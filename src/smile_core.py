"""
smile_core.py  --  numpy / scipy / sklearn only (no torch).

Contents
  1. build_cache()      one-time pkl -> uint8 .npy memmaps on local disk (OOM safety)
  2. make_splits()      fixed test split + unlabeled pool
  3. PoolState          absolute-index bookkeeping (labeled / unlabeled / train / val)
  4. SMILE selection    t-SNE -> KMeans(silhouette) -> spread ranking -> maximin LHS
     + baselines        k-center greedy, random
"""
from __future__ import annotations

import gc
import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# =============================================================================
# 1. Data cache  (pkl -> memmap).  Everything downstream reads via np.load(mmap).
# =============================================================================
def _to_gray_u8(a) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 3:  # collapse a channel axis if present
        if a.shape[-1] in (1, 3):
            a = a[..., 0] if a.shape[-1] == 1 else a.mean(-1)
        elif a.shape[0] in (1, 3):
            a = a[0] if a.shape[0] == 1 else a.mean(0)
        else:
            raise ValueError(f"Cannot interpret image shape {a.shape}")
    if a.ndim != 2:
        raise ValueError(f"Expected 2-D image, got {a.shape}")
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if lo >= 0.0 and hi <= 1.0 + 1e-6:      # [0,1] floats
        a = a * 255.0
    else:                                    # z-scored / arbitrary range -> per-image min-max
        a = (a - lo) / (hi - lo + 1e-8) * 255.0
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _mask_to_u8(m) -> np.ndarray:
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0] if m.shape[-1] == 1 else (m[0] if m.shape[0] == 1 else m.max(-1))
    thr = 0.5 if m.dtype.kind == "f" else 0
    return (m > thr).astype(np.uint8)


def build_cache(pkl_path: str, cache_dir: str, img_key: str = "images",
                mask_key: str = "masks", force: bool = False) -> dict:
    """Convert the pickle into two uint8 memmaps (N,H,W). Idempotent.
    Run once, ideally in a fresh runtime: peak RAM ~= the pickle's contents."""
    os.makedirs(cache_dir, exist_ok=True)
    meta_p = os.path.join(cache_dir, "meta.json")
    if os.path.exists(meta_p) and not force:
        return json.load(open(meta_p))

    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    for k in (img_key, mask_key):
        if k not in d:
            raise KeyError(f"'{k}' not in pickle. Keys found: {list(d.keys())}")
    imgs, msks = d[img_key], d[mask_key]
    del d
    n = len(imgs)
    assert len(msks) == n, "images / masks length mismatch"

    h, w = _to_gray_u8(imgs[0]).shape
    img_p, msk_p = (os.path.join(cache_dir, s) for s in ("images_u8.npy", "masks_u8.npy"))
    X = np.lib.format.open_memmap(img_p, mode="w+", dtype=np.uint8, shape=(n, h, w))
    Y = np.lib.format.open_memmap(msk_p, mode="w+", dtype=np.uint8, shape=(n, h, w))
    for i in range(n):
        a, m = _to_gray_u8(imgs[i]), _mask_to_u8(msks[i])
        if a.shape != (h, w) or m.shape != (h, w):
            raise ValueError(f"Item {i}: shape {a.shape}/{m.shape} != {(h, w)}. "
                             "Cache needs uniform size (your preprocessing resized them?).")
        X[i], Y[i] = a, m
        if isinstance(imgs, list):           # free progressively
            imgs[i] = None
            if isinstance(msks, list):
                msks[i] = None
    X.flush(); Y.flush()
    fg = float(np.mean([Y[i].mean() for i in range(0, n, max(1, n // 200))]))
    del X, Y, imgs, msks
    gc.collect()
    meta = dict(n=n, h=h, w=w, img_path=img_p, msk_path=msk_p, fg_fraction_est=fg)
    json.dump(meta, open(meta_p, "w"))
    return meta


# =============================================================================
# 2. Splits
# =============================================================================
def make_splits(n_total: int, n_test: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pool_ids, test_ids) as sorted absolute indices into the cache."""
    perm = np.random.default_rng(seed).permutation(n_total)
    return np.sort(perm[n_test:]).astype(np.int64), np.sort(perm[:n_test]).astype(np.int64)


# =============================================================================
# 3. PoolState -- the ONLY owner of labeled/unlabeled bookkeeping
# =============================================================================
class PoolState:
    """All ids are ABSOLUTE indices into the cache arrays.

    Invariant: feature row i  <->  state.unlabeled[i].  Selection returns LOCAL row
    positions; the caller maps them with `state.unlabeled[local]` exactly once.
    """

    def __init__(self, pool_ids, test_ids):
        self.pool_ids = np.asarray(pool_ids, dtype=np.int64)
        self.test_ids = np.asarray(test_ids, dtype=np.int64)
        self.unlabeled = self.pool_ids.copy()          # kept sorted & unique
        self.train_ids: List[int] = []
        self.val_ids: List[int] = []
        self.history: List[dict] = []

    @property
    def n_labeled(self) -> int:
        return len(self.train_ids) + len(self.val_ids)

    def reveal(self, abs_ids, val_frac: float, rng: np.random.Generator) -> None:
        """Simulated annotation: move ids unlabeled -> labeled and assign each to
        train OR val (base-image level; never changes later)."""
        abs_ids = np.asarray(abs_ids, dtype=np.int64)
        assert len(np.unique(abs_ids)) == len(abs_ids), "duplicate ids in batch"
        assert np.isin(abs_ids, self.unlabeled).all(), "revealing an id that is not unlabeled"
        self.unlabeled = self.unlabeled[~np.isin(self.unlabeled, abs_ids)]
        perm = rng.permutation(abs_ids)
        n_val = int(round(val_frac * len(perm)))
        if len(self.val_ids) == 0:
            n_val = max(n_val, 1)                      # always have >=1 val image
        n_val = min(n_val, len(perm) - 1) if len(perm) > 1 else 0
        self.val_ids += [int(i) for i in perm[:n_val]]
        self.train_ids += [int(i) for i in perm[n_val:]]
        self.check()

    def check(self) -> None:
        tr, va = set(self.train_ids), set(self.val_ids)
        un, pool, test = set(self.unlabeled.tolist()), set(self.pool_ids.tolist()), set(self.test_ids.tolist())
        assert not (tr & va), "train/val overlap"
        assert not ((tr | va) & un), "labeled/unlabeled overlap"
        assert (tr | va) | un == pool, "labeled U unlabeled != pool"
        assert not (pool & test), "test leaked into pool"
        assert len(un) == len(self.unlabeled) and np.all(np.diff(self.unlabeled) > 0), "unlabeled not sorted/unique"

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        json.dump(dict(pool_ids=self.pool_ids.tolist(), test_ids=self.test_ids.tolist(),
                       unlabeled=self.unlabeled.tolist(), train_ids=self.train_ids,
                       val_ids=self.val_ids, history=self.history), open(tmp, "w"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "PoolState":
        d = json.load(open(path))
        s = cls(d["pool_ids"], d["test_ids"])
        s.unlabeled = np.asarray(d["unlabeled"], dtype=np.int64)
        s.train_ids, s.val_ids, s.history = d["train_ids"], d["val_ids"], d["history"]
        s.check()
        return s


# =============================================================================
# 4. Selection strategies.  All return LOCAL row positions into `features`.
# =============================================================================
def _check_features(features: np.ndarray) -> None:
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("features must be a finite 2-D array (got NaN/inf or wrong rank) -- "
                         "check the model / hook before selecting.")


def _embed_tsne(features: np.ndarray, seed: int, perplexity: float = 30.0,
                pca_dim: int = 50) -> np.ndarray:
    n = len(features)
    X = StandardScaler().fit_transform(features.astype(np.float64))
    if X.shape[1] > pca_dim and n > pca_dim:
        X = PCA(n_components=pca_dim, random_state=seed).fit_transform(X)
    perp = float(min(perplexity, max(2.0, (n - 1) / 3.0)))
    return TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto",
                random_state=seed).fit_transform(X)


def _choose_n_clusters(emb: np.ndarray, k_max: int, seed: int) -> int:
    """Silhouette-selected k (paper, Sec 2.2)."""
    best_k, best_s = 2, -1.0
    ss = min(len(emb), 2000)
    for k in range(2, max(3, min(k_max, len(emb) - 1)) + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb)
        if len(np.unique(lab)) < 2:
            continue
        s = silhouette_score(emb, lab, sample_size=ss, random_state=seed)
        if s > best_s:
            best_k, best_s = k, s
    return best_k


def _allocate_quota(sizes: np.ndarray, spreads: np.ndarray, batch: int) -> np.ndarray:
    """Round-robin over clusters in DESCENDING spread order, capped by cluster size.
    => every cluster gets batch//C, the remainder goes to the highest-spread clusters,
       and if batch < C only the top-spread clusters get a slot. Sum == min(batch, sum(sizes))."""
    quota = np.zeros(len(sizes), dtype=int)
    order = np.argsort(-spreads)
    remaining = min(batch, int(sizes.sum()))
    while remaining > 0:
        progressed = False
        for c in order:
            if remaining == 0:
                break
            if quota[c] < sizes[c]:
                quota[c] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quota


def _lhs(m: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Plain Latin hypercube in [0,1]^d."""
    perms = np.stack([rng.permutation(m) for _ in range(d)], axis=1)
    return (perms + rng.random((m, d))) / m


def _maximin_lhs_pick(points: np.ndarray, m: int, rng: np.random.Generator,
                      n_trials: int = 200) -> np.ndarray:
    """Pick m DISTINCT real points from `points` (n,2) via maximin LHS:
    draw n_trials LHS designs, keep the one with the largest minimum pairwise
    distance, then snap design points to unique real points (Hungarian assignment)."""
    n = len(points)
    if m >= n:
        return np.arange(n)
    best, best_d = None, -1.0
    for _ in range(n_trials):
        u = _lhs(m, 2, rng)
        dmin = pdist(u).min() if m > 1 else 0.0
        if dmin > best_d:
            best, best_d = u, dmin
    lo, hi = points.min(0), points.max(0)
    design = lo + best * (hi - lo)
    r, c = linear_sum_assignment(cdist(design, points))
    return c[np.argsort(r)]


def run_smile(features: np.ndarray, batch: int, seed: int = 0,
              n_clusters: Optional[int] = None, max_clusters: int = 10,
              perplexity: float = 30.0, pca_dim: int = 50) -> Tuple[np.ndarray, dict]:
    """SMILE: t-SNE(2D) -> KMeans (k by silhouette) -> rank clusters by spread
    (L2 norm of per-axis std) -> maximin-LHS inside each cluster.
    Guarantees exactly min(batch, n) unique local indices."""
    n = len(features)
    _check_features(features)
    if batch >= n:
        return np.arange(n), {"note": "batch >= pool, returned everything"}
    if features.std(axis=0).max() < 1e-8:      # constant features crash sklearn's t-SNE (NaN init)
        print("[SMILE] WARNING: features are constant -> falling back to random selection")
        return run_random(n, batch, seed)
    rng = np.random.default_rng(seed)
    emb = _embed_tsne(features, seed, perplexity, pca_dim)
    k = n_clusters or _choose_n_clusters(emb, max_clusters, seed)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb)
    cl = np.unique(labels)
    sizes = np.array([(labels == c).sum() for c in cl])
    spreads = np.array([np.linalg.norm(emb[labels == c].std(axis=0)) for c in cl])
    quota = _allocate_quota(sizes, spreads, batch)

    chosen: List[int] = []
    for ci in np.argsort(-spreads):                      # descending spread
        if quota[ci] == 0:
            continue
        members = np.flatnonzero(labels == cl[ci])
        pick = _maximin_lhs_pick(emb[members], int(quota[ci]), rng)
        chosen.extend(members[pick].tolist())
    chosen = np.asarray(chosen, dtype=np.int64)
    assert len(chosen) == len(np.unique(chosen)) == min(batch, n)
    return chosen, dict(embedding=emb, labels=labels, spreads=spreads, quota=quota, n_clusters=int(k))


def run_kcenter_greedy(features: np.ndarray, batch: int, seed: int = 0,
                       labeled_features: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
    """Greedy k-center (Sener & Savarese 2018, Algorithm 1) in the full feature space.
    Baseline / ablation -- this is NOT what the SMILE paper does.

    labeled_features: features of ALL images labelled so far. They are the first centres, as in Algorithm 1. Only when nothing is
    labelled yet, the first image is drawn at random. The scaler is fitted on unlabelled + labelled rows together, which is the
    whole pool at every step. Until Dec 27 2026 the labelled images were ignored and every call started from a random image;
    the K-Center results of Report 1 come from that restarted variant (KNOWN_ISSUES.md)."""
    n = len(features)
    _check_features(features)
    if batch <= 0:
        return np.empty(0, dtype=np.int64), {}
    if batch >= n:
        return np.arange(n), {}
    lab = np.empty((0, features.shape[1])) if labeled_features is None else np.asarray(labeled_features)
    if len(lab):
        _check_features(lab)
    Z = StandardScaler().fit_transform(np.concatenate([features, lab]).astype(np.float64)).astype(np.float32)
    X, chosen, dmin = Z[:n], [], np.full(n, np.inf, np.float32)
    for c in Z[n:]:
        dmin = np.minimum(dmin, ((X - c) ** 2).sum(1))
    if not len(lab):
        first = int(np.random.default_rng(seed).integers(n))
        chosen.append(first)
        dmin = ((X - X[first]) ** 2).sum(1)
        dmin[first] = -1.0
    while len(chosen) < batch:
        nxt = int(np.argmax(dmin))
        chosen.append(nxt)
        dmin = np.minimum(dmin, ((X - X[nxt]) ** 2).sum(1))
        dmin[chosen] = -1.0                      # never re-pick (matters with duplicate points)
    return np.asarray(chosen, dtype=np.int64), {}


def run_random(n_items: int, batch: int, seed: int = 0) -> Tuple[np.ndarray, dict]:
    return np.random.default_rng(seed).choice(n_items, size=min(batch, n_items), replace=False), {}


def select_batch(strategy: str, features: Optional[np.ndarray], batch: int, seed: int,
                 n_items: Optional[int] = None, labeled_features: Optional[np.ndarray] = None,
                 **smile_kw) -> Tuple[np.ndarray, dict]:
    if strategy == "smile":
        return run_smile(features, batch, seed, **smile_kw)
    if strategy == "kcenter":
        return run_kcenter_greedy(features, batch, seed, labeled_features)
    if strategy == "random":
        return run_random(n_items if features is None else len(features), batch, seed)
    raise ValueError(f"unknown strategy '{strategy}'")
