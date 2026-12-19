"""
typiclust.py -- TypiClust selection (Hacohen, Dekel & Weinshall, "Active Learning on a Budget: Opposite Strategies
Suit High and Low Budgets", ICML 2022), as an optional literature baseline arm for bench.py.

Ported from the authors' code (github.com/avihu111/TypiClust, deep-al/pycls/al/typiclust.py, read Dec 17 2026):
  * features are L2-normalised (pycls/datasets/utils/features.py: load_features(normalized=True));
  * K-Means over labelled + unlabelled pool features into min(|L| + B, 500) clusters
    (sklearn KMeans if <= 50 clusters, else MiniBatchKMeans(batch_size=5000));
  * clusters with size <= 5 are dropped; clusters are sorted by (number of labelled members ascending,
    cluster size descending); the i-th pick goes to cluster i mod n_clusters;
  * inside the cluster, among the still-unlabelled members, pick the max typicality
    1 / (mean squared-L2 distance to the K nearest neighbours + 1e-5), K = min(20, n_members // 2)
    (faiss IndexFlatL2 returns SQUARED L2 distances; self is excluded).

Differences from the authors' setting (disclose in the paper):
  * features: frozen ImageNet ResNet18 (the same 512-d features SMILE uses in bench.py), not SimCLR/DINO
    self-supervised features. Same features for every strategy keeps the comparison about the selection rule.
  * exact NN with numpy instead of faiss (same result up to ties); KMeans gets a fixed random_state and n_init=10
    (the authors use sklearn defaults without a seed).
  * arithmetic in float64 (features are cast before L2 normalisation; the authors keep float32), and the labelled
    count per cluster is computed with np.bincount over the labelled rows (same counts as the authors' loop);
  * guards the authors' code does not need on CIFAR: a cluster whose members are all labelled is skipped, and a
    cluster with a single unlabelled member returns that member (K would be 0).
Pure numpy + sklearn, no torch: runs in bench.py's spawned selection process.
"""
from __future__ import annotations

import numpy as np

MIN_CLUSTER_SIZE = 5
MAX_NUM_CLUSTERS = 500
K_NN = 20


def _l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    from sklearn.cluster import KMeans, MiniBatchKMeans
    if k <= 50:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    else:
        km = MiniBatchKMeans(n_clusters=k, batch_size=5000, n_init=10, random_state=seed)
    return km.fit_predict(x)


def typicality(x: np.ndarray, k: int) -> np.ndarray:
    """1 / (mean squared-L2 distance to the k nearest OTHER points + 1e-5)."""
    sq = (x * x).sum(1)
    d = np.maximum(sq[:, None] + sq[None, :] - 2.0 * x @ x.T, 0.0)
    np.fill_diagonal(d, np.inf)
    nn = np.sort(d, axis=1)[:, :k]
    return 1.0 / (nn.mean(axis=1) + 1e-5)


def select(unl_feats: np.ndarray, lab_feats: np.ndarray, batch: int, seed: int = 0):
    """Return (LOCAL row positions into unl_feats, info). lab_feats may have 0 rows (cold start)."""
    unl = _l2n(unl_feats)
    lab = _l2n(lab_feats) if len(lab_feats) else np.empty((0, unl.shape[1]))
    n_l, n_u = len(lab), len(unl)
    assert batch <= n_u
    feats = np.concatenate([lab, unl])                    # labelled first, as in the authors' relevant_indices
    n_clusters = min(n_l + batch, MAX_NUM_CLUSTERS)
    labels = _kmeans(feats, n_clusters, seed).copy()
    ids, sizes = np.unique(labels, return_counts=True)
    lab_counts = np.bincount(labels[:n_l], minlength=n_clusters)[ids] if n_l else np.zeros(len(ids), int)
    keep = sizes > MIN_CLUSTER_SIZE
    ids, sizes, lab_counts = ids[keep], sizes[keep], lab_counts[keep]
    order = np.lexsort((-sizes, lab_counts))              # existing_count asc, then size desc
    ids = ids[order]
    labels[:n_l] = -1
    chosen, picked_from = [], []
    i = 0
    while len(chosen) < batch:
        if i >= 10 * (len(ids) + batch):
            raise RuntimeError("TypiClust could not fill the batch (no cluster with unlabelled members)")
        c = ids[i % len(ids)]
        i += 1
        members = np.flatnonzero(labels == c)
        if len(members) == 0:                             # guard: cluster exhausted
            continue
        if len(members) == 1:
            best = members[0]
        else:
            best = members[int(np.argmax(typicality(feats[members], min(K_NN, len(members) // 2))))]
        chosen.append(int(best) - n_l)
        picked_from.append(int(c))
        labels[best] = -1
    local = np.asarray(chosen, dtype=np.int64)
    assert len(np.unique(local)) == batch and local.min() >= 0
    return local, dict(n_clusters=int(n_clusters), quota=np.asarray(picked_from))   # quota = cluster id of each pick
