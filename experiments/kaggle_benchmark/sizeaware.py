"""
sizeaware.py -- selection rules of Paper 1 (protocol: docs/results/sizeaware_protocol.md). numpy / scipy only at import.

  sizequota  size quota + uniform random pick inside a size bin
  sizesmile  the same quota + SMILE (smile_core.run_smile, unchanged) inside a size bin
  entropy    mean of the 50 highest pixel entropies of the U-Net trained at the previous budget (see entropy_scores)

The size of the defect is ESTIMATED FROM THE IMAGE before any label exists: Gaussian blur (sigma 1), pixels further than
K = 6 robust standard units (median absolute deviation + 0.5 grey levels) from the image median, largest connected component
that touches the central half of the image. No mask and no model is used. K was fixed on pool masks (protocol, section 3).

Freeze the estimates (done once, committed):
  python sizeaware.py --orig /path/to/zenodo/data --out docs/results/sizeaware/size_proxy.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SIZE_ARMS = ("sizesmile", "sizequota")
K = 6                                             # primary threshold; the others are only for the selection-count table
KS = (4, 6, 8, 12)
EDGES = (1, 150, 300, 600, 1200, 2400, 4800)      # px: bin 0 = nothing found, 1 = 1..149, ..., 7 = 4800 and more
KEEP = 250                                        # columns 0..249: the dark scan border on the right is left out
MIN_SMILE = 30                                    # below this many images t-SNE/KMeans is pointless -> random in the bin
ENTROPY_TOP = 50                                  # px, = the frozen minimum component area of the scoring


# ---------------------------------------------------------------------------- size estimate
def estimate_size(img_u8, ks=(K,)):
    """256x256 uint8 image -> list of estimated defect sizes in px, one per threshold."""
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(np.asarray(img_u8, np.float32), 1.0)[:, :KEEP]
    h, w = img_u8.shape
    m = np.median(a)
    mad = np.median(np.abs(a - m)) + 0.5
    out = []
    for k in ks:
        lab, _ = ndi.label(np.abs(a - m) > k * mad, np.ones((3, 3)))
        c = np.unique(lab[h // 4:3 * h // 4, w // 4:3 * w // 4])
        c = c[c > 0]
        out.append(int(np.bincount(lab.ravel())[c].max()) if len(c) else 0)
    return out


def size_bins(px):
    return np.digitize(np.asarray(px), EDGES)


def load_bins(path, n):
    """-> array bin[id] for all n images (committed csv, column px_k6)."""
    rows = list(csv.DictReader(open(path, newline="")))
    if [int(r["id"]) for r in rows] != list(range(n)):
        raise ValueError(f"{path}: needs ids 0..{n - 1} in order")
    return size_bins([int(r[f"px_k{K}"]) for r in rows])


# ---------------------------------------------------------------------------- quota
def quota(bins_unlabeled, bins_labeled, k, rng):
    """How many of the k picks go to each bin: every pick goes to the bin with the fewest labels so far (ties at random),
    among bins that still have unlabelled images. Over many picks this gives equal shares."""
    n_bins = len(EDGES) + 1
    have = np.bincount(np.asarray(bins_labeled, np.int64), minlength=n_bins).astype(int)
    left = np.bincount(np.asarray(bins_unlabeled, np.int64), minlength=n_bins).astype(int)
    if left.sum() < k:
        raise ValueError("fewer unlabelled images than picks")
    q = np.zeros(n_bins, int)
    for _ in range(k):
        open_ = np.flatnonzero(left - q > 0)
        load = (have + q)[open_]
        q[rng.choice(open_[load == load.min()])] += 1
    return q


def select(strategy, feats, k, seed, bins_unlabeled, bins_labeled, smile_kw=None):
    """-> (local row positions, info). feats row i <-> bins_unlabeled[i]."""
    if strategy not in SIZE_ARMS:
        raise ValueError(strategy)
    rng = np.random.default_rng(seed)
    bins_unlabeled = np.asarray(bins_unlabeled)
    q = quota(bins_unlabeled, bins_labeled, k, rng)
    chosen = []
    for b in np.flatnonzero(q):
        members = np.flatnonzero(bins_unlabeled == b)
        if strategy == "sizesmile" and len(members) >= MIN_SMILE:
            import smile_core as sc
            pick, _ = sc.run_smile(np.asarray(feats)[members], int(q[b]), seed=int(seed) * 10 + int(b), **(smile_kw or {}))
        else:
            pick = rng.choice(len(members), size=int(q[b]), replace=False)
        chosen.extend(members[pick].tolist())
    chosen = np.asarray(chosen, np.int64)
    assert len(np.unique(chosen)) == k
    return chosen, dict(size_quota=q)


# ---------------------------------------------------------------------------- entropy
def top_mean_entropy(logits, top=ENTROPY_TOP):
    """torch (B,H,W) logits -> (B,) mean of the `top` largest binary pixel entropies (nats)."""
    import torch
    import torch.nn.functional as F
    z = logits.float()
    h = F.binary_cross_entropy_with_logits(z, torch.sigmoid(z), reduction="none")      # = H(p), stable for large |z|
    return h.flatten(1).topk(top, dim=1).values.mean(1)


def entropy_scores(alp, model, X, ids, device, amp, keep_w=254, batch=16):
    """Score every image in `ids`; columns 254-255 (scan border) are left out, as in the scoring."""
    import torch
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), batch):
            x = torch.from_numpy(np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids[s:s + batch]]))[:, None].to(device)
            xp, (h, w) = alp.pad16(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                z = model(xp)
            out.append(top_mean_entropy(z[:, 0, :h, :min(w, keep_w)]).cpu().numpy())
    s = np.concatenate(out)
    if not np.isfinite(s).all():
        raise RuntimeError("non-finite entropy scores")
    return s


def top_k_by_score(scores, k):
    """Local positions of the k highest scores; ties go to the lower image id (stable sort)."""
    return np.argsort(-np.asarray(scores), kind="stable")[:k]


# ---------------------------------------------------------------------------- make the frozen csv
def _one(p):
    from PIL import Image
    return estimate_size(np.asarray(Image.open(p).convert("L").resize((256, 256), Image.BILINEAR)), KS)


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="unpacked Zenodo data.zip (images/, masks/)")
    ap.add_argument("--split_csv", default=os.path.join(REPO, "docs/results/newsplit/split_g1.csv"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.split_csv, newline="")))
    with ProcessPoolExecutor() as ex:
        px = list(ex.map(_one, [os.path.join(a.orig, "images", r["filename"] + ".jpg") for r in rows], chunksize=50))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["id"] + [f"px_k{k}" for k in KS])
        w.writerows([int(r["id"]), *p] for r, p in zip(rows, px))
    b = size_bins([p[KS.index(K)] for p in px])
    pool = np.array([r["split"] == "pool" for r in rows])
    print("pool images per size bin (K = 6):", np.bincount(b[pool], minlength=len(EDGES) + 1).tolist(), file=sys.stderr)


if __name__ == "__main__":
    main()
