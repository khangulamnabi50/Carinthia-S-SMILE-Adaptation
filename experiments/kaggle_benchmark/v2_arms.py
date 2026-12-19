"""
v2_arms.py -- the three SMILE variants of the v2 protocol (docs/results/v2_protocol.md, frozen Dec 19 2026).

  smile6x4   : smile_core.run_smile with the authors' fixed n_clusters = 6 (instead of silhouette k)
  smilehyb   : per step, r uniform-random picks + (k - r) SMILE picks; r from the cumulative 1-in-4 rule
               hybrid_n_random(n0, k) so that after reaching n labels exactly floor(n / 4) were random
  smilelocal : V1 SMILE (silhouette k) on max-pooled ResNet18 layer4 features; the features are computed in
               bench.py (resnet18_features(..., pool="max")), so selection here is plain run_smile

smile_core.py is NOT changed: the V1 SMILE / Random code path stays byte-identical.
Pure numpy + sklearn, no torch: runs in bench.py's spawned selection process.
"""
from __future__ import annotations

import numpy as np

V2_SMILE_ARMS = ("smile6x4", "smilehyb", "smilelocal")
AUTHORS_N_CLUSTERS = 6          # MI-LAB-IITM SMILE.py: n_clusters = 6, k = 4
HYBRID_PERIOD = 4               # 1 random in every 4 labels (3 SMILE + 1 random), fixed a priori


def hybrid_n_random(n0: int, k: int, period: int = HYBRID_PERIOD) -> int:
    """Random picks for the step n0 -> n0 + k under the cumulative rule (floor(n / period) random after n labels)."""
    return (n0 + k) // period - n0 // period


def select(strategy, feats, k, seed, smile_kw, n_random=0):
    """Return (LOCAL row positions into feats, info dict). smile_kw = V1 kwargs for smile_core.run_smile."""
    import smile_core as sc
    n = len(feats)
    if strategy == "smile6x4":
        kw = dict(smile_kw, n_clusters=AUTHORS_N_CLUSTERS)
        return sc.run_smile(feats, k, seed, **kw)
    if strategy == "smilelocal":
        return sc.run_smile(feats, k, seed, **smile_kw)
    if strategy == "smilehyb":
        assert 0 <= n_random <= k
        info = {}
        if k - n_random > 0:
            s_local, info = sc.run_smile(feats, k - n_random, seed, **smile_kw)
            s_local = np.asarray(s_local, np.int64)
        else:
            s_local = np.empty(0, np.int64)
        rest = np.setdiff1d(np.arange(n), s_local)
        r_local = np.random.default_rng([int(seed), 1]).choice(rest, size=n_random, replace=False).astype(np.int64)
        local = np.concatenate([s_local, r_local])
        assert len(np.unique(local)) == k
        info = dict(info, n_random=int(n_random), random_local=r_local)
        return local, info
    raise ValueError(f"unknown v2 arm '{strategy}'")
