"""
make_newsplit.py -- builds the frozen group-aware split of docs/results/newsplit_protocol.md (section 2). CPU only.

Input: the original Carinthia-S files (Zenodo 16895427, data.zip unpacked: images/*.jpg, masks/*.png) and the committed
id <-> filename table (class_labels.csv, order confirmed in order_verify.json). No model output is read.

  1. repeat score r(i,j): peak over all shifts of the whitened cross-correlation of the high-passed images (256 px,
     halved to 128 px, tapered; scan border replaced). High only if the same physical structure is in both images.
  2. look-alike score c(i,j): plain Pearson correlation of the images at 128 px without shift, with mask IoU J(i,j).
  3. groups = connected components of  r >= 0.45  OR  (c >= 0.94 and J >= 0.5, both masks non-empty)
  4. candidates = groups without any image of the old 500-image test set or of the seed-2026 dev set (A = 50 was tuned there)
  5. whole groups are drawn in a random order (rng 20261222) until every stratum (class x size) has its proportional
     share of 1,000 test images. Everything else is the pool.

Usage: python make_newsplit.py --orig /path/to/data --work /tmp/newsplit [--jobs 4]       (about 6 min on 4 cores)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
S = 128                          # side of the registered images
R_MIN, C_MIN, J_MIN = 0.45, 0.94, 0.5
N_TEST, DRAW_SEED = 1000, 20261222
KEEP_W, SMALL = 254, 300         # as v2_eval.py
SIZES = ("empty", "small", "large")


def load(orig, rows):
    """-> images (n,256,256) u8 bilinear; masks (n,256,256) bool, nearest, any non-zero = defect; same at > 127."""
    from PIL import Image
    X, M, M127 = [], [], []
    for r in rows:
        with Image.open(os.path.join(orig, "images", r["filename"] + ".jpg")) as im:
            X.append(np.asarray(im.convert("L").resize((256, 256), Image.BILINEAR)))
        with Image.open(os.path.join(orig, "masks", r["filename"] + ".png")) as im:
            m = np.asarray(im.convert("L"))
        m = m[np.arange(256) * m.shape[0] // 256][:, np.arange(256) * m.shape[1] // 256]
        M.append(m > 0); M127.append(m > 127)
    return np.stack(X), np.stack(M), np.stack(M127)


def spectra(X):
    """Whitened unit-norm rfft2 of the high-passed images; irfft2(F_i * conj(F_j)) is then the correlation over shifts."""
    import scipy.fft as sf
    from scipy.ndimage import gaussian_filter
    t = np.hanning(S + 2)[1:-1] ** 0.5
    F = np.empty((len(X), S, S // 2 + 1), np.complex64)
    for i, x in enumerate(X):
        a = x.astype(np.float32); a[:, 250:] = a[:, [249]]
        a = (a - gaussian_filter(a, 4)).reshape(S, 2, S, 2).mean((1, 3)) * np.outer(t, t)
        F[i] = sf.rfft2(a - a.mean())
    mag = np.sqrt((np.abs(F) ** 2).mean(0))
    F /= mag + 1e-3 * mag.max(); F[:, 0, 0] = 0
    h = np.full(S // 2 + 1, 2.0); h[0] = h[-1] = 1
    return F / (np.sqrt((np.abs(F) ** 2 * h).sum((1, 2)))[:, None, None] / S).astype(np.float32)


def _rows(a):
    """Repeat scores r(i, j > i) for rows w, w+jobs, ..."""
    import scipy.fft as sf
    path, w, jobs = a
    F = np.load(path, mmap_mode="r"); n = len(F)
    out = {}
    for i in range(w, n, jobs):
        v = np.zeros(n, np.float16)
        for s in range(i + 1, n, 256):
            v[s:s + 256] = sf.irfft2(F[s:s + 256] * F[i].conj(), s=(S, S), overwrite_x=True).reshape(-1, S * S).max(1)
        out[i] = v
    return out


def repeat_scores(X, work, jobs):
    p = os.path.join(work, "repeat_scores.npy")
    if not os.path.exists(p):
        fp = os.path.join(work, "spectra.npy"); np.save(fp, spectra(X))
        R = np.zeros((len(X), len(X)), np.float16)
        with ProcessPoolExecutor(jobs) as ex:
            for d in ex.map(_rows, [(fp, w, jobs) for w in range(jobs)]):
                for i, v in d.items():
                    R[i] = v
        np.save(p, np.maximum(R, R.T)); os.remove(fp)
    return np.load(p)


def lookalike_scores(X, M):
    D = X.reshape(len(X), S, 2, S, 2).mean((2, 4), dtype=np.float32)[:, 1:-1, 1:-1].reshape(len(X), -1)
    D -= D.mean(1, keepdims=True); D /= np.linalg.norm(D, axis=1, keepdims=True)
    C = D @ D.T
    m = M[:, ::2, ::2].reshape(len(M), -1).astype(np.float32)
    I = m @ m.T; s = m.sum(1)
    J = I / np.maximum(s[:, None] + s[None] - I, 1)
    np.fill_diagonal(C, -1); np.fill_diagonal(J, 0)
    return C, J


def quotas(strata, n_test):
    """Proportional counts per stratum, largest remainder."""
    names, cnt = np.unique(strata, return_counts=True)
    x = n_test * cnt / cnt.sum(); q = np.floor(x).astype(int)
    q[np.argsort(-(x - q), kind="stable")[:n_test - q.sum()]] += 1
    return dict(zip(names.tolist(), q.tolist()))


def draw(groups, strata, blocked, n_test, seed):
    """Whole groups in random order; a group is taken only if no stratum quota is exceeded. -> bool test mask."""
    q = quotas(strata, n_test)
    left, test = dict(q), np.zeros(len(groups), bool)
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(int(g), []).append(i)
    for g in np.random.default_rng(seed).permutation(sorted(members)):
        m = members[int(g)]
        need = {}
        for i in m:
            need[strata[i]] = need.get(strata[i], 0) + 1
        if not blocked[m].any() and all(left[s] >= k for s, k in need.items()):
            test[m] = True
            for s, k in need.items():
                left[s] -= k
    if any(left.values()):
        raise RuntimeError(f"quota not filled: { {s: k for s, k in left.items() if k} }")
    return test, q


def main():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--work", required=True, help="folder for the cached pair scores")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "docs/results/newsplit"))
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out_dir, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(REPO, "docs/results/class_analysis/class_labels.csv"), newline="")))
    X, M, M127 = load(a.orig, rows)
    n = len(rows)
    px, pxc, px127 = (v.reshape(n, -1).sum(1) for v in (M, M[:, :, :KEEP_W], M127))
    assert px.tolist() == [int(r["gt_px"]) for r in rows], "masks do not match the committed defect pixel counts"
    R = repeat_scores(X, a.work, a.jobs)
    C, J = lookalike_scores(X, M)
    rep, look = R >= R_MIN, (C >= C_MIN) & (J >= J_MIN)
    n_grp, groups = connected_components(csr_matrix(rep | look), directed=False)
    old_test = np.array([r["split"] == "test" for r in rows])
    dev = np.zeros(n, bool)
    dev[json.load(open(os.path.join(REPO, "docs/results/postproc/dev_set.json")))["dev_ids"]] = True
    assert old_test.sum() == 500 and dev.sum() == 500 and not (old_test & dev).any()
    size = np.where(pxc == 0, "empty", np.where(pxc <= SMALL, "small", "large"))
    strata = np.array([f"c{r['label']}_{s}" for r, s in zip(rows, size)])
    test, q = draw(groups, strata, old_test | dev, N_TEST, DRAW_SEED)
    grey = (px - px127) > 0.1 * np.maximum(px, 1)
    sim = np.where(test, np.where(test[None], 0, R).max(1), np.nan)
    assert not (set(groups[test]) & set(groups[~test])), "a group is on both sides"
    with open(os.path.join(a.out_dir, "split_g1.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["id", "filename", "split", "group", "label", "size", "gt_px", "gt_px_crop", "grey_over10", "max_pool_sim"])
        for i, r in enumerate(rows):
            w.writerow([i, r["filename"], "test" if test[i] else "pool", int(groups[i]), r["label"], size[i], int(px[i]), int(pxc[i]),
                        int(grey[i]), f"{sim[i]:.4f}" if test[i] else ""])
    iu = np.triu_indices(n, 1)
    sizes = np.bincount(groups)
    strong = [(int(i), int(j), round(float(R[i, j]), 3)) for i, j in zip(*np.nonzero(np.triu(R >= 0.45, 1)))]
    Cp, Jp = np.where(test[None], -1, C), np.where(test[None], 0, J)          # similarity of test images to pool images
    def old_style(rowsel, colsel):
        return round(float(((J[np.ix_(rowsel, colsel)] > 0.3) & (C[np.ix_(rowsel, colsel)] > 0.8)).any(1).mean()), 3)
    info = dict(n=n, n_pool=int((~test).sum()), n_test=int(test.sum()), draw_seed=DRAW_SEED,
                rules=dict(repeat_r=R_MIN, lookalike_c=C_MIN, lookalike_iou=J_MIN),
                pairs=dict(all=len(iu[0]), repeat_rule=int(rep[iu].sum()), lookalike_rule=int(look[iu].sum())),
                groups=dict(n_groups=int(n_grp), multi=int((sizes > 1).sum()), images_in_multi=int(sizes[sizes > 1].sum()),
                            largest=int(sizes.max())),
                old_split_pairs_crossing=int(((rep | look)[np.ix_(old_test, ~old_test)]).sum()),
                old_test_or_dev_in_new_test=int((test & (old_test | dev)).sum()),
                quotas=q, size_counts={w: {s: int((size[m] == s).sum()) for s in SIZES} for w, m in (("pool", ~test), ("test", test))},
                class_counts={w: {str(c): int(sum(rows[i]["label"] == str(c) for i in np.flatnonzero(m))) for c in range(1, 7)}
                              for w, m in (("pool", ~test), ("test", test))},
                test_grey_over10=dict(all=int(grey[test].sum()), small=int((grey & test & (size == "small")).sum())),
                lookalike_share_c08_iou03=dict(old=old_style(old_test, ~old_test), new=old_style(test, ~test)),
                max_repeat_score_test_vs_pool=round(float(np.nanmax(sim)), 3),
                max_lookalike_c_nonempty_test_vs_pool=round(float(np.where(Jp >= J_MIN, Cp, -1)[test].max()), 3),
                strongest_repeat_pairs=sorted(strong, key=lambda t: -t[2])[:25])
    json.dump(info, open(os.path.join(a.out_dir, "split_g1.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
