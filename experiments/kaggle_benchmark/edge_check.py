"""
edge_check.py -- is the right-most image column (x = 255) a data / annotation artefact?

Why: gate_eval.py showed that after A = 50 almost all false-positive pixels on the empty-GT test images lie in
the LAST column (x = 255): 45,240 of 46,674 for SMILE and 9,656 of 9,819 for Random, pooled over all models
(docs/results/gate_eval.md). The components are thin vertical lines, and the models are very confident
about them (max probability >= 0.99). A model learns that confidently only if the training data teaches it, so
this script checks the DATA. It needs no GPU and no checkpoints.

For the first and last EDGE columns and rows, and the interior as reference, it reports:
  * image side: mean / std of the grey value, share of images where that column is constant, and share of
    images where it is identical to its inner neighbour (a padding or copy artefact shows up here);
  * mask side: share of masks with >= 1 defect pixel in that column / row, the defect-pixel fraction there, and
    the share of masks where the column is ENTIRELY defect (a full-height line).
Split: pool / test / all, and non-empty vs empty masks.
If --runs is given, it also reports for every run and budget how many of the labelled (train + val) images
have defect pixels in column 255 (SMILE vs Random).

Usage (Kaggle CPU is enough):
  python edge_check.py --data .../carinthia_s_full.pkl --out_dir /kaggle/working/edge [--runs .../bench_out/runs]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EDGE = 4


def line_stats(Xa, Ya, ids, axis, idx):
    """stats of column (axis=1) or row (axis=0) idx over the images ids (Xa uint8 N×H×W, Ya bool N×H×W)."""
    size = Xa.shape[2] if axis == 1 else Xa.shape[1]
    nb = idx - 1 if idx == size - 1 or idx > 0 else idx + 1
    take = (lambda a, j: a[ids, :, j]) if axis == 1 else (lambda a, j: a[ids, j, :])
    li, lm, ln = take(Xa, idx).astype(np.float32), take(Ya, idx), take(Xa, nb).astype(np.float32)
    return dict(mean_grey=float(li.mean()), std_grey=float(li.std()),
                const_share=float(np.mean(li.max(1) == li.min(1))),
                same_as_neighbour_share=float(np.mean(np.all(li == ln, axis=1))),
                mask_any_share=float(lm.any(1).mean()), mask_px_frac=float(lm.mean()),
                mask_full_line_share=float(lm.all(1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--split_seed", type=int, default=42)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src")); sys.path.insert(0, HERE)
    import smile_core as sc
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X = np.load(meta["img_path"], mmap_mode="r"); Y = np.load(meta["msk_path"], mmap_mode="r")
    N, H, W = X.shape[0], X.shape[1], X.shape[2]
    pool, test = sc.make_splits(N, args.n_test, args.split_seed)       # returns (pool_ids, test_ids)
    Xa = np.asarray(X); Ya = np.asarray(Y) > 0                         # ~300 MB + ~300 MB for 4,591 × 256 × 256
    gt_px = Ya.reshape(N, -1).sum(1)
    os.makedirs(args.out_dir, exist_ok=True)
    groups = {"all": np.arange(N), "pool": pool, "test": test,
              "all_nonempty": np.nonzero(gt_px > 0)[0], "all_empty": np.nonzero(gt_px == 0)[0]}
    lines = [("col", 1, j) for j in list(range(EDGE)) + list(range(W - EDGE, W))] + \
            [("row", 0, j) for j in list(range(EDGE)) + list(range(H - EDGE, H))] + [("col", 1, W // 2), ("row", 0, H // 2)]
    rows = []
    for g, ids in groups.items():
        for kind, axis, j in lines:
            rows.append(dict(group=g, n=len(ids), line=f"{kind}{j}", **line_stats(Xa, Ya, ids, axis, j)))
        print(f"[{g}] done ({len(ids)} images)", flush=True)
    with open(os.path.join(args.out_dir, "edge_lines.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    last_col_any = Ya[:, :, W - 1].any(1)
    L = [f"# Edge check (data only). Images {N} × {H}×{W}; split make_splits({N}, {args.n_test}, {args.split_seed})", "",
         "| group | line | mean grey | std grey | const share | = neighbour share | mask any | mask px frac | full-line mask share |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["group"] in ("all", "all_nonempty", "all_empty"):
            L.append(f"| {r['group']} | {r['line']} | {r['mean_grey']:.1f} | {r['std_grey']:.1f} | {r['const_share']:.3f} | "
                     f"{r['same_as_neighbour_share']:.3f} | {r['mask_any_share']:.3f} | {r['mask_px_frac']:.4f} | "
                     f"{r['mask_full_line_share']:.3f} |")
    L += ["", f"Masks with defect pixels in col {W - 1}: {int(last_col_any.sum())}/{N} "
              f"(pool {int(last_col_any[pool].sum())}/{len(pool)}, test {int(last_col_any[test].sum())}/{len(test)}).", ""]

    if args.runs:
        from empty_mask_check import labelled_sets
        L += ["## Labelled images with defect pixels in the last column, per budget", ""]
        out = []
        for rd in sorted(glob.glob(os.path.join(args.runs, "*_rs*"))):
            if not os.path.exists(os.path.join(rd, "state.json")):
                continue
            for b, (tr, va) in sorted(labelled_sets(rd).items()):
                ids = np.asarray(list(tr) + list(va), dtype=np.int64)
                out.append(dict(run=os.path.basename(rd), strategy=os.path.basename(rd).rsplit("_rs", 1)[0], budget=b,
                                n=len(ids), n_lastcol=int(last_col_any[ids].sum())))
        with open(os.path.join(args.out_dir, "edge_labelled.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
        budgets = sorted({o["budget"] for o in out})
        L += ["| strategy | " + " | ".join(str(b) for b in budgets) + " |", "|---|" + "---|" * len(budgets)]
        for s in sorted({o["strategy"] for o in out}):
            cells = []
            for b in budgets:
                v = [o["n_lastcol"] / o["n"] for o in out if o["strategy"] == s and o["budget"] == b]
                cells.append(f"{np.mean(v):.3f}" if v else "")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L += ["", "(share of labelled images with ≥ 1 defect pixel in the last column, mean over seeds; "
                  f"pool share = {last_col_any[pool].mean():.3f})"]
    open(os.path.join(args.out_dir, "edge_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
