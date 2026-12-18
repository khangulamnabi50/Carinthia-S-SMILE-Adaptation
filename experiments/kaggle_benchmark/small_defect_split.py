"""
small_defect_split.py -- EXPLORATORY (post hoc, Dec 18 2026): split the per-image defect F1 of the 476 non-empty
test images by ground-truth defect size (<= 300 px vs > 300 px) and count small-defect images with 0 predicted px.

Limits (state them with any number from this script):
  * threshold 300 px was chosen after looking at the data (not pre-registered);
  * input = bench.py per_image_roundXX.csv = RAW full-image scoring (A = 0, border included), not the primary ign|50;
    for non-empty images the two differ only by border pixels and by the A = 50 removal of small predicted blobs;
  * only runs whose per-image CSVs are available (seeds 5-9; the V1 seeds 0-4 CSVs are only in the V1 Kaggle output).
Also reports, per run and budget, how many LABELLED images are small-defect (needs mask_stats.csv: id, gt_px).

Usage: python small_defect_split.py --runs <bench10_out>/runs --mask_stats docs/results/empty_mask_check/mask_stats.csv \
           --out docs/results/ten_seed/small_defect_split.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

THRESH = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--mask_stats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt_pool = {int(r["id"]): int(r["gt_px"]) for r in csv.DictReader(open(args.mask_stats))}
    rows = []
    for rd in sorted(glob.glob(os.path.join(args.runs, "*_rs*"))):
        name = os.path.basename(rd)
        strat, seed = name.rsplit("_rs", 1)
        st, hist = json.load(open(f"{rd}/state.json")), json.load(open(f"{rd}/history.json"))
        for h in hist:
            p = f"{rd}/per_image_round{h['round']:02d}.csv"
            if not os.path.exists(p):
                continue
            P = list(csv.DictReader(open(p)))
            ne = [r for r in P if int(r["gt_px"]) > 0]
            sm = [r for r in ne if int(r["gt_px"]) <= THRESH]
            lg = [r for r in ne if int(r["gt_px"]) > THRESH]
            f = lambda rs: float(np.mean([float(r["defect_f1"]) for r in rs]))
            lab = st["train_ids"][:h["n_train"]] + st["val_ids"][:h["n_val"]]
            assert len(lab) == h["n_labeled"]
            lab_px = np.array([gt_pool[i] for i in lab])
            rows.append(dict(strategy=strat, seed=int(seed), budget=h["n_labeled"], n_nonempty=len(ne), n_small=len(sm),
                             n_large=len(lg), f1_nonempty=f(ne), f1_small=f(sm), f1_large=f(lg),
                             small_with_zero_pred=sum(int(r["pred_px"]) == 0 for r in sm),
                             labelled_small=int(((lab_px > 0) & (lab_px <= THRESH)).sum()),
                             labelled_empty=int((lab_px == 0).sum()), labelled_median_px=float(np.median(lab_px))))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
