"""
make_labelsets.py -- writes the SMILE / Random label sets of the new-split run (seeds 10-21) to one small csv, so that
Paper 2 (docs/results/model_vs_selection_protocol.md) trains on exactly these images. Reads only train_ids, val_ids and, as a
check, the label counts of finished budgets in state.json. It never reads or prints a score.

Usage: python make_labelsets.py --runs <newsplit_results>/runs --out docs/results/model_vs_selection/labelsets.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bench import make_schedule  # noqa: E402

BUDGETS = [4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100]     # new-split run
STEP, VAL_FRAC = 4, 0.2
SEEDS, SOURCES = range(10, 22), ("random", "smile")


def split_counts(n_labeled):
    """(n_train, n_val) after n_labeled labels: replays PoolState.reveal on the benchmark schedule."""
    tr = va = 0
    for n0, k in make_schedule(BUDGETS, STEP):
        if n0 >= n_labeled:
            break
        v = int(round(VAL_FRAC * k))
        v = max(v, 1) if va == 0 else v
        v = min(v, k - 1) if k > 1 else 0
        tr, va = tr + k - v, va + v
    assert tr + va == n_labeled, f"{n_labeled} is not on the schedule"
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, missing = [], []
    for s in SOURCES:
        for k in SEEDS:
            p = os.path.join(a.runs, f"{s}_rs{k}", "state.json")
            st = json.load(open(p)) if os.path.exists(p) else None
            ids = st["train_ids"] + st["val_ids"] if st else []
            if len(ids) != 100 or [h["n_labeled"] for h in st["history"]] != BUDGETS:      # all 11 budgets trained
                missing.append(f"{s}_rs{k}"); continue
            if len(set(ids)) != 100 or not set(ids) <= set(st["pool_ids"]) - set(st["test_ids"]):
                raise RuntimeError(f"{s}_rs{k}: label ids repeated or outside the pool")
            for h in st["history"]:
                if (h["n_train"], h["n_val"]) != split_counts(h["n_labeled"]):
                    raise RuntimeError(f"{s}_rs{k}: label counts at {h['n_labeled']} do not follow the schedule")
            for role in ("train", "val"):
                rows += [dict(source=s, seed=k, role=role, order=i, id=x) for i, x in enumerate(st[f"{role}_ids"])]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "seed", "role", "order", "id"], lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows, {len(rows) // 100} label sets | not finished yet: {missing or 'none'}")


if __name__ == "__main__":
    main()
