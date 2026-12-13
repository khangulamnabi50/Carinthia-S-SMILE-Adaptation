"""
summarize.py -- aggregate bench.py runs into tables (no significance claims).

Reads  <out_root>/runs/*/history.json
Writes <out_root>/summary/long.csv         one row per run x budget x subset (all / non_empty_gt / empty_gt)
       <out_root>/summary/summary.md       mean ± SD over seeds per strategy x budget, paired deltas vs Random
       <out_root>/summary/summary.json

Paired delta = (strategy - random) for the SAME run_seed, then mean ± SD over the seeds that have both.
"wins" = number of seeds where the strategy is strictly higher than Random. With 5 seeds a two-sided
Wilcoxon signed-rank test cannot reach p < 0.05 (minimum p = 0.0625), so no p-values are printed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

METRICS = ["defect_f1_mean", "iou", "macro_f1_mean", "precision", "recall", "per_image_iou_mean",
           "empty_gt_any_fp_rate"]


def load(out_root):
    rows = []
    for hp in sorted(glob.glob(os.path.join(out_root, "runs", "*", "history.json"))):
        name = os.path.basename(os.path.dirname(hp))
        strat, seed = name.rsplit("_rs", 1)
        for h in json.load(open(hp)):
            for sub, d in h["breakdown"].items():
                rows.append(dict(run=name, strategy=strat, seed=int(seed), budget=h["n_labeled"], subset=sub,
                                 train_seconds=h.get("train_seconds"), **{m: d.get(m) for m in METRICS},
                                 n_images=d.get("n_images")))
    return rows


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "undef"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.4f} (n=1)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    args = ap.parse_args()
    rows = load(args.out_root)
    od = os.path.join(args.out_root, "summary")
    os.makedirs(od, exist_ok=True)
    if not rows:
        print("no history.json found yet")
        return
    with open(os.path.join(od, "long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    idx = defaultdict(dict)                     # (strategy, budget, subset) -> {seed: row}
    for r in rows:
        idx[(r["strategy"], r["budget"], r["subset"])][r["seed"]] = r
    strategies = sorted({r["strategy"] for r in rows}, key=lambda s: (s != "smile", s != "random", s))
    budgets = sorted({r["budget"] for r in rows})
    out, md = {}, ["# SMILE vs Random benchmark (Carinthia-S, 500 fixed test images)", "",
                   "Mean ± SD over seeds (ddof=1). Final-epoch weights. Primary metrics: defect F1 (per-image mean) "
                   "and IoU (pooled). Macro F1 is inflated by background pixels.", ""]
    for sub in ("all", "non_empty_gt", "empty_gt"):
        cols = ["defect_f1_mean", "iou", "macro_f1_mean"] if sub != "empty_gt" else ["defect_f1_mean", "empty_gt_any_fp_rate"]
        md += [f"## subset: {sub}", "", "| strategy | budget | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
        for s in strategies:
            for b in budgets:
                cell = idx.get((s, b, sub))
                if not cell:
                    continue
                vals = {c: ms([r[c] for r in cell.values()]) for c in cols}
                out.setdefault(sub, {}).setdefault(s, {})[b] = vals
                md.append(f"| {s} | {b} | " + " | ".join(vals[c] for c in cols) + " |")
        md.append("")

    md += ["## Paired difference vs Random (same seed), subset: all", "",
           "| strategy | budget | Δ defect F1 | wins/seeds | Δ IoU | wins/seeds |", "|---|---|---|---|---|---|"]
    for s in strategies:
        if s == "random":
            continue
        for b in budgets:
            a, r = idx.get((s, b, "all"), {}), idx.get(("random", b, "all"), {})
            common = sorted(set(a) & set(r))
            if not common:
                continue
            cells = []
            for m in ("defect_f1_mean", "iou"):
                d = [a[k][m] - r[k][m] for k in common]
                cells += [ms(d), f"{sum(x > 0 for x in d)}/{len(d)}"]
            md.append(f"| {s} | {b} | " + " | ".join(cells) + " |")
    md += ["", "## Curve mean over the budgets each run has (subset all, defect F1)", "",
           "| run | budgets | curve mean F1 | curve mean IoU |", "|---|---|---|---|"]
    by_run = defaultdict(list)
    for r in rows:
        if r["subset"] == "all":
            by_run[r["run"]].append(r)
    for run, rr in sorted(by_run.items()):
        md.append(f"| {run} | {len(rr)} | {np.mean([x['defect_f1_mean'] for x in rr]):.4f} | {np.mean([x['iou'] for x in rr]):.4f} |")
    md += ["", "Curve means are only comparable between runs that cover the same budgets.",
           "No significance claims: with 5 seeds the minimum two-sided Wilcoxon p is 0.0625."]
    open(os.path.join(od, "summary.md"), "w").write("\n".join(md) + "\n")
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
