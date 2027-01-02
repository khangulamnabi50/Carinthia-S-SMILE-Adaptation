"""
small_defect_section5.py -- the numbers of section 5 of docs/results/small_defect.md, from the 220 per-image csv files of
small_defect_results.zip (not committed). Descriptive, written after the results were seen.

  python small_defect_section5.py --per_image <unpacked zip>/per_image > docs/results/small_defect/section5_numbers.md
"""
import argparse
import csv
import os

import numpy as np
from scipy.stats import wilcoxon

BUDGETS = (4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100)
ARMS, SEEDS = ("smile", "random"), range(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_image", required=True)
    root, D = ap.parse_args().per_image, {}
    for s in ARMS:
        for k in SEEDS:
            for r, b in enumerate(BUDGETS):
                with open(os.path.join(root, f"{s}_rs{k}_r{r:02d}.csv"), newline="") as fh:
                    R = sorted(csv.DictReader(fh), key=lambda x: int(x["id"]))
                assert len(R) == 500 and {int(x["budget"]) for x in R} == {b}
                D[s, k, b] = {c: np.array([int(x[c]) for x in R]) for c in ("id", "gt_px", "pred_px_a0", "tp_a0", "pred_px_a50", "tp_a50")}
    ids, gt = D["smile", 0, 4]["id"], D["smile", 0, 4]["gt_px"]
    assert all((d["id"] == ids).all() and (d["gt_px"] == gt).all() for d in D.values())
    small, empty = (gt > 0) & (gt <= 300), gt == 0

    def f1(d, a):
        n = d["gt_px"] + d[f"pred_px_a{a}"]
        return np.where(n == 0, 1.0, 2 * d[f"tp_a{a}"] / np.maximum(n, 1))
    curve = lambda s, k, a, g: np.mean([f1(D[s, k, b], a)[g].mean() for b in BUDGETS])
    print("# Numbers of section 5 (`small_defect.md`)\n\nWritten by `experiments/kaggle_benchmark/small_defect_section5.py`. Descriptive.\n\n## SMILE - Random, curve mean\n")
    for a in (50, 0):
        for n, g in (("small", small), ("large", gt > 300), ("empty", empty)):
            d = np.array([curve("smile", k, a, g) - curve("random", k, a, g) for k in SEEDS])
            print(f"* ign|{a}, {n} ({g.sum()} images): mean {d.mean():+.4f}, share of the all-500 difference {d.mean() * g.sum() / 500:+.5f}; seeds 0-9: " + ", ".join(f"{v:+.4f}" for v in d)
                  + (f"; seeds 0-4 one-sided p = {wilcoxon(d[:5], alternative='less', method='exact').pvalue:.4f}" if n == "small" else ""))
    print(f"\n## 50 px filter, {small.sum()} small images x 110 models\n\n* Smallest defects: " + ", ".join(map(str, sorted(gt[small])[:3])) + " px.")
    for s in ARMS:
        M = [d for (m, _, _), d in D.items() if m == s]
        cut = sum(((d["pred_px_a0"] > 0) & (d["pred_px_a50"] == 0))[small].sum() for d in M)
        print(f"* {s}: {cut} predictions removed completely; mean F1 lost {np.mean([(f1(d, 0) - f1(d, 50))[small].mean() for d in M]):.4f}.")
    print("\n## Seed 3, small images, ign|50\n\n| arm | labels | precision | recall | false px | most in one image | false px on empty images |\n|---|---|---|---|---|---|---|")
    for s in ARMS:
        for b in (30, 40, 50, 75, 100):
            d = D[s, 3, b]; p, t = d["pred_px_a50"], d["tp_a50"]; e = p[empty]
            print(f"| {s} | {b} | {t[small].sum() / p[small].sum():.3f} | {t[small].sum() / gt[small].sum():.3f} | {(p - t)[small].sum()} | {(p - t)[small].max()} | {e.sum()} on {(e > 0).sum()} |")
    print("\n## Two images, 110 models per arm\n")
    for i in (2465, 4564):
        j = int(np.nonzero(ids == i)[0][0])
        for s in ARMS:
            M = [d for (m, _, _), d in D.items() if m == s]
            print(f"* id {i} ({gt[j]} px), {s}: mean F1 {np.mean([f1(d, 50)[j] for d in M]):.3f}; no predicted px in {sum(d['pred_px_a50'][j] == 0 for d in M)} models (ign|50), "
                  f"{sum(d['pred_px_a0'][j] == 0 for d in M)} (ign|0); at least one correct px in {sum(d['tp_a0'][j] > 0 for d in M)} (ign|0).")


if __name__ == "__main__":
    main()
