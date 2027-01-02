"""
posthoc_checks.py -- the numbers in newsplit_results.md and model_vs_selection_results.md that the frozen analysis code does not
print. Written after the results were known. Nothing here is a planned test and no decision uses it.

  python experiments/kaggle_benchmark/posthoc_checks.py --newsplit newsplit_results.zip --mvs mvs_results.zip --sizeaware sizeaware_results.zip

Reads only per-image csv files, label sets and stats.json from the results zips (Kaggle outputs, not in the repository).
"""
import argparse
import csv
import io
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from newsplit_stats import compare, wilcoxon_p  # noqa: E402

SEEDS = range(10, 22)
IOU_BUDGETS = [4, 8, 12, 16, 20, 24, 30, 40, 50]
WRONG_POOL = [584, 1015, 1348, 1351, 2109, 2421, 2630, 2852]
WRONG = [371, 454, 3006, 3264]                    # test images whose mask covers the scan square
MODELS = ("scratch_bce", "scratch_dicebce", "imagenet_bce", "imagenet_dicebce")


def read(z, name):
    return list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8")))


def line(name, d, p=True):
    c = compare(d)
    tail = f" | two-sided p {wilcoxon_p(d):.4f}" if p else ""
    print(f"| {name} | {c['mean']:+.4f} ± {c['sd']:.4f} | [{c['t_ci95'][0]:+.4f}, {c['t_ci95'][1]:+.4f}] | {int((d > 0).sum())}/{len(d)}{tail} |")


def loo(d, alternative):
    return {s: round(float(wilcoxon_p(np.delete(d, i), alternative)), 4) for i, s in enumerate(SEEDS)}


def holm(p):
    out, last = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        last = max(last, min(1.0, (len(p) - i) * p[k]))
        out[k] = round(last, 3)
    return out


def newsplit(path, cls):
    z = zipfile.ZipFile(path)
    keeps = {"H2, main scoring": lambda i: np.ones(len(i), bool), "H2, no 50 px filter": lambda i: np.ones(len(i), bool),
             "H2, without the 4 wrong test masks": lambda i: ~np.isin(i, WRONG),
             "H2, without class 4": lambda i: np.array([cls[x] != 4 for x in i]), "H2, class 4 only": lambda i: np.array([cls[x] == 4 for x in i])}
    res = {k: {"smile": [], "random": []} for k in keeps}
    for arm in ("smile", "random"):
        for s in SEEDS:
            iou = {k: [] for k in keeps}
            for r in range(len(IOU_BUDGETS)):
                rows = read(z, f"eval/per_image/{arm}_rs{s}_r{r:02d}.csv")
                assert len(rows) == 1000 and int(rows[0]["budget"]) == IOU_BUDGETS[r]
                ids = np.array([int(x["id"]) for x in rows])
                for k, f in keeps.items():
                    a = "a0" if "no 50 px" in k else "a50"
                    g, p, t = (np.array([int(x[c]) for x in rows])[f(ids)].sum() for c in ("gt_px", f"pred_px_{a}", f"tp_{a}"))
                    iou[k].append(t / (g + p - t))
            for k in keeps:
                y = iou[k]
                res[k][arm].append(sum((y[i] + y[i + 1]) / 2 * (IOU_BUDGETS[i + 1] - IOU_BUDGETS[i]) for i in range(len(y) - 1)) / 46)
    print("\n## New split: pooled IoU, area from 4 to 50 labels, SMILE-style - Random\n")
    print("| check | mean ± SD | paired-t 95 % CI | seeds higher | p (uncorrected) |\n|---|---|---|---|---|")
    for k, v in res.items():
        line(k, np.array(v["smile"]) - np.array(v["random"]))
    print("\nThe two variants that both round to +0.0175:", *(f"{k}: {np.mean(np.array(res[k]['smile']) - np.array(res[k]['random'])):+.6f};" for k in ("H2, no 50 px filter", "H2, without the 4 wrong test masks")))
    print("\n## New split: large-defect F1, mean over 11 budgets, SMILE-style - Random\n")
    print("| check | mean ± SD | paired-t 95 % CI | seeds higher |\n|---|---|---|---|")
    big = {k: {"smile": [], "random": []} for k in ("H3, main scoring", "H3, without the 4 wrong test masks")}
    for arm in ("smile", "random"):
        for s in SEEDS:
            f1 = {k: [] for k in big}
            for b in range(11):
                R = read(z, f"eval/per_image/{arm}_rs{s}_r{b:02d}.csv")
                gt, i = (np.array([int(x[c]) for x in R]) for c in ("gt_px", "id"))
                y = np.array([float(x["f1_a50"]) for x in R])
                f1["H3, main scoring"].append(y[gt > 300].mean())
                f1["H3, without the 4 wrong test masks"].append(y[(gt > 300) & ~np.isin(i, WRONG)].mean())
            for k in big:
                big[k][arm].append(np.mean(f1[k]))
    for k, v in big.items():
        line(k, np.array(v["smile"]) - np.array(v["random"]), p=False)
    k = "H2, main scoring"
    print("\nH2, two-sided p without one seed:", loo(np.array(res[k]["smile"]) - np.array(res[k]["random"]), "two-sided"))
    print("\nClass-4 test images:", sum(cls[int(x["id"])] == 4 for x in rows))
    for arm in ("smile", "random"):
        n = {50: [], 100: []}
        for s in SEEDS:
            st = json.loads(z.read(f"runs/{arm}_rs{s}/state.json"))
            for b, ids in ((50, st["train_ids"][:39] + st["val_ids"][:11]), (100, st["train_ids"] + st["val_ids"])):   # ids are in labelling order
                n[b].append(sum(cls[int(i)] == 4 for i in ids))
        print(f"Class-4 images among the first 50 / 100 labels, {arm}: mean {np.mean(n[50]):.1f} / {np.mean(n[100]):.1f}")


def mvs(path):
    z = zipfile.ZipFile(path)
    F = {}
    empty_fp = []
    for m in MODELS:
        for lab in ("random", "smile"):
            for s in SEEDS:
                acc = {}
                for b in (24, 50, 100):
                    rows = read(z, f"per_image/{m}_{lab}_rs{s}_b{b:03d}.csv")
                    assert len(rows) == 1000
                    gt = np.array([int(x["gt_px"]) for x in rows])
                    for a in ("a50", "a0"):
                        f1 = np.array([float(x[f"f1_{a}"]) for x in rows])
                        acc.setdefault(("small", a), []).append(f1[(gt > 0) & (gt <= 300)].mean())
                        acc.setdefault(("large", a), []).append(f1[gt > 300].mean())
                    fp = sum(int(x["pred_px_a50"]) > 0 for x, g in zip(rows, gt) if g == 0)
                    if fp > 1:
                        empty_fp.append((m, lab, s, b, fp))
                for q, v in acc.items():
                    F.setdefault((m, lab) + q, []).append(np.mean(v))
    F = {k: np.array(v) for k, v in F.items()}

    def cell(m, size="small", a="a50"):
        return (F[m, "random", size, a] + F[m, "smile", size, a]) / 2

    def gap(m, a="a50"):
        return F[m, "random", "small", a] - F[m, "smile", "small", a]

    print("\n## Model or selection: mean over 24, 50 and 100 labels\n")
    print("| check | mean ± SD | paired-t 95 % CI | seeds higher | p (uncorrected) |\n|---|---|---|---|---|")
    line("small F1, Dice term, random start", cell("scratch_dicebce") - cell("scratch_bce"))
    line("small F1, Dice term, ImageNet start", cell("imagenet_dicebce") - cell("imagenet_bce"))
    line("small F1, ImageNet + Dice - random start + Dice", cell("imagenet_dicebce") - cell("scratch_dicebce"))
    line("small F1, ImageNet - random start, BCE only", cell("imagenet_bce") - cell("scratch_bce"))
    keep = [i for i, s in enumerate(SEEDS) if s not in (11, 18)]
    line("small F1, ImageNet + Dice - random start + Dice, without seeds 11 and 18", (cell("imagenet_dicebce") - cell("scratch_dicebce"))[keep])
    line("M1, without seeds 11 and 18", (cell("imagenet_dicebce") - cell("scratch_bce"))[keep])
    line("M2, without seeds 11 and 18", (gap("scratch_bce") - gap("imagenet_dicebce"))[keep])
    line("large F1, ImageNet - random start, BCE only", cell("imagenet_bce", "large") - cell("scratch_bce", "large"))
    line("large F1, ImageNet + Dice - random start + Dice", cell("imagenet_dicebce", "large") - cell("scratch_dicebce", "large"))
    line("small F1, baseline deficit (Random - SMILE-style)", gap("scratch_bce"))
    line("small F1, baseline deficit, no 50 px filter", gap("scratch_bce", "a0"))
    print("\nM1, one-sided p without one seed:", loo(cell("imagenet_dicebce") - cell("scratch_bce"), "greater"))
    print("\nM2, one-sided p without one seed:", loo(gap("scratch_bce") - gap("imagenet_dicebce"), "greater"))
    print("\nModels with false defects on more than one of the 49 empty images (model, labels, seed, budget, images):", empty_fp)


def main():
    ap = argparse.ArgumentParser()
    for a in ("newsplit", "mvs", "sizeaware"):
        ap.add_argument("--" + a, required=True)
    args = ap.parse_args()
    with open(os.path.join(HERE, "..", "..", "docs", "results", "class_analysis", "class_labels.csv"), encoding="utf-8") as f:
        cls = {int(r["id"]): int(r["label"]) for r in csv.DictReader(f)}
    print("# Post hoc checks (exploratory, written after the results were known; script: posthoc_checks.py)")
    newsplit(args.newsplit, cls)
    with open(os.path.join(HERE, "..", "..", "docs", "results", "model_vs_selection", "labelsets.csv"), encoding="utf-8") as f:
        hit = [r for r in csv.DictReader(f) if int(r["id"]) in WRONG_POOL]
    print("\nThe 8 wrong pool masks in the 24 label sets of 100 images (labelsets.csv; both studies use these sets):\n")
    for src in ("smile", "random"):
        h = [f"seed {r['seed']} image {r['id']} ({r['role']}, position {int(r['order']) + 1})" for r in hit if r["source"] == src]
        print(f"* {src}: {len(h)}" + (": " + "; ".join(h) if h else ""))
    mvs(args.mvs)
    st = {k: json.loads(zipfile.ZipFile(getattr(args, k)).read("stats/stats.json")) for k in ("newsplit", "mvs", "sizeaware")}
    p = {"H1": st["newsplit"]["H1"]["p_one_sided"]}
    for k, names in (("sizeaware", ("P1", "P2")), ("mvs", ("M1", "M2"))):
        for n in names:
            p[n] = st[k]["primary"][n]["p_one_sided"]
    print("\n## Holm correction over the five primary tests of three studies that share the 80 small test images\n")
    print("One-sided p:", {k: round(v, 4) for k, v in p.items()}, "\n\nHolm p:", holm(p))


if __name__ == "__main__":
    main()
