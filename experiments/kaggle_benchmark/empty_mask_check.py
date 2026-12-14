"""
empty_mask_check.py -- why does per-image defect F1 favour Random while pooled IoU favours SMILE?

Two parts:
  (A) mask stats (needs the data, CPU only, ~1-2 min):
        python empty_mask_check.py stats --data carinthia_s_full.pkl --out mask_stats.csv
      -> one row per image: id, gt_px (defect pixels in the GT mask), split (pool/test)
  (B) analysis (needs bench_out/runs + optionally mask_stats.csv; no GPU, no data):
        python empty_mask_check.py analyse --runs bench_out/runs [--mask_stats mask_stats.csv] --out_dir DIR
      * test side (from per_image_roundXX.csv): on the 24 empty-GT test images, how many get >= 1 predicted
        pixel and how large those predictions are; decomposition of the per-image F1 gap
        (all = 476/500 * non-empty gap + 24/500 * empty gap)
      * labelled side (needs mask_stats.csv): number / share of empty-mask images and mean defect-pixel
        fraction in each run's labelled set at every budget, vs the pool; Spearman correlation between
        "empty images in the training set" and "empty-GT test images with a false positive"

The labelled set at each budget is rebuilt from state.json: PoolState.reveal() appends each step's val ids to
val_ids and its train ids to train_ids, and the val count per step is deterministic
(round(val_frac*k), at least 1 for the first step, at most k-1). The rebuild is checked against the n_train /
n_val stored in history.json for every budget.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


# ----------------------------------------------------------------------------- (A) stats
def cmd_stats(args):
    sys.path.insert(0, os.path.join(REPO, "src"))
    import smile_core as sc
    if os.path.isdir(args.data):
        msk = os.path.join(args.data, "masks_u8.npy")
    else:
        msk = sc.build_cache(args.data, args.cache_dir)["msk_path"]
    Y = np.load(msk, mmap_mode="r")
    pool, test = sc.make_splits(len(Y), 500, 42)
    split = np.empty(len(Y), dtype=object)
    split[pool], split[test] = "pool", "test"
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gt_px", "n_px", "split"])
        for i in range(len(Y)):
            w.writerow([i, int(np.count_nonzero(Y[i])), int(Y.shape[1] * Y.shape[2]), split[i]])
    g = np.array([int(np.count_nonzero(Y[i])) for i in range(len(Y))])
    print(f"wrote {args.out}: {len(Y)} images, empty masks {int((g == 0).sum())} "
          f"(pool {int((g[pool] == 0).sum())}, test {int((g[test] == 0).sum())})")


# ----------------------------------------------------------------------------- (B) analysis
def schedule(budgets, step):
    sched, cur = [], 0
    for b in budgets:
        while cur < b:
            k = min(step, b - cur)
            sched.append((cur, k))
            cur += k
    return sched


def labelled_sets(run_dir):
    """{budget: (train_ids, val_ids)} rebuilt from state.json, verified against history.json."""
    st = json.load(open(os.path.join(run_dir, "state.json")))
    bc = json.load(open(os.path.join(run_dir, "bench_config.json")))
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    hist = {h["n_labeled"]: h for h in st["history"]}
    tr_all, va_all = st["train_ids"], st["val_ids"]
    tr, va, ti, vi, out = [], [], 0, 0, {}
    for n0, k in schedule(bc["budgets"], bc["step"]):
        n_val = int(round(cfg["val_frac"] * k))
        if not va:
            n_val = max(n_val, 1)
        n_val = min(n_val, k - 1) if k > 1 else 0
        va += va_all[vi:vi + n_val]; vi += n_val
        tr += tr_all[ti:ti + k - n_val]; ti += k - n_val
        b = n0 + k
        if b in hist:
            h = hist[b]
            assert (len(tr), len(va)) == (h["n_train"], h["n_val"]), f"{run_dir} b={b}: rebuild mismatch"
            out[b] = (list(tr), list(va))
    assert ti == len(tr_all) and vi == len(va_all), f"{run_dir}: not all labelled ids consumed"
    return out


def per_image(run_dir, budget_index):
    with open(os.path.join(run_dir, f"per_image_round{budget_index:02d}.csv")) as f:
        return list(csv.DictReader(f))


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def cmd_analyse(args):
    from scipy.stats import spearmanr
    runs = sorted(d for d in glob.glob(os.path.join(args.runs, "*_rs*")) if os.path.exists(os.path.join(d, "history.json")))
    stats = None
    if args.mask_stats and os.path.exists(args.mask_stats):
        stats = {int(r["id"]): (int(r["gt_px"]), int(r["n_px"]), r["split"]) for r in csv.DictReader(open(args.mask_stats))}
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for rd in runs:
        name = os.path.basename(rd)
        strat, seed = name.rsplit("_rs", 1)
        budgets = json.load(open(os.path.join(rd, "bench_config.json")))["budgets"]
        sets = labelled_sets(rd) if stats else {}
        for bi, b in enumerate(budgets):
            pi = per_image(rd, bi)
            emp = [r for r in pi if r["gt_empty"] == "True"]
            ne = [r for r in pi if r["gt_empty"] != "True"]
            px = np.array([int(r["pred_px"]) for r in emp])
            row = dict(run=name, strategy=strat, seed=int(seed), budget=b, n_test_empty=len(emp),
                       empty_any_fp=int((px > 0).sum()), empty_fp_ge10px=int((px >= 10).sum()),
                       empty_fp_ge50px=int((px >= 50).sum()), empty_pred_px_median=float(np.median(px)),
                       empty_pred_px_max=int(px.max()),
                       f1_all=float(np.mean([float(r["defect_f1"]) for r in pi])),
                       f1_empty=float(np.mean([float(r["defect_f1"]) for r in emp])),
                       f1_nonempty=float(np.mean([float(r["defect_f1"]) for r in ne])))
            if stats:
                tr, va = sets[b]
                lab = tr + va
                g = np.array([stats[i][0] for i in lab]); gt = np.array([stats[i][0] for i in tr])
                npx = stats[lab[0]][1]
                row.update(lab_n=len(lab), lab_empty=int((g == 0).sum()), train_empty=int((gt == 0).sum()),
                           lab_defect_px_frac=float(g.sum() / (len(g) * npx)),
                           lab_gt_px_median_nonempty=float(np.median(g[g > 0])) if (g > 0).any() else None)
            rows.append(row)
    with open(os.path.join(args.out_dir, "empty_mask_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)

    idx = {(r["strategy"], r["seed"], r["budget"]): r for r in rows}
    strategies = sorted({r["strategy"] for r in rows}, key=lambda s: (s != "smile", s))
    seeds = sorted({r["seed"] for r in rows})
    budgets = sorted({r["budget"] for r in rows})
    n_e = rows[0]["n_test_empty"]; n_t = len(per_image(runs[0], 0))
    L = ["# Empty-mask check: SMILE vs Random", "",
         f"Test set: {n_t} images, {n_e} with an empty GT mask. Per-image defect F1 of an empty-GT image is 1 only "
         "if the prediction is completely empty, so a single predicted pixel gives 0.", "",
         "## A. Empty-GT test images that get >= 1 predicted pixel (out of %d), per seed" % n_e, "",
         "| budget | " + " | ".join(f"{s} any FP" for s in strategies) + " | " +
         " | ".join(f"{s} FP >= 50 px" for s in strategies) + " |", "|" + "---|" * (1 + 2 * len(strategies))]
    for b in budgets:
        c1 = [str([idx[(s, k, b)]["empty_any_fp"] for k in seeds]) for s in strategies]
        c2 = [str([idx[(s, k, b)]["empty_fp_ge50px"] for k in seeds]) for s in strategies]
        L.append(f"| {b} | " + " | ".join(c1 + c2) + " |")
    tot = {s: [idx[(s, k, b)]["empty_any_fp"] for k in seeds for b in budgets] for s in strategies}
    L += ["", "Models (run × budget) with >= 20 of %d empty-GT images flagged: " % n_e +
          ", ".join(f"{s} {sum(x >= 20 for x in v)}/{len(v)}" for s, v in tot.items()) +
          "; with 0 flagged: " + ", ".join(f"{s} {sum(x == 0 for x in v)}/{len(v)}" for s, v in tot.items()) + ".", ""]

    if "random" in strategies:
        L += ["## B. Where the per-image F1 gap comes from (SMILE − Random, same seed; mean over seeds)", "",
              f"all = ({n_t - n_e}/{n_t}) × non-empty gap + ({n_e}/{n_t}) × empty gap", "",
              "| budget | Δ F1 all | from non-empty images | from empty-GT images |", "|---|---|---|---|"]
        for b in budgets:
            for s in strategies:
                if s == "random":
                    continue
                d = lambda m: np.mean([idx[(s, k, b)][m] - idx[("random", k, b)][m] for k in seeds])
                L.append(f"| {b} | {d('f1_all'):+.4f} | {(n_t - n_e) / n_t * d('f1_nonempty'):+.4f} | "
                         f"{n_e / n_t * d('f1_empty'):+.4f} |")
        L.append("")

    if stats:
        pool = np.array([v[0] for v in stats.values() if v[2] == "pool"])
        L += ["## C. Empty-mask images in the labelled sets", "",
              f"Pool: {int((pool == 0).sum())} of {len(pool)} images have an empty mask "
              f"({(pool == 0).mean():.2%}). A random draw of n images is expected to contain n × that share.", "",
              "| budget | " + " | ".join(f"{s}: empty in labelled set, per seed" for s in strategies) + " | " +
              " | ".join(f"{s}: defect-px fraction" for s in strategies) + " |", "|" + "---|" * (1 + 2 * len(strategies))]
        for b in budgets:
            c1 = [str([idx[(s, k, b)]["lab_empty"] for k in seeds]) for s in strategies]
            c2 = [ms([idx[(s, k, b)]["lab_defect_px_frac"] for k in seeds]) for s in strategies]
            L.append(f"| {b} | " + " | ".join(c1 + c2) + " |")
        L += ["", f"Pool defect-pixel fraction: {pool.sum() / (len(pool) * next(iter(stats.values()))[1]):.4f}.", ""]
        x = [r["train_empty"] for r in rows]; y = [r["empty_any_fp"] for r in rows]
        rho, p = spearmanr(x, y)
        L += ["## D. Training-set empties vs empty-GT false positives", "",
              f"Spearman rho between 'empty images in the training set' and 'empty-GT test images with >= 1 predicted "
              f"pixel', over all {len(rows)} run × budget models: rho = {rho:.3f} (p = {p:.3g}). The models are not "
              "independent (same run, nested labelled sets), so read the p-value as descriptive only.", "",
              "## E. Same question within each strategy (removes the strategy confound)", "",
              "| strategy | training set | models | flag >= 20 of %d | flag 0 | mean flagged |" % n_e, "|---|---|---|---|---|---|"]
        for s in strategies:
            for lab, cond in (("0 empty images", lambda r: r["train_empty"] == 0), (">= 1 empty image", lambda r: r["train_empty"] >= 1)):
                g = [r["empty_any_fp"] for r in rows if r["strategy"] == s and cond(r)]
                if g:
                    L.append(f"| {s} | {lab} | {len(g)} | {sum(v >= 20 for v in g)} | {sum(v == 0 for v in g)} | {np.mean(g):.1f} |")
        L.append("")
    else:
        L += ["(Labelled-set part skipped: no mask_stats.csv given.)", ""]
    open(os.path.join(args.out_dir, "empty_mask_check.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("stats")
    a.add_argument("--data", required=True, help="carinthia_s_full.pkl or a folder with masks_u8.npy")
    a.add_argument("--cache_dir", default="/tmp/cache")
    a.add_argument("--out", default="mask_stats.csv")
    b = sp.add_parser("analyse")
    b.add_argument("--runs", required=True)
    b.add_argument("--mask_stats", default=None)
    b.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    cmd_stats(args) if args.cmd == "stats" else cmd_analyse(args)


if __name__ == "__main__":
    main()
