"""
ten_seed_stats.py -- paired statistics for the 10-seed SMILE vs Random benchmark (seeds 0-4 = V1, 5-9 = new).

Protocol (fixed before seeds 5-9 were run): docs/results/ten_seed_protocol.md. In short:
  * scoring variant: primary "ign|50" from edge_eval.py (columns 254-255 void in prediction and GT, min-area A = 50),
    subset "all" (500 test images); the unit of analysis is the run seed (paired: same seed, two strategies);
  * H1 (primary): pooled-IoU AULC over budgets 4-50 (trapezoid, divided by 50 - 4), SMILE - Random,
    two-sided exact Wilcoxon signed-rank;
  * H2 (primary): per-image-mean defect F1, curve mean over all 11 budgets, SMILE - Random,
    equivalence (TOST) with margin +-0.01 (paired t; Wilcoxon-based TOST next to it);
  * every comparison also gets: mean +- SD, seeds where A > B, paired-t 95 % CI, paired bootstrap 95 % CI
    (percentile, 10,000 resamples of seeds, rng 12345), exact Wilcoxon p;
  * reported for seeds 0-9 (primary), 0-4 (V1) and 5-9 (new seeds alone, replication check);
  * Holm adjustment over the two primary tests is printed next to the raw p.

Inputs: one or more edge_eval_long.csv files (the V1 one is committed in docs/results/edge_eval/; the new one comes
from the 10-seed Kaggle cell). Rows are de-duplicated on (strategy, seed, budget, variant, area, subset); two files
giving DIFFERENT values for the same key is an error.

Usage:
  python ten_seed_stats.py --long docs/results/edge_eval/edge_eval_long.csv /kaggle/working/bench10_out/edge_eval/edge_eval_long.csv \
      --out_dir /kaggle/working/bench10_out/stats
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from itertools import combinations

import numpy as np

PRIMARY_KEY = ("ign", 50)
BUDGETS = [4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100]
AULC_RANGE = (4, 50)
MARGIN = 0.01
N_BOOT = 10_000
BOOT_SEED = 12345
SEED_SETS = {"seeds 0-9 (primary)": list(range(10)), "seeds 0-4 (V1)": list(range(5)), "seeds 5-9 (new)": list(range(5, 10))}


# ---------------------------------------------------------------------------- loading
def load(paths, variant=PRIMARY_KEY[0], area=PRIMARY_KEY[1], subset="all"):
    """-> {(strategy, seed): {budget: {"f1": .., "iou": ..}}}"""
    seen, out = {}, {}
    for p in paths:
        for r in csv.DictReader(open(p)):
            if r["variant"] != variant or int(r["area"]) != area or r["subset"] != subset:
                continue
            key = (r["strategy"], int(r["seed"]), int(r["budget"]))
            val = (float(r["defect_f1_mean"]), float(r["iou"]))
            if key in seen:
                if not np.allclose(seen[key][0], val, atol=1e-9):
                    raise ValueError(f"{key}: {seen[key][1]} gives {seen[key][0]}, {p} gives {val}")
                continue
            seen[key] = (val, p)
            out.setdefault(key[:2], {})[key[2]] = dict(f1=val[0], iou=val[1])
    return out


# ---------------------------------------------------------------------------- per-run summaries
def curve_mean(d, met, budgets=BUDGETS):
    return float(np.mean([d[b][met] for b in budgets]))


def aulc(d, met, lo=AULC_RANGE[0], hi=AULC_RANGE[1]):
    b = np.array([x for x in BUDGETS if lo <= x <= hi], float)
    y = np.array([d[int(x)][met] for x in b])
    return float(np.sum((b[1:] - b[:-1]) * (y[1:] + y[:-1]) / 2.0) / (hi - lo))


SUMMARIES = {
    "IoU AULC 4-50 (H1)": lambda d: aulc(d, "iou"),
    "F1 curve mean, 11 budgets (H2)": lambda d: curve_mean(d, "f1"),
    "F1 AULC 4-50": lambda d: aulc(d, "f1"),
    "IoU curve mean, 11 budgets": lambda d: curve_mean(d, "iou"),
}


# ---------------------------------------------------------------------------- tests (pure numpy/scipy, unit-testable)
TIE_TOL = 1e-12


def has_ties_or_zeros(d, tol=TIE_TOL):
    """True if any difference is ~0 or two |differences| are equal within tol (the exact null distribution
    of the signed-rank statistic assumes neither)."""
    a = np.sort(np.abs(np.asarray(d, float)))
    return bool(len(a) and (a[0] <= tol or np.any(np.diff(a) <= tol)))


def wilcoxon_method(d):
    return "approx (ties/zeros)" if has_ties_or_zeros(d) else "exact"


def wilcoxon_p(d, alternative="two-sided"):
    """Exact signed-rank p when there are no ties/zeros; otherwise the normal approximation
    (scipy default zero_method='wilcox', i.e. zeros dropped) and the caller flags it via wilcoxon_method()."""
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if np.all(np.abs(d) <= TIE_TOL):
        return 1.0
    if has_ties_or_zeros(d):
        return float(wilcoxon(d, alternative=alternative, method="approx").pvalue)
    return float(wilcoxon(d, alternative=alternative, method="exact").pvalue)


def t_ci(d, level=0.95):
    from scipy.stats import t
    d = np.asarray(d, float)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = t.ppf(0.5 + level / 2, n - 1) * se
    return float(m - h), float(m + h)


def tost_t(d, margin=MARGIN):
    """Paired TOST: H0 |mean| >= margin. Returns p = max of the two one-sided t-test p-values."""
    from scipy.stats import t
    d = np.asarray(d, float)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    if se == 0:
        return 0.0 if abs(m) < margin else 1.0
    p_lo = 1 - t.cdf((m + margin) / se, n - 1)     # H0: mean <= -margin
    p_hi = t.cdf((m - margin) / se, n - 1)         # H0: mean >= +margin
    return float(max(p_lo, p_hi))


def tost_wilcoxon(d, margin=MARGIN):
    d = np.asarray(d, float)
    return float(max(wilcoxon_p(d + margin, "greater"), wilcoxon_p(d - margin, "less")))


def boot_ci(d, n_boot=N_BOOT, seed=BOOT_SEED, level=0.95):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, (1 - level) / 2)), float(np.quantile(means, 1 - (1 - level) / 2))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def compare(d):
    d = np.asarray(d, float)
    return dict(n=len(d), mean=float(d.mean()), sd=float(d.std(ddof=1)), wins=int((d > 0).sum()),
                losses=int((d < 0).sum()), t_ci95=t_ci(d), boot_ci95=boot_ci(d), wilcoxon_p=wilcoxon_p(d),
                tost_t_p=tost_t(d), tost_wilcoxon_p=tost_wilcoxon(d), t_ci90=t_ci(d, 0.90),
                wilcoxon_method=wilcoxon_method(d),
                tost_wilcoxon_method=("approx (ties/zeros)" if has_ties_or_zeros(d + MARGIN) or has_ties_or_zeros(d - MARGIN)
                                      else "exact"))


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", nargs="+", required=True, help="edge_eval_long.csv files")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    runs = load(args.long)
    complete = {k: v for k, v in runs.items() if all(b in v for b in BUDGETS)}
    incomplete = sorted(f"{s}_rs{k}" for (s, k) in runs if (s, k) not in complete)
    strategies = sorted({s for s, _ in complete}, key=lambda s: ({"smile": 0, "random": 1}.get(s, 2), s))
    # A - B with Random always as B, SMILE as A against the other arms (e.g. TypiClust)
    others = [s for s in strategies if s not in ("smile", "random")]
    pairs = [("smile", "random")] + [(s, "random") for s in others] + [("smile", s) for s in others]
    pairs += [(a, b) for a, b in combinations(others, 2)]
    pairs = [p for p in pairs if p[0] in strategies and p[1] in strategies]

    per_seed_rows, res = [], {}
    for (s, k), d in sorted(complete.items()):
        per_seed_rows.append(dict(strategy=s, seed=k, **{n: f(d) for n, f in SUMMARIES.items()}))
    for a, b in pairs:
        for set_name, seeds in SEED_SETS.items():
            sk = [k for k in seeds if (a, k) in complete and (b, k) in complete]
            if len(sk) < 3:
                continue
            for name, f in SUMMARIES.items():
                delta = [f(complete[(a, k)]) - f(complete[(b, k)]) for k in sk]
                res[f"{a} - {b} | {set_name} | {name}"] = dict(seeds=sk, delta=delta, **compare(delta))
            for bud in BUDGETS:
                for met in ("f1", "iou"):
                    delta = [complete[(a, k)][bud][met] - complete[(b, k)][bud][met] for k in sk]
                    res[f"{a} - {b} | {set_name} | budget {bud} {met}"] = dict(seeds=sk, delta=delta, **compare(delta))

    # Holm over the two primary tests (seeds 0-9, SMILE - Random)
    h1 = res.get("smile - random | seeds 0-9 (primary) | IoU AULC 4-50 (H1)")
    h2 = res.get("smile - random | seeds 0-9 (primary) | F1 curve mean, 11 budgets (H2)")
    if h1 and h2:
        h1["holm_p"], h2["holm_p"] = holm([h1["wilcoxon_p"], h2["tost_t_p"]])

    with open(os.path.join(args.out_dir, "per_seed.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader(); w.writerows(per_seed_rows)
    json.dump(dict(primary=list(PRIMARY_KEY), margin=MARGIN, n_boot=N_BOOT, boot_seed=BOOT_SEED, inputs=args.long,
                   complete_runs=sorted(f"{s}_rs{k}" for s, k in complete), incomplete_runs=incomplete, results=res),
              open(os.path.join(args.out_dir, "stats.json"), "w"), indent=1)

    f4 = lambda x: f"{x:+.4f}"
    ci = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"
    L = ["# 10-seed paired statistics (scoring: cols 254-255 ignored, A = 50; 500 test images)", "",
         f"Complete runs ({len(complete)}): {', '.join(sorted(f'{s}_rs{k}' for s, k in complete))}.",
         f"Incomplete runs (left out): {', '.join(incomplete) or 'none'}.",
         f"Δ = A − B for the same seed. Bootstrap: {N_BOOT} resamples of seeds (rng {BOOT_SEED}). TOST margin ±{MARGIN}.", ""]
    if h1 and h2:
        L += ["## Primary tests (seeds 0-9, SMILE − Random; protocol: docs/results/ten_seed_protocol.md)", "",
              *([f"**WARNING: only {h1['n']} of 10 seeds are complete; this is NOT the pre-registered n = 10 analysis.**", ""]
                if h1["n"] < 10 else []),
              "| test | n | mean Δ ± SD | wins | 95 % bootstrap CI | p | Holm p |", "|---|---|---|---|---|---|---|",
              f"| H1 IoU AULC 4-50, Wilcoxon two-sided | {h1['n']} | {f4(h1['mean'])} ± {h1['sd']:.4f} | {h1['wins']}/{h1['n']} | "
              f"{ci(h1['boot_ci95'])} | {h1['wilcoxon_p']:.4f} | {h1['holm_p']:.4f} |",
              f"| H2 F1 curve mean, TOST ±{MARGIN} (paired t) | {h2['n']} | {f4(h2['mean'])} ± {h2['sd']:.4f} | {h2['wins']}/{h2['n']} | "
              f"{ci(h2['boot_ci95'])} | {h2['tost_t_p']:.4f} (90 % t-CI {ci(h2['t_ci90'])}) | {h2['holm_p']:.4f} |", "",
              "H2 equivalence holds only if the TOST p < 0.05, i.e. the 90 % t-CI lies inside ±0.01. "
              f"Wilcoxon-based TOST p = {h2['tost_wilcoxon_p']:.4f} (secondary).", ""]
    L += ["## All curve-level comparisons", "",
          "| A − B | seeds | summary | n | mean Δ ± SD | wins | 95 % t-CI | 95 % bootstrap CI | Wilcoxon p | TOST p (t) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in res.items():
        pair, set_name, name = key.split(" | ")
        if name.startswith("budget"):
            continue
        L.append(f"| {pair} | {set_name} | {name} | {r['n']} | {f4(r['mean'])} ± {r['sd']:.4f} | {r['wins']}/{r['n']} | "
                 f"{ci(r['t_ci95'])} | {ci(r['boot_ci95'])} | {r['wilcoxon_p']:.4f} | {r['tost_t_p']:.4f} |")
    for a, b in pairs:
        set_name = "seeds 0-9 (primary)"
        if f"{a} - {b} | {set_name} | budget 4 f1" not in res:
            continue
        L += ["", f"## Per budget, {a} − {b}, {set_name}", "",
              "| budget | Δ F1 mean (wins) | F1 95 % boot CI | F1 Wilcoxon p | Δ IoU mean (wins) | IoU 95 % boot CI | IoU Wilcoxon p |",
              "|---|---|---|---|---|---|---|"]
        for bud in BUDGETS:
            rf, ri = res[f"{a} - {b} | {set_name} | budget {bud} f1"], res[f"{a} - {b} | {set_name} | budget {bud} iou"]
            L.append(f"| {bud} | {f4(rf['mean'])} ({rf['wins']}/{rf['n']}) | {ci(rf['boot_ci95'])} | {rf['wilcoxon_p']:.4f} | "
                     f"{f4(ri['mean'])} ({ri['wins']}/{ri['n']}) | {ci(ri['boot_ci95'])} | {ri['wilcoxon_p']:.4f} |")
    approx = [k for k, r in res.items() if r["wilcoxon_method"] != "exact" or r["tost_wilcoxon_method"] != "exact"]
    L += ["", f"Wilcoxon p-values: exact unless ties/zeros; normal approximation used for {len(approx)} of {len(res)} comparisons"
              + (": " + "; ".join(approx) if approx else ".")]
    L += ["", "Per-budget p-values are descriptive (22 tests per pair, no correction). Test set is in-distribution only. "
              "With n = 5 seeds the smallest two-sided exact Wilcoxon p is 0.0625; with n = 10 it is 0.0020."]
    open(os.path.join(args.out_dir, "stats.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
