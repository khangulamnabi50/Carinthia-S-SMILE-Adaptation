"""
newsplit_stats.py -- pre-registered analysis of the new-split confirmation run (docs/results/newsplit_protocol.md).

Input: the training runs (bench.py --split_csv, SMILE and Random, seeds 10-21) and the per-image csv files written by
`v2_eval.py score` (prediction and GT cropped to columns 0..253, components < A px removed, A = 50 primary, A = 0
sensitivity). Unit = run seed, paired SMILE - Random.

  H1 (primary)    small-defect F1 curve mean, exact one-sided Wilcoxon (SMILE lower), alpha 0.05
  H2 (secondary)  pooled-IoU AULC 4-50, exact two-sided Wilcoxon            } Holm over H2, H3
  H3 (secondary)  large-defect F1 curve mean, TOST equivalence +-0.01       }
  Sensitivity     H1 with ign|0; without grey-mask images; on the less / more look-alike half of the small test images
  Descriptive     recall / precision, zero-prediction images, collapsed models, all-image F1, labelled small / empty

No SMILE-vs-Random number is printed or written until all 24 runs x 11 budgets are complete and valid: before that only
the completeness and validity report is produced (no interim look at the result).

Usage: python newsplit_stats.py --runs <out>/runs --per_image <out>/eval/per_image --out_dir <out>/stats
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ten_seed_stats as tss  # noqa: E402
from ten_seed_stats import holm, tost_t  # noqa: E402
from v2_eval import csv_valid, f1, group, md5  # noqa: E402
from v2_stats import aulc  # noqa: E402

SPLIT = os.path.join(REPO, "docs/results/newsplit/split_g1.csv")
STRATS = ("smile", "random")
SEEDS = list(range(10, 22))
BUDGETS = [4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100]
ALPHA = 0.05
H3_MARGIN = 0.01


def load_split(path):
    rows = list(csv.DictReader(open(path, newline="")))
    return {int(r["id"]): dict(split=r["split"], gt_px=int(r["gt_px"]), gt_px_crop=int(r["gt_px_crop"]),
                               grey=int(r["grey_over10"]), sim=float(r["max_pool_sim"]) if r["max_pool_sim"] else None)
            for r in rows}


# ---------------------------------------------------------------------------- exact test (amendment 1)
def wilcoxon_p(d, alternative="two-sided"):
    """Exact signed-rank p, also with ties: zeros dropped, average ranks for tied |d| (equal within 1e-12), null
    distribution from all 2^n sign patterns. Without ties or zeros this equals scipy's method="exact"."""
    d = np.asarray(d, float)
    d = d[np.abs(d) > tss.TIE_TOL]
    n = len(d)
    if n == 0:
        return 1.0
    a = np.abs(d)
    ranks = np.array([(a < v - tss.TIE_TOL).sum() + ((np.abs(a - v) <= tss.TIE_TOL).sum() + 1) / 2 for v in a])
    null = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) @ ranks
    w = ranks[d > 0].sum()
    less, greater = float((null <= w + 1e-9).mean()), float((null >= w - 1e-9).mean())
    return {"less": less, "greater": greater}.get(alternative, min(1.0, 2 * min(less, greater)))


def compare(d):
    c = tss.compare(d)
    return {k: c[k] for k in ("n", "mean", "sd", "wins", "losses", "t_ci95", "boot_ci95")} | dict(
        wilcoxon_p=wilcoxon_p(d), ties_or_zeros=tss.has_ties_or_zeros(d))


# ---------------------------------------------------------------------------- validity
def check_run(name, rd, S, per_image, manifest=None):
    """-> (problems, {budget: rows}) for one run directory. The csv sidecar md5 must equal the md5 of the checkpoint file,
    or, for a results zip without checkpoints, the md5 recorded for it in the live run (manifest)."""
    test = sorted(i for i, r in S.items() if r["split"] == "test")
    pool = sorted(i for i, r in S.items() if r["split"] == "pool")
    st_p, hi_p = os.path.join(rd, "state.json"), os.path.join(rd, "history.json")
    if not (os.path.exists(st_p) and os.path.exists(hi_p)):
        return [f"{name}: not started"], {}
    st, hist = json.load(open(st_p)), json.load(open(hi_p))
    bad, out = [], {}
    if sorted(st["test_ids"]) != test or sorted(st["pool_ids"]) != pool:
        bad.append(f"{name}: test / pool ids differ from the frozen split")
    lab = st["train_ids"] + st["val_ids"]
    if len(set(lab)) != len(lab) or not set(lab) <= set(pool):
        bad.append(f"{name}: labelled ids repeated or outside the pool")
    rounds = {h["n_labeled"]: h for h in hist}
    for r, b in enumerate(BUDGETS):
        p = os.path.join(per_image, f"{name}_r{r:02d}.csv")
        if b not in rounds or rounds[b]["round"] != r:
            bad.append(f"{name}: budget {b} not trained"); continue
        if not (os.path.exists(p) and os.path.exists(p[:-4] + ".json")):
            bad.append(f"{name}: budget {b} not scored"); continue
        P = list(csv.DictReader(open(p, newline="")))
        if not csv_valid(P, test, b) or any(int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] for x in P):
            bad.append(f"{name}: budget {b} csv has wrong ids, budget or ground truth"); continue
        ck = os.path.join(rd, f"unet_round{r:02d}.pth")
        ck_md5 = md5(ck) if manifest is None and os.path.exists(ck) else (manifest or {}).get(f"{name}_r{r:02d}")
        if ck_md5 is None:
            bad.append(f"{name}: budget {b} checkpoint missing, csv cannot be verified"); continue
        if json.load(open(p[:-4] + ".json")).get("ckpt_md5") != ck_md5:
            bad.append(f"{name}: budget {b} csv belongs to another checkpoint"); continue
        ids = st["train_ids"][:rounds[b]["n_train"]] + st["val_ids"][:rounds[b]["n_val"]]
        out[b] = dict(rows=P, labelled=ids, ckpt_md5=ck_md5)
    return bad, out


# ---------------------------------------------------------------------------- per run
def model_quantities(P, S, a, keep=None):
    """Metrics of one model for min-area a; `keep` restricts the SMALL group to a set of ids (sensitivity)."""
    ids = np.array([int(x["id"]) for x in P])
    gt = np.array([int(x["gt_px"]) for x in P]); tp = np.array([int(x[f"tp_a{a}"]) for x in P])
    pp = np.array([int(x[f"pred_px_a{a}"]) for x in P])
    f = np.array([f1(t, p - t, g - t) for t, p, g in zip(tp, pp, gt)])
    g = np.array([group(v) for v in gt])
    sm = (g == "small") & (np.isin(ids, list(keep)) if keep is not None else True)
    return dict(small_f1=float(f[sm].mean()), large_f1=float(f[g == "large"].mean()),
                empty_f1=float(f[g == "empty"].mean()), all_f1=float(f.mean()),
                iou=float(tp.sum() / max((pp + gt - tp).sum(), 1)),
                small_recall=float(tp[sm].sum() / max(gt[sm].sum(), 1)),
                small_precision=float(tp[sm].sum() / max(pp[sm].sum(), 1)),
                small_zero=float((pp[sm] == 0).mean()))


def per_run(runs, S, a, keep=None):
    out = {}
    for key, d in runs.items():
        M = {b: model_quantities(d[b]["rows"], S, a, keep) for b in BUDGETS}
        q = {k: float(np.mean([M[b][k] for b in BUDGETS])) for k in M[BUDGETS[0]]}
        q["iou_aulc"] = aulc({b: M[b]["iou"] for b in BUDGETS})
        q["collapsed"] = int(sum(M[b]["small_zero"] >= 0.5 for b in BUDGETS))
        for b in (50, 100):
            px = np.array([S[i]["gt_px"] for i in d[b]["labelled"]])
            q[f"lab_small_{b}"], q[f"lab_empty_{b}"] = int(((px > 0) & (px <= 300)).sum()), int((px == 0).sum())
        q["by_budget"] = {b: M[b]["small_f1"] for b in BUDGETS}
        out[key] = q
    return out


def delta(R, q):
    return np.array([R[("smile", k)][q] - R[("random", k)][q] for k in SEEDS])


def analyse(runs, S):
    R = per_run(runs, S, 50)
    d1, d2, d3 = delta(R, "small_f1"), delta(R, "iou_aulc"), delta(R, "large_f1")
    p1, p2, p3 = wilcoxon_p(d1, "less"), wilcoxon_p(d2), tost_t(d3, H3_MARGIN)
    h2, h3 = holm([p2, p3])
    res = dict(
        H1=dict(**compare(d1), lower=int((d1 < 0).sum()), p_one_sided=p1, confirmed=bool(p1 < ALPHA)),
        H2=dict(**compare(d2), p=p2, p_holm=h2,
                decision="SMILE higher" if h2 < ALPHA and np.median(d2) > 0 else "SMILE lower" if h2 < ALPHA else "not shown"),
        H3=dict(**compare(d3), tost_p=p3, p_holm=h3, margin=H3_MARGIN, equivalent=bool(h3 < ALPHA)))
    small = {i for i, r in S.items() if r["split"] == "test" and group(r["gt_px_crop"]) == "small"}
    order = sorted(small, key=lambda i: (S[i]["sim"], i))
    half = len(order) // 2
    sens = {}
    for name, a, keep in (("ign\\|0 (no min-area filter)", 0, None),
                          ("without grey-mask images", 50, {i for i in small if not S[i]["grey"]}),
                          ("less look-alike half", 50, set(order[:half])), ("more look-alike half", 50, set(order[half:]))):
        d = delta(per_run(runs, S, a, keep), "small_f1")
        sens[name] = dict(**compare(d), lower=int((d < 0).sum()), p_one_sided=wilcoxon_p(d, "less"),
                          n_images=len(small if keep is None else keep))
    res["sensitivity"] = sens
    res["descriptive"] = {q: compare(delta(R, q)) for q in ("small_recall", "small_precision", "small_zero", "all_f1", "empty_f1")}
    res["means"] = {s: {q: float(np.mean([R[(s, k)][q] for k in SEEDS])) for q in R[("smile", SEEDS[0])] if q != "by_budget"}
                    for s in STRATS}
    res["collapsed_total"] = {s: sum(R[(s, k)]["collapsed"] for k in SEEDS) for s in STRATS}
    res["labelled_range"] = {s: {q: [min(R[(s, k)][q] for k in SEEDS), max(R[(s, k)][q] for k in SEEDS)]
                                 for q in ("lab_small_50", "lab_small_100", "lab_empty_50", "lab_empty_100")} for s in STRATS}
    res["per_seed_small_f1"] = {s: {k: R[(s, k)]["small_f1"] for k in SEEDS} for s in STRATS}
    res["by_budget_small_f1"] = {s: {b: float(np.mean([R[(s, k)]["by_budget"][b] for k in SEEDS])) for b in BUDGETS} for s in STRATS}
    return res


def report(res):
    H1, H2, H3 = res["H1"], res["H2"], res["H3"]
    ci = lambda c: " | ".join(f"[{c[k][0]:+.4f}, {c[k][1]:+.4f}]" for k in ("t_ci95", "boot_ci95"))
    L = ["# New split, seeds 10-21: pre-registered results (protocol: docs/results/newsplit_protocol.md)", "",
         "| | Quantity (SMILE - Random) | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds | p | Holm | decision |", "|---|---|---|---|---|---|---|---|---|",
         f"| **H1** | small-defect F1, curve mean | {H1['mean']:+.4f} ± {H1['sd']:.4f} | {ci(H1)} | lower {H1['lower']}/{H1['n']} | "
         f"{H1['p_one_sided']:.4f} (one-sided; two-sided {H1['wilcoxon_p']:.4f}) | - | {'**confirmed**' if H1['confirmed'] else 'not confirmed'} |",
         f"| H2 | pooled IoU, AULC 4-50 | {H2['mean']:+.4f} ± {H2['sd']:.4f} | {ci(H2)} | higher {H2['wins']}/{H2['n']} | {H2['p']:.4f} | "
         f"{H2['p_holm']:.4f} | {H2['decision']} |",
         f"| H3 | large-defect F1, curve mean, TOST ±{H3['margin']} | {H3['mean']:+.4f} ± {H3['sd']:.4f} | {ci(H3)} | higher {H3['wins']}/{H3['n']} | "
         f"{H3['tost_p']:.4f} | {H3['p_holm']:.4f} | {'equivalent' if H3['equivalent'] else 'equivalence not shown'} |",
         "", "## Sensitivity of H1 (no decision)", "", "| variant | images | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | lower | one-sided p |", "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {c['n_images']} | {c['mean']:+.4f} ± {c['sd']:.4f} | {ci(c)} | {c['lower']}/{c['n']} | {c['p_one_sided']:.4f} |"
          for k, c in res["sensitivity"].items()]
    L += ["", "## Descriptive differences (SMILE - Random)", "", "| quantity | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | higher |",
          "|---|---|---|---|---|"]
    L += [f"| {q} | {c['mean']:+.4f} ± {c['sd']:.4f} | {ci(c)} | {c['wins']}/{c['n']} |" for q, c in res["descriptive"].items()]
    L += ["", "## Means over seeds (descriptive)", "", "| quantity | SMILE | Random |", "|---|---|---|"]
    L += [f"| {q} | {res['means']['smile'][q]:.4f} | {res['means']['random'][q]:.4f} |" for q in res["means"]["smile"]]
    L += [f"| collapsed models (of {len(SEEDS) * len(BUDGETS)}) | {res['collapsed_total']['smile']} | {res['collapsed_total']['random']} |"]
    L += ["", "## Small-defect F1 per seed", "", "| seed | SMILE | Random |", "|---|---|---|"]
    L += [f"| {k} | {res['per_seed_small_f1']['smile'][k]:.4f} | {res['per_seed_small_f1']['random'][k]:.4f} |" for k in SEEDS]
    L += ["", "## Small-defect F1 per budget (mean over seeds)", "", "| budget | SMILE | Random |", "|---|---|---|"]
    L += [f"| {b} | {res['by_budget_small_f1']['smile'][b]:.4f} | {res['by_budget_small_f1']['random'][b]:.4f} |" for b in BUDGETS]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--per_image", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_csv", default=SPLIT)
    ap.add_argument("--manifest", default="", help="ONLY to re-check a results zip without checkpoints: its "
                    "stats/ckpt_manifest.json, written by the live run from the checkpoint files")
    args = ap.parse_args()
    manifest = json.load(open(args.manifest)) if args.manifest else None
    os.makedirs(args.out_dir, exist_ok=True)
    S = load_split(args.split_csv)
    runs, problems = {}, []
    for s in STRATS:
        for k in SEEDS:
            name = f"{s}_rs{k}"
            bad, d = check_run(name, os.path.join(args.runs, name), S, args.per_image, manifest)
            problems += bad
            runs[(s, k)] = d
    n_ok = sum(len(d) for d in runs.values())
    complete = not problems and n_ok == len(STRATS) * len(SEEDS) * len(BUDGETS)
    json.dump(dict(complete_and_valid=complete, models_ok=n_ok, models_expected=len(STRATS) * len(SEEDS) * len(BUDGETS),
                   problems=problems), open(os.path.join(args.out_dir, "check.json"), "w"), indent=1)
    if manifest is None:
        json.dump({f"{s}_rs{k}_r{BUDGETS.index(b):02d}": v["ckpt_md5"] for (s, k), d in runs.items() for b, v in d.items()},
                  open(os.path.join(args.out_dir, "ckpt_manifest.json"), "w"), indent=0)
    if not complete:
        print(f"NOT COMPLETE: {n_ok} of {len(STRATS) * len(SEEDS) * len(BUDGETS)} models ready; {len(problems)} open items, "
              f"first: {problems[:3]}. No comparison is computed (protocol, section 5).")
        return
    res = analyse(runs, S)
    json.dump(res, open(os.path.join(args.out_dir, "stats.json"), "w"), indent=1)
    md = report(res)
    open(os.path.join(args.out_dir, "newsplit_summary.md"), "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
