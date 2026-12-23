"""
sizeaware_stats.py -- pre-registered analysis of Paper 1 (docs/results/sizeaware_protocol.md, section 5).

Input: runs + per-image csv files of the three new arms (sizesmile, sizequota, entropy) and of the SMILE / Random runs of the
new-split run (same split, seeds 10-21, budgets, training and scoring code). Unit = run seed, paired differences.

  P1  small-defect F1 curve mean, sizesmile - smile, exact one-sided Wilcoxon (arm higher), alpha 0.05
  P2  the same, sizequota - random; tested only if P1 is significant (fixed sequence, so no correction is needed)
  S   small F1, two-sided, Holm over three: sizesmile - random, entropy - random, sizequota - entropy
  G   guard for P1 / P2: pooled-IoU AULC 4-50, arm - parent, lower end of the 90 % paired-t interval > -0.01
  Sensitivity (no 50 px filter; without grey-mask images) and descriptive numbers, no decision.

No comparison is computed until all 36 new and 24 parent runs are complete and valid.
Usage: python sizeaware_stats.py --runs <new>/runs --per_image <new>/eval/per_image \
         --base_runs <newsplit_out>/runs --base_per_image <newsplit_out>/eval/per_image --out_dir <new>/stats
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import newsplit_stats as ns  # noqa: E402
from ten_seed_stats import holm, t_ci  # noqa: E402

NEW = ("sizesmile", "sizequota", "entropy")
BASE = ("smile", "random")
PRIMARY = (("P1", "sizesmile", "smile"), ("P2", "sizequota", "random"))
SECONDARY = (("sizesmile", "random"), ("entropy", "random"), ("sizequota", "entropy"))
NAME = dict(sizesmile="size quota + SMILE", sizequota="size quota + Random", entropy="entropy", smile="SMILE", random="Random")
ALPHA, G_MARGIN = 0.05, 0.01


def diff(R, a, b, q):
    return np.array([R[(a, k)][q] - R[(b, k)][q] for k in ns.SEEDS])


def guard(d):
    lo, hi = t_ci(d, 0.90)
    return dict(mean=float(np.mean(d)), ci90=[lo, hi], ok=bool(lo > -G_MARGIN))


def analyse(runs, S):
    R = ns.per_run(runs, S, 50)
    res, prev = dict(primary={}, secondary={}, sensitivity={}), True
    for tag, a, b in PRIMARY:
        d = diff(R, a, b, "small_f1")
        p = ns.wilcoxon_p(d, "greater")
        sig = bool(p < ALPHA)
        res["primary"][tag] = dict(arm=a, parent=b, **ns.compare(d), p_one_sided=p, tested=prev, significant=bool(prev and sig),
                                   guard=guard(diff(R, a, b, "iou_aulc")))
        prev = prev and sig
    D = [diff(R, a, b, "small_f1") for a, b in SECONDARY]
    for (a, b), d, ph in zip(SECONDARY, D, holm([ns.wilcoxon_p(d) for d in D])):
        res["secondary"][f"{a} - {b}"] = dict(**ns.compare(d), p_holm=ph)
    small = {i for i, r in S.items() if r["split"] == "test" and ns.group(r["gt_px_crop"]) == "small"}
    for label, area, keep in (("no 50 px filter", 0, None), ("without grey-mask images", 50, {i for i in small if not S[i]["grey"]})):
        Q = ns.per_run(runs, S, area, keep)
        for tag, a, b in PRIMARY:
            d = diff(Q, a, b, "small_f1")
            res["sensitivity"][f"{tag}, {label}"] = dict(**ns.compare(d), p_one_sided=ns.wilcoxon_p(d, "greater"))
    keys = [q for q in R[("random", ns.SEEDS[0])] if q != "by_budget"]
    res["means"] = {s: {q: float(np.mean([R[(s, k)][q] for k in ns.SEEDS])) for q in keys} for s in BASE + NEW}
    res["sd_small_f1"] = {s: float(np.std([R[(s, k)]["small_f1"] for k in ns.SEEDS], ddof=1)) for s in BASE + NEW}
    res["by_budget_small_f1"] = {s: {b: float(np.mean([R[(s, k)]["by_budget"][b] for k in ns.SEEDS])) for b in ns.BUDGETS}
                                 for s in BASE + NEW}
    res["per_seed_small_f1"] = {s: {k: R[(s, k)]["small_f1"] for k in ns.SEEDS} for s in BASE + NEW}
    return res


def report(res):
    row = lambda c: (f"{c['mean']:+.4f} ± {c['sd']:.4f} | [{c['t_ci95'][0]:+.4f}, {c['t_ci95'][1]:+.4f}] | "
                     f"[{c['boot_ci95'][0]:+.4f}, {c['boot_ci95'][1]:+.4f}] | {c['wins']}/{c['n']}")
    head = "| | difference | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | higher | p | decision |"
    L = ["# Size-aware selection: pre-registered results (protocol: docs/results/sizeaware_protocol.md)", "",
         "Small-defect F1, mean over 11 budgets, 12 paired seeds.", "", head, "|---" * 8 + "|"]
    for t, c in res["primary"].items():
        dec = ("not tested (P1 not significant)" if not c["tested"] else
               "not shown" if not c["significant"] else "**shown**" + ("" if c["guard"]["ok"] else ", but IoU guard not met"))
        L.append(f"| **{t}** | {NAME[c['arm']]} − {NAME[c['parent']]} | {row(c)} | {c['p_one_sided']:.4f} (one-sided) | {dec} |")
    for t, c in res["secondary"].items():
        a, b = t.split(" - ")
        L.append(f"| S | {NAME[a]} − {NAME[b]} | {row(c)} | {c['p_holm']:.4f} (Holm) | {'different' if c['p_holm'] < ALPHA else 'not shown'} |")
    L += ["", "IoU guard (AULC 4-50, arm − parent, 90 % CI, must stay above −0.01): " + "; ".join(
        f"{t} {c['guard']['mean']:+.4f} [{c['guard']['ci90'][0]:+.4f}, {c['guard']['ci90'][1]:+.4f}] {'met' if c['guard']['ok'] else 'not met'}"
        for t, c in res["primary"].items()), "", "## Sensitivity (no decision)", "",
        "| variant | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | higher | one-sided p |", "|---" * 6 + "|"]
    L += [f"| {k} | {row(c)} | {c['p_one_sided']:.4f} |" for k, c in res["sensitivity"].items()]
    arms = BASE + NEW
    L += ["", "## Means over seeds (descriptive)", "", "| quantity | " + " | ".join(NAME[s] for s in arms) + " |", "|---" * 6 + "|"]
    L += [f"| {q} | " + " | ".join(f"{res['means'][s][q]:.4f}" for s in arms) + " |" for q in res["means"]["random"]]
    L += ["", "## Small-defect F1 per budget", "", "| budget | " + " | ".join(NAME[s] for s in arms) + " |", "|---" * 6 + "|"]
    L += [f"| {b} | " + " | ".join(f"{res['by_budget_small_f1'][s][b]:.4f}" for s in arms) + " |" for b in ns.BUDGETS]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    for a in ("--runs", "--per_image", "--base_runs", "--base_per_image", "--out_dir"):
        ap.add_argument(a, required=True)
    ap.add_argument("--split_csv", default=ns.SPLIT)
    ap.add_argument("--manifest", default="", help="ONLY to re-check a results zip without checkpoints (new and parent runs)")
    args = ap.parse_args()
    manifest = json.load(open(args.manifest)) if args.manifest else None
    os.makedirs(args.out_dir, exist_ok=True)
    S = ns.load_split(args.split_csv)
    runs, problems = {}, []
    for strats, rd, pi in ((BASE, args.base_runs, args.base_per_image), (NEW, args.runs, args.per_image)):
        for s in strats:
            for k in ns.SEEDS:
                bad, runs[(s, k)] = ns.check_run(f"{s}_rs{k}", os.path.join(rd, f"{s}_rs{k}"), S, pi, manifest)
                problems += bad
    expected = (len(BASE) + len(NEW)) * len(ns.SEEDS) * len(ns.BUDGETS)
    n_new = sum(len(d) for (s, _), d in runs.items() if s in NEW)
    n_ok = sum(len(d) for d in runs.values())
    complete = not problems and n_ok == expected
    json.dump(dict(complete_and_valid=complete, models_ok=n_ok, models_expected=expected, new_models_ok=n_new, problems=problems),
              open(os.path.join(args.out_dir, "check.json"), "w"), indent=1)
    if manifest is None:
        json.dump({f"{s}_rs{k}_r{ns.BUDGETS.index(b):02d}": v["ckpt_md5"] for (s, k), d in runs.items() for b, v in d.items()},
                  open(os.path.join(args.out_dir, "ckpt_manifest.json"), "w"), indent=0)
    if not complete:
        print(f"NOT COMPLETE: {n_ok} of {expected} models ready ({n_new} new); {len(problems)} open items, first: {problems[:3]}. "
              "No comparison is computed (protocol, section 5).")
        return
    res = analyse(runs, S)
    json.dump(res, open(os.path.join(args.out_dir, "stats.json"), "w"), indent=1)
    md = report(res)
    open(os.path.join(args.out_dir, "sizeaware_summary.md"), "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
