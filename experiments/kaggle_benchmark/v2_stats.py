"""
v2_stats.py -- pre-registered tests of the v2 protocol (docs/results/v2_protocol.md, section 4) from v2_eval.py's
v2_long.csv (one row per model; arms + the re-scored SMILE / Random comparators).

  P  (primary)  small-image F1 curve mean (ign|50), arm - SMILE, exact one-sided Wilcoxon (arm higher), Holm over 4 arms
  G  (guard)    pooled-IoU AULC 4-50 (ign|50), arm - Random, lower end of the 90 % two-sided paired-t CI > -0.01
  G2 (trade-off) same vs SMILE; "without losing IoU vs SMILE" only if G2 also holds
  S1            small F1, arm - Random, exact two-sided Wilcoxon, Holm over 4 arms; gap closure + bootstrap CI
  S2            small F1, arm - Random, TOST equivalence +-0.03 (paired t), Holm over 4 arms (amendment 2)
  S3            descriptive: IoU AULC, all-500 F1 / IoU curve means, small recall / precision, collapses
  Sens          P with ign|0
Decision: "reduces SMILE's small-defect deficit" = P (Holm) < 0.05 and G; "closes the gap to Random" = that + S2.

Usage: python v2_stats.py --long <eval>/v2_long.csv --check <eval>/v2_check.json --out_dir <v2_out>/stats
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ten_seed_stats import boot_ci, compare, holm, t_ci, tost_t, wilcoxon_method, wilcoxon_p  # noqa: E402

BUDGETS = [4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100]
AULC_RANGE = (4, 50)
ARMS = ("smile6x4", "smilehyb", "smilelocal", "typiclust")
LABEL = {"smile6x4": "SMILE-6x4", "smilehyb": "SMILE-Hybrid 3+1", "smilelocal": "SMILE-Local", "typiclust": "TypiClust",
         "smile": "SMILE (V1)", "random": "Random"}
SEEDS = list(range(10))
G_MARGIN = 0.01
S2_MARGIN = 0.03
ALPHA = 0.05
N_BOOT, BOOT_SEED = 10_000, 12345
COLLAPSE_ZERO = 18


def aulc(y_by_b, lo=AULC_RANGE[0], hi=AULC_RANGE[1]):
    b = np.array([x for x in BUDGETS if lo <= x <= hi], float)
    y = np.array([y_by_b[int(x)] for x in b])
    return float(np.sum((b[1:] - b[:-1]) * (y[1:] + y[:-1]) / 2.0) / (hi - lo))


def per_run(rows):
    """-> {(strategy, seed): {quantity: value}} for runs with all 11 budgets."""
    by = {}
    for r in rows:
        by.setdefault((r["strategy"], int(r["seed"])), {})[int(r["budget"])] = r
    out = {}
    for key, d in by.items():
        if not all(b in d for b in BUDGETS):
            continue
        q = {}
        for a in (50, 0):
            cm = lambda col: float(np.mean([float(d[b][f"{col}_a{a}"]) for b in BUDGETS]))
            q[f"small_f1_a{a}"] = cm("f1_small")
            q[f"iou_aulc_a{a}"] = aulc({b: float(d[b][f"iou_a{a}"]) for b in BUDGETS})
            q[f"f1_all_a{a}"] = cm("f1_all")
            q[f"iou_cm_a{a}"] = cm("iou")
            q[f"recall_small_a{a}"] = cm("recall_small")
            q[f"precision_small_a{a}"] = cm("precision_small")
        q["large_f1_a50"] = float(np.mean([float(d[b]["f1_large_a50"]) for b in BUDGETS]))
        q["collapsed_models"] = int(sum(int(d[b]["small_zero_pred_a50"]) >= COLLAPSE_ZERO for b in BUDGETS))
        for b in (50, 100):
            v = d[b].get("labelled_small", "")
            q[f"labelled_small_{b}"] = int(v) if v not in ("", None) else None
            v = d[b].get("labelled_empty", "")
            q[f"labelled_empty_{b}"] = int(v) if v not in ("", None) else None
        out[key] = q
    return out


def diff(R, a, b, qty, seeds=SEEDS):
    ss = [k for k in seeds if (a, k) in R and (b, k) in R]
    return ss, np.array([R[(a, k)][qty] - R[(b, k)][qty] for k in ss])


GAP_MIN = 0.02          # amendment 2: closure ratio only if |mean(SMILE - Random)| >= 0.02 and its bootstrap CI excludes 0


def gap_closure(R, arm, seeds):
    """1 - mean(arm - Random) / mean(SMILE - Random) on small F1, with a paired bootstrap 95 % CI over seeds.
    Returns None ("not estimable") if the denominator is small or its own bootstrap CI includes 0. Bootstrap resamples
    whose denominator has the wrong sign or |den| < GAP_MIN / 2 are counted and reported, not silently dropped."""
    ar = np.array([R[(arm, k)]["small_f1_a50"] - R[("random", k)]["small_f1_a50"] for k in seeds])
    sr = np.array([R[("smile", k)]["small_f1_a50"] - R[("random", k)]["small_f1_a50"] for k in seeds])
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(seeds), size=(N_BOOT, len(seeds)))
    den = sr[idx].mean(1)
    den_ci = (float(np.quantile(den, 0.025)), float(np.quantile(den, 0.975)))
    if abs(sr.mean()) < GAP_MIN or den_ci[0] <= 0 <= den_ci[1]:
        return None
    ok = (np.sign(den) == np.sign(sr.mean())) & (np.abs(den) >= GAP_MIN / 2)
    bs = 1 - ar[idx].mean(1)[ok] / den[ok]
    return float(1 - ar.mean() / sr.mean()), (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))), int((~ok).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", required=True)
    ap.add_argument("--check", default="")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    R = per_run(list(csv.DictReader(open(args.long))))
    chk = json.load(open(args.check)) if args.check and os.path.exists(args.check) else {}
    valid = bool(chk.get("check_ok")) and bool(chk.get("selection_checks_ok", False))
    comp_ok = all(("smile", k) in R and ("random", k) in R for k in SEEDS)
    complete = {a: all((a, k) in R for k in SEEDS) for a in ARMS}

    res = dict(valid=valid, comparators_complete=comp_ok, arms_complete=complete, check=chk, arms={})
    # ---- P and Sens (Holm family = the 4 arms; an incomplete arm enters with p = 1)
    for a in (50, 0):
        ps = []
        for arm in ARMS:
            ss, d = diff(R, arm, "smile", f"small_f1_a{a}")
            p = wilcoxon_p(d, "greater") if complete[arm] and comp_ok else 1.0
            ps.append(p)
            res["arms"].setdefault(arm, {})[f"P_a{a}"] = dict(seeds=ss, delta=d.tolist(), mean=float(d.mean()) if len(d) else None,
                                                              wins=int((d > 0).sum()), p_one_sided=p,
                                                              method=wilcoxon_method(d) if len(d) else None)
        for arm, ph in zip(ARMS, holm(ps)):
            res["arms"][arm][f"P_a{a}"]["p_holm"] = ph
    # ---- G, S1, S2, S3
    s1, s2 = [], []
    for arm in ARMS:
        A = res["arms"][arm]
        for gk, ref in (("G", "random"), ("G2", "smile")):
            ss, d = diff(R, arm, ref, "iou_aulc_a50")
            lo = t_ci(d, 0.90)[0] if len(d) > 2 else None
            A[gk] = dict(ref=ref, delta=d.tolist(), mean=float(d.mean()) if len(d) else None, t90_lower=lo,
                         boot95=boot_ci(d) if len(d) > 2 else None, met=bool(lo is not None and lo > -G_MARGIN))
        ss, d = diff(R, arm, "random", "small_f1_a50")
        p = wilcoxon_p(d) if complete[arm] and comp_ok else 1.0
        s1.append(p)
        A["S1"] = dict(delta=d.tolist(), mean=float(d.mean()) if len(d) else None, wins=int((d > 0).sum()), p_two_sided=p,
                       gap_closure=gap_closure(R, arm, ss) if len(ss) > 2 and comp_ok else None)
        A["S2"] = dict(tost_p=tost_t(d, S2_MARGIN) if len(d) > 2 else None, margin=S2_MARGIN)
        s2.append(A["S2"]["tost_p"] if complete[arm] and comp_ok and A["S2"]["tost_p"] is not None else 1.0)
        A["S3"] = {}
        for ref in ("smile", "random"):
            for qty in ("iou_aulc_a50", "f1_all_a50", "iou_cm_a50", "recall_small_a50", "precision_small_a50",
                        "large_f1_a50", "small_f1_a50"):
                _, d = diff(R, arm, ref, qty)
                if len(d) > 2:
                    A["S3"][f"{qty} vs {ref}"] = compare(d)
        pa = A["P_a50"]
        ok = complete[arm] and comp_ok and valid
        A["decision"] = dict(
            reduces_deficit=bool(ok and pa["p_holm"] < ALPHA and A["G"]["met"]),
            no_iou_loss_vs_smile=bool(ok and A["G2"]["met"]),
            closes_gap=False,                     # set after the S2 Holm step below
            ign0_agrees=bool((A["P_a0"]["p_holm"] < ALPHA) == (pa["p_holm"] < ALPHA)),
            status="complete" if ok else ("INCOMPLETE - not the pre-registered analysis" if not complete[arm] or not comp_ok
                                          else "INVALID (validity check failed)"))
    for arm, ph in zip(ARMS, holm(s1)):
        res["arms"][arm]["S1"]["p_holm"] = ph
    for arm, ph in zip(ARMS, holm(s2)):
        A = res["arms"][arm]
        A["S2"]["p_holm"] = ph
        A["decision"]["closes_gap"] = bool(A["decision"]["reduces_deficit"] and ph < ALPHA)

    # ---- tables
    L = ["# v2 results (protocol: docs/results/v2_protocol.md)", ""]
    if not valid:
        L += [f"**VALIDITY: NOT OK or incomplete** (comparator check ok = {chk.get('check_ok')}, max diff "
              f"{chk.get('comparator_max_abs_diff')}, models checked {chk.get('n_checked')}/220; selection checks ok = "
              f"{chk.get('selection_checks_ok')}). No decision below is final.", ""]
    else:
        L += [f"Validity OK: comparator re-score max |diff| vs committed edge_eval = {chk['comparator_max_abs_diff']:.2e} "
              f"over {chk['n_checked']} models; selection checks passed.", ""]
    L += ["Complete arms (10 seeds × 11 budgets): " + ", ".join(f"{LABEL[a]} {'yes' if c else '**no**'}" for a, c in complete.items())
          + f"; comparators {'yes' if comp_ok else '**no**'}.", "",
          "## Per-arm means over seeds (curve means, ign|50 unless stated)", "",
          "| arm | seeds | small F1 | small F1 ign\\|0 | small recall | small precision | large F1 | all-500 F1 | IoU AULC 4-50 | collapsed models (of 110) | labelled small @50 / @100 | labelled empty @100 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("random", "smile") + ARMS:
        ks = [k for k in SEEDS if (s, k) in R]
        if not ks:
            continue
        m = lambda q: np.mean([R[(s, k)][q] for k in ks])
        lab = lambda q: (f"{min(R[(s, k)][q] for k in ks)}-{max(R[(s, k)][q] for k in ks)}"
                         if all(R[(s, k)][q] is not None for k in ks) else "n/a")
        L.append(f"| {LABEL[s]} | {len(ks)} | {m('small_f1_a50'):.3f} | {m('small_f1_a0'):.3f} | {m('recall_small_a50'):.3f} | "
                 f"{m('precision_small_a50'):.3f} | {m('large_f1_a50'):.4f} | {m('f1_all_a50'):.4f} | {m('iou_aulc_a50'):.4f} | "
                 f"{sum(R[(s, k)]['collapsed_models'] for k in ks)} | {lab('labelled_small_50')} / {lab('labelled_small_100')} | "
                 f"{lab('labelled_empty_100')} |")
    L += ["", "## Pre-registered decisions", "",
          "| arm | P: Δ small F1 vs SMILE (wins) | P one-sided p | P Holm | G: Δ IoU AULC vs Random (90 % t lower) | G met | "
          "G2: Δ IoU AULC vs SMILE (90 % t lower) | G2 met | "
          "S1: Δ small F1 vs Random (wins), Holm p | gap closure [95 % CI] | S2 TOST ±0.03 p (Holm) | ign\\|0 P Holm | reduces deficit | closes gap | status |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, n=4: "n/a" if x is None else f"{x:+.{n}f}"
    for arm in ARMS:
        A = res["arms"][arm]
        P, G, G2, S1, S2, P0, D = A["P_a50"], A["G"], A["G2"], A["S1"], A["S2"], A["P_a0"], A["decision"]
        gc = S1["gap_closure"]
        tp_s = "n/a" if S2["tost_p"] is None else f"{S2['tost_p']:.4f} ({S2['p_holm']:.4f})"
        L.append(f"| {LABEL[arm]} | {f(P['mean'])} ({P['wins']}/{len(P['seeds'])}) | {P['p_one_sided']:.4f} | {P['p_holm']:.4f} | "
                 f"{f(G['mean'])} ({f(G['t90_lower'])}) | {'yes' if G['met'] else 'no'} | "
                 f"{f(G2['mean'])} ({f(G2['t90_lower'])}) | {'yes' if G2['met'] else 'no'} | {f(S1['mean'])} ({S1['wins']}/{len(S1['delta'])}), "
                 f"{S1['p_holm']:.4f} | " + (f"{gc[0]:.2f} [{gc[1][0]:.2f}, {gc[1][1]:.2f}]" + (f" ({gc[2]} resamples dropped)" if gc[2] else "")
                    if gc else "not estimable") +
                 f" | {tp_s} | "
                 f"{P0['p_holm']:.4f} | {'**yes**' if D['reduces_deficit'] else 'no'} | {'**yes**' if D['closes_gap'] else 'no'} | {D['status']} |")
    L += ["", "## Secondary / descriptive (S3), seeds 0-9", "",
          "| arm | comparison | mean Δ ± SD | arm higher | paired-t 95 % CI | bootstrap 95 % CI | Wilcoxon 2-sided p |",
          "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for key, c in res["arms"][arm]["S3"].items():
            L.append(f"| {LABEL[arm]} | {key} | {c['mean']:+.4f} ± {c['sd']:.4f} | {c['wins']}/{c['n']} | "
                     f"[{c['t_ci95'][0]:+.4f}, {c['t_ci95'][1]:+.4f}] | [{c['boot_ci95'][0]:+.4f}, {c['boot_ci95'][1]:+.4f}] | "
                     f"{c['wilcoxon_p']:.4f} |")
    L += ["", "## Seed subsets (descriptive): Δ small F1 ign|50", "", "| arm | vs | seeds 0-4 mean (wins) | seeds 5-9 mean (wins) |",
          "|---|---|---|---|"]
    for arm in ARMS:
        for ref in ("smile", "random"):
            cells = []
            for ss in (range(5), range(5, 10)):
                _, d = diff(R, arm, ref, "small_f1_a50", list(ss))
                cells.append(f"{d.mean():+.4f} ({(d > 0).sum()}/{len(d)})" if len(d) else "n/a")
            L.append(f"| {LABEL[arm]} | {LABEL[ref]} | {cells[0]} | {cells[1]} |")
    L += ["", "## Per seed: small F1 curve mean (ign|50)", "", "| run | " + " | ".join(str(k) for k in SEEDS) + " |",
          "|---|" + "---|" * len(SEEDS)]
    for s in ("random", "smile") + ARMS:
        L.append(f"| {LABEL[s]} | " + " | ".join(f"{R[(s, k)]['small_f1_a50']:.3f}" if (s, k) in R else "-" for k in SEEDS) + " |")
    L += ["", "In-distribution Carinthia-S test split (500 images; 36 small, 440 large, 24 empty after cropping cols 254-255). "
          "Per-image pixel metrics only; the SMILE − Random gap is not an independent estimate (see protocol §6)."]
    open(os.path.join(args.out_dir, "v2_summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(args.out_dir, "v2_stats.json"), "w"), indent=1, default=float)
    with open(os.path.join(args.out_dir, "per_run.csv"), "w", newline="") as fh:
        keys = sorted({kk for q in R.values() for kk in q})
        w = csv.writer(fh); w.writerow(["strategy", "seed"] + keys)
        for (s, k), q in sorted(R.items()):
            w.writerow([s, k] + [q.get(kk) for kk in keys])
    print("\n".join(L))


if __name__ == "__main__":
    main()
