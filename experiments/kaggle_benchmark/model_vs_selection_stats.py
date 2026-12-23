"""
model_vs_selection_stats.py -- pre-registered analysis of Paper 2 (docs/results/model_vs_selection_protocol.md, section 5).

Quantity: small-defect F1 (ign|50), mean over budgets 24, 50, 100. Unit = seed (n = 12), all contrasts paired.
  M1 (primary)   model effect: imagenet_dicebce - scratch_bce, mean over both label sources, > 0
  M2 (primary)   SMILE's deficit (Random - SMILE) is smaller with imagenet_dicebce than with scratch_bce
                 exact one-sided Wilcoxon each, Holm over the two
  Secondary      main effect of ImageNet start, main effect of the Dice term, start x loss interaction,
                 (exact two-sided Wilcoxon, Holm over three)
  Descriptive    model effect minus selection effect, all cell means, large-defect F1, pooled IoU, per budget; sensitivity

No contrast is computed until all 288 models are complete and valid.
Usage: python model_vs_selection_stats.py --out_root <mvs_out> [--allow_no_preds]
       smoke test: add --seeds 10,11 --budgets 24 --epochs 2 -> the same validity check on that subset, never an analysis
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
import model_vs_selection as mv  # noqa: E402
import newsplit_stats as ns  # noqa: E402
from ten_seed_stats import holm  # noqa: E402
from v2_eval import csv_valid  # noqa: E402

ALPHA = 0.05
EPOCHS = 24
BASE, BEST = "scratch_bce", "imagenet_dicebce"


def check(out_root, labels, S, allow_no_preds=False, seeds=mv.SEEDS, budgets=mv.BUDGETS, epochs=EPOCHS):
    """-> (problems, {(cell, source, seed, budget): rows})"""
    pool = {i for i, r in S.items() if r["split"] == "pool"}
    test = sorted(i for i, r in S.items() if r["split"] == "test")
    bad, out = [], {}
    for k in seeds:
        for b in budgets:
            for s in mv.SOURCES:
                for c in mv.CELLS:
                    n = mv.key(c, s, k, b)
                    p = os.path.join(out_root, "per_image", n)
                    if not (os.path.exists(p + ".csv") and os.path.exists(p + ".json")):
                        bad.append(f"{n}: missing"); continue
                    P, J = list(csv.DictReader(open(p + ".csv", newline=""))), json.load(open(p + ".json"))
                    arch, dw = mv.CELLS[c]
                    if not csv_valid(P, test, b) or any(int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] or x["run"] != n for x in P):
                        bad.append(f"{n}: wrong ids, budget or ground truth"); continue
                    if (s, k) not in labels or [J["train_ids"], J["val_ids"]] != list(map(list, mv.label_ids(labels, s, k, b))):
                        bad.append(f"{n}: trained on other label ids than the frozen file"); continue
                    ids = J["train_ids"] + J["val_ids"]
                    if len(set(ids)) != b or len(ids) != b or not set(ids) <= pool:
                        bad.append(f"{n}: labelled ids repeated or outside the pool"); continue
                    if (J["arch"], J["dice_weight"], J["epochs"]) != (arch, dw, epochs):
                        bad.append(f"{n}: wrong model, loss or epochs"); continue
                    if J.get("csv_md5") != mv.file_md5(p + ".csv"):
                        bad.append(f"{n}: score file changed after it was written"); continue
                    z = os.path.join(out_root, "preds", n + ".npz")
                    if os.path.exists(z):
                        with np.load(z) as Z:
                            packed, shape, zid = Z["packed"], tuple(Z["shape"]), Z["ids"].tolist()
                        if mv.pack_md5(packed) != J["pred_md5"] or zid != test:
                            bad.append(f"{n}: prediction file does not match"); continue
                        px = np.unpackbits(packed, axis=1)[:, :shape[1] * shape[2]].reshape(shape)[:, :, :mv.KEEP_W].sum((1, 2))
                        got = {int(x["id"]): int(x["pred_px_a0"]) for x in P}
                        if [got[i] for i in test] != px.tolist():
                            bad.append(f"{n}: scores do not come from the stored predictions"); continue
                    elif not allow_no_preds:
                        bad.append(f"{n}: prediction file missing"); continue
                    out[(c, s, k, b)] = P
    return bad, out


def table(models, S, a=50, keep=None):
    """-> {quantity: array cell x source x seed x budget}"""
    Q = {}
    for i, c in enumerate(mv.CELLS):
        for j, s in enumerate(mv.SOURCES):
            for m, k in enumerate(mv.SEEDS):
                for n, b in enumerate(mv.BUDGETS):
                    for q, v in ns.model_quantities(models[(c, s, k, b)], S, a, keep).items():
                        Q.setdefault(q, np.empty((4, 2, 12, 3)))[i, j, m, n] = v
    return Q


def contrasts(T):
    """T = cell x source x seed (budget mean) -> per-seed contrasts."""
    c, r, s = {x: i for i, x in enumerate(mv.CELLS)}, mv.SOURCES.index("random"), mv.SOURCES.index("smile")
    m = T.mean(1)                                                   # mean over label sources
    sb, sd, ib, id_ = (m[c[x]] for x in ("scratch_bce", "scratch_dicebce", "imagenet_bce", "imagenet_dicebce"))
    gap = lambda x: T[c[x], r] - T[c[x], s]                         # Random - SMILE
    model, selection = id_ - sb, (T[:, r] - T[:, s]).mean(0)
    return dict(M1=model, M2=gap(BASE) - gap(BEST), start=(ib + id_ - sb - sd) / 2, loss=(sd + id_ - sb - ib) / 2,
                interaction=(id_ - ib) - (sd - sb), selection=selection, model_minus_selection=model - selection,
                gap_base=gap(BASE), gap_best=gap(BEST))


def analyse(models, S):
    Q = table(models, S)
    C = contrasts(Q["small_f1"].mean(3))
    res = dict(primary={}, secondary={}, descriptive={}, sensitivity={})
    ps = [ns.wilcoxon_p(C[k], "greater") for k in ("M1", "M2")]
    for k, p, h in zip(("M1", "M2"), ps, holm(ps)):
        res["primary"][k] = dict(**ns.compare(C[k]), p_one_sided=p, p_holm=h, confirmed=bool(h < ALPHA))
    sec = ("start", "loss", "interaction")
    for k, h in zip(sec, holm([ns.wilcoxon_p(C[k]) for k in sec])):
        res["secondary"][k] = dict(**ns.compare(C[k]), p_holm=h)
    for k in ("selection", "model_minus_selection", "gap_base", "gap_best"):
        res["descriptive"][k] = ns.compare(C[k])
    small = {i for i, r in S.items() if r["split"] == "test" and ns.group(r["gt_px_crop"]) == "small"}
    for label, a, keep in (("no 50 px filter", 0, None), ("without grey-mask images", 50, {i for i in small if not S[i]["grey"]})):
        D = contrasts(table(models, S, a, keep)["small_f1"].mean(3))
        for k in ("M1", "M2"):
            res["sensitivity"][f"{k}, {label}"] = dict(**ns.compare(D[k]), p_one_sided=ns.wilcoxon_p(D[k], "greater"))
    res["cells"] = {c: {s: {q: [float(v[i, j].mean(1).mean()), float(v[i, j].mean(1).std(ddof=1))] for q, v in Q.items()}
                        for j, s in enumerate(mv.SOURCES)} for i, c in enumerate(mv.CELLS)}
    res["by_budget_small_f1"] = {c: {s: dict(zip(map(str, mv.BUDGETS), Q["small_f1"][i, j].mean(0).tolist()))
                                     for j, s in enumerate(mv.SOURCES)} for i, c in enumerate(mv.CELLS)}
    return res


LABEL = dict(M1="model effect: ImageNet + Dice+BCE − scratch + BCE", M2="shrink of SMILE's deficit with the better model",
             start="ImageNet start (main effect)", loss="Dice term (main effect)", interaction="start × loss",
             selection="selection effect: Random − SMILE, mean over 4 models", model_minus_selection="model effect − selection effect",
             gap_base="Random − SMILE with scratch + BCE", gap_best="Random − SMILE with ImageNet + Dice+BCE")


def report(res):
    row = lambda c: (f"{c['mean']:+.4f} ± {c['sd']:.4f} | [{c['t_ci95'][0]:+.4f}, {c['t_ci95'][1]:+.4f}] | "
                     f"[{c['boot_ci95'][0]:+.4f}, {c['boot_ci95'][1]:+.4f}] | {c['wins']}/{c['n']}")
    H = "mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds > 0"
    L = ["# Model or selection: pre-registered results (protocol: docs/results/model_vs_selection_protocol.md)", "",
         "Small-defect F1, mean over budgets 24 / 50 / 100, 12 paired seeds.", "",
         f"| | contrast | {H} | one-sided p | Holm | decision |", "|---" * 9 + "|"]
    L += [f"| **{k}** | {LABEL[k]} | {row(c)} | {c['p_one_sided']:.4f} | {c['p_holm']:.4f} | {'**confirmed**' if c['confirmed'] else 'not shown'} |"
          for k, c in res["primary"].items()]
    L += ["", f"| secondary | {H} | Holm (two-sided) |", "|---" * 6 + "|"]
    L += [f"| {LABEL[k]} | {row(c)} | {c['p_holm']:.4f} |" for k, c in res["secondary"].items()]
    L += ["", f"| descriptive | {H} |", "|---" * 5 + "|"]
    L += [f"| {LABEL[k]} | {row(c)} |" for k, c in res["descriptive"].items()]
    L += ["", f"| sensitivity | {H} | one-sided p |", "|---" * 6 + "|"]
    L += [f"| {k} | {row(c)} | {c['p_one_sided']:.4f} |" for k, c in res["sensitivity"].items()]
    L += ["", "## Cell means ± SD over seeds", "", "| model | labels | small F1 | large F1 | empty F1 | all F1 | pooled IoU |", "|---" * 7 + "|"]
    L += [f"| {c} | {s} | " + " | ".join(f"{d[q][0]:.4f} ± {d[q][1]:.4f}" for q in ("small_f1", "large_f1", "empty_f1", "all_f1", "iou")) + " |"
          for c, x in res["cells"].items() for s, d in x.items()]
    L += ["", "## Small-defect F1 per budget", "", "| model | labels | 24 | 50 | 100 |", "|---" * 5 + "|"]
    L += [f"| {c} | {s} | " + " | ".join(f"{d[str(b)]:.4f}" for b in mv.BUDGETS) + " |"
          for c, x in res["by_budget_small_f1"].items() for s, d in x.items()]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--labelsets", default=mv.LABELS)
    ap.add_argument("--split_csv", default=mv.SPLIT)
    ap.add_argument("--allow_no_preds", action="store_true", help="ONLY to re-check a results zip that has no prediction files")
    ap.add_argument("--seeds", default=",".join(map(str, mv.SEEDS)))
    ap.add_argument("--budgets", default=",".join(map(str, mv.BUDGETS)))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    a = ap.parse_args()
    seeds, budgets = ([int(v) for v in x.split(",")] for x in (a.seeds, a.budgets))
    full = (seeds, budgets, a.epochs) == (list(mv.SEEDS), list(mv.BUDGETS), EPOCHS)
    S = ns.load_split(a.split_csv)
    bad, models = check(a.out_root, mv.load_labelsets(a.labelsets), S, a.allow_no_preds, seeds, budgets, a.epochs)
    n = len(seeds) * len(budgets) * len(mv.SOURCES) * len(mv.CELLS)
    d = os.path.join(a.out_root, "stats"); os.makedirs(d, exist_ok=True)
    complete = not bad and len(models) == n
    json.dump(dict(complete_and_valid=complete and full, subset_valid=complete, models_ok=len(models), models_expected=n, problems=bad),
              open(os.path.join(d, "check.json"), "w"), indent=1)
    if not complete:
        print(f"NOT COMPLETE: {len(models)} of {n} models ready; first open items: {bad[:3]}. No comparison is computed.")
        return
    if not full:
        print(f"SUBSET OK: {n} models valid (seeds {seeds}, budgets {budgets}, {a.epochs} epochs). No comparison is computed.")
        return
    res = analyse(models, S)
    json.dump(res, open(os.path.join(d, "stats.json"), "w"), indent=1)
    md = report(res)
    open(os.path.join(d, "model_vs_selection_summary.md"), "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
