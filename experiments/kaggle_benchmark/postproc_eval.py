"""
postproc_eval.py -- minimum-area post-processing on the SAVED benchmark checkpoints (no retraining).

For every run x budget checkpoint (unet_roundXX.pth, final-epoch weights) it predicts exactly like
al_pipeline.evaluate() (pad16, fp16 autocast on CUDA, sigmoid > 0.5) and then removes predicted connected
components (8-connectivity, scipy.ndimage.label) with fewer than A pixels, for A in --areas. This is the same
operation as skimage.morphology.remove_small_objects(min_size=A).

Threshold choice WITHOUT the test set:
  * dev set = --n_dev pool images (default 500) that are unlabelled in EVERY run's final state (so no model was
    trained or validated on them), drawn with a fixed seed. The test set is never used to choose A.
  * one global A for all models and both strategies = the A with the highest mean per-image defect F1 on the dev
    set, averaged over all models (ties -> smaller A). Dev labels are used for this choice only; in a real AL
    loop they would not be free, which is stated in the write-up.
Reported: raw (A = 0) and filtered (chosen A) on the 500 test images, all / non-empty / empty GT, plus a
supplementary table of test metrics for every A (for transparency only, NOT used to pick A).

The A = 0 test metrics are cross-checked against history.json (they must match evaluate()).

Usage (Kaggle, GPU):
  python postproc_eval.py --runs /kaggle/input/.../bench_out/runs --data .../carinthia_s_full.pkl --out_dir /kaggle/working/postproc
Resumable: one JSON per model in out_dir/models/.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from dataclasses import fields

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STRUCT8 = np.ones((3, 3), dtype=bool)


def remove_small(pred: np.ndarray, area: int) -> np.ndarray:
    if area <= 0 or not pred.any():
        return pred
    lab, n = ndimage.label(pred, structure=STRUCT8)
    sizes = np.bincount(lab.ravel())
    keep = sizes >= area
    keep[0] = False
    return keep[lab]


def dev_ids(run_dirs, n_dev, seed):
    labelled, pool = set(), None
    for rd in run_dirs:
        st = json.load(open(os.path.join(rd, "state.json")))
        labelled |= set(st["train_ids"]) | set(st["val_ids"])
        pool = st["pool_ids"] if pool is None else pool
    cand = np.array(sorted(set(pool) - labelled), dtype=np.int64)
    return np.sort(np.random.default_rng(seed).choice(cand, size=min(n_dev, len(cand)), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="bench_out/runs (with unet_roundXX.pth)")
    ap.add_argument("--data", required=True, help="carinthia_s_full.pkl or folder with images_u8.npy + masks_u8.npy")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--areas", default="0,5,10,20,50,100")
    ap.add_argument("--n_dev", type=int, default=500)
    ap.add_argument("--dev_seed", type=int, default=2026)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src")); sys.path.insert(0, os.path.join(REPO, "baselines")); sys.path.insert(0, HERE)
    import torch
    import al_pipeline as alp
    import smile_core as sc
    import seg_metrics as segm
    from bench import predict_test

    areas = sorted({int(a) for a in args.areas.split(",")} | {0})
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X = np.load(meta["img_path"], mmap_mode="r"); Y = np.load(meta["msk_path"], mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dirs = sorted(d for d in glob.glob(os.path.join(args.runs, "*_rs*")) if glob.glob(os.path.join(d, "unet_round*.pth")))
    assert run_dirs, f"no checkpoints under {args.runs}"
    os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)
    dev = dev_ids(run_dirs, args.n_dev, args.dev_seed)
    test = np.asarray(json.load(open(os.path.join(run_dirs[0], "state.json")))["test_ids"], dtype=np.int64)
    assert not set(dev.tolist()) & set(test.tolist())
    json.dump(dict(dev_ids=dev.tolist(), n_dev=len(dev), dev_seed=args.dev_seed, areas=areas,
                   rule="dev = pool images unlabelled in every run's final state"),
              open(os.path.join(args.out_dir, "dev_set.json"), "w"))
    gt_test = [np.asarray(Y[i]) > 0 for i in test]
    gt_dev = [np.asarray(Y[i]) > 0 for i in dev]
    print(f"{len(run_dirs)} runs | dev {len(dev)} (empty GT {sum(not g.any() for g in gt_dev)}) | test {len(test)} "
          f"(empty GT {sum(not g.any() for g in gt_test)}) | areas {areas} | device {device}", flush=True)
    cfg_fields = {f.name for f in fields(alp.Config)}
    t0 = time.time()
    cks = [(rd, ck) for rd in run_dirs for ck in sorted(glob.glob(os.path.join(rd, "unet_round*.pth")))]
    for n, (rd, ck) in enumerate(cks, 1):
        name, r = os.path.basename(rd), int(re.search(r"round(\d+)", ck).group(1))
        out_p = os.path.join(args.out_dir, "models", f"{name}_r{r:02d}.json")
        if os.path.exists(out_p):
            continue
        cfg_d = json.load(open(os.path.join(rd, "config.json")))
        cfg = alp.Config(**{k: (tuple(v) if k == "lr_decay_epochs" else v) for k, v in cfg_d.items() if k in cfg_fields})
        model = alp.build_unet(cfg)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        hist = {h["round"]: h for h in json.load(open(os.path.join(rd, "history.json")))}
        res = dict(run=name, strategy=name.rsplit("_rs", 1)[0], seed=int(name.rsplit("_rs", 1)[1]), round=r,
                   budget=hist[r]["n_labeled"], dev={}, test={})
        for split, ids, gts in (("test", test, gt_test), ("dev", dev, gt_dev)):
            raw = predict_test(alp, model, X, ids, device, cfg.amp)
            for a in areas:
                preds = [remove_small(p, a) for p in raw]
                bd = segm.breakdown(segm.score_masks(preds, gts, ids))
                res[split][str(a)] = bd
        ref = hist[r]["test"]
        res["a0_vs_history_max_abs_diff"] = max(abs(res["test"]["0"]["all"][k] - ref[k])
                                               for k in ("defect_f1_mean", "macro_f1_mean", "precision", "recall", "iou"))
        json.dump(res, open(out_p, "w"))
        print(f"[{n}/{len(cks)}] {name} n={res['budget']}: test F1 raw {res['test']['0']['all']['defect_f1_mean']:.4f} "
              f"| check vs history {res['a0_vs_history_max_abs_diff']:.1e} | {time.time() - t0:.0f}s", flush=True)
        del model
        alp.free()
    summarize(args.out_dir, areas)


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "undef"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def summarize(out_dir, areas):
    M = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "models", "*.json")))]
    dev_score = {a: float(np.mean([m["dev"][str(a)]["all"]["defect_f1_mean"] for m in M])) for a in areas}
    A = max(areas, key=lambda a: (round(dev_score[a], 6), -a))
    rows = []
    for m in M:
        for a in areas:
            for split in ("dev", "test"):
                for sub, d in m[split][str(a)].items():
                    rows.append(dict(run=m["run"], strategy=m["strategy"], seed=m["seed"], budget=m["budget"], area=a,
                                     split=split, subset=sub, **{k: d.get(k) for k in (
                                         "n_images", "defect_f1_mean", "iou", "precision", "recall", "macro_f1_mean",
                                         "empty_gt_any_fp_rate")}))
    with open(os.path.join(out_dir, "postproc_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    idx = {(m["strategy"], m["seed"], m["budget"]): m for m in M}
    strategies = sorted({m["strategy"] for m in M}, key=lambda s: (s != "smile", s))
    seeds = sorted({m["seed"] for m in M}); budgets = sorted({m["budget"] for m in M})
    g = lambda s, k, b, a, sub, key: idx[(s, k, b)]["test"][str(a)][sub].get(key)
    L = ["# Minimum-area post-processing on the saved checkpoints (no retraining)", "",
         f"Models: {len(M)}. Max |A=0 test metrics − history.json|: {max(m['a0_vs_history_max_abs_diff'] for m in M):.2e}.", "",
         "## Threshold choice (dev set only, test never used)", "",
         "| A (px) | " + " | ".join(str(a) for a in areas) + " |", "|---|" + "---|" * len(areas),
         "| mean dev per-image F1 over all models | " + " | ".join(f"{dev_score[a]:.4f}" for a in areas) + " |", "",
         f"**Chosen A = {A} px** (highest mean dev F1; ties go to the smaller A).", "",
         f"## Test: raw (A = 0) vs filtered (A = {A}), mean ± SD over seeds", ""]
    cols = [("all", "defect_f1_mean", "F1 all"), ("non_empty_gt", "defect_f1_mean", "F1 non-empty"),
            ("all", "iou", "IoU"), ("empty_gt", "empty_gt_any_fp_rate", "empty-GT FP rate")]
    L += ["| strategy | budget | " + " | ".join(f"{c[2]} raw | {c[2]} A={A}" for c in cols) + " |",
          "|---|---|" + "---|" * (2 * len(cols))]
    for s in strategies:
        for b in budgets:
            cells = []
            for sub, key, _ in cols:
                cells += [ms([g(s, k, b, 0, sub, key) for k in seeds]), ms([g(s, k, b, A, sub, key) for k in seeds])]
            L.append(f"| {s} | {b} | " + " | ".join(cells) + " |")
    if "random" in strategies and len(strategies) > 1:
        L += ["", "## Paired SMILE − Random (same seed), per-image F1 and IoU, raw vs filtered", "",
              "| budget | Δ F1 raw (wins) | Δ F1 filtered (wins) | Δ IoU raw (wins) | Δ IoU filtered (wins) |", "|---|---|---|---|---|"]
        curve = {}
        for b in budgets:
            cells = []
            for key in ("defect_f1_mean", "iou"):
                for a in (0, A):
                    d = [g("smile", k, b, a, "all", key) - g("random", k, b, a, "all", key) for k in seeds]
                    curve.setdefault((key, a), []).append(d)
                    cells.append(f"{np.mean(d):+.4f} ± {np.std(d, ddof=1):.4f} ({sum(x > 0 for x in d)}/{len(d)})")
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        L += ["", "Curve mean (mean over budgets, then over seeds):", ""]
        for (key, a), v in curve.items():
            per_seed = np.mean(np.array(v), axis=0)
            L.append(f"- {key}, A={a}: Δ = {per_seed.mean():+.4f} ± {per_seed.std(ddof=1):.4f}, "
                     f"SMILE higher in {int((per_seed > 0).sum())}/{len(per_seed)} seeds")
    L += ["", "## Supplementary: test per-image F1 (all) for every A, mean over all models of a strategy", "",
          "Shown for transparency only. A was NOT chosen with these numbers.", "",
          "| strategy | " + " | ".join(f"A={a}" for a in areas) + " |", "|---|" + "---|" * len(areas)]
    for s in strategies:
        L.append(f"| {s} | " + " | ".join(f"{np.mean([g(s, k, b, a, 'all', 'defect_f1_mean') for k in seeds for b in budgets]):.4f}"
                                           for a in areas) + " |")
    L += ["", f"{len(seeds)} seeds: no significance claims (with 5 seeds the minimum two-sided Wilcoxon p is 0.0625)."]
    open(os.path.join(out_dir, "postproc_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
