"""
edge_eval.py -- re-score the SAVED Version 1 checkpoints with the right-edge scan border excluded (no retraining).

Why (docs/results/edge_artefact.md):
  * The official dataset description (Kofler et al. 2024, Zenodo 10.5281/zenodo.10715190, carinthia_dataset.html,
    "Image features") says the images have a black border on the RIGHT side: 3 px wide for defect classes 1-5 and
    2 px for class 6 (no defect observed). edge_check.py measured it in our 256 px copy: column 255 is near-black
    in all 4,591 images and column 254 is a partial (anti-aliased) transition.
  * gate_eval.py showed that ~97-98 % of the post-A50 false-positive pixels on the 24 empty-GT test images lie in
    column 255.
The border is not part of the specimen, so it is treated like a "void" region in standard segmentation benchmarks
(PASCAL VOC, Cityscapes): its pixels are excluded from both prediction and ground truth before scoring.

FIXED A PRIORI (before any result of this script was seen; nothing here is tuned on test):
  * ignored region: columns 254 and 255 (the two columns whose mean grey differs from the interior, edge_check.py);
  * min-area A = 50 px, frozen from postproc_eval.py (chosen there on the seed-2026 pool dev set); it is applied
    AFTER the crop, i.e. to the prediction on columns 0..253;
  * primary row: variant "ign", A = 50. "ign" A = 0 and "full" are reported next to it.

Variants (every checkpoint, the 500 test images):
  full   original input, scored on all 256 columns (A = 0 must reproduce history.json exactly)
  ign    original input, prediction and GT cropped to columns 0..253 before scoring
  clean  input columns 254-255 replaced by a mirror of columns 252-251 (reflect), then scored like "ign".
         Diagnostic only: does the model use the border (whose width differs between defect and no-defect
         images) for its decisions ELSEWHERE in the image? If "clean" ~ "ign", the border affects only its own
         pixels and evaluation-side exclusion is enough for the existing checkpoints. Caveat: the mirrored
         columns are themselves an input the model never saw, so a difference is not proof of a shortcut.

Also: false-positive pixel LOCATION on the empty-GT test images (cols 254-255 / row 0 / rest), because the
empty images also have a darker first row (edge_check.py: row0 77.8 vs ~103).

Usage (Kaggle, GPU):
  python edge_eval.py --runs /kaggle/input/.../bench_out/runs --data .../carinthia_s_full.pkl --out_dir /kaggle/working/edge_eval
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
IGNORE_COLS = (254, 255)                 # fixed a priori, see docstring
KEEP_W = IGNORE_COLS[0]                  # score columns 0..253
VARIANTS = ("full", "ign", "clean")
PRIMARY = ("ign", 50)


# ---------------------------------------------------------------------------- pure numpy helpers (unit-testable)
def clean_input(x: np.ndarray) -> np.ndarray:
    """x (..., H, W) float: replace the last two columns by a mirror of the interior (col254 <- 252, col255 <- 251)."""
    keep = x[..., :KEEP_W]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, x.shape[-1] - KEEP_W)]
    return np.pad(keep, pad, mode="reflect")


def crop(m: np.ndarray) -> np.ndarray:
    return m[..., :KEEP_W]


def fp_location(pred_full: np.ndarray) -> dict:
    """pred (H, W) bool on an EMPTY-GT image: every predicted pixel is a FP. Count by location."""
    p = np.asarray(pred_full, bool)
    border = int(p[:, KEEP_W:].sum())
    inner = p[:, :KEEP_W]
    row0 = int(inner[0].sum())
    return dict(cols_254_255=border, row0=row0, rest=int(inner.sum()) - row0)


def score(preds, gts, ids, area, remove_small, segm):
    return segm.breakdown(segm.score_masks([remove_small(p, area) for p in preds], gts, ids))


# ---------------------------------------------------------------------------- prediction
def predict(alp, model, X, ids, device, amp, clean=False):
    import torch
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), 16):
            b = np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids[s:s + 16]])
            if clean:
                b = clean_input(b)
            x = torch.from_numpy(np.ascontiguousarray(b))[:, None].to(device)
            xp, (h, w) = alp.pad16(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(xp)
            out.append((torch.sigmoid(logits.float())[:, 0, :h, :w] > 0.5).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="bench_out/runs (with unet_roundXX.pth)")
    ap.add_argument("--data", required=True, help="carinthia_s_full.pkl or folder with images_u8.npy + masks_u8.npy")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--areas", default="0,50", help="A = 50 is frozen from postproc_eval.py; do not tune it here")
    ap.add_argument("--stop_at", type=float, default=0.0,
                    help="unix time; do not start another checkpoint after it (Kaggle 12 h limit). 0 = no limit")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src")); sys.path.insert(0, os.path.join(REPO, "baselines")); sys.path.insert(0, HERE)
    import torch
    import al_pipeline as alp
    import smile_core as sc
    import seg_metrics as segm
    from postproc_eval import remove_small

    areas = sorted({int(a) for a in args.areas.split(",")} | {0})
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X = np.load(meta["img_path"], mmap_mode="r"); Y = np.load(meta["msk_path"], mmap_mode="r")
    assert X.shape[2] == 256, f"expected 256 px wide images, got {X.shape}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dirs = sorted(d for d in glob.glob(os.path.join(args.runs, "*_rs*")) if glob.glob(os.path.join(d, "unet_round*.pth")))
    assert run_dirs, f"no checkpoints under {args.runs}"
    os.makedirs(os.path.join(args.out_dir, "models"), exist_ok=True)
    test = np.asarray(json.load(open(os.path.join(run_dirs[0], "state.json")))["test_ids"], dtype=np.int64)
    gt_full = [np.asarray(Y[i]) > 0 for i in test]
    gt_crop = [crop(g) for g in gt_full]
    n_empty_full = sum(not g.any() for g in gt_full)
    n_empty_crop = sum(not g.any() for g in gt_crop)
    gt_px_border = int(sum(g[:, KEEP_W:].sum() for g in gt_full))
    info = dict(ignore_cols=list(IGNORE_COLS), areas=areas, primary=list(PRIMARY), n_test=len(test),
                n_empty_gt_full=n_empty_full, n_empty_gt_after_crop=n_empty_crop,
                n_test_with_gt_in_border=int(sum(g[:, KEEP_W:].any() for g in gt_full)),
                gt_px_in_border=gt_px_border, gt_px_total=int(sum(g.sum() for g in gt_full)))
    json.dump(info, open(os.path.join(args.out_dir, "settings.json"), "w"), indent=2)
    print(f"{len(run_dirs)} runs | test {len(test)} | empty GT full {n_empty_full}, after crop {n_empty_crop} | "
          f"GT px in cols 254-255: {gt_px_border} of {info['gt_px_total']} | device {device}", flush=True)
    empty_idx = [k for k, g in enumerate(gt_full) if not g.any()]
    cfg_fields = {f.name for f in fields(alp.Config)}
    t0 = time.time()
    cks = [(rd, ck) for rd in run_dirs for ck in sorted(glob.glob(os.path.join(rd, "unet_round*.pth")))]
    for n, (rd, ck) in enumerate(cks, 1):
        name, r = os.path.basename(rd), int(re.search(r"round(\d+)", ck).group(1))
        out_p = os.path.join(args.out_dir, "models", f"{name}_r{r:02d}.json")
        if os.path.exists(out_p):
            continue
        if args.stop_at and time.time() > args.stop_at:
            print(f"[time] stop_at reached after {n - 1}/{len(cks)} checkpoints -> stopping; re-run to continue", flush=True)
            break
        cfg_d = json.load(open(os.path.join(rd, "config.json")))
        cfg = alp.Config(**{k: (tuple(v) if k == "lr_decay_epochs" else v) for k, v in cfg_d.items() if k in cfg_fields})
        model = alp.build_unet(cfg)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        hist = {h["round"]: h for h in json.load(open(os.path.join(rd, "history.json")))}
        res = dict(run=name, strategy=name.rsplit("_rs", 1)[0], seed=int(name.rsplit("_rs", 1)[1]), round=r,
                   budget=hist[r]["n_labeled"], test={}, fp_loc={})
        raw = predict(alp, model, X, test, device, cfg.amp)
        raw_clean = predict(alp, model, X, test, device, cfg.amp, clean=True)
        for a in areas:
            res["test"][f"full|{a}"] = score(raw, gt_full, test, a, remove_small, segm)
            res["test"][f"ign|{a}"] = score([crop(p) for p in raw], gt_crop, test, a, remove_small, segm)
            res["test"][f"clean|{a}"] = score([crop(p) for p in raw_clean], gt_crop, test, a, remove_small, segm)
            # FP location on the empty-GT images (A applied on the full image for "full", on the crop otherwise)
            for v, preds in (("full", raw), ("ign", raw), ("clean", raw_clean)):
                loc = dict(cols_254_255=0, row0=0, rest=0)
                for k in empty_idx:
                    if v == "full":
                        p = remove_small(preds[k], a)
                    else:
                        p = np.zeros_like(preds[k]); p[:, :KEEP_W] = remove_small(crop(preds[k]), a)
                    for kk, vv in fp_location(p).items():
                        loc[kk] += vv
                res["fp_loc"][f"{v}|{a}"] = loc
        ref = hist[r]["test"]
        res["full_a0_vs_history_max_abs_diff"] = max(abs(res["test"]["full|0"]["all"][k] - ref[k])
                                                    for k in ("defect_f1_mean", "macro_f1_mean", "precision", "recall", "iou"))
        json.dump(res, open(out_p + ".tmp", "w"))
        os.replace(out_p + ".tmp", out_p)
        print(f"[{n}/{len(cks)}] {name} n={res['budget']}: F1 full {res['test']['full|0']['all']['defect_f1_mean']:.4f} "
              f"| ign {res['test']['ign|0']['all']['defect_f1_mean']:.4f} | clean {res['test']['clean|0']['all']['defect_f1_mean']:.4f} "
              f"| check vs history {res['full_a0_vs_history_max_abs_diff']:.1e} | {time.time() - t0:.0f}s", flush=True)
        del model
        alp.free()
    if all(os.path.exists(os.path.join(args.out_dir, "models", f"{os.path.basename(rd)}_r{int(re.search(r'round(\d+)', ck).group(1)):02d}.json"))
           for rd, ck in cks):
        summarize(args.out_dir, areas)
    else:
        print("not all checkpoints scored yet -> summary skipped (re-run to finish)")


# ---------------------------------------------------------------------------- summary
def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "undef"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def summarize(out_dir, areas):
    M = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "models", "*.json")))]
    info = json.load(open(os.path.join(out_dir, "settings.json")))
    keys = [f"{v}|{a}" for v in VARIANTS for a in areas]
    rows = []
    for m in M:
        for key in keys:
            for sub, d in m["test"][key].items():
                rows.append(dict(run=m["run"], strategy=m["strategy"], seed=m["seed"], budget=m["budget"],
                                 variant=key.split("|")[0], area=int(key.split("|")[1]), subset=sub,
                                 **{k: d.get(k) for k in ("n_images", "defect_f1_mean", "iou", "precision", "recall",
                                                          "macro_f1_mean", "empty_gt_any_fp_rate")}))
    with open(os.path.join(out_dir, "edge_eval_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    idx = {(m["strategy"], m["seed"], m["budget"]): m for m in M}
    strategies = sorted({m["strategy"] for m in M}, key=lambda s: (s != "smile", s))
    seeds = sorted({m["seed"] for m in M}); budgets = sorted({m["budget"] for m in M})
    g = lambda s, k, b, key, sub, met: idx[(s, k, b)]["test"][key][sub].get(met) if (s, k, b) in idx else None
    # paired tables only over seeds where SMILE and Random both have every budget (a session may hold other arms)
    pseeds = [k for k in seeds if all((s, k, b) in idx for s in ("smile", "random") for b in budgets)]
    label = lambda key: {"full": "full image", "ign": "cols 254-255 ignored", "clean": "border mirrored + ignored"}[
        key.split("|")[0]] + f", A={key.split('|')[1]}"
    L = ["# Re-scoring the saved checkpoints with the right-edge border excluded (no retraining)", "",
         f"Models: {len(M)}. Max |full, A=0 − history.json|: {max(m['full_a0_vs_history_max_abs_diff'] for m in M):.2e}.",
         f"Ignored columns (fixed a priori): {info['ignore_cols']}. Primary: {info['primary']}. A = 50 frozen from postproc_eval.",
         f"Test GT: {info['n_test_with_gt_in_border']}/{info['n_test']} images have defect px in cols 254-255 "
         f"({info['gt_px_in_border']} of {info['gt_px_total']} defect px); empty-GT images {info['n_empty_gt_full']} "
         f"(full) -> {info['n_empty_gt_after_crop']} (after crop).", "",
         "## 1. Mean over all models of a strategy", "",
         "| strategy | variant | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate | large-blob models (FP rate ≥ 0.8) |",
         "|---|---|---|---|---|---|---|"]
    for s in strategies:
        for key in keys:
            ms_ = [m for m in M if m["strategy"] == s]
            mean = lambda sub, met: np.mean([x for x in (m["test"][key][sub].get(met) for m in ms_) if x is not None])
            blob = sum((m["test"][key]["empty_gt"].get("empty_gt_any_fp_rate") or 0) >= 0.8 for m in ms_)
            L.append(f"| {s} | {label(key)} | {mean('all', 'defect_f1_mean'):.4f} | {mean('non_empty_gt', 'defect_f1_mean'):.4f} | "
                     f"{mean('all', 'iou'):.4f} | {mean('empty_gt', 'empty_gt_any_fp_rate'):.4f} | {blob}/{len(ms_)} |")
    if pseeds:
        L += ["", "## 2. Paired SMILE − Random (same seed), curve mean (mean over budgets, then mean ± SD over seeds)", "",
              "| variant | Δ per-image F1 (SMILE higher) | ... part from empty-GT imgs | ... part from non-empty imgs | Δ pooled IoU (SMILE higher) |",
              "|---|---|---|---|---|"]
        for key in keys:
            cell = []
            for sub, met in (("all", "defect_f1_mean"), ("empty_gt", "defect_f1_mean"), ("non_empty_gt", "defect_f1_mean"), ("all", "iou")):
                per_seed = []
                for k in pseeds:
                    d = []
                    for b in budgets:
                        a_, r_ = idx[("smile", k, b)]["test"][key][sub], idx[("random", k, b)]["test"][key][sub]
                        x = a_.get(met) - r_.get(met)
                        if sub != "all":                       # contribution to the all-image mean
                            x *= a_["n_images"] / idx[("smile", k, b)]["test"][key]["all"]["n_images"]
                        d.append(x)
                    per_seed.append(np.mean(d))
                per_seed = np.array(per_seed)
                if sub == "all":
                    cell.append(f"{per_seed.mean():+.4f} ± {per_seed.std(ddof=1):.4f} ({int((per_seed > 0).sum())}/{len(per_seed)})")
                else:
                    cell.append(f"{per_seed.mean():+.4f}")
            L.append(f"| {label(key)} | " + " | ".join(cell) + " |")
        L += ["", "## 3. Per budget, paired Δ (SMILE − Random), mean ± SD over seeds (wins)", ""]
        show = [k for k in ("full|50", "ign|0", "ign|50", "clean|50") if k in keys]
        L += ["| budget | " + " | ".join(f"Δ F1 {label(k)}" for k in show) + " | " + " | ".join(f"Δ IoU {label(k)}" for k in show) + " |",
              "|---|" + "---|" * (2 * len(show))]
        for b in budgets:
            cells = []
            for met in ("defect_f1_mean", "iou"):
                for key in show:
                    d = [g("smile", k, b, key, "all", met) - g("random", k, b, key, "all", met) for k in pseeds]
                    cells.append(f"{np.mean(d):+.4f} ± {np.std(d, ddof=1):.4f} ({sum(x > 0 for x in d)}/{len(d)})")
            L.append(f"| {b} | " + " | ".join(cells) + " |")
    pk = f"{PRIMARY[0]}|{PRIMARY[1]}"
    if pk in keys:
        L += ["", f"## 4. Primary variant ({label(pk)}), per budget, mean ± SD over seeds", "",
              "| strategy | budget | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate |", "|---|---|---|---|---|---|"]
        for s in strategies:
            for b in budgets:
                L.append(f"| {s} | {b} | " + " | ".join(ms([g(s, k, b, pk, sub, met) for k in seeds]) for sub, met in (
                    ("all", "defect_f1_mean"), ("non_empty_gt", "defect_f1_mean"), ("all", "iou"),
                    ("empty_gt", "empty_gt_any_fp_rate"))) + " |")
    L += ["", f"## 5. False-positive pixels on the {info['n_empty_gt_full']} empty-GT test images, summed over all models", "",
          "| strategy | variant | cols 254-255 | row 0 | rest | models with any FP |", "|---|---|---|---|---|---|"]
    for s in strategies:
        for key in keys:
            ms_ = [m for m in M if m["strategy"] == s]
            loc = {k: sum(m["fp_loc"][key][k] for m in ms_) for k in ("cols_254_255", "row0", "rest")}
            anyfp = sum(sum(m["fp_loc"][key].values()) > 0 for m in ms_)
            L.append(f"| {s} | {label(key)} | {loc['cols_254_255']} | {loc['row0']} | {loc['rest']} | {anyfp}/{len(ms_)} |")
    L += ["", f"{len(seeds)} seeds: no significance claims (with 5 seeds the minimum two-sided Wilcoxon p is 0.0625). "
              "In-distribution test set only."]
    open(os.path.join(out_dir, "edge_eval_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
