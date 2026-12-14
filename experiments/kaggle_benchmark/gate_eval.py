"""
gate_eval.py -- stronger, label-free fixes for false positives on defect-free (empty-GT) images,
evaluated on the SAVED Version 1 checkpoints (no retraining).

Background (docs/results/empty_mask_check.md, docs/results/postproc_min_area.md): SMILE models flag most of the
24 empty-GT test images. The fixed min-area filter (A = 50 px) removes the speckle, but 12/55 SMILE models (vs 2/55
Random) still predict blobs >= 50 px on almost every empty image. This script tests three things on top of A = 50:

  1. DIAGNOSIS (descriptive only, nothing is chosen from it)
     * where the remaining false-positive pixels on empty-GT images are: a heat map per strategy and the share of
       FP pixels within BORDER px of the image edge (a padding / border artefact would show up here);
     * how confident they are: the max probability of every predicted component on the dev set, split into
       components that touch the GT (true) and components that do not (false). If false components have a
       clearly lower max probability, an image-level gate can separate them; if not, it cannot.

  2. PRIOR-SHIFT CORRECTION (label-free)
     Saerens, Latinne & Decaestecker, Neural Computation 14(1), 2002, doi:10.1162/089976602753284446.
     Hypothesis being tested: SMILE's labelled sets are more defect-heavy than the pool, so its U-Net is biased
     towards "defect". Per model:
       * pi_t = mean predicted probability on the model's OWN training images (full 256 px images). This is an
         approximation of the prior the outputs are calibrated to: the U-Net was trained on patches sampled with
         fg_prob = 0.5, so the true training prior is not a simple pixel count. Stated as a limitation.
       * pi_n = EM estimate of the defect prior on the UNLABELLED dev pool (Saerens et al. Sec. 2.3). No labels.
       * every probability is re-weighted: p' = (pi_n/pi_t) p / [(pi_n/pi_t) p + ((1-pi_n)/(1-pi_t)) (1-p)],
         then thresholded at 0.5 and filtered with A = 50.

  3. IMAGE-LEVEL GATE
     After thresholding and A = 50, an image is set to EMPTY if the max probability inside its remaining
     components is below tau. One global tau for all models and both strategies is chosen on the dev set
     (same dev set and same rule as A: highest mean dev per-image F1 over all models, ties -> smaller tau, i.e.
     the less aggressive gate). Dev labels are used for this choice only; the test set is never used to choose.
     Chosen separately for "gate" and "prior + gate".

Reported (test, 500 images): raw, A=50, prior+A50, gate+A50, prior+gate+A50 for all / non-empty / empty GT,
paired SMILE - Random deltas, number of "large-blob" models (empty-GT FP rate >= 0.8), and the diagnosis.
A gate can also delete real small defects, so the non-empty F1 must be read next to the empty-GT gain.

Usage (Kaggle, GPU):
  python gate_eval.py --runs .../bench_out/runs --data .../carinthia_s_full.pkl --out_dir /kaggle/working/gate
Resumable: one JSON (+ one small npz heat map) per model in out_dir/models/.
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
sys.path.insert(0, os.path.join(REPO, "baselines")); sys.path.insert(0, HERE)
from postproc_eval import STRUCT8, dev_ids, ms, remove_small  # noqa: E402
import seg_metrics as segm  # noqa: E402

A_FIXED = 50                     # frozen in docs/results/postproc_min_area.md (dev-chosen, never re-tuned here)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)   # 0.5 = no gate (every kept pixel already has p > 0.5)
BORDER = 8
LARGE_BLOB_RATE = 0.8
CONF_BINS = np.linspace(0.5, 1.0, 26)


# ----------------------------------------------------------------------------- core (numpy, testable without torch)
def em_prior(p: np.ndarray, pi_t: float, iters: int = 200, tol: float = 1e-7) -> float:
    """Saerens et al. 2002 EM: new prior from unlabelled posteriors p (any shape) given training prior pi_t."""
    p = np.clip(p.astype(np.float64).ravel(), 1e-7, 1 - 1e-7)
    pi_t = float(np.clip(pi_t, 1e-7, 1 - 1e-7))
    pi_n = pi_t
    for _ in range(iters):
        new = float(adjust(p, pi_t, pi_n).mean())
        if abs(new - pi_n) < tol:
            return new
        pi_n = new
    return pi_n


def adjust(p: np.ndarray, pi_t: float, pi_n: float) -> np.ndarray:
    a = (pi_n / pi_t) * p
    b = ((1 - pi_n) / (1 - pi_t)) * (1 - p)
    return a / np.maximum(a + b, 1e-12)


def masks_and_conf(P: np.ndarray, area: int, thr: float = 0.5):
    """threshold + min-area filter. Returns kept masks, per-image max probability inside them, and per image the
    component labels + per-component max probability (computed once, reused by the component-level gate)."""
    masks, conf, comps = [], [], []
    for p in P:
        m = remove_small(p > thr, area)
        if m.any():
            lab, n = ndimage.label(m, structure=STRUCT8)
            mx = np.asarray(ndimage.maximum(p, lab, index=np.arange(1, n + 1)), dtype=np.float64)
            conf.append(float(mx.max()))
        else:
            lab, mx = None, np.zeros(0)
            conf.append(0.0)
        masks.append(m); comps.append((lab, mx))
    return masks, np.asarray(conf), comps


def gate(masks, conf, tau):
    """image-level gate: the whole image is set empty if its most confident kept pixel is below tau."""
    if tau <= 0.5:
        return masks
    return [m if c >= tau else np.zeros_like(m) for m, c in zip(masks, conf)]


def comp_gate(masks, comps, tau):
    """component-level gate: drop each kept component whose max probability is below tau."""
    if tau <= 0.5:
        return masks
    out = []
    for m, (lab, mx) in zip(masks, comps):
        if lab is None:
            out.append(m); continue
        keep = np.concatenate([[False], mx >= tau])
        out.append(keep[lab])
    return out


def method_masks(P, P_adj, taus):
    """{method: list of masks}; P_adj may be None (prior correction not available).
    gate = image-level (whole image set empty), cgate = component-level (only weak components removed)."""
    out = {"raw": [p > 0.5 for p in P]}
    for pref, Q in (("", P), ("prior+", P_adj)):
        if Q is None:
            continue
        m50, c50, comps = masks_and_conf(Q, A_FIXED)
        out[pref + "A50"] = m50
        for t in taus:
            if t > 0.5:
                out[f"{pref}gate{t}+A50"] = gate(m50, c50, t)
                out[f"{pref}cgate{t}+A50"] = comp_gate(m50, comps, t)
    return out


def component_conf_hist(P, gts, area=A_FIXED):
    """histograms (over CONF_BINS) of component max-prob, split into components touching GT vs not."""
    h_true = np.zeros(len(CONF_BINS) - 1, np.int64); h_false = np.zeros_like(h_true)
    for p, g in zip(P, gts):
        m = remove_small(p > 0.5, area)
        if not m.any():
            continue
        lab, n = ndimage.label(m, structure=STRUCT8)
        mx = ndimage.maximum(p, lab, index=np.arange(1, n + 1))
        hit = ndimage.maximum(g.astype(np.uint8), lab, index=np.arange(1, n + 1)) > 0
        h_true += np.histogram(np.asarray(mx)[hit], CONF_BINS)[0]
        h_false += np.histogram(np.asarray(mx)[~hit], CONF_BINS)[0]
    return h_true, h_false


def empty_diag(masks, gts):
    """heat map and border share of predicted pixels on empty-GT images."""
    em = [m for m, g in zip(masks, gts) if not g.any()]
    if not em:
        return None, dict(n_empty=0)
    heat = np.sum([m.astype(np.uint16) for m in em], axis=0).astype(np.uint16)
    H, W = heat.shape
    border = np.zeros((H, W), bool)
    border[:BORDER] = border[-BORDER:] = True; border[:, :BORDER] = border[:, -BORDER:] = True
    tot = int(heat.sum())
    return heat, dict(n_empty=len(em), n_flagged=int(sum(m.any() for m in em)), fp_px=tot,
                      border_share=(float(heat[border].sum() / tot) if tot else None),
                      border_area_share=float(border.mean()))


def evaluate_model(P_test, P_dev, gt_test, gt_dev, test_ids, dev_ids_, pi_t):
    res = dict(pi_t=pi_t)
    if pi_t is not None:
        pi_n = em_prior(P_dev[:, ::4, ::4], pi_t)       # pixel subsample: the prior is a mean, 1/16 of the pixels is plenty
        res["pi_n"] = pi_n
        adj_t, adj_d = adjust(P_test, pi_t, pi_n), adjust(P_dev, pi_t, pi_n)
    else:
        adj_t = adj_d = None
    for split, P, Pa, gts, ids in (("test", P_test, adj_t, gt_test, test_ids), ("dev", P_dev, adj_d, gt_dev, dev_ids_)):
        res[split] = {k: segm.breakdown(segm.score_masks(v, gts, ids)) for k, v in method_masks(P, Pa, TAUS).items()}
    mt = method_masks(P_test, None, ())["A50"]
    heat, diag = empty_diag(mt, gt_test)
    res["diag_test_empty_A50"] = diag
    ht, hf = component_conf_hist(P_dev, gt_dev)
    res["dev_comp_conf_true"], res["dev_comp_conf_false"] = ht.tolist(), hf.tolist()
    return res, heat


# ----------------------------------------------------------------------------- prediction (torch)
def predict_probs(alp, model, X, ids, device, amp):
    """same forward pass as bench.predict_test / al_pipeline.evaluate(), but returns probabilities."""
    import torch
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), 16):
            b = ids[s:s + 16]
            x = torch.from_numpy(np.stack([np.asarray(X[i], np.float32) / 255.0 for i in b]))[:, None].to(device)
            xp, (h, w) = alp.pad16(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(xp)
            out.append(torch.sigmoid(logits.float())[:, 0, :h, :w].cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_dev", type=int, default=500)
    ap.add_argument("--dev_seed", type=int, default=2026)
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(REPO, "src"))
    import torch
    import al_pipeline as alp
    import smile_core as sc
    from empty_mask_check import labelled_sets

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
    ref = os.path.join(REPO, "docs", "results", "postproc", "dev_set.json")
    if os.path.exists(ref):
        assert json.load(open(ref))["dev_ids"] == dev.tolist(), "dev set differs from the one used to choose A = 50"
    json.dump(dict(dev_ids=dev.tolist(), dev_seed=args.dev_seed, A=A_FIXED, taus=list(TAUS), border=BORDER),
              open(os.path.join(args.out_dir, "settings.json"), "w"))
    gt_test = [np.asarray(Y[i]) > 0 for i in test]
    gt_dev = [np.asarray(Y[i]) > 0 for i in dev]
    print(f"{len(run_dirs)} runs | dev {len(dev)} (empty {sum(not g.any() for g in gt_dev)}) | test {len(test)} "
          f"(empty {sum(not g.any() for g in gt_test)}) | device {device}", flush=True)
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
        budget = hist[r]["n_labeled"]
        tr_ids, _ = labelled_sets(rd)[budget]
        P_test = predict_probs(alp, model, X, test, device, cfg.amp)
        P_dev = predict_probs(alp, model, X, dev, device, cfg.amp)
        pi_t = float(predict_probs(alp, model, X, np.asarray(tr_ids, np.int64), device, cfg.amp).mean())
        res, heat = evaluate_model(P_test, P_dev, gt_test, gt_dev, test, dev, pi_t)
        res.update(run=name, strategy=name.rsplit("_rs", 1)[0], seed=int(name.rsplit("_rs", 1)[1]), round=r,
                   budget=budget, train_defect_px=float(np.mean([np.asarray(Y[i]) > 0 for i in tr_ids])))
        hr = hist[r]["test"]
        res["raw_vs_history_max_abs_diff"] = max(abs(res["test"]["raw"]["all"][k] - hr[k])
                                                 for k in ("defect_f1_mean", "macro_f1_mean", "precision", "recall", "iou"))
        if heat is not None:
            np.savez_compressed(out_p.replace(".json", "_heat.npz"), heat=heat)
        json.dump(res, open(out_p, "w"))
        print(f"[{n}/{len(cks)}] {name} n={budget}: pi_t {pi_t:.4f} pi_n {res['pi_n']:.4f} | "
              f"test F1 raw {res['test']['raw']['all']['defect_f1_mean']:.4f} A50 {res['test']['A50']['all']['defect_f1_mean']:.4f} "
              f"| check {res['raw_vs_history_max_abs_diff']:.1e} | {time.time() - t0:.0f}s", flush=True)
        del model, P_test, P_dev
        alp.free()
    summarize(args.out_dir)


# ----------------------------------------------------------------------------- summary
def summarize(out_dir):
    M = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "models", "*.json")))]
    has_prior = all("prior+A50" in m["dev"] for m in M)
    dev_mean = lambda meth: float(np.mean([m["dev"][meth]["all"]["defect_f1_mean"] for m in M]))
    def name(pf, t):        # pf in {gate, cgate, prior+gate, prior+cgate}; tau 0.5 = no gate = plain A50
        return pf.rsplit("gate", 1)[0].removesuffix("c") + "A50" if t <= 0.5 else f"{pf}{t}+A50"
    pick = lambda pref: max(TAUS, key=lambda t: (round(dev_mean(name(pref, t)), 6), -t))
    prefs = ["gate", "cgate"] + (["prior+gate", "prior+cgate"] if has_prior else [])
    chosen = {pf: pick(pf) for pf in prefs}
    methods = ["raw", "A50"] + (["prior+A50"] if has_prior else []) + [name(pf, chosen[pf]) for pf in prefs]
    methods = list(dict.fromkeys(methods))
    strategies = sorted({m["strategy"] for m in M}, key=lambda s: (s != "smile", s))
    seeds = sorted({m["seed"] for m in M}); budgets = sorted({m["budget"] for m in M})
    idx = {(m["strategy"], m["seed"], m["budget"]): m for m in M}
    g = lambda s, k, b, meth, sub, key: idx[(s, k, b)]["test"][meth][sub].get(key) if (s, k, b) in idx else None

    rows = []
    for m in M:
        for split in ("dev", "test"):
            for meth, d in m[split].items():
                for sub, v in d.items():
                    rows.append(dict(run=m["run"], strategy=m["strategy"], seed=m["seed"], budget=m["budget"], method=meth,
                                     split=split, subset=sub, pi_t=m.get("pi_t"), pi_n=m.get("pi_n"),
                                     **{k: v.get(k) for k in ("n_images", "defect_f1_mean", "iou", "precision", "recall",
                                                              "empty_gt_any_fp_rate")}))
    with open(os.path.join(out_dir, "gate_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    L = ["# Label-free fixes for false positives on empty-GT images (saved V1 checkpoints, no retraining)", "",
         f"Models: {len(M)}. Max |raw test metrics − history.json|: {max(m['raw_vs_history_max_abs_diff'] for m in M):.2e}. "
         f"A = {A_FIXED} px fixed (from postproc_min_area.md).", "",
         "## Choice of tau (dev set only, test never used)", "",
         "Mean dev per-image F1 over all models. gate = image-level, cgate = component-level.", "",
         "| method \\ tau | " + " | ".join(str(t) for t in TAUS) + " |", "|---|" + "---|" * len(TAUS)]
    for pf in prefs:
        L.append(f"| {pf} | " + " | ".join(f"{dev_mean(name(pf, t)):.4f}"
                                           for t in TAUS) + " |")
    primary = max(methods[1:], key=lambda m: round(dev_mean(m), 6))
    L += ["", "**Chosen tau:** " + ", ".join(f"{pf} = {chosen[pf]}" for pf in prefs) +
          " (0.5 = no gate; ties go to the smaller tau).", "",
          f"**Primary fix (highest mean dev F1 among A50 and the chosen variants, decided before looking at test): {primary}**", ""]
    if has_prior:
        L += ["## Prior-shift estimates (Saerens EM on the unlabelled dev pool)", "",
              "| strategy | mean train defect px | mean pi_t (model, own train imgs) | mean pi_n (EM, dev pool) | min / max pi_n/pi_t |",
              "|---|---|---|---|---|"]
        for s in strategies:
            ms_ = [m for m in M if m["strategy"] == s]
            ratio = [m["pi_n"] / m["pi_t"] for m in ms_]
            L.append(f"| {s} | {np.mean([m['train_defect_px'] for m in ms_]):.4f} | {np.mean([m['pi_t'] for m in ms_]):.4f} | "
                     f"{np.mean([m['pi_n'] for m in ms_]):.4f} | {min(ratio):.2f} / {max(ratio):.2f} |")
        L += ["", "EM is only trustworthy if the outputs are roughly calibrated; a ratio far from 1 (e.g. > 3 or < 0.33) "
              "means the correction should not be interpreted.", ""]
    L += ["## Test, mean over all models of a strategy (5 seeds × budgets)", "",
          "| strategy | method | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate | large-blob models (FP rate ≥ 0.8) |",
          "|---|---|---|---|---|---|---|"]
    for s in strategies:
        for meth in methods:
            ms_ = [m for m in M if m["strategy"] == s]
            v = lambda sub, key: np.mean([m["test"][meth][sub][key] for m in ms_])
            nb = sum(m["test"][meth]["empty_gt"]["empty_gt_any_fp_rate"] >= LARGE_BLOB_RATE for m in ms_)
            L.append(f"| {s} | {meth} | {v('all', 'defect_f1_mean'):.4f} | {v('non_empty_gt', 'defect_f1_mean'):.4f} | "
                     f"{v('all', 'iou'):.4f} | {v('empty_gt', 'empty_gt_any_fp_rate'):.4f} | {nb}/{len(ms_)} |")
    if "smile" in strategies and "random" in strategies:
        L += ["", "## Paired SMILE − Random curve mean (mean over budgets per seed, then mean ± SD over seeds)", "",
              "| method | Δ per-image F1 (SMILE higher) | Δ F1 non-empty | Δ pooled IoU (SMILE higher) |", "|---|---|---|---|"]
        for meth in methods:
            cells = []
            for sub, key in (("all", "defect_f1_mean"), ("non_empty_gt", "defect_f1_mean"), ("all", "iou")):
                per_seed = np.array([np.mean([g("smile", k, b, meth, sub, key) - g("random", k, b, meth, sub, key)
                                              for b in budgets]) for k in seeds])
                cells.append(f"{per_seed.mean():+.4f} ± {per_seed.std(ddof=1):.4f} ({int((per_seed > 0).sum())}/{len(seeds)})")
            L.append(f"| {meth} | " + " | ".join(cells) + " |")
    L += ["", "## Diagnosis (A = 50, test empty-GT images; descriptive only)", "",
          f"Border band = {BORDER} px ({M[0]['diag_test_empty_A50'].get('border_area_share', 0):.3f} of the image area).", "",
          "| strategy | models flagging ≥1 empty img | mean flagged / 24 | FP px share in border band (pooled) |", "|---|---|---|---|"]
    for s in strategies:
        ds = [m["diag_test_empty_A50"] for m in M if m["strategy"] == s]
        bshare = [d["border_share"] * d["fp_px"] for d in ds if d.get("fp_px")]
        tot = sum(d.get("fp_px", 0) for d in ds)
        L.append(f"| {s} | {sum(d.get('n_flagged', 0) > 0 for d in ds)}/{len(ds)} | "
                 f"{np.mean([d.get('n_flagged', 0) for d in ds]):.1f} | {(sum(bshare) / tot) if tot else float('nan'):.3f} |")
    L += ["", "Component max-probability on the dev set (A = 50), components touching GT vs not (share per bin):", "",
          "| strategy | max-prob bin | true comps | false comps |", "|---|---|---|---|"]
    edges = [(0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001)]
    centers = (CONF_BINS[:-1] + CONF_BINS[1:]) / 2
    for s in strategies:
        ht = np.sum([m["dev_comp_conf_true"] for m in M if m["strategy"] == s], axis=0)
        hf = np.sum([m["dev_comp_conf_false"] for m in M if m["strategy"] == s], axis=0)
        for lo, hi in edges:
            sel = (centers >= lo) & (centers < hi)
            L.append(f"| {s} | [{lo}, {min(hi, 1.0)}) | {ht[sel].sum() / max(ht.sum(), 1):.3f} | {hf[sel].sum() / max(hf.sum(), 1):.3f} |")
    heat_plot(out_dir, M, strategies)
    L += ["", "Heat maps of FP pixels on the empty-GT test images: `heat_<strategy>.png`.", "",
          f"{len(seeds)} seeds: no significance claims (minimum two-sided Wilcoxon p with 5 pairs is 0.0625).",
          "pi_t is an approximation (patch sampling with fg_prob 0.5 during training); the prior correction is a test of "
          "the 'defect-heavy labelled set' hypothesis, not an exact Bayes adjustment."]
    open(os.path.join(out_dir, "gate_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def heat_plot(out_dir, M, strategies):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    for s in strategies:
        hs = [np.load(p)["heat"].astype(np.float64) for p in
              sorted(glob.glob(os.path.join(out_dir, "models", f"{s}_rs*_heat.npz")))]
        if not hs:
            continue
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(np.sum(hs, axis=0), cmap="magma")
        ax.set_title(f"{s}: FP px on empty-GT test imgs (A=50)", fontsize=8); ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.savefig(os.path.join(out_dir, f"heat_{s}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
