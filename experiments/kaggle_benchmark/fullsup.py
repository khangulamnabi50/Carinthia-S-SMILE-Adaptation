"""
fullsup.py -- full-supervision upper bound for the Carinthia-S SMILE/Random curves (Kaggle T4, resumable).

Question: how good does the SAME U-Net get with ALL 4,091 pool images labelled? This is the ceiling against which
the active-learning curves are read ("x % of full supervision at 100 labels", hypothesis H4).

PROTOCOL (fixed before any result; identical to bench.py / Version 1 unless stated):
  * split      : sc.make_splits(4591, 500, 42) -> 4,091 pool / 500 test. The test set is the SAME 500 images.
  * labels     : the whole pool is revealed in ONE call of PoolState.reveal(val_frac=0.2) -> ~3,273 train /
                 ~818 val. AL runs also train on 80 % of their labels, so the ratio is unchanged. The train/val
                 partition depends on the run seed (same rng formula as bench.py, step 0).
  * model      : AtomAI U-Net (arch="atomai"), 128 px patches, 200 patches/image, fg_prob 0.5, BCE, Adam 1e-3.
  * schedule   : 24 epochs, lr x0.1 at epochs (8, 16), patience 99, FINAL-epoch weights (no best-val pick).
  * steps      : max_samples_per_epoch = 8192 -> 256 optimizer steps/epoch, 6,144 steps in total. This is the
                 SAME number of steps every V1 model with >= 41 train images got (budgets 75 and 100: ~550 s each
                 on a T4, docs/results/kaggle_benchmark_v1/long.csv). So arm "v1proto" changes ONLY how many
                 distinct images the patches come from. That is what makes it comparable with the V1 curves.
  * scoring    : primary = cols 254-255 ignored in pred + GT, min-area A = 50 (both frozen: edge_eval.md,
                 postproc_min_area.md). Also reported: full image A = 0 (raw, = evaluate()) and the other variants.

ARMS (run in this order; each arm x seed is one training):
  v1proto  original input. Same recipe as V1 -> THE number for "% of upper bound". (primary)
  clean    input columns 254-255 replaced by a mirror of columns 252-251 (images AND masks, train AND test),
           exactly edge_eval.clean_input(). This follows the edge_eval rule "new training runs should drop the
           border at the input". It is NOT used for the V1 comparison (V1 was trained with the border); it shows
           whether the ceiling itself depends on the border.
  long4x   original input, max_samples_per_epoch = 32768 (4x the optimizer steps, same 24-epoch lr shape).
           Saturation check: if long4x >> v1proto, the matched-step ceiling is compute-limited and must be
           reported as "upper bound under the V1 training budget", not as the absolute ceiling.

Output (out_root/runs/fullsup_<arm>_rs<seed>/): config.json, state.json, history.json (1 entry; "test" = evaluate()
on the arm's own input, "variants" = all scoring variants), unet_round00.pth, per_image_primary.csv.
out_root/fullsup_summary.md + fullsup_long.csv: mean +- SD over seeds, and "% of upper bound" for the V1 curves
(read from docs/results/edge_eval/edge_eval_long.csv in the repo, same primary variant).

Usage: python fullsup.py --data .../carinthia_s_full.pkl --out_root /kaggle/working/fullsup_out
Re-running continues where it stopped (a finished arm x seed is skipped). --time_limit_h stops cleanly.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import sys
import time
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ARMS = {  # name -> (input, max_samples_per_epoch)
    "v1proto": ("orig", 8192),
    "clean": ("clean", 8192),
    "long4x": ("orig", 32768),
}
PRIMARY = "ign|50"
V1_LONG = os.path.join(REPO, "docs", "results", "edge_eval", "edge_eval_long.csv")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carinthia_s_full.pkl, OR a folder with images_u8.npy + masks_u8.npy")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--arms", default="v1proto,clean,long4x")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr_decay", default="8,16")
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--areas", default="0,50", help="A = 50 is frozen from postproc_eval.py; do not tune it here")
    ap.add_argument("--time_limit_h", type=float, default=11.0)
    ap.add_argument("--arch", default="atomai", help="atomai (default) | builtin (offline smoke tests only)")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit_images", type=int, default=0, help="smoke tests only")
    ap.add_argument("--samples_scale", type=float, default=1.0, help="smoke tests only: scales max_samples_per_epoch")
    return ap.parse_args()


# ----------------------------------------------------------------------------- data
def open_cache(args, sc):
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X = np.load(meta["img_path"], mmap_mode="r")
    n = X.shape[0] if not args.limit_images else min(X.shape[0], args.limit_images)
    return dict(img_path=meta["img_path"], msk_path=meta["msk_path"], n=int(n), h=int(X.shape[1]), w=int(X.shape[2]))


def make_clean_cache(meta, cache_dir, clean_input):
    """uint8 memmaps with columns 254-255 mirrored (edge_eval.clean_input), for images AND masks. Idempotent."""
    d = os.path.join(cache_dir, "clean_border")
    ip, mp_ = os.path.join(d, "images_u8.npy"), os.path.join(d, "masks_u8.npy")
    done = os.path.join(d, "done.json")
    if os.path.exists(done):
        return dict(meta, img_path=ip, msk_path=mp_)
    os.makedirs(d, exist_ok=True)
    for src, dst in ((meta["img_path"], ip), (meta["msk_path"], mp_)):
        S = np.load(src, mmap_mode="r")
        D = np.lib.format.open_memmap(dst, mode="w+", dtype=np.uint8, shape=S.shape)
        for s in range(0, S.shape[0], 256):
            D[s:s + 256] = clean_input(np.asarray(S[s:s + 256]))
        D.flush(); del D
    Xo, Xc = np.load(meta["img_path"], mmap_mode="r"), np.load(ip, mmap_mode="r")
    assert np.array_equal(Xo[:5, :, :254], Xc[:5, :, :254]), "clean cache changed the interior"
    assert np.array_equal(Xc[:5, :, 254], Xo[:5, :, 252]) and np.array_equal(Xc[:5, :, 255], Xo[:5, :, 251])
    json.dump(dict(rule="cols 254<-252, 255<-251 (np.pad reflect), images and masks"), open(done, "w"))
    print(f"[clean] mirrored-border cache -> {d}")
    return dict(meta, img_path=ip, msk_path=mp_)


# ----------------------------------------------------------------------------- one training
def predict(alp, model, X, ids, device, amp):
    import torch
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), 16):
            b = np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids[s:s + 16]])
            x = torch.from_numpy(b)[:, None].to(device)
            xp, (h, w) = alp.pad16(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(xp)
            out.append((torch.sigmoid(logits.float())[:, 0, :h, :w] > 0.5).cpu().numpy())
    return np.concatenate(out)


def run_one(args, arm, seed, metas, device, t_start, alp, sc, segm, ee, remove_small, areas):
    import torch
    inp, msp = ARMS[arm]
    msp = max(256, int(msp * args.samples_scale))
    meta = metas[inp]
    name = f"fullsup_{arm}_rs{seed}"
    run_dir = os.path.join(args.out_root, "runs", name)
    hist_p = os.path.join(run_dir, "history.json")
    if os.path.exists(hist_p) and os.path.exists(os.path.join(run_dir, "unet_round00.pth")):
        print(f"[{name}] done -> skip")
        return "done"
    os.makedirs(run_dir, exist_ok=True)

    # time guard (rough T4 estimate: ~600 s per 6,144 steps + eval)
    est = 600 * msp / 8192 + 120
    if (time.time() - t_start) + 1.3 * est > args.time_limit_h * 3600:
        print(f"[time] stopping cleanly before {name} (needs ~{est / 60:.0f} min). Re-run with this output attached.")
        return "paused"

    cfg = alp.Config(pkl_path=args.data, cache_dir=args.cache_dir, run_dir=run_dir, n_test=args.n_test,
                     seed=args.split_seed, strategy=f"fullsup_{arm}", init_batch=0, round_batch=0, n_rounds=0,
                     arch=args.arch, max_epochs=args.epochs,
                     lr_decay_epochs=tuple(int(v) for v in args.lr_decay.split(",") if v),
                     patience=99, use_best_checkpoint=False, run_seed=seed,
                     max_samples_per_epoch=msp, num_workers=args.num_workers)
    json.dump(asdict(cfg), open(os.path.join(run_dir, "config.json"), "w"), indent=2)

    pool, test = sc.make_splits(metas["orig"]["n"], args.n_test, args.split_seed)
    state = sc.PoolState(pool, test)
    state.reveal(pool, cfg.val_frac, np.random.default_rng(args.split_seed + 7919 * 1 + 100003 * seed))
    state.check()
    assert len(state.unlabeled) == 0 and len(state.train_ids) + len(state.val_ids) == len(pool)
    print(f"\n######## {name}: train {len(state.train_ids)} / val {len(state.val_ids)} | input {inp} | "
          f"{msp} samples/epoch x {args.epochs} epochs ########", flush=True)

    model, tinfo = alp.train_unet(cfg, state, 0, meta["img_path"], meta["msk_path"], device)
    ev = alp.evaluate(model, meta["img_path"], meta["msk_path"], state.test_ids, device, cfg.infer_batch,
                      amp=cfg.amp, num_workers=cfg.num_workers)
    X = np.load(meta["img_path"], mmap_mode="r")
    Yo = np.load(metas["orig"]["msk_path"], mmap_mode="r")          # scoring always against the ORIGINAL GT
    raw = predict(alp, model, X, state.test_ids, device, cfg.amp)
    gt_full = [np.asarray(Yo[i]) > 0 for i in state.test_ids]
    gt_crop = [ee.crop(g) for g in gt_full]
    variants = {}
    for a in areas:
        rows_full = segm.score_masks([remove_small(p, a) for p in raw], gt_full, state.test_ids)
        rows_ign = segm.score_masks([remove_small(ee.crop(p), a) for p in raw], gt_crop, state.test_ids)
        variants[f"full|{a}"] = segm.breakdown(rows_full)
        variants[f"ign|{a}"] = segm.breakdown(rows_ign)
        if f"ign|{a}" == PRIMARY:
            with open(os.path.join(run_dir, "per_image_primary.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows_ign[0].keys())); w.writeheader(); w.writerows(rows_ign)
    diff = max(abs(variants["full|0"]["all"][k] - ev[k]) for k in ("defect_f1_mean", "macro_f1_mean", "precision", "recall", "iou"))
    if inp == "orig" and diff > 1e-6:
        raise RuntimeError(f"evaluate() and the numpy scorer disagree by {diff}")
    torch.save(model.state_dict(), os.path.join(run_dir, "unet_round00.pth"))
    state.history.append(dict(round=0, strategy=f"fullsup_{arm}", arm=arm, input=inp, run_seed=seed,
                              n_labeled=len(pool), n_train=len(state.train_ids), n_val=len(state.val_ids),
                              max_samples_per_epoch=msp, optimizer_steps=tinfo["epochs"] * (msp // cfg.batch_size),
                              **tinfo, test=ev, variants=variants, evaluate_vs_full0_max_abs_diff=diff))
    state.save(os.path.join(run_dir, "state.json"))
    json.dump(state.history, open(hist_p, "w"), indent=1)
    p = variants[PRIMARY]
    print(f"   {name}: primary F1 {p['all']['defect_f1_mean']:.4f} | non-empty {p['non_empty_gt']['defect_f1_mean']:.4f} | "
          f"IoU {p['all']['iou']:.4f} | raw F1 {ev['defect_f1_mean']:.4f} | train {tinfo['train_seconds']:.0f}s | "
          f"check {diff:.1e} [total {(time.time() - t_start) / 3600:.2f} h]", flush=True)
    del model
    alp.free()
    return "done"


# ----------------------------------------------------------------------------- summary
def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "undef"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def summarize(out_root):
    H = []
    for hp in sorted(glob.glob(os.path.join(out_root, "runs", "fullsup_*_rs*", "history.json"))):
        H += json.load(open(hp))
    if not H:
        print("no finished runs yet"); return
    keys = sorted(H[0]["variants"].keys())
    rows = []
    for h in H:
        for key in keys:
            for sub, d in h["variants"][key].items():
                rows.append(dict(arm=h["arm"], seed=h["run_seed"], variant=key.split("|")[0], area=int(key.split("|")[1]),
                                 subset=sub, train_seconds=h["train_seconds"], optimizer_steps=h["optimizer_steps"],
                                 **{k: d.get(k) for k in ("n_images", "defect_f1_mean", "iou", "precision", "recall",
                                                          "macro_f1_mean", "empty_gt_any_fp_rate")}))
    with open(os.path.join(out_root, "fullsup_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    arms = [a for a in ARMS if any(h["arm"] == a for h in H)]
    g = lambda a, key, sub, met: [h["variants"][key][sub].get(met) for h in H if h["arm"] == a]
    L = ["# Full-supervision upper bound (all 4,091 pool images, 80/20 train/val)", "",
         "Protocol: see the docstring of experiments/kaggle_benchmark/fullsup.py. Primary = cols 254-255 ignored, A = 50.", "",
         "## 1. Mean ± SD over seeds", "",
         "| arm | variant | seeds | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate | train s | steps |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        for key in keys:
            sd = [h for h in H if h["arm"] == a]
            L.append(f"| {a} | {key} | {len(sd)} | {ms(g(a, key, 'all', 'defect_f1_mean'))} | "
                     f"{ms(g(a, key, 'non_empty_gt', 'defect_f1_mean'))} | {ms(g(a, key, 'all', 'iou'))} | "
                     f"{ms(g(a, key, 'empty_gt', 'empty_gt_any_fp_rate'))} | {np.mean([h['train_seconds'] for h in sd]):.0f} | "
                     f"{sd[0]['optimizer_steps']} |")
    full_test = all(h["variants"][PRIMARY]["all"]["n_images"] == 500 for h in H)
    if "v1proto" in arms and os.path.exists(V1_LONG) and full_test:   # never mix a smoke test with V1 numbers
        ub_f1 = np.mean(g("v1proto", PRIMARY, "all", "defect_f1_mean"))
        ub_iou = np.mean(g("v1proto", PRIMARY, "all", "iou"))
        V = [r for r in csv.DictReader(open(V1_LONG)) if r["variant"] == "ign" and r["area"] == "50" and r["subset"] == "all"]
        L += ["", "## 2. V1 active-learning curves as % of the v1proto upper bound (primary variant, same 500 test images)", "",
              f"Upper bound (v1proto, mean over seeds): F1 {ub_f1:.4f}, pooled IoU {ub_iou:.4f}. "
              "Ratio = mean over the 5 V1 seeds / upper-bound mean. The SD is over V1 seeds only (the upper-bound "
              "SD is in table 1).", "",
              "| strategy | budget | F1 | F1 % of UB | IoU | IoU % of UB |", "|---|---|---|---|---|---|"]
        for s in ("smile", "random"):
            for b in sorted({int(r["budget"]) for r in V}):
                f1 = [float(r["defect_f1_mean"]) for r in V if r["strategy"] == s and int(r["budget"]) == b]
                io = [float(r["iou"]) for r in V if r["strategy"] == s and int(r["budget"]) == b]
                if f1:
                    L.append(f"| {s} | {b} | {ms(f1)} | {100 * np.mean(f1) / ub_f1:.1f} % | {ms(io)} | {100 * np.mean(io) / ub_iou:.1f} % |")
    L += ["", f"Seeds per arm: {sorted({h['run_seed'] for h in H})}. With 3 seeds report mean ± SD only; no significance "
              "tests. In-distribution test set only. GPU training is not bit-deterministic (cudnn.benchmark)."]
    open(os.path.join(out_root, "fullsup_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    args = parse_args()
    t_start = time.time()
    for p in (os.path.join(REPO, "src"), os.path.join(REPO, "baselines"), HERE):
        sys.path.insert(0, p)
    import torch
    import al_pipeline as alp
    import smile_core as sc
    import seg_metrics as segm
    import edge_eval as ee
    from postproc_eval import remove_small

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out_root, exist_ok=True)
    vers = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None)
    try:
        import atomai; vers["atomai"] = atomai.__version__
    except Exception as e:  # noqa: BLE001
        vers["atomai"] = f"unavailable ({type(e).__name__})"
    json.dump(vers, open(os.path.join(args.out_root, "env_versions.json"), "w"), indent=2)
    print("env:", vers)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    assert all(a in ARMS for a in arms), f"unknown arm in {arms}; choose from {list(ARMS)}"
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    areas = sorted({int(a) for a in args.areas.split(",")} | {0})
    assert 50 in areas, "the primary variant needs A = 50"
    metas = {"orig": open_cache(args, sc)}
    assert metas["orig"]["w"] == 256, f"expected 256 px wide images, got {metas['orig']['w']}"
    if any(ARMS[a][0] == "clean" for a in arms):
        metas["clean"] = make_clean_cache(metas["orig"], args.cache_dir, ee.clean_input)
    pool, test = sc.make_splits(metas["orig"]["n"], args.n_test, args.split_seed)
    if not args.limit_images:
        assert (len(pool), len(test)) == (4091, 500), (len(pool), len(test))
    print(f"data: {metas['orig']['n']} images -> pool {len(pool)} / test {len(test)} | arms {arms} | seeds {seeds}")

    status = {}
    for arm in arms:                       # arm-major: the primary arm (v1proto) finishes first
        for seed in seeds:
            st = run_one(args, arm, seed, metas, device, t_start, alp, sc, segm, ee, remove_small, areas)
            status[f"fullsup_{arm}_rs{seed}"] = st
            if st == "paused":
                break
        if "paused" in status.values():
            break
    json.dump(status, open(os.path.join(args.out_root, "last_session_status.json"), "w"), indent=2)
    summarize(args.out_root)
    print("\nstatus:", status, f"\ntotal {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
