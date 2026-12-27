"""
bench.py -- Phase 2 / Step 2: Navaratna-style SMILE vs Random benchmark on Carinthia-S (Kaggle T4, resumable).

What is fixed (same as study_v1 unless stated):
  * split      : make_splits(4591, 500, 42) -> 4,091 pool / 500 test (identical for every run)
  * model      : AtomAI U-Net (arch="atomai", no silent fallback), 128 px patches, 200 patches/image
  * training   : 24 epochs, lr 1e-3 x0.1 at epochs (8, 16), patience 99, FINAL-epoch weights (no best-val)
  * metrics    : al_pipeline.evaluate() (stored as history[i]["test"], same format as study_v1)
                 + seg_metrics.breakdown() all / non-empty GT / empty GT (history[i]["breakdown"])
                 + one per-image CSV per evaluated budget
What is new (disclosed choices, NOT from the paper):
  * features   : frozen ImageNet ResNet18 (torchvision IMAGENET1K_V1), global-avg-pool 512-d, computed ONCE
                 for all images. The paper does not name its SMILE feature extractor. This also removes the
                 Phase-1 cold start (untrained net.bn features at round 0).
  * schedule   : labels are acquired in steps of STEP (=4, as the paper's k=4) from the remaining pool. The
                 U-Net is trained + evaluated only at the budgets in --budgets. Because the features are
                 frozen, selection never looks at the U-Net, so this gives exactly the same selections as
                 retraining after every step, at a fraction of the cost. The step that reaches a budget
                 that is not a multiple of STEP is smaller (e.g. 28 -> 30 takes 2).

Resumable: every selection step and every evaluated budget is written to disk (state.json, history.json,
unet_roundXX.pth). Re-running the same command continues where it stopped. Budgets can be extended later
(e.g. add 150) and old runs just continue. Before each training the script checks --time_limit_h and stops
cleanly so Kaggle can save the output.

Output layout (out_root):
  features/resnet18_imagenet.npy (+ .json)      row i <-> absolute image id i
  runs/<strategy>_rs<seed>/config.json          al_pipeline.Config (model_breakdown.py can rebuild the net)
                          bench_config.json     budgets / step / feature info
                          state.json            PoolState (labeled / unlabeled / test ids + history)
                          history.json          one entry per evaluated budget
                          unet_roundXX.pth      final-epoch weights at budget index XX
                          per_image_roundXX.csv tp/fp/fn/tn, defect_f1, gt_empty, ... for the 500 test images
                          selection_stepXXX.npz ids chosen at each acquisition step (+ t-SNE for SMILE)
  env_versions.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import faulthandler
import multiprocessing as mp
import json
import os
import platform
import sys
import time
from dataclasses import asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_dir", default=os.path.join(REPO, "src"), help="folder with smile_core.py + al_pipeline.py")
    ap.add_argument("--data", required=True,
                    help="carinthia_s_full.pkl, OR a folder that holds images_u8.npy + masks_u8.npy")
    ap.add_argument("--img_key", default="images")
    ap.add_argument("--mask_key", default="masks")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--strategies", default="smile,random",
                    help="comma list from smile,random,kcenter,typiclust + v2 arms smile6x4,smilehyb,smilelocal "
                         "+ size-aware protocol arms sizesmile,sizequota,entropy")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--budgets", default="4,8,12,16,20,24,30,40,50,75,100")
    ap.add_argument("--step", type=int, default=4, help="labels acquired per selection step")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr_decay", default="8,16")
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--split_csv", default="",
                    help="frozen split file with columns id,split (pool|test), e.g. docs/results/newsplit/split_g1.csv. "
                         "Replaces make_splits; --n_test must match. --split_seed still seeds selection / val split")
    ap.add_argument("--proxy_csv", default="",
                    help="frozen size estimates (docs/results/sizeaware/size_proxy.csv); needed by sizesmile / sizequota")
    ap.add_argument("--time_limit_h", type=float, default=11.0, help="stop before starting work that would pass this")
    ap.add_argument("--feature_weights", default="imagenet", choices=["imagenet", "none"],
                    help="'none' = random-init ResNet18, ONLY for offline smoke tests")
    ap.add_argument("--arch", default="atomai", help="atomai (default, no fallback) | builtin (offline tests only)")
    ap.add_argument("--max_samples_per_epoch", type=int, default=8192)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--select_timeout_min", type=float, default=20.0,
                    help="kill + report a selection step that takes longer than this")
    ap.add_argument("--watchdog_min", type=float, default=15.0,
                    help="print all thread stacks if nothing is printed for this long (diagnosis only)")
    ap.add_argument("--limit_images", type=int, default=0, help="smoke tests only: use the first N images")
    ap.add_argument("--deadline", type=float, default=0.0,
                    help="unix time: do not start a training that would end after it (0 = only --time_limit_h)")
    ap.add_argument("--tag", default="", help="suffix for env_versions / last_session_status (parallel workers)")
    ap.add_argument("--features_only", action="store_true",
                    help="compute/load the features the strategies need, then exit (run before parallel workers)")
    return ap.parse_args()


V2_SMILE_ARMS = ("smile6x4", "smilehyb", "smilelocal")     # v2_arms.py; docs/results/v2_protocol.md
SIZE_ARMS = ("sizesmile", "sizequota")                     # sizeaware.py; docs/results/sizeaware_protocol.md


# ----------------------------------------------------------------------------- data
def prepare_cache(args, smile_core):
    """Returns meta dict with img_path / msk_path / n / h / w."""
    if os.path.isdir(args.data):
        ip, mp = os.path.join(args.data, "images_u8.npy"), os.path.join(args.data, "masks_u8.npy")
        if not (os.path.exists(ip) and os.path.exists(mp)):
            raise FileNotFoundError(f"{args.data} has no images_u8.npy + masks_u8.npy")
        X = np.load(ip, mmap_mode="r")
        meta = dict(n=int(X.shape[0]), h=int(X.shape[1]), w=int(X.shape[2]), img_path=ip, msk_path=mp)
    else:
        meta = smile_core.build_cache(args.data, args.cache_dir, args.img_key, args.mask_key)
    if args.limit_images:
        meta = dict(meta, n=min(meta["n"], args.limit_images))
    return meta


def get_splits(args, sc, n):
    """(pool_ids, test_ids): make_splits as in V1, or the frozen --split_csv file."""
    if not args.split_csv:
        return sc.make_splits(n, args.n_test, args.split_seed)
    with open(args.split_csv, newline="") as fh:
        rows = [(int(r["id"]), r["split"]) for r in csv.DictReader(fh)]
    if sorted(i for i, _ in rows) != list(range(n)) or {s for _, s in rows} != {"pool", "test"}:
        raise ValueError(f"{args.split_csv}: needs every id 0..{n - 1} exactly once, split = pool | test")
    pool, test = (np.array(sorted(i for i, s in rows if s == w), dtype=np.int64) for w in ("pool", "test"))
    if len(test) != args.n_test:
        raise ValueError(f"{args.split_csv} has {len(test)} test images but --n_test is {args.n_test}")
    return pool, test


# ----------------------------------------------------------------------------- features
def resnet18_features(meta, out_root, weights: str, device, batch: int = 64, pool: str = "avg") -> np.ndarray:
    """pool="avg": V1 features (torchvision default global average pool). pool="max": v2 SMILE-Local, the same
    network and preprocessing with avgpool replaced by AdaptiveMaxPool2d(1) (max over the 7x7 layer4 map)."""
    import torch
    import torch.nn.functional as F
    import torchvision

    os.makedirs(os.path.join(out_root, "features"), exist_ok=True)
    tag = "resnet18_imagenet" if weights == "imagenet" else "resnet18_RANDOMINIT_test_only"
    if pool == "max":
        tag += "_maxpool"
    fp, jp = (os.path.join(out_root, "features", tag + s) for s in (".npy", ".json"))
    if os.path.exists(fp) and os.path.exists(jp):
        f = np.load(fp)
        if f.shape[0] >= meta["n"]:
            print(f"[features] loaded {fp} {f.shape}")
            return f[:meta["n"]]
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if weights == "imagenet" else None
    if w is None:
        torch.manual_seed(0)
    net = torchvision.models.resnet18(weights=w)
    net.fc = torch.nn.Identity()
    if pool == "max":
        net.avgpool = torch.nn.AdaptiveMaxPool2d(1)
    net.eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    X = np.load(meta["img_path"], mmap_mode="r")

    def embed(ids):
        x = torch.from_numpy(np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids]))[:, None].to(device)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        x = (x.repeat(1, 3, 1, 1) - mean) / std
        with torch.no_grad():
            return net(x).float().cpu().numpy()            # fp32: batch-independent features

    t0 = time.time()
    n = meta["n"]
    feats = np.empty((n, 512), dtype=np.float32)
    for s in range(0, n, batch):
        ids = np.arange(s, min(s + batch, n))
        feats[ids] = embed(ids)
    pos = np.random.default_rng(0).choice(n, size=min(3, n), replace=False)   # alignment check, one at a time
    ref = np.concatenate([embed([int(p)]) for p in pos])
    if not np.allclose(ref, feats[pos], rtol=1e-3, atol=1e-4):
        raise RuntimeError("ResNet18 feature rows are not aligned with image ids (or are batch-dependent)")
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite ResNet18 features")
    np.save(fp, feats)
    json.dump(dict(model="torchvision resnet18", weights=str(w) if w else "random-init (TEST ONLY)",
                   torchvision=torchvision.__version__, input="gray uint8/255 -> bilinear 224x224 (antialias) "
                   "-> repeat 3ch -> ImageNet mean/std", output=("global avg pool" if pool == "avg" else "global MAX pool over the 7x7 layer4 map")
                   + ", 512-d (fc removed)",
                   n=n, seconds=round(time.time() - t0, 1)), open(jp, "w"), indent=2)
    print(f"[features] {tag}: {feats.shape} in {time.time() - t0:.0f}s -> {fp}")
    del net
    return feats


# ----------------------------------------------------------------------------- schedule
def make_schedule(budgets, step):
    """List of (n_labeled_before, batch_size). Steps of `step`, the last step before a budget may be smaller."""
    sched, cur = [], 0
    for b in budgets:
        while cur < b:
            k = min(step, b - cur)
            sched.append((cur, k))
            cur += k
    return sched


# ----------------------------------------------------------------------------- selection (isolated process)
def _select_in_child(code_dir, strategy, feats, k, seed, n_items, kw):
    """Runs in a SPAWNED process that never imports torch: sklearn's OpenMP (t-SNE, KMeans) cannot
    interact with torch/CUDA thread pools or forked DataLoader workers of the training process."""
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    if strategy in V2_SMILE_ARMS:                # v2 protocol arms (v2_arms.py, next to this file)
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import v2_arms
        kw = dict(kw)
        n_random = kw.pop("n_random", 0)
        local, info = v2_arms.select(strategy, feats, k, seed, kw, n_random=n_random)
        keep = {kk: info[kk] for kk in ("embedding", "labels", "quota", "n_clusters", "n_random", "random_local")
                if kk in info}
        return np.asarray(local), keep
    if strategy in SIZE_ARMS:                    # size-aware protocol arms (sizeaware.py, next to this file)
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import sizeaware
        return sizeaware.select(strategy, feats, k, seed, **kw)
    if strategy == "typiclust":                  # optional literature baseline (typiclust.py, next to this file)
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import typiclust
        local, info = typiclust.select(feats, kw["labeled_feats"], k, seed=seed)
    else:
        import smile_core as sc
        local, info = sc.select_batch(strategy, feats, k, seed=seed, n_items=n_items, **kw)
    keep = {kk: info[kk] for kk in ("embedding", "labels", "quota", "n_clusters") if kk in info}
    return np.asarray(local), keep


class Selector:
    def __init__(self, code_dir, timeout_s):
        self.code_dir, self.timeout_s, self.ex = code_dir, timeout_s, None

    def __call__(self, *a):
        if self.ex is None:
            self.ex = cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        fut = self.ex.submit(_select_in_child, self.code_dir, *a)
        try:
            return fut.result(timeout=self.timeout_s)
        except cf.TimeoutError:
            for p in list(getattr(self.ex, "_processes", {}).values()):
                p.kill()
            self.ex.shutdown(wait=False, cancel_futures=True)
            self.ex = None
            raise RuntimeError(f"selection step took > {self.timeout_s / 60:.0f} min and was killed. "
                               "Everything up to the previous step is saved; send the log in the thread.")

    def close(self):
        if self.ex is not None:
            self.ex.shutdown(wait=True)


def beat(args):
    """Reset the hang watchdog (called at every progress line)."""
    if args.watchdog_min > 0:
        faulthandler.dump_traceback_later(args.watchdog_min * 60, repeat=True, file=sys.stdout)


# ----------------------------------------------------------------------------- one run
def predict_test(alp, model, X, test, device, amp):
    import torch
    model.eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(test), 16):
            ids = test[s:s + 16]
            x = torch.from_numpy(np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids]))[:, None].to(device)
            xp, (h, w) = alp.pad16(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
                logits = model(xp)
            out.append((torch.sigmoid(logits.float())[:, 0, :h, :w] > 0.5).cpu().numpy())
    return np.concatenate(out)


def entropy_rank(args, cfg, run_dir, prev_round, X, pool, device, alp):
    """{image id: entropy score} of the checkpoint of round `prev_round` for every pool image (saved for the record)."""
    import torch
    import sizeaware
    model = alp.build_unet(cfg)
    model.load_state_dict(torch.load(os.path.join(run_dir, f"unet_round{prev_round:02d}.pth"), map_location="cpu"))
    t0 = time.time()
    s = sizeaware.entropy_scores(alp, model, X, pool, device, cfg.amp)
    np.savez_compressed(os.path.join(run_dir, f"entropy_after_round{prev_round:02d}.npz"), ids=pool, scores=s)
    print(f"   entropy of {len(pool)} pool images from round {prev_round} model ({time.time() - t0:.0f}s)", flush=True)
    del model
    alp.free()
    return dict(zip((int(i) for i in pool), s.tolist()))


def run_one(args, strategy, run_seed, budgets, feats, meta, device, t_start, alp, sc, segm, select, feats_max=None):
    import torch
    if strategy == "smilelocal":
        assert feats_max is not None, "smilelocal needs the max-pool features"
        feats = feats_max
    run_dir = os.path.join(args.out_root, "runs", f"{strategy}_rs{run_seed}")
    os.makedirs(run_dir, exist_ok=True)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    cfg = alp.Config(pkl_path=args.data, cache_dir=args.cache_dir, run_dir=run_dir, n_test=args.n_test,
                     seed=args.split_seed, strategy=strategy, init_batch=args.step, round_batch=args.step,
                     n_rounds=len(budgets) - 1, arch=args.arch, max_epochs=args.epochs,
                     lr_decay_epochs=tuple(int(v) for v in args.lr_decay.split(",") if v),
                     patience=99, use_best_checkpoint=False, run_seed=run_seed,
                     max_samples_per_epoch=args.max_samples_per_epoch, num_workers=args.num_workers)
    json.dump(asdict(cfg), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    json.dump(dict(budgets=budgets, step=args.step, features="frozen ImageNet ResNet18 512-d (see features/*.json)"
                   if args.feature_weights == "imagenet" else "RANDOM-INIT ResNet18 (smoke test only)",
                   selection="steps of `step` from the remaining pool; train+eval only at budgets",
                   **({"split_csv": os.path.basename(args.split_csv)} if args.split_csv else {}),
                   smile=dict(n_clusters="silhouette (2..10)", tsne_perplexity=cfg.tsne_perplexity, pca_dim=cfg.pca_dim),
                   **({"typiclust": "typiclust.py (Hacohen et al. ICML 2022 port; same frozen ResNet18 features)"}
                      if strategy == "typiclust" else {}),
                   **({"v2_arm": {"smile6x4": "SMILE with fixed n_clusters=6 (authors' SMILE.py), k=4 per step",
                                  "smilehyb": "per step r=floor((n0+k)/4)-floor(n0/4) uniform random + k-r SMILE",
                                  "smilelocal": "SMILE on max-pooled ResNet18 layer4 features "
                                                "(features/resnet18_imagenet_maxpool.*)"}[strategy],
                       "protocol": "docs/results/v2_protocol.md"} if strategy in V2_SMILE_ARMS else {}),
                   **({"sizeaware_arm": strategy, "protocol": "docs/results/sizeaware_protocol.md"}
                      if strategy in SIZE_ARMS + ("entropy",) else {})),
              open(os.path.join(run_dir, "bench_config.json"), "w"), indent=2)

    state_p = os.path.join(run_dir, "state.json")
    pool, test = get_splits(args, sc, meta["n"])
    if os.path.exists(state_p):
        state = sc.PoolState.load(state_p)
        assert np.array_equal(state.test_ids, test), "saved run has a different test split"
    else:
        state = sc.PoolState(pool, test)
    done = {h["n_labeled"] for h in state.history}
    if all(b in done for b in budgets):
        print(f"[{strategy}_rs{run_seed}] complete ({len(state.history)} budgets) -> skip")
        return "done"
    print(f"\n######## {strategy}_rs{run_seed}: {len(state.history)} budgets done, {state.n_labeled} labeled ########")

    X = np.load(meta["img_path"], mmap_mode="r")
    Y = np.load(meta["msk_path"], mmap_mode="r")
    bins = None
    if strategy in SIZE_ARMS:
        import sizeaware
        bins = sizeaware.load_bins(args.proxy_csv, meta["n"])
    ent_scores = None                                          # entropy arm: image id -> score of the last model
    sched = make_schedule(budgets, args.step)
    sel_seed_base = args.split_seed * 1000 + 100003 * run_seed
    for bi, b in enumerate(budgets):
        if b in done:
            continue
        if state.n_labeled > b:
            raise RuntimeError(f"run has {state.n_labeled} labels but budget {b} was never evaluated "
                               "(budgets list changed in the middle?)")
        # ---------------- acquisition steps up to budget b (cheap; frozen features)
        while state.n_labeled < b:
            si = [i for i, (n0, _) in enumerate(sched) if n0 == state.n_labeled]
            assert len(si) == 1, f"n_labeled={state.n_labeled} is not on the schedule"
            si = si[0]
            k = sched[si][1]
            ids = state.unlabeled.copy()                       # feature row i <-> ids[i]
            t0 = time.time()
            kw = dict(n_clusters=None, max_clusters=cfg.smile_max_clusters, perplexity=cfg.tsne_perplexity,
                      pca_dim=cfg.pca_dim) if strategy in ("smile",) + V2_SMILE_ARMS else {}
            if strategy == "smilehyb":
                import v2_arms
                kw["n_random"] = v2_arms.hybrid_n_random(state.n_labeled, k)
            if strategy == "kcenter":                          # labelled images = first centres of k-center greedy
                kw = dict(labeled_features=feats[np.asarray(state.train_ids + state.val_ids, dtype=np.int64)])
            if strategy == "typiclust":
                kw = dict(labeled_feats=feats[np.asarray(state.train_ids + state.val_ids, dtype=np.int64)])
            if strategy in SIZE_ARMS:
                kw = dict(bins_unlabeled=bins[ids], bins_labeled=bins[np.asarray(state.train_ids + state.val_ids, dtype=np.int64)],
                          smile_kw=dict(n_clusters=None, max_clusters=cfg.smile_max_clusters,
                                        perplexity=cfg.tsne_perplexity, pca_dim=cfg.pca_dim))
            print(f"   step {si:02d}: selecting {k} of {len(ids)} ({strategy}) ...", flush=True)
            beat(args)
            if strategy == "entropy" and bi > 0:       # the model trained at the previous budget ranks the pool; the
                if ent_scores is None:                 # ranking is used until the next budget (labels still in steps)
                    ent_scores = entropy_rank(args, cfg, run_dir, bi - 1, X, pool, device, alp)
                import sizeaware
                local, info = sizeaware.top_k_by_score([ent_scores[int(i)] for i in ids], k), {}
            else:                                      # entropy at the first budget = the same draw as Random
                local, info = select("random" if strategy == "entropy" else strategy,
                                     feats[ids] if strategy not in ("random", "entropy") else None, k,
                                     sel_seed_base + si, len(ids), kw)
            new_abs = ids[local]
            assert len(np.unique(new_abs)) == len(new_abs) == k and np.isin(new_abs, state.unlabeled).all()
            np.savez_compressed(os.path.join(run_dir, f"selection_step{si:03d}.npz"), selected_abs=new_abs,
                                selected_local=local, n_unlabeled=len(ids),
                                embedding=info.get("embedding", np.empty((0, 2))).astype(np.float32),
                                labels=info.get("labels", np.empty(0)),
                                **({"n_random": info["n_random"], "random_local": info["random_local"]}
                                   if "n_random" in info else {}),
                                **({"size_quota": info["size_quota"]} if "size_quota" in info else {}))
            state.reveal(new_abs, cfg.val_frac, np.random.default_rng(args.split_seed + 7919 * (si + 1) + 100003 * run_seed))
            state.save(state_p)
            extra = f" k={info['n_clusters']} quota={info['quota'].tolist()}" if "n_clusters" in info else ""
            if "n_random" in info:
                extra += f" random={info['n_random']}"
            if "size_quota" in info:
                extra += f" size_quota={info['size_quota'].tolist()}"
            print(f"   step {si:02d}: +{k} -> {state.n_labeled} labeled ({time.time() - t0:.1f}s){extra}", flush=True)

        # ---------------- time guard (before the expensive part)
        last = [h.get("train_seconds", 0) for h in state.history]
        est = 1.3 * (last[-1] if last else 600) + 60
        elapsed = time.time() - t_start
        if elapsed + est > args.time_limit_h * 3600 or (args.deadline and time.time() + est > args.deadline):
            print(f"[time] {elapsed / 3600:.2f} h used, next training needs ~{est / 60:.0f} min -> stopping cleanly. "
                  "Re-run (with this output as input) to continue.")
            return "paused"

        # ---------------- train + evaluate at budget b
        beat(args)
        print(f"=== {strategy}_rs{run_seed}  budget {b}  (train {len(state.train_ids)} / val {len(state.val_ids)}) ===")
        model, tinfo = alp.train_unet(cfg, state, bi, meta["img_path"], meta["msk_path"], device)
        ev = alp.evaluate(model, meta["img_path"], meta["msk_path"], state.test_ids, device, cfg.infer_batch,
                          amp=cfg.amp, num_workers=cfg.num_workers)
        preds = predict_test(alp, model, X, state.test_ids, device, cfg.amp)
        rows = segm.score_masks(preds, (np.asarray(Y[i]) > 0 for i in state.test_ids), state.test_ids)
        bd = segm.breakdown(rows)
        diff = max(abs(bd["all"][kk] - ev[kk]) for kk in ("defect_f1_mean", "macro_f1_mean", "precision", "recall", "iou"))
        with open(os.path.join(run_dir, f"per_image_round{bi:02d}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        ck_p = os.path.join(run_dir, f"unet_round{bi:02d}.pth")      # atomic: a killed save never leaves a partial file
        torch.save(model.state_dict(), ck_p + ".tmp")
        os.replace(ck_p + ".tmp", ck_p)
        state.history.append(dict(round=bi, strategy=strategy, run_seed=run_seed, n_labeled=state.n_labeled,
                                  n_train=len(state.train_ids), n_val=len(state.val_ids), **tinfo, test=ev,
                                  breakdown=bd, evaluate_vs_breakdown_max_abs_diff=diff))
        state.check()
        state.save(state_p)
        hp = os.path.join(run_dir, "history.json")
        json.dump(state.history, open(hp + ".tmp", "w"), indent=1)
        os.replace(hp + ".tmp", hp)
        ne, em = bd["non_empty_gt"], bd["empty_gt"]
        print(f"   TEST n={b}: defect-F1 {ev['defect_f1_mean']:.4f} | IoU {ev['iou']:.4f} | macroF1 {ev['macro_f1_mean']:.4f}"
              f" | non-empty F1 {ne['defect_f1_mean']:.4f} | empty-GT FP-rate {em.get('empty_gt_any_fp_rate')}"
              f" | train {tinfo['train_seconds']:.0f}s | check {diff:.1e}  [total {(time.time() - t_start) / 3600:.2f} h]",
              flush=True)
        beat(args)
        ent_scores = None
        del model
        alp.free()
    return "done"


def main():
    args = parse_args()
    t_start = time.time()
    sys.path.insert(0, args.code_dir)
    sys.path.insert(0, os.path.join(REPO, "baselines"))
    import torch
    import al_pipeline as alp
    import smile_core as sc
    import seg_metrics as segm

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out_root, exist_ok=True)
    vers = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None)
    for m in ("sklearn", "scipy", "torchvision", "atomai"):
        try:
            vers[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            vers[m] = f"unavailable ({type(e).__name__})"
    json.dump(vers, open(os.path.join(args.out_root, f"env_versions{args.tag}.json"), "w"), indent=2)
    print("env:", vers)

    meta = prepare_cache(args, sc)
    pool, test = get_splits(args, sc, meta["n"])
    print(f"data: {meta['n']} images {meta['h']}x{meta['w']} -> pool {len(pool)} / test {len(test)}")
    if not args.limit_images and meta["n"] == 4591 and not args.split_csv:
        assert len(pool) == 4091 and len(test) == 500

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    feats = resnet18_features(meta, args.out_root, args.feature_weights, device)
    feats_max = (resnet18_features(meta, args.out_root, args.feature_weights, device, pool="max")
                 if "smilelocal" in strategies else None)
    if args.features_only:
        print("features ready -> exit (--features_only)")
        return
    budgets = sorted({int(v) for v in args.budgets.split(",") if v})
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    if set(strategies) & set(SIZE_ARMS) and not args.proxy_csv:
        raise SystemExit("sizesmile / sizequota need --proxy_csv")
    print(f"budgets {budgets} | step {args.step} | strategies {strategies} | seeds {seeds}")

    status = {}
    select = Selector(args.code_dir, args.select_timeout_min * 60)
    beat(args)
    for seed in seeds:                       # seed-major order: a cut-off session still leaves PAIRED runs
        for strat in strategies:
            st = run_one(args, strat, seed, budgets, feats, meta, device, t_start, alp, sc, segm, select, feats_max)
            status[f"{strat}_rs{seed}"] = st
            if st == "paused":
                break
        if "paused" in status.values():
            break
    select.close()
    faulthandler.cancel_dump_traceback_later()
    json.dump(status, open(os.path.join(args.out_root, f"last_session_status{args.tag}.json"), "w"), indent=2)
    print("\nstatus:", status)
    print(f"total {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
