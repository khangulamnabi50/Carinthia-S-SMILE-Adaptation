"""
v2_eval.py -- score every saved checkpoint of the v2 arms AND of the SMILE / Random comparators with the same code on
the same device (protocol: docs/results/v2_protocol.md, section 3).

Per image, exactly as small_defect_eval.py (validated against edge_eval.py): prediction (edge_eval.predict, fp16
autocast on GPU) and GT cropped to columns 0..253, predicted components < A px removed (8-connectivity),
A in {0, 50}; A = 50 primary. One csv per checkpoint in <out_dir>/per_image/<run>_rXX.csv (same columns as
small_defect_eval.py). Then one row per model in <out_dir>/v2_long.csv with per-image-mean F1 (all / small / large),
pooled IoU (sum TP / sum(TP+FP+FN), as seg_metrics), small-image pixel recall / precision, zero-prediction counts and
labelled small / empty images, and a validity check of the comparators against the committed edge_eval values.

Usage:
  python v2_eval.py score --runs <v2_out>/runs <V1>/bench_out/runs <10seed>/bench10_out/runs --data ... \
      --out_dir <v2_out>/eval [--shard 0 --n_shards 2] [--stop_at UNIX]
  python v2_eval.py summarize --runs ... --out_dir <v2_out>/eval --mask_stats docs/results/empty_mask_check/mask_stats.csv \
      --edge_long docs/results/edge_eval/edge_eval_long.csv docs/results/ten_seed/edge_eval/edge_eval_long.csv
Resumable (skips checkpoints whose csv exists). Shards split the checkpoint list round-robin (one per GPU).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import fields

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
THRESH = 300                       # small_defect_protocol.md, frozen
KEEP_W = 254                       # columns 0..253 (edge_eval.IGNORE_COLS = 254, 255)
AREAS = (0, 50)
COMPARATORS = ("smile", "random")
ARMS = ("smile6x4", "smilehyb", "smilelocal", "typiclust")
SIZE_AWARE = ("sizesmile", "sizequota", "entropy")            # docs/results/sizeaware_protocol.md
COLLAPSE_ZERO = 18                 # model "collapsed" if >= 18 of the 36 small images have 0 predicted px (A = 50)


def group(gt_px):
    return "empty" if gt_px == 0 else ("small" if gt_px <= THRESH else "large")


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else 1.0


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_valid(P, test_ids, budget):
    """A per-image csv is usable only if it has exactly the test images, once each, and one budget."""
    return (len(P) == len(test_ids) and sorted(int(x["id"]) for x in P) == sorted(int(i) for i in test_ids)
            and all(int(x["budget"]) == budget for x in P))


def find_runs(roots, keep=COMPARATORS + ARMS + SIZE_AWARE):
    runs = {}
    for root in roots:
        for rd in sorted(glob.glob(os.path.join(root, "*_rs*"))):
            name = os.path.basename(rd)
            if name.rsplit("_rs", 1)[0] in keep and glob.glob(os.path.join(rd, "unet_round*.pth")):
                runs.setdefault(name, rd)
    return runs


# ---------------------------------------------------------------------------- scoring
def score(args):
    sys.path[:0] = [os.path.join(REPO, "src"), os.path.join(REPO, "baselines"), HERE]
    import torch
    import al_pipeline as alp
    import smile_core as sc
    from postproc_eval import remove_small
    from edge_eval import predict

    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X = np.load(meta["img_path"], mmap_mode="r"); Y = np.load(meta["msk_path"], mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    runs = find_runs(args.runs)
    if args.only:
        runs = {k: v for k, v in runs.items() if re.match(args.only, k)}
    assert runs, f"no checkpoints under {args.runs}"
    out = os.path.join(args.out_dir, "per_image"); os.makedirs(out, exist_ok=True)
    test = np.asarray(json.load(open(os.path.join(next(iter(runs.values())), "state.json")))["test_ids"], np.int64)
    gt = [np.asarray(Y[i])[:, :KEEP_W] > 0 for i in test]
    cfg_fields = {f.name for f in fields(alp.Config)}
    cks = [(n, rd, ck) for n, rd in sorted(runs.items()) for ck in sorted(glob.glob(os.path.join(rd, "unet_round*.pth")))]
    cks = cks[args.shard::args.n_shards]
    def done(name, ck):
        p = os.path.join(out, f"{name}_r{int(re.search(r'round(\d+)', ck).group(1)):02d}")
        if not (os.path.exists(p + ".csv") and os.path.exists(p + ".json")):
            return False
        return json.load(open(p + ".json")).get("ckpt_md5") == md5(ck)     # stale csv (other checkpoint) -> rescore
    todo = [c for c in cks if not done(c[0], c[2])]
    print(f"[score {args.shard}/{args.n_shards}] {len(runs)} runs, {len(cks)} checkpoints in shard, {len(todo)} to do | "
          f"device {device}", flush=True)
    t0 = time.time()
    for n, (name, rd, ck) in enumerate(todo, 1):
        r = int(re.search(r"round(\d+)", ck).group(1))
        p = os.path.join(out, f"{name}_r{r:02d}.csv")
        if args.stop_at and time.time() > args.stop_at:
            print(f"[time] stop_at reached after {n - 1}/{len(todo)} -> stopping; re-run to continue", flush=True)
            return False
        st = json.load(open(os.path.join(rd, "state.json")))
        assert np.array_equal(np.asarray(st["test_ids"]), test), f"{name}: different test split"
        cfg_d = json.load(open(os.path.join(rd, "config.json")))
        cfg = alp.Config(**{k: (tuple(v) if k == "lr_decay_epochs" else v) for k, v in cfg_d.items() if k in cfg_fields})
        model = alp.build_unet(cfg)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        rounds = {h["round"]: h["n_labeled"] for h in json.load(open(os.path.join(rd, "history.json")))}
        if r not in rounds:                       # checkpoint without a history entry: never scored
            print(f"[score {args.shard}] {name} round {r}: not in history.json -> skipped", flush=True)
            continue
        budget = rounds[r]
        ck_md5 = md5(ck)
        raw = predict(alp, model, X, test, device, cfg.amp)
        rows = []
        for k, i in enumerate(test):
            row = dict(run=name, budget=budget, id=int(i), gt_px=int(gt[k].sum()))
            for a in AREAS:
                pr = remove_small(raw[k][:, :KEEP_W], a)
                tp = int(np.logical_and(pr, gt[k]).sum()); fp = int(pr.sum()) - tp; fn = row["gt_px"] - tp
                row.update({f"pred_px_a{a}": int(pr.sum()), f"tp_a{a}": tp, f"f1_a{a}": f1(tp, fp, fn)})
            rows.append(row)
        with open(p + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        os.replace(p + ".tmp", p)
        sp = p[:-4] + ".json"
        json.dump(dict(ckpt=os.path.relpath(ck, os.path.dirname(os.path.dirname(rd))), ckpt_md5=ck_md5, n_rows=len(rows)),
                  open(sp + ".tmp", "w"))
        os.replace(sp + ".tmp", sp)
        print(f"[score {args.shard}] [{n}/{len(todo)}] {name} n={budget}: F1 ign|50 "
              f"{np.mean([x['f1_a50'] for x in rows]):.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        alp.free()
    return True


# ---------------------------------------------------------------------------- per-model table
def model_row(P, a):
    """P = per-image rows of one checkpoint -> metrics for min-area a (pure, unit-testable)."""
    gpx = np.array([int(x["gt_px"]) for x in P]); tp = np.array([int(x[f"tp_a{a}"]) for x in P])
    pp = np.array([int(x[f"pred_px_a{a}"]) for x in P]); f = np.array([float(x[f"f1_a{a}"]) for x in P])
    g = np.array([group(v) for v in gpx])
    sm = g == "small"
    den = (tp + (pp - tp) + (gpx - tp)).sum()
    return {f"f1_all_a{a}": float(f.mean()), f"iou_a{a}": float(tp.sum() / max(den, 1)),
            f"f1_small_a{a}": float(f[sm].mean()), f"f1_large_a{a}": float(f[g == "large"].mean()),
            f"recall_small_a{a}": float(tp[sm].sum() / max(gpx[sm].sum(), 1)),
            f"precision_small_a{a}": float(tp[sm].sum() / max(pp[sm].sum(), 1)),
            f"small_zero_pred_a{a}": int((pp[sm] == 0).sum()), "n_small": int(sm.sum()),
            "n_large": int((g == "large").sum()), "n_empty": int((g == "empty").sum())}


def summarize(args):
    runs = find_runs(args.runs)
    ms = {int(r["id"]): int(r["gt_px"]) for r in csv.DictReader(open(args.mask_stats))}
    edge = {}
    for p in args.edge_long:
        for r in csv.DictReader(open(p)):
            if r["variant"] == "ign" and r["area"] == "50" and r["subset"] == "all":
                edge[(r["run"], int(r["budget"]))] = (float(r["defect_f1_mean"]), float(r["iou"]))
    test = np.asarray(json.load(open(os.path.join(next(iter(runs.values())), "state.json")))["test_ids"], np.int64) if runs else None
    rows, check, invalid = [], [], []
    for p in sorted(glob.glob(os.path.join(args.out_dir, "per_image", "*.csv"))):
        P = list(csv.DictReader(open(p)))
        if not P:
            invalid.append(f"{os.path.basename(p)}: empty"); continue
        name, b = P[0]["run"], int(P[0]["budget"])
        strat, seed = name.rsplit("_rs", 1)
        if test is None or not csv_valid(P, test, b):
            invalid.append(f"{os.path.basename(p)}: wrong rows/ids/budget"); continue
        rd = runs.get(name)
        if rd:                                    # the csv must belong to the checkpoint that is there now
            r = int(re.search(r"_r(\d+)\.csv$", p).group(1))
            ck, sp = os.path.join(rd, f"unet_round{r:02d}.pth"), p[:-4] + ".json"
            hist = {h["round"]: h["n_labeled"] for h in json.load(open(os.path.join(rd, "history.json")))}
            if hist.get(r) != b:
                invalid.append(f"{os.path.basename(p)}: budget {b} != history {hist.get(r)}"); continue
            if os.path.exists(ck) and (not os.path.exists(sp) or json.load(open(sp)).get("ckpt_md5") != md5(ck)):
                invalid.append(f"{os.path.basename(p)}: checkpoint md5 mismatch / no sidecar"); continue
        row = dict(strategy=strat, seed=int(seed), budget=b, run=name)
        for a in AREAS:
            row.update(model_row(P, a))
        if (name, b) in edge:
            e = edge[(name, b)]
            check.append(dict(run=name, budget=b, d_f1=abs(row["f1_all_a50"] - e[0]), d_iou=abs(row["iou_a50"] - e[1])))
        lab_small = lab_empty = lab_rand = None
        if rd:
            st, hist = json.load(open(os.path.join(rd, "state.json"))), json.load(open(os.path.join(rd, "history.json")))
            h = next(h for h in hist if h["n_labeled"] == b)
            px = np.array([ms[i] for i in st["train_ids"][:h["n_train"]] + st["val_ids"][:h["n_val"]]])
            lab_small, lab_empty = int(((px > 0) & (px <= THRESH)).sum()), int((px == 0).sum())
            if strat == "smilehyb":
                zs = [np.load(z) for z in sorted(glob.glob(os.path.join(rd, "selection_step*.npz")))]
                pool_n = int(zs[0]["n_unlabeled"]) if zs else 0       # step 0 starts from the whole pool
                lab_rand = sum(int(z["n_random"]) for z in zs if pool_n - int(z["n_unlabeled"]) < b) if zs else None
        row.update(labelled_small=lab_small, labelled_empty=lab_empty, labelled_random=lab_rand)
        rows.append(row)
    rows.sort(key=lambda r: (r["strategy"], r["seed"], r["budget"]))
    os.makedirs(args.out_dir, exist_ok=True)
    if rows:
        with open(os.path.join(args.out_dir, "v2_long.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # selection log: clusters per step (all SMILE-type runs, V1 SMILE included = silhouette k, descriptive) + hard checks
    sel, bad = [], []
    for name, rd in sorted(runs.items()):
        strat = name.rsplit("_rs", 1)[0]
        zs = sorted(glob.glob(os.path.join(rd, "selection_step*.npz")))
        if strat == "random" or not zs:
            continue
        pool_n = int(np.load(zs[0])["n_unlabeled"])
        n_rand_cum = 0
        for z in zs:
            zz = np.load(z)
            n0, k = pool_n - int(zz["n_unlabeled"]), len(zz["selected_abs"])
            lab = zz["labels"] if "labels" in zz else np.empty(0)
            nc = int(len(np.unique(lab))) if lab.size else None
            nr = int(zz["n_random"]) if "n_random" in zz else None
            sel.append(dict(run=name, strategy=strat, step=int(re.search(r"step(\d+)", z).group(1)), n0=n0, k=k,
                            n_clusters=nc, n_random=nr))
            if strat == "smile6x4" and nc != 6:
                bad.append(f"{name} step n0={n0}: {nc} clusters (expected 6)")
            if strat == "smilehyb":
                n_rand_cum += nr or 0
                if n_rand_cum != (n0 + k) // 4:
                    bad.append(f"{name} after {n0 + k} labels: {n_rand_cum} random (expected {(n0 + k) // 4})")
    if sel:
        with open(os.path.join(args.out_dir, "selection_log.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sel[0].keys())); w.writeheader(); w.writerows(sel)
    kdist = {}
    for s in sel:
        if s["n_clusters"] is not None:
            kdist.setdefault(s["strategy"], {}).setdefault(str(s["n_clusters"]), 0)
            kdist[s["strategy"]][str(s["n_clusters"])] += 1
    comp = [r for r in rows if r["strategy"] in COMPARATORS]
    mx = max([max(c["d_f1"], c["d_iou"]) for c in check], default=None)
    res = dict(n_models=len(rows), n_comparator_models=len(comp), n_checked=len(check),
               comparator_max_abs_diff=mx, tol=args.check_tol,
               n_invalid_csv=len(invalid), invalid_csv=invalid[:20],
               check_ok=bool(mx is not None and mx < args.check_tol and len(check) == len(comp) == 220 and not invalid),
               worst=sorted(check, key=lambda c: -max(c["d_f1"], c["d_iou"]))[:5],
               selection_checks_ok=not bad, selection_check_failures=bad[:20],
               clusters_per_step_by_strategy=kdist)
    json.dump(res, open(os.path.join(args.out_dir, "v2_check.json"), "w"), indent=1)
    print(f"[summarize] {len(rows)} models ({len(comp)} comparator) -> v2_long.csv | comparator check vs committed "
          f"edge_eval: max |diff| {mx} over {len(check)} (tol {args.check_tol:g}) | invalid csv {len(invalid)} -> "
          f"{'OK' if res['check_ok'] else 'NOT OK / incomplete'}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "summarize"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", default="")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--stop_at", type=float, default=0.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--only", default="", help="regex on run names (smoke tests)")
    ap.add_argument("--mask_stats", default=os.path.join(REPO, "docs/results/empty_mask_check/mask_stats.csv"))
    ap.add_argument("--edge_long", nargs="*", default=[os.path.join(REPO, "docs/results/edge_eval/edge_eval_long.csv"),
                                                        os.path.join(REPO, "docs/results/ten_seed/edge_eval/edge_eval_long.csv")])
    ap.add_argument("--check_tol", type=float, default=5e-3)
    args = ap.parse_args()
    if args.cmd == "score":
        ok = score(args)
        print("SCORE_COMPLETE" if ok else "SCORE_PAUSED")
    else:
        summarize(args)


if __name__ == "__main__":
    main()
