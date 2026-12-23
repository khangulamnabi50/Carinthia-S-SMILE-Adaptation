"""
model_vs_selection.py -- Paper 2: does a better model or a better choice of images matter more for small defects?
Protocol: docs/results/model_vs_selection_protocol.md. Kaggle T4 x2, resumable, one process per GPU (--seeds).

2 x 2 x 2 design on the frozen label sets of the new-split run (labelsets.csv), budgets 24, 50, 100, seeds 10-21:
  start   random | imagenet     encoder weights of the same ResNet18 U-Net (src/resnet_unet.py)
  loss    bce | dicebce         BCE, or BCE + Dice with weight 1 (al_pipeline.seg_loss)
  source  random | smile        which images were labelled
Everything else is al_pipeline.train_unet unchanged (24 epochs, final-epoch weights, same patches, same training seeds).

Each model is scored at once as in v2_eval.py (columns 0..253, predicted components < 50 px removed; also without that
filter). Weights are not kept (about 57 MB each, 288 models); the packed test predictions are, so scores can be recomputed.

  <out>/per_image/<cell>_<source>_rs<seed>_b<budget>.csv     same columns as v2_eval.py
  <out>/per_image/<...>.json                                 label ids, settings, training time, loss curve, prediction md5
  <out>/preds/<...>.npz                                      raw predictions > 0.5 (np.packbits)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE]
from make_labelsets import BUDGETS as ALL_BUDGETS, SEEDS as _SEEDS, SOURCES, split_counts  # noqa: E402
from v2_eval import AREAS, KEEP_W, f1  # noqa: E402

SEEDS = list(_SEEDS)
BUDGETS = (24, 50, 100)
CELLS = {"scratch_bce": ("resnet18unet_random", 0.0), "scratch_dicebce": ("resnet18unet_random", 1.0),
         "imagenet_bce": ("resnet18unet_imagenet", 0.0), "imagenet_dicebce": ("resnet18unet_imagenet", 1.0)}
SPLIT = os.path.join(REPO, "docs/results/newsplit/split_g1.csv")
LABELS = os.path.join(REPO, "docs/results/model_vs_selection/labelsets.csv")


def key(cell, source, seed, budget):
    return f"{cell}_{source}_rs{seed}_b{budget:03d}"


def load_labelsets(path):
    """-> {(source, seed): (train_ids, val_ids)} in labelling order."""
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        d = out.setdefault((r["source"], int(r["seed"])), dict(train=[], val=[]))[r["role"]]
        if int(r["order"]) != len(d):
            raise ValueError(f"{path}: rows of {r['source']} seed {r['seed']} are out of order")
        d.append(int(r["id"]))
    for k, d in out.items():
        if (len(d["train"]), len(d["val"])) != split_counts(100) or len(set(d["train"] + d["val"])) != 100:
            raise ValueError(f"{path}: label set {k} is incomplete or has repeats")
    return {k: (d["train"], d["val"]) for k, d in out.items()}


def label_ids(labels, source, seed, budget):
    tr, va = split_counts(budget)
    return labels[(source, seed)][0][:tr], labels[(source, seed)][1][:va]


def pack_md5(packed):
    return hashlib.md5(packed.tobytes()).hexdigest()


def file_md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def score_rows(name, budget, test, pred, gt, remove_small):
    rows = []
    for i, p, g in zip(test, pred, gt):
        row = dict(run=name, budget=budget, id=int(i), gt_px=int(g.sum()))
        for a in AREAS:
            q = remove_small(p[:, :KEEP_W], a)
            tp = int(np.logical_and(q, g).sum()); fp = int(q.sum()) - tp
            row.update({f"pred_px_a{a}": int(q.sum()), f"tp_a{a}": tp, f"f1_a{a}": f1(tp, fp, row["gt_px"] - tp)})
        rows.append(row)
    return rows


def write_atomic(path, write, mode="w", **kw):
    with open(path + ".tmp", mode, **kw) as fh:
        write(fh)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carinthia_s_full.pkl, or a folder with images_u8.npy + masks_u8.npy")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--labelsets", default=LABELS)
    ap.add_argument("--split_csv", default=SPLIT)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr_decay", default="8,16")
    ap.add_argument("--max_samples_per_epoch", type=int, default=8192)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time: start no training that would end after it")
    args = ap.parse_args()
    sys.path[:0] = [os.path.join(REPO, "src"), os.path.join(REPO, "baselines")]
    import torch
    import al_pipeline as alp
    import smile_core as sc
    from edge_eval import predict
    from postproc_eval import remove_small

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X, Y = (np.load(meta[k], mmap_mode="r") for k in ("img_path", "msk_path"))
    split = {int(r["id"]): r["split"] for r in csv.DictReader(open(args.split_csv, newline=""))}
    test = np.array(sorted(i for i, s in split.items() if s == "test"), np.int64)
    gt = [np.asarray(Y[i])[:, :KEEP_W] > 0 for i in test]
    labels = load_labelsets(args.labelsets)
    seeds, budgets = [int(s) for s in args.seeds.split(",")], [int(b) for b in args.budgets.split(",")]
    for s in SOURCES:
        for k in seeds:
            if (s, k) not in labels:
                raise SystemExit(f"no label set for {s} seed {k} in {args.labelsets}")
            assert all(split[i] == "pool" for ids in labels[(s, k)] for i in ids), "a labelled image is not in the pool"
    for d in ("per_image", "preds"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)
    todo = [(k, b, s, c) for k in seeds for b in budgets for s in SOURCES for c in CELLS]     # paired cells back to back
    slowest, t00 = 0.0, time.time()
    for n, (seed, b, source, cell) in enumerate(todo, 1):
        name = key(cell, source, seed, b)
        p = os.path.join(args.out_root, "per_image", name)
        if os.path.exists(p + ".csv") and os.path.exists(p + ".json"):       # the json is written last
            continue
        if args.deadline and time.time() + 1.3 * (slowest or 900) > args.deadline:
            print(f"[time] stopping before {name}; run again with this output attached to continue", flush=True)
            return
        arch, dice_w = CELLS[cell]
        tr, va = label_ids(labels, source, seed, b)
        cfg = alp.Config(arch=arch, dice_weight=dice_w, seed=42, run_seed=seed, max_epochs=args.epochs,
                         lr_decay_epochs=tuple(int(v) for v in args.lr_decay.split(",") if v), patience=99,
                         use_best_checkpoint=False, max_samples_per_epoch=args.max_samples_per_epoch,
                         num_workers=args.num_workers)
        t0 = time.time()
        print(f"=== [{n}/{len(todo)}] {name} (train {len(tr)} / val {len(va)})", flush=True)
        model, info = alp.train_unet(cfg, SimpleNamespace(train_ids=tr, val_ids=va), ALL_BUDGETS.index(b),
                                     meta["img_path"], meta["msk_path"], device)
        pred = np.asarray(predict(alp, model, X, test, device, cfg.amp)).astype(bool)
        rows = score_rows(name, b, test, pred, gt, remove_small)
        packed = np.packbits(pred.reshape(len(test), -1), axis=1)
        write_atomic(os.path.join(args.out_root, "preds", name + ".npz"),
                     lambda fh: np.savez_compressed(fh, packed=packed, shape=pred.shape, ids=test), "wb")

        def dump(fh):
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write_atomic(p + ".csv", dump, newline="")
        slowest = max(slowest, time.time() - t0)
        write_atomic(p + ".json", lambda fh: json.dump(dict(
            cell=cell, source=source, seed=seed, budget=b, arch=arch, dice_weight=dice_w, train_ids=tr, val_ids=va,
            epochs=info["epochs"], train_seconds=info["train_seconds"], loss_curve=info["loss_curve"],
            pred_md5=pack_md5(packed), csv_md5=file_md5(p + ".csv")), fh))
        print(f"    done in {time.time() - t0:.0f}s | F1 all test images {np.mean([r['f1_a50'] for r in rows]):.4f} "
              f"| {(time.time() - t00) / 3600:.2f} h", flush=True)
        del model
        alp.free()
    print("all models of this worker done")


if __name__ == "__main__":
    main()
