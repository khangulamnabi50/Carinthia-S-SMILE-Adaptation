"""
fullsup_newsplit.py -- full supervision on the new split (3,591 pool images labelled, 1,000 test images).
Protocol: docs/results/fullsup_newsplit_protocol.md. Kaggle T4 x2, one session, one process per GPU (--arms).

  python fullsup_newsplit.py train --data ... --out_root <out> --arms atomai,scratch_bce --seeds 10,11,12
  python fullsup_newsplit.py stats --out_root <out> [--newsplit DIR --sizeaware DIR --mvs DIR]

`train`: every arm uses al_pipeline.train_unet unchanged (24 epochs, final-epoch weights). The whole pool is revealed once with the
80/20 train/val rule of the label-budget runs. The training seed is that of the 100-label model with the same run seed, so both
start from the same weights. Scoring and files are those of model_vs_selection.py (columns 0..253, components < 50 px removed).
`stats`: validity check, then mean and SD over seeds. The three folders are the unpacked results zips of the earlier runs; with
them the label-budget models are also given as % of full supervision. No significance tests (3 seeds).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "baselines")]
import model_vs_selection as mv  # noqa: E402
import newsplit_stats as ns  # noqa: E402
from v2_eval import csv_valid  # noqa: E402

SEEDS = [10, 11, 12]
ROUND = mv.ALL_BUDGETS.index(100)            # training seed of the 100-label models
STEPS = 8192                                 # patches per epoch, as in every earlier run
ARMS = {  # name -> (architecture, Dice weight, patches per epoch)
    "atomai": ("atomai", 0.0, STEPS),
    "atomai_long4x": ("atomai", 0.0, 4 * STEPS),
    **{c: (*v, STEPS) for c, v in mv.CELLS.items()},
    "anchor": ("atomai", 0.0, STEPS),        # not full supervision: repeats the finished model random_rs10 with 100 labels
}
ANCHOR_SEED = 10
WRONG_MASKS = {371, 454, 3006, 3264}         # test images whose mask covers the scan area (found Dec 24)
QUANTITIES = ("small_f1", "large_f1", "empty_f1", "all_f1", "iou")


def key(arm, seed):
    return f"full_{arm}_rs{seed}"


def jobs(arms, seeds):
    return [(a, k) for k in seeds for a in arms if a != "anchor" or k == ANCHOR_SEED]


def label_ids(arm, seed, S, labelsets=mv.LABELS):
    """-> (train ids, val ids): the frozen 100-label set for the anchor, otherwise the whole pool split 80/20."""
    if arm == "anchor":
        return tuple(map(list, mv.label_ids(mv.load_labelsets(labelsets), "random", seed, 100)))
    sys.path[:0] = [os.path.join(REPO, "src")]
    from smile_core import PoolState
    pool, test = (np.array(sorted(i for i, r in S.items() if r["split"] == w), np.int64) for w in ("pool", "test"))
    st = PoolState(pool, test)
    st.reveal(pool, 0.2, np.random.default_rng(42 + 7919 + 100003 * seed))      # bench.py, first step
    return st.train_ids, st.val_ids


# ---------------------------------------------------------------------------- training
def train(args):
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
    S = ns.load_split(args.split_csv)
    test = np.array(sorted(i for i, r in S.items() if r["split"] == "test"), np.int64)
    gt = [np.asarray(Y[i])[:, :mv.KEEP_W] > 0 for i in test]
    for d in ("per_image", "preds", "ckpt"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)
    todo, t00 = jobs(args.arms.split(","), [int(s) for s in args.seeds.split(",")]), time.time()
    for n, (arm, seed) in enumerate(todo, 1):
        name, (arch, dice_w, per_epoch) = key(arm, seed), ARMS[arm]
        per_epoch = int(per_epoch * args.samples_scale)
        tr, va = label_ids(arm, seed, S)
        cfg = alp.Config(arch=arch, dice_weight=dice_w, seed=42, run_seed=seed, max_epochs=args.epochs,
                         lr_decay_epochs=tuple(int(v) for v in args.lr_decay.split(",") if v), patience=99,
                         use_best_checkpoint=False, max_samples_per_epoch=per_epoch, num_workers=args.num_workers)
        t0 = time.time()
        print(f"=== [{n}/{len(todo)}] {name} (train {len(tr)} / val {len(va)}, {per_epoch} patches per epoch)", flush=True)
        model, info = alp.train_unet(cfg, SimpleNamespace(train_ids=tr, val_ids=va), ROUND, meta["img_path"], meta["msk_path"], device)
        pred = np.asarray(predict(alp, model, X, test, device, cfg.amp)).astype(bool)
        rows = mv.score_rows(name, len(tr) + len(va), test, pred, gt, remove_small)
        packed = np.packbits(pred.reshape(len(test), -1), axis=1)
        torch.save(model.state_dict(), os.path.join(args.out_root, "ckpt", name + ".pth"))
        mv.write_atomic(os.path.join(args.out_root, "preds", name + ".npz"),
                        lambda fh: np.savez_compressed(fh, packed=packed, shape=pred.shape, ids=test, gt=np.packbits(np.stack(gt))), "wb")
        p = os.path.join(args.out_root, "per_image", name)

        def dump(fh):
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        mv.write_atomic(p + ".csv", dump, newline="")
        mv.write_atomic(p + ".json", lambda fh: json.dump(dict(
            arm=arm, seed=seed, arch=arch, dice_weight=dice_w, patches_per_epoch=per_epoch, lr_decay=list(cfg.lr_decay_epochs), train_ids=tr, val_ids=va,
            epochs=info["epochs"], train_seconds=info["train_seconds"], loss_curve=info["loss_curve"],
            pred_md5=mv.pack_md5(packed), csv_md5=mv.file_md5(p + ".csv")), fh))
        print(f"    done in {time.time() - t0:.0f}s | F1 all test images {np.mean([r['f1_a50'] for r in rows]):.4f} "
              f"| {(time.time() - t00) / 3600:.2f} h", flush=True)
        del model
        alp.free()


# ---------------------------------------------------------------------------- validity
def problem(out_root, arm, seed, S, epochs, scale, lr_decay=(8, 16)):
    """-> (reason or None, rows) for one model."""
    from postproc_eval import remove_small
    name = key(arm, seed)
    p, z = os.path.join(out_root, "per_image", name), os.path.join(out_root, "preds", name + ".npz")
    if not all(map(os.path.exists, (p + ".csv", p + ".json", z))):
        return "missing", None
    P, J = list(csv.DictReader(open(p + ".csv", newline=""))), json.load(open(p + ".json"))
    test = sorted(i for i, r in S.items() if r["split"] == "test")
    tr, va = label_ids(arm, seed, S)
    arch, dice_w, per_epoch = ARMS[arm]
    if J["csv_md5"] != mv.file_md5(p + ".csv"):
        return "score file changed after it was written", None
    if not csv_valid(P, test, len(tr) + len(va)) or any(int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] for x in P):
        return "wrong ids, label count or ground truth", None
    if [J["train_ids"], J["val_ids"]] != [tr, va]:
        return "trained on other label ids", None
    if (J["arch"], J["dice_weight"], J["patches_per_epoch"], J["epochs"], J["lr_decay"]) != (
            arch, dice_w, int(per_epoch * scale), epochs, list(lr_decay)):
        return "wrong model, loss, patches per epoch, epochs or learning-rate steps", None
    with np.load(z) as Z:
        packed, shape, ids, gt = Z["packed"], tuple(Z["shape"]), Z["ids"].tolist(), Z["gt"]
    if mv.pack_md5(packed) != J["pred_md5"] or ids != test:
        return "prediction file does not match", None
    unpack = lambda b, sh: np.unpackbits(b, axis=None)[:int(np.prod(sh))].reshape(sh).astype(bool)      # H x W is a multiple of 8
    again = mv.score_rows(name, len(tr) + len(va), test, unpack(packed, shape), unpack(gt, (len(test), shape[1], mv.KEEP_W)), remove_small)
    got = {int(x["id"]): x for x in P}
    if any(float(got[x["id"]][c]) != float(x[c]) for x in again for c in x if c != "run"):
        return "scores do not come from the stored predictions", None
    if not np.isfinite(np.array(J["loss_curve"], float)).all():
        return "NaN or infinite loss", None
    return None, P


# ---------------------------------------------------------------------------- numbers
def quantities(P, S, a=50, drop=(), keep=None):
    P = [x for x in P if int(x["id"]) not in drop]
    q = ns.model_quantities(P, S, a, keep)
    q["empty_fp"] = sum(int(x["gt_px"]) == 0 and int(x[f"pred_px_a{a}"]) > 0 for x in P)
    return q


def reference(folder, name, budget, S):
    """Per-image rows of an earlier model, checked against the frozen split. bench.py runs and Paper 2 models."""
    sub = "eval/per_image" if os.path.isdir(os.path.join(folder, "eval")) else "per_image"
    P = list(csv.DictReader(open(os.path.join(folder, sub, name + ".csv"), newline="")))
    test = [i for i, r in S.items() if r["split"] == "test"]
    if not csv_valid(P, test, budget) or any(int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] for x in P):
        raise ValueError(f"{folder}/{name}: wrong ids, budget or ground truth")
    return P


def ms(v, d=4):
    return f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}"


def summary(M, S, refs):
    """M = {(arm, seed): rows}; refs = {"newsplit"|"sizeaware"|"mvs": folder or ""} -> (dict, markdown)"""
    small = {i for i, r in S.items() if r["split"] == "test" and ns.group(r["gt_px_crop"]) == "small"}
    variants = {"ign\\|50 (main)": {}, "ign\\|0 (no 50 px filter)": dict(a=0),
                "without the 4 known wrong masks": dict(drop=WRONG_MASKS),
                "small F1 without grey-pixel masks (the other columns use their usual images)": dict(keep={i for i in small if not S[i]["grey"]})}
    arms = [a for a in ARMS if a != "anchor"]
    U = {v: {a: [quantities(M[(a, k)], S, **kw) for k in SEEDS] for a in arms} for v, kw in variants.items()}
    main = U["ign\\|50 (main)"]
    L = ["# Full supervision on the new split (protocol: docs/results/fullsup_newsplit_protocol.md)", "",
         f"Seeds {SEEDS}, mean ± SD, no tests. 3,591 labelled images = 2,873 training + 718 validation. 1,000 test images."]
    for v, d in U.items():
        L += ["", f"## {v}", "", "| arm | small F1 | large F1 | empty F1 | all F1 | pooled IoU | empty images with a prediction (per seed) |", "|" + "---|" * 7]
        L += [f"| {a} | " + " | ".join(ms([q[x] for q in d[a]]) for x in QUANTITIES) + f" | {[q['empty_fp'] for q in d[a]]} of 49 |" for a in arms]
    L += ["", "## Small-defect F1 per seed (main scoring)", "", "| arm | " + " | ".join(map(str, SEEDS)) + " |", "|" + "---|" * (len(SEEDS) + 1)]
    L += [f"| {a} | " + " | ".join(f"{q['small_f1']:.4f}" for q in main[a]) + " |" for a in arms]
    res = dict(per_seed={v: {a: q for a, q in d.items()} for v, d in U.items()}, percent={})

    def compare(title, arm, groups):
        """groups = [(label, budget, [rows of each seed])]"""
        nonlocal L
        for v, kw in list(variants.items())[:2]:
            ub = {x: float(np.mean([q[x] for q in U[v][arm]])) for x in QUANTITIES}
            L += ["", f"## {title}, {v}", "", "Full supervision (= 100 %): " + ", ".join(f"{x} {ub[x]:.4f}" for x in QUANTITIES), "",
                  "| labels chosen by | labels | " + " | ".join(f"{x} | %" for x in QUANTITIES) + " |", "|" + "---|" * (2 + 2 * len(QUANTITIES))]
            for label, b, G in groups:
                R = [quantities(P, S, **kw) for P in G]
                pc = {x: 100 * float(np.mean([q[x] for q in R])) / ub[x] if ub[x] else None for x in QUANTITIES}
                res["percent"].setdefault(v, {}).setdefault(arm, {}).setdefault(label, {})[b] = pc
                L.append(f"| {label} | {b} | " + " | ".join(f"{ms([q[x] for q in R])} | {'n/a' if pc[x] is None else format(pc[x], '.1f')}" for x in QUANTITIES) + " |")

    al = [(s, refs["newsplit"]) for s in ns.STRATS] + [(s, refs["sizeaware"]) for s in ("sizesmile", "sizequota", "entropy")]
    groups = [(s, b, [reference(f, f"{s}_rs{k}_r{r:02d}", b, S) for k in ns.SEEDS]) for s, f in al if f for r, b in enumerate(ns.BUDGETS)]
    if groups:
        compare("AtomAI U-Net, label budgets as % of full supervision", "atomai", groups)
    if refs["mvs"]:
        for c in mv.CELLS:
            compare(f"ResNet18 U-Net {c}, label budgets as % of full supervision", c,
                    [(s, b, [reference(refs["mvs"], mv.key(c, s, k, b), b, S) for k in mv.SEEDS]) for s in mv.SOURCES for b in mv.BUDGETS])
    if refs["newsplit"]:
        old = {int(x["id"]): x for x in reference(refs["newsplit"], f"random_rs{ANCHOR_SEED}_r{ROUND:02d}", 100, S)}
        new = {int(x["id"]): x for x in M[("anchor", ANCHOR_SEED)]}
        same = sum(all(int(old[i][c]) == int(new[i][c]) for c in ("pred_px_a0", "tp_a0", "pred_px_a50", "tp_a50")) for i in old)
        a, b = quantities(list(new.values()), S), quantities(list(old.values()), S)
        res["anchor"] = dict(identical_images=same, new={x: a[x] for x in QUANTITIES}, old={x: b[x] for x in QUANTITIES})
        L += ["", "## Anchor: the finished model random_rs10 with 100 labels, trained again in this session", "",
              f"{same} of {len(old)} test images have identical pixel counts.", "", "| | " + " | ".join(QUANTITIES) + " |", "|" + "---|" * (1 + len(QUANTITIES)),
              "| new | " + " | ".join(f"{a[x]:.4f}" for x in QUANTITIES) + " |", "| finished run | " + " | ".join(f"{b[x]:.4f}" for x in QUANTITIES) + " |"]
    return res, "\n".join(L) + "\n"


def stats(args):
    S, out = ns.load_split(args.split_csv), os.path.join(args.out_root, "stats")
    os.makedirs(out, exist_ok=True)
    want = jobs(args.arms.split(","), [int(s) for s in args.seeds.split(",")])
    steps = tuple(int(v) for v in args.lr_decay.split(",") if v)
    for f in ("stats.json", "fullsup_newsplit_summary.md"):      # an earlier summary must not survive a failed check
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    M, bad = {}, []
    for a, k in want:
        why, P = problem(args.out_root, a, k, S, args.epochs, args.samples_scale, steps)
        if why:
            bad.append(f"{key(a, k)}: {why}")
        else:
            M[(a, k)] = P
    full = want == jobs(list(ARMS), SEEDS) and (args.epochs, args.samples_scale, steps) == (24, 1.0, (8, 16))
    json.dump(dict(all_valid=not bad, models_ok=len(M), models_expected=len(want), problems=bad, full_run=full),
              open(os.path.join(out, "check.json"), "w"), indent=1)
    print(f"{len(M)} of {len(want)} models valid", *bad, sep="\n  ")
    if bad or not full:
        print("no summary: it is written only when all 19 models of the real run are valid")
        return
    res, md = summary(M, S, dict(newsplit=args.newsplit, sizeaware=args.sizeaware, mvs=args.mvs))
    json.dump(res, open(os.path.join(out, "stats.json"), "w"), indent=1)
    with open(os.path.join(out, "fullsup_newsplit_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "stats"])
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--data", default="", help="carinthia_s_full.pkl, or a folder with images_u8.npy + masks_u8.npy")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--split_csv", default=mv.SPLIT)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr_decay", default="8,16")
    ap.add_argument("--samples_scale", type=float, default=1.0, help="smoke tests only: scales the patches per epoch")
    ap.add_argument("--num_workers", type=int, default=2)
    for r in ("newsplit", "sizeaware", "mvs"):
        ap.add_argument(f"--{r}", default="", help="unpacked results zip of that earlier run")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else stats(args)


if __name__ == "__main__":
    main()
