"""
ckpt_kcenter.py -- last-epoch or best-validation weights, and a K-Center baseline with the labelled images as centres.
Protocol: docs/results/ckpt_kcenter_protocol.md (frozen before any training). 108 models: 3 label sources x budgets 24, 50, 100 x
seeds 10-21. Every training gives three scored sets of weights:
  last   epoch 24 (the weights of all finished runs, main result)
  best   the epoch with the lowest validation loss (improvement > 1e-4 needed), as in the authors' notebook
  large  the same rule on a fixed set of 300 extra pool images, the same for all models. Large-validation diagnostic: outside the
         label budget (300 extra labels), never a main result

  select   CPU, no training: K-Center label sets -> docs/results/ckpt_kcenter/kcenter_labelsets.csv, and the 300 extra validation images -> large_val.csv
  images   stops unless the images are exactly those the label sets were chosen from
  train    Kaggle, one process per GPU (--seeds), resumable, prints no score
  resume   copies the valid models of an earlier session (--source_root) to --out_root
  check    validity of the finished models, prints no score
  stats    analysis, only when all 108 models are valid

  <out>/per_image/<source>_rs<seed>_b<budget>_{last,best,large}.csv, <...>.json   scores and record of one training
  <out>/preds/<...>.npz    predictions > 0.5 of all three weights and the ground truth (np.packbits)
  <out>/ckpt/<...>_{last,best,large}.pth   the weights
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
import zlib
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "src"), os.path.join(REPO, "baselines")]
import model_vs_selection as mv  # noqa: E402
import newsplit_stats as ns  # noqa: E402
from make_labelsets import BUDGETS as ALL_BUDGETS, STEP, VAL_FRAC  # noqa: E402
from ten_seed_stats import holm  # noqa: E402
from v2_eval import csv_valid  # noqa: E402

SOURCES, WEIGHTS = ("random", "smile", "kcenter"), ("last", "best", "large")
SEEDS, BUDGETS = mv.SEEDS, mv.BUDGETS
KLABELS = os.path.join(REPO, "docs/results/ckpt_kcenter/kcenter_labelsets.csv")
LARGE_VAL = os.path.join(REPO, "docs/results/ckpt_kcenter/large_val.csv")
N_LARGE, CROPS_LARGE = 300, 7                           # 2,100 patches; the small validation sets give 1,200 to 2,048
IMAGE_MD5 = "02f6255fb7a744e8d0d64d0d51d342b3"          # all 4,591 images, uint8, 256 x 256
WRONG_MASKS = (371, 454, 3006, 3264)                    # test images whose mask covers the scan square (found Dec 24)
SPLIT_SEED = 42
SHOWN, TESTED = ("small_f1", "iou", "large_f1", "empty_f1", "all_f1"), ("small_f1", "iou")
DRIFT = 0.01
REAL = dict(arch="atomai", epochs=24, lr_decay="8,16", patches_per_epoch=8192)
PX = ("pred_px_a0", "tp_a0", "pred_px_a50", "tp_a50")


def key(source, seed, budget):
    return f"{source}_rs{seed}_b{budget:03d}"


def load_labels():
    return {**mv.load_labelsets(mv.LABELS), **mv.load_labelsets(KLABELS)}


def jobs(seeds, budgets):
    return [(s, k, b) for k in seeds for b in budgets for s in SOURCES]        # the models that are compared run back to back


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def load_large_val():
    return [int(r["id"]) for r in read_csv(LARGE_VAL)]


def ints(text):
    return [int(v) for v in text.split(",") if v]


# ---------------------------------------------------------------------------- label sets (CPU, before any training)
def replay(strategy, seed, pool, test, feats=None):
    """The selection loop of bench.py up to 100 labels: same steps, seeds and training / validation split."""
    from bench import make_schedule
    from smile_core import PoolState, select_batch
    st = PoolState(np.asarray(pool, np.int64), np.asarray(test, np.int64))
    for si, (_, k) in enumerate(make_schedule(ALL_BUDGETS, STEP)):
        ids, kw = st.unlabeled.copy(), {}
        if strategy == "kcenter":
            kw["labeled_features"] = feats[np.asarray(st.train_ids + st.val_ids, np.int64)]
        local, _ = select_batch(strategy, None if feats is None else feats[ids], k,
                                seed=SPLIT_SEED * 1000 + 100003 * seed + si, n_items=len(ids), **kw)
        st.reveal(ids[local], VAL_FRAC, np.random.default_rng(SPLIT_SEED + 7919 * (si + 1) + 100003 * seed))
    return [int(i) for i in st.train_ids], [int(i) for i in st.val_ids]


def size_class(px):
    return "empty" if px == 0 else "small" if px <= 300 else "large" if px <= 2400 else "over2400"


def pick_large_val(S, L):
    """300 pool images that no label set of this study contains, so that the set is the same for every model. Drawn at random within
    four size classes, to get the size mix of the whole pool (most very large defects were labelled by SMILE-style or K-Center)."""
    pool = sorted(i for i, r in S.items() if r["split"] == "pool")
    used, rng = set().union(*(set(a + b) for a, b in L.values())), np.random.default_rng(SPLIT_SEED)
    out = []
    for c in ("empty", "small", "large", "over2400"):
        members = [i for i in pool if size_class(S[i]["gt_px_crop"]) == c]
        n = round(N_LARGE * len(members) / len(pool))
        out += rng.choice([i for i in members if i not in used], n, replace=False).tolist()
    return sorted(int(i) for i in out)


def select(args):
    S = ns.load_split(args.split_csv)
    pool, test = (sorted(i for i, r in S.items() if r["split"] == s) for s in ("pool", "test"))
    frozen = mv.load_labelsets(mv.LABELS)
    for k in SEEDS:                                       # the replay must give the finished Random label sets
        if replay("random", k, pool, test) != frozen[("random", k)]:
            raise SystemExit(f"the replay does not reproduce the finished Random label set of seed {k}")
    print("replay reproduces the 12 finished Random label sets")
    feats = np.load(args.features)
    assert feats.shape == (len(S), 512), f"expected one 512-value row per image id, got {feats.shape}"
    rows = []
    for k in SEEDS:
        for role, ids in zip(("train", "val"), replay("kcenter", k, pool, test, feats)):
            rows += [dict(source="kcenter", seed=k, role=role, order=i, id=x) for i, x in enumerate(ids)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "seed", "role", "order", "id"], lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} rows -> {args.out} (md5 {mv.file_md5(args.out)})")
    large = os.path.join(os.path.dirname(os.path.abspath(args.out)), os.path.basename(LARGE_VAL))
    ids = pick_large_val(S, {**frozen, **mv.load_labelsets(args.out)})
    with open(large, "w", newline="") as fh:
        fh.write("id\n" + "".join(f"{i}\n" for i in ids))
    print(f"{len(ids)} extra validation images -> {large} (md5 {mv.file_md5(large)})")


def image_md5(X):
    h = hashlib.md5()
    for s in range(0, len(X), 256):
        h.update(np.ascontiguousarray(X[s:s + 256]).tobytes())
    return h.hexdigest()


def images(args):
    X = np.load(os.path.join(args.data, "images_u8.npy"), mmap_mode="r")
    if image_md5(X) != IMAGE_MD5:
        raise SystemExit("wrong images (not those the K-Center label sets were chosen from): aborting")
    print(f"images OK: {len(X)}, identical in every pixel")


# ---------------------------------------------------------------------------- training
def recipe(args):
    return dict(arch=args.arch, epochs=args.epochs, lr_decay=args.lr_decay, patches_per_epoch=args.max_samples_per_epoch)


def train(args):
    import torch
    import al_pipeline as alp
    import smile_core as sc
    from edge_eval import predict
    from postproc_eval import remove_small

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True                 # as in the finished runs
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X, Y = (np.load(meta[k], mmap_mode="r") for k in ("img_path", "msk_path"))
    S, L = ns.load_split(args.split_csv), load_labels()
    test = np.array(sorted(i for i, r in S.items() if r["split"] == "test"), np.int64)
    gt = [np.asarray(Y[i])[:, :mv.KEEP_W] > 0 for i in test]
    big = load_large_val()
    assert all(S[i]["split"] == "pool" for i in big) and not set(big) & set().union(*(set(a + v) for a, v in L.values()))
    ds = alp.PatchDataset(meta["img_path"], meta["msk_path"], big, CROPS_LARGE, 128, False, 0.5, SPLIT_SEED)   # fixed crops
    extra_val = tuple(torch.stack(v) for v in zip(*(ds[i] for i in range(len(ds)))))
    for d in ("per_image", "preds", "ckpt"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)
    todo, slowest, t00 = jobs(ints(args.seeds), ints(args.budgets)), 0.0, time.time()
    for n, (source, seed, b) in enumerate(todo, 1):
        name, (tr, va) = key(source, seed, b), mv.label_ids(L, source, seed, b)
        p = os.path.join(args.out_root, "per_image", name)
        if finished(args.out_root, source, seed, b, S, L, recipe(args)):
            continue
        if args.deadline and time.time() + 1.3 * (slowest or 900) > args.deadline:
            print(f"[time] stopping before {name}; run again with this output attached to continue", flush=True)
            return
        assert all(S[i]["split"] == "pool" for i in tr + va), "a labelled image is not in the pool"
        cfg = alp.Config(arch=args.arch, seed=SPLIT_SEED, run_seed=seed, max_epochs=args.epochs,
                         lr_decay_epochs=tuple(ints(args.lr_decay)), patience=99, use_best_checkpoint=False,
                         max_samples_per_epoch=args.max_samples_per_epoch, num_workers=args.num_workers)
        t0, best = time.time(), {}
        print(f"=== [{n}/{len(todo)}] {name} (train {len(tr)} / val {len(va)})", flush=True)
        model, info = alp.train_unet(cfg, SimpleNamespace(train_ids=tr, val_ids=va), ALL_BUDGETS.index(b),
                                     meta["img_path"], meta["msk_path"], device, best_out=best,
                                     extra_val=extra_val)
        if best["state"] is None or best["extra_state"] is None:
            raise RuntimeError(f"{name}: no epoch with a finite validation loss")
        packed, csv_md5, ckpt_md5, shape = {}, {}, {}, None
        for w in WEIGHTS:
            if w != "last":
                model.load_state_dict(best[dict(best="state", large="extra_state")[w]])
            pred = np.asarray(predict(alp, model, X, test, device, cfg.amp)).astype(bool)
            rows, shape = mv.score_rows(name, b, test, pred, gt, remove_small), pred.shape
            packed[w] = np.packbits(pred.reshape(len(test), -1), axis=1)

            def dump(fh, rows=rows):
                wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
            mv.write_atomic(f"{p}_{w}.csv", dump, newline="")
            ck = os.path.join(args.out_root, "ckpt", f"{name}_{w}.pth")
            mv.write_atomic(ck, lambda fh: torch.save(model.state_dict(), fh), "wb")
            csv_md5[w], ckpt_md5[w] = mv.file_md5(f"{p}_{w}.csv"), mv.file_md5(ck)
        mv.write_atomic(os.path.join(args.out_root, "preds", name + ".npz"),
                        lambda fh: np.savez_compressed(fh, **packed, shape=shape, ids=test, gt=np.packbits(np.stack(gt))), "wb")
        mv.write_atomic(p + ".json", lambda fh: json.dump(dict(
            source=source, seed=seed, budget=b, recipe=recipe(args), train_ids=tr, val_ids=va, epochs=info["epochs"],
            best_epoch=info["best_epoch"], large_epoch=best["extra_epoch"], large_curve=best["extra_curve"], large_val_md5=mv.file_md5(LARGE_VAL),
            train_seconds=info["train_seconds"], loss_curve=info["loss_curve"],
            pred_md5={w: mv.pack_md5(v) for w, v in packed.items()}, csv_md5=csv_md5, ckpt_md5=ckpt_md5), fh))
        slowest = max(slowest, time.time() - t0)
        print(f"    done in {time.time() - t0:.0f}s | {(time.time() - t00) / 3600:.2f} h", flush=True)      # no score in the log
        del model, best
        alp.free()
    print("all models of this worker done")


# ---------------------------------------------------------------------------- validity
def best_epoch_of(losses, tol=1e-4):
    """The rule of train_unet, replayed on the stored validation losses (one value per epoch)."""
    best, ep = float("inf"), 0
    for e, v in enumerate(losses, 1):
        if v < best - tol:
            best, ep = v, e
    return ep


def unpack(b, sh):
    """np.packbits output -> bool masks of shape sh = (images, height, width), or None if the size does not fit. Two layouts: one row of
    bytes per image (axis=1, the predictions) and one flat array (axis=None, the ground truth)."""
    if len(sh) != 3 or min(sh) < 1:
        return None
    n, h, w = map(int, sh)
    if b.shape not in ((n, (h * w + 7) // 8), ((n * h * w + 7) // 8,)):
        return None
    bits = np.unpackbits(b, axis=1)[:, :h * w] if b.ndim == 2 else np.unpackbits(b)[:n * h * w]
    return bits.reshape(n, h, w).astype(bool)


def problem(root, source, seed, b, S, L, want):
    """-> (reason or None, {weights: rows}) of one training. Every score is computed again from the stored predictions."""
    from postproc_eval import remove_small
    name = key(source, seed, b)
    p, z = os.path.join(root, "per_image", name), os.path.join(root, "preds", name + ".npz")
    files = [p + ".json", z, *(f"{p}_{w}.csv" for w in WEIGHTS)]
    if not all(map(os.path.exists, files)):
        return "missing", None
    test = sorted(i for i, r in S.items() if r["split"] == "test")
    try:
        J = read_json(p + ".json")
        with np.load(z) as Z:
            packed, shape, ids, gt = {w: Z[w] for w in WEIGHTS}, tuple(map(int, Z["shape"])), Z["ids"].tolist(), Z["gt"]
        P = {w: read_csv(f"{p}_{w}.csv") for w in WEIGHTS}
        if (J["source"], J["seed"], J["budget"]) != (source, seed, b):
            return "the record belongs to another model", None
        if (J["train_ids"], J["val_ids"]) != tuple(map(list, mv.label_ids(L, source, seed, b))):
            return "trained on other label ids", None
        if J["recipe"] != want or J["epochs"] != want["epochs"] or len(J["loss_curve"]) != want["epochs"]:
            return "wrong training recipe", None
        if len(J["large_curve"]) != want["epochs"] or J["large_val_md5"] != mv.file_md5(LARGE_VAL):
            return "another extra validation set, or its loss curve is incomplete", None
        if not np.isfinite(np.array(J["loss_curve"], float)).all() or not np.isfinite(np.array(J["large_curve"], float)).all():
            return "NaN or infinite loss", None
        if (J["best_epoch"], J["large_epoch"]) != (best_epoch_of([v for _, v in J["loss_curve"]]), best_epoch_of(J["large_curve"])):
            return "a stored best epoch does not follow from the loss curve", None
        g = unpack(gt, (len(test), shape[1], min(shape[2], mv.KEEP_W))) if len(shape) == 3 else None
        if g is None or ids != test or shape[0] != len(test):
            return "prediction file does not match the test images", None
        if g.sum((1, 2)).tolist() != [S[i]["gt_px_crop"] for i in test]:
            return "stored ground truth differs from the split file", None
        for w in WEIGHTS:
            if J["csv_md5"][w] != mv.file_md5(f"{p}_{w}.csv") or J["pred_md5"][w] != mv.pack_md5(packed[w]):
                return f"score or prediction file of the {w} weights changed after it was written", None
            if not csv_valid(P[w], test, b) or {x["run"] for x in P[w]} != {name}:
                return f"wrong ids, budget or name in the scores of the {w} weights", None
            pred = unpack(packed[w], shape)
            if pred is None:
                return f"stored predictions of the {w} weights do not have the stated shape", None
            again = mv.score_rows(name, b, test, pred, g, remove_small)
            if any(float(x[c]) != float(y[c]) for x, y in zip(P[w], again) for c in y if c != "run"):
                return f"scores of the {w} weights do not come from the stored predictions", None
        ep = dict(last=want["epochs"], best=J["best_epoch"], large=J["large_epoch"])
        if any(ep[v] == ep[w] and J["pred_md5"][v] != J["pred_md5"][w] for v in WEIGHTS for w in WEIGHTS):
            return "two weights are from the same epoch, but their predictions differ", None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        return f"unreadable ({type(e).__name__}: {e})", None
    return None, P


def finished(root, source, seed, b, S, L, want):
    """True if a valid model is already in the output folder. Stops at an invalid one: nothing is skipped or overwritten silently."""
    p = os.path.join(root, "per_image", key(source, seed, b) + ".json")                 # the json is written last
    if not os.path.exists(p):
        return False
    why, _ = problem(root, source, seed, b, S, L, want)
    if why:
        raise SystemExit(f"{p} is there, but the model is not valid ({'a file is missing' if why == 'missing' else why}). "
                         "Delete this json to train the model again, or use another --out_root.")
    return True


def bad_weights(root, name):
    """The stored weights must be the ones that were scored. `check` does not need them: the results zip has no weights."""
    want = read_json(os.path.join(root, "per_image", name + ".json"))["ckpt_md5"]
    for w in WEIGHTS:
        f = os.path.join(root, "ckpt", f"{name}_{w}.pth")
        if not os.path.exists(f) or mv.file_md5(f) != want[w]:
            return f"the {w} weights are missing or damaged"


def check(args):
    """-> {(source, seed, budget): {weights: rows}} of the valid models; writes stats/check.json. Prints no score."""
    S, L = ns.load_split(args.split_csv), load_labels()
    out = os.path.join(args.out_root, "stats")
    os.makedirs(out, exist_ok=True)
    cj = os.path.join(out, "check.json")
    if os.path.exists(cj):                                # an older result must not survive a crash in this check
        os.remove(cj)
    want, M, bad, missing = jobs(ints(args.seeds), ints(args.budgets)), {}, [], []
    for s, k, b in want:
        why, P = problem(args.out_root, s, k, b, S, L, recipe(args))
        if why == "missing":
            missing.append(key(s, k, b))
        elif why:
            bad.append(f"{key(s, k, b)}: {why}")
        else:
            M[(s, k, b)] = P
    full = sorted(want) == sorted(jobs(SEEDS, BUDGETS)) and recipe(args) == REAL
    with open(cj, "w") as fh:
        json.dump(dict(models_ok=len(M), models_expected=len(want), missing=missing, problems=bad, full_run=full,
                       complete_and_valid=not bad and not missing), fh, indent=1)
    print(f"{len(M)} of {len(want)} models valid, {len(missing)} not trained yet", *bad, sep="\n  ")
    return M, S, L, full and not bad and not missing


def resume(args):
    """Finished models of an earlier session: only valid ones are copied, the others are trained again. Scores play no part."""
    S, L = ns.load_split(args.split_csv), load_labels()
    for d in ("per_image", "preds", "ckpt"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)
    n = 0
    for s, k, b in jobs(ints(args.seeds), ints(args.budgets)):
        name = key(s, k, b)
        if finished(args.out_root, s, k, b, S, L, recipe(args)):
            continue
        why = problem(args.source_root, s, k, b, S, L, recipe(args))[0] or bad_weights(args.source_root, name)
        if why:
            if why != "missing":
                print(f"!! {name} is not carried over: {why}")
            continue
        for f in (*(f"ckpt/{name}_{w}.pth" for w in WEIGHTS), f"preds/{name}.npz",
                  *(f"per_image/{name}_{w}.csv" for w in WEIGHTS), f"per_image/{name}.json"):               # json last
            src, dst = os.path.join(args.source_root, f), os.path.join(args.out_root, f)
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        n += 1
    print(f"{n} finished models carried over from {args.source_root}")


# ---------------------------------------------------------------------------- numbers
def table(M, S, a=50, drop=()):
    """-> {(source, weights, quantity): array seed x budget}"""
    T = {}
    for s in SOURCES:
        for w in WEIGHTS:
            q = [[ns.model_quantities([x for x in M[(s, k, b)][w] if int(x["id"]) not in drop], S, a) for b in BUDGETS] for k in SEEDS]
            for c in SHOWN:
                T[(s, w, c)] = np.array([[v[c] for v in r] for r in q])
    return T


def clear(c):
    """-1 / +1 if the 95 % interval lies on one side of 0, else 0."""
    lo, hi = c["t_ci95"]
    return int(lo > 0) - int(hi < 0)


def analyse(M, S, a=50, drop=()):
    T, res = table(M, S, a, drop), {}
    gap = lambda x, y, w, q: T[(x, w, q)] - T[(y, w, q)]
    shift = lambda s, q, w: T[(s, w, q)] - T[(s, "last", q)]
    describe = lambda d: {k: v for k, v in ns.compare(d).items() if k not in ("wilcoxon_p", "ties_or_zeros")}
    both = lambda A: dict(mean=describe(A.mean(1)), by_budget={str(b): describe(A[:, i]) for i, b in enumerate(BUDGETS)})
    res["change"], res["change_large"] = ({q: both(gap("smile", "random", w, q) - gap("smile", "random", "last", q)) for q in SHOWN}
                                          for w in ("best", "large"))            # only "best" is tested
    for q in TESTED:                                      # the only two tests of the protocol
        res["change"][q]["mean"] = ns.compare((gap("smile", "random", "best", q) - gap("smile", "random", "last", q)).mean(1))
    for q, p in zip(TESTED, holm([res["change"][q]["mean"]["wilcoxon_p"] for q in TESTED])):
        res["change"][q]["holm_p"] = p
    res["smile_minus_random"] = {q: {w: both(gap("smile", "random", w, q)) for w in WEIGHTS} for q in SHOWN}
    res["conclusion_differs"] = {q: bool(np.sign(d["last"]["mean"]["mean"]) != np.sign(d["best"]["mean"]["mean"])
                                         or clear(d["last"]["mean"]) != clear(d["best"]["mean"]))
                                 for q, d in res["smile_minus_random"].items() if q in TESTED}
    for w in ("best", "large"):
        res[f"{w}_minus_last"] = {s: {q: both(shift(s, q, w)) for q in SHOWN} for s in SOURCES}
    res["kcenter"] = {f"kcenter - {o}": {q: {w: both(gap("kcenter", o, w, q)) for w in WEIGHTS} for q in SHOWN} for o in ("random", "smile")}
    res["means"] = {s: {w: {q: [float(T[(s, w, q)].mean()), float(T[(s, w, q)].mean(1).std(ddof=1)), T[(s, w, q)].mean(0).tolist()]
                            for q in SHOWN} for w in WEIGHTS} for s in SOURCES}
    return res


def overlap(L, budget):
    """Mean number of images that the label sets of two seeds share."""
    out = {}
    for s in SOURCES:
        sets = [set(sum(mv.label_ids(L, s, k, budget), [])) for k in SEEDS]
        out[s] = float(np.mean([len(a & b) for i, a in enumerate(sets) for b in sets[:i]]))
    return out


def composition(L, S, budget):
    out = {}
    for s in SOURCES:
        px = np.array([[S[i]["gt_px_crop"] for i in sum(mv.label_ids(L, s, k, budget), [])] for k in SEEDS])
        out[s] = dict(small=float(((px > 0) & (px <= 300)).sum(1).mean()), empty=float((px == 0).sum(1).mean()),
                      over2400=float((px > 2400).sum(1).mean()))
    return out


def epochs(out_root):
    """Chosen epochs per method and budget: small validation set (`best`) and the 300 extra images (`large`)."""
    out = {}
    for s in SOURCES:
        for b in BUDGETS:
            J = [read_json(os.path.join(out_root, "per_image", key(s, k, b) + ".json")) for k in SEEDS]
            e = np.array([[j["best_epoch"], j["large_epoch"]] for j in J])
            out[f"{s} {b}"] = dict(best=e[:, 0].tolist(), large=e[:, 1].tolist(), mean_distance=float(np.abs(e[:, 0] - e[:, 1]).mean()))
    return out


def reproduction(M, S, folder):
    """Last-epoch weights against the finished new-split run (SMILE-style and Random, same label sets and training seeds)."""
    test, out = [i for i, r in S.items() if r["split"] == "test"], []
    for s in ("random", "smile"):
        for k in SEEDS:
            for b in BUDGETS:
                p = os.path.join(folder, "eval", "per_image", f"{s}_rs{k}_r{ALL_BUDGETS.index(b):02d}.csv")
                old = read_csv(p)
                if not csv_valid(old, test, b) or {x["run"] for x in old} != {f"{s}_rs{k}"}:
                    raise ValueError(f"{p}: wrong ids, budget or run")
                if any(int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] for x in old) or any(
                        not 0 <= int(x[f"tp_a{m}"]) <= min(int(x[f"pred_px_a{m}"]), int(x["gt_px"])) for x in old for m in (0, 50)):
                    raise ValueError(f"{p}: other ground truth or impossible pixel counts")
                new, ref = M[(s, k, b)]["last"], {int(x["id"]): x for x in old}
                a, c = ns.model_quantities(new, S, 50), ns.model_quantities(old, S, 50)
                out.append(dict(model=key(s, k, b), identical_images=sum(all(int(x[f]) == int(ref[int(x["id"])][f]) for f in PX) for x in new),
                                **{q: a[q] - c[q] for q in TESTED}))
    return out


def report(res, repro, ov, comp, ep):
    r = lambda c: f"{c['mean']:+.4f} ± {c['sd']:.4f} | {c['t_ci95'][0]:+.4f} to {c['t_ci95'][1]:+.4f} | {c['wins']}/12"
    H = "mean ± SD | 95 % CI | seeds > 0"
    A = res["ign|50 (main)"]
    T = ["# Last-epoch or best-validation weights, and K-Center (protocol: docs/results/ckpt_kcenter_protocol.md)", "",
         "Exploratory. Mean over 24, 50 and 100 labels, 12 paired seeds.", ""]
    T += ["## Does the choice of weights change SMILE-style minus Random?", "",
          "| quantity | " + " | ".join(f"{t}: {h}" for t in ("last epoch", "best validation", "change") for h in H.split(" | "))
          + " | p | p (Holm, 2 tests) |", "|" + "---|" * 12]
    for q in SHOWN:
        d, c = A["smile_minus_random"][q], A["change"][q]
        T.append(f"| {q} | {r(d['last']['mean'])} | {r(d['best']['mean'])} | {r(c['mean'])} | "
                 + (f"{c['mean']['wilcoxon_p']:.4f} | {c['holm_p']:.4f} |" if q in TESTED else "not tested | |"))
    for q in TESTED:
        T += ["", f"**{q}:** " + ("the direction or the clarity of SMILE-style - Random DIFFERS between the two weights. Protocol section 6, rule 2: "
                                  "discuss this in the main text." if A["conclusion_differs"][q]
                                  else "same direction and same clarity under both weights. This is not proof that the weights do not matter.")]
    T += ["", "## The same change per budget", "", f"| quantity | labels | {H} |", "|" + "---|" * 5]
    T += [f"| {q} | {b} | {r(A['change'][q]['by_budget'][str(b)])} |" for q in TESTED for b in BUDGETS]
    T += ["", "## Best-validation minus last-epoch weights per method", "", f"| method | weights | quantity | {H} |", "|" + "---|" * 6]
    T += [f"| {s} | {w} | {q} | {r(A[f'{w}_minus_last'][s][q]['mean'])} |" for s in SOURCES for w in ("best", "large") for q in SHOWN]
    T += ["", "## Large-validation diagnostic: epoch chosen on 300 extra images (`large`), outside the label budget, no test", "",
          "These images are not part of any label budget. The result can suggest a noisy small validation set as a possible reason "
          "for a change, but does not prove it. It is not what a user with 24 to 100 labels would get.", "",
          "| quantity | " + " | ".join(f"{t}: {h}" for t in ("SMILE-style - Random", "change (large - last)") for h in H.split(" | ")) + " |",
          "|" + "---|" * 7]
    T += [f"| {q} | {r(A['smile_minus_random'][q]['large']['mean'])} | {r(A['change_large'][q]['mean'])} |" for q in SHOWN]
    T += ["", "| method and labels | mean epoch, small set | mean epoch, 300 images | mean distance in epochs |", "|" + "---|" * 4]
    T += [f"| {n} | {np.mean(e['best']):.1f} | {np.mean(e['large']):.1f} | {e['mean_distance']:.1f} |" for n, e in ep.items()]
    T += ["", "## K-Center (labelled images as centres), no test", "",
          f"Two K-Center label sets share {ov['24']['kcenter']:.1f} of 24 and {ov['100']['kcenter']:.1f} of 100 images on average (Random "
          f"{ov['100']['random']:.1f}, SMILE-style {ov['100']['smile']:.1f} of 100). The spread over K-Center seeds therefore shows training and "
          "validation-split variation, hardly any selection variation.", "",
          f"| contrast | weights | quantity | {H} |", "|" + "---|" * 6]
    T += [f"| {c} | {w} | {q} | {r(d[q][w]['mean'])} |" for c, d in A["kcenter"].items() for w in WEIGHTS for q in SHOWN]
    T += ["", "## Means over seeds and budgets", "", "| method | weights | " + " | ".join(SHOWN) + " |", "|" + "---|" * (2 + len(SHOWN))]
    T += [f"| {s} | {w} | " + " | ".join(f"{d[q][0]:.4f} ± {d[q][1]:.4f}" for q in SHOWN) + " |" for s, x in A["means"].items() for w, d in x.items()]
    for v in list(res)[1:]:
        T += ["", f"## Sensitivity: {v}", "", f"| quantity | SMILE-style - Random | {H} | p | p (Holm, 2 tests) |", "|" + "---|" * 7]
        for q in TESTED:
            d, c = res[v]["smile_minus_random"][q], res[v]["change"][q]
            T += [f"| {q} | {t} | {r(d[w]['mean'])} | | |" for t, w in (("last epoch", "last"), ("best validation", "best"))]
            T.append(f"| {q} | change (best - last) | {r(c['mean'])} | {c['mean']['wilcoxon_p']:.4f} | {c['holm_p']:.4f} |")
        differs = [q for q in TESTED if res[v]["conclusion_differs"][q]]
        T += ["", "Direction or clarity of SMILE-style - Random differs between the two weights: " + (", ".join(differs) or "none") + "."]
    T += ["", "## Labelled images", "", "| labels | method | small defect | empty | over 2400 px |", "|" + "---|" * 5]
    T += [f"| {b} | {s} | {d['small']:.2f} | {d['empty']:.2f} | {d['over2400']:.2f} |" for b, x in comp.items() for s, d in x.items()]
    n = np.array([x["identical_images"] for x in repro])
    big = [x["model"] for x in repro if abs(x["small_f1"]) > DRIFT or abs(x["iou"]) > DRIFT]
    T += ["", "## Last-epoch weights against the finished run (72 models)", "",
          f"Images with identical pixel counts per model: median {np.median(n):.0f}, lowest {n.min()} of 1,000. Largest difference: "
          + ", ".join(f"{q} {max(abs(x[q]) for x in repro):.4f}" for q in TESTED) + f". Models off by more than {DRIFT}: {', '.join(big) or 'none'}."]
    return "\n".join(T) + "\n"


def stats(args):
    out = os.path.join(args.out_root, "stats")
    for f in ("stats.json", "ckpt_kcenter_summary.md"):       # an earlier summary must not survive a failed check
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    M, S, L, ok = check(args)
    if not ok:
        raise SystemExit("no summary: it is written only when all 108 models of the real run are valid")
    res = {"ign|50 (main)": analyse(M, S), "ign|0 (no 50 px filter)": analyse(M, S, a=0),
           "without the 4 known wrong masks": analyse(M, S, drop=WRONG_MASKS)}
    repro = reproduction(M, S, args.newsplit)
    ov, comp = {str(b): overlap(L, b) for b in BUDGETS}, {str(b): composition(L, S, b) for b in BUDGETS}
    ep = epochs(args.out_root)
    md = report(res, repro, ov, comp, ep)
    with open(os.path.join(out, "stats.json"), "w") as fh:
        json.dump(dict(variants=res, epochs=ep, reproduction=repro, overlap=ov, composition=comp), fh, indent=1)
    with open(os.path.join(out, "ckpt_kcenter_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "images", "train", "resume", "check", "stats"])
    ap.add_argument("--data", default="", help="train: carinthia_s_full.pkl or a folder with images_u8.npy + masks_u8.npy; images: the folder")
    ap.add_argument("--features", default="", help="select: ResNet18 features as written by bench.py, row = image id")
    ap.add_argument("--out", default=KLABELS, help="select: label-set csv")
    ap.add_argument("--out_root", default="")
    ap.add_argument("--source_root", default="", help="resume: output folder of the earlier session")
    ap.add_argument("--newsplit", default="", help="stats: unpacked results zip of the new-split run")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--split_csv", default=mv.SPLIT)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    ap.add_argument("--arch", default="atomai", help="atomai | builtin (offline tests only)")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr_decay", default="8,16")
    ap.add_argument("--max_samples_per_epoch", type=int, default=8192)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=0.0, help="unix time: start no training that would end after it")
    args = ap.parse_args()
    if args.cmd not in ("select", "images") and not args.out_root:
        ap.error("--out_root is required")
    if args.cmd == "stats" and not args.newsplit:
        ap.error("--newsplit is required")
    dict(select=select, images=images, train=train, resume=resume, check=check, stats=stats)[args.cmd](args)


if __name__ == "__main__":
    main()
