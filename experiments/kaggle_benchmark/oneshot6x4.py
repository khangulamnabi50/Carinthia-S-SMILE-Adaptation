"""
oneshot6x4.py -- the authors' selection recipe on wafers: 6 clusters x 4 images chosen AT ONCE, 24 labels, new split.
Protocol: docs/results/oneshot6x4_protocol.md. Exploratory (the test set has been used before).

  raw6x4      flattened raw grey pixels -> t-SNE -> the authors' SMILE.py (what the authors did; e-mail of Dec 26 2026)
  resnet6x4   the ResNet18 embedding of our iterative SMILE (standardise, PCA 50, t-SNE) -> the authors' SMILE.py
  anchor      the finished model random_rs10 with 24 labels, trained again (does this session reproduce the old runs?)

  python oneshot6x4.py select --data DIR --features resnet18_imagenet.npy --smile_py SMILE.py --out labelsets.csv     (CPU, once)
  python oneshot6x4.py train  --data ... --out_root <out> --seeds 10,11,12                                       (one process per GPU)
  python oneshot6x4.py check  --out_root <out>                                                                   (validity only)
  python oneshot6x4.py stats  --out_root <out> --newsplit <unpacked newsplit_results_session2_final.zip>

`train` is al_pipeline.train_unet unchanged, with the training seed of the finished 24-label models of the same run seed.
`check` never compares arms. `stats` refuses to run unless all 25 models are valid.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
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
from ten_seed_stats import holm  # noqa: E402
from v2_eval import csv_valid  # noqa: E402

ARMS = ("raw6x4", "resnet6x4")
SEEDS = list(ns.SEEDS)                       # 10-21
BUDGET, N_CLUSTERS, PER_CLUSTER = 24, 6, 4
ROUND = ns.BUDGETS.index(BUDGET)             # training seed of the finished 24-label models
ANCHOR_SEED = 10
DRIFT = .01                    # anchor vs finished model, small-defect F1 (protocol, section 7)
LABELS = os.path.join(REPO, "docs/results/oneshot6x4/labelsets.csv")
PRINTS = os.path.join(os.path.dirname(LABELS), "image_fingerprint.npy")
IMAGE_MD5 = "02f6255fb7a744e8d0d64d0d51d342b3"         # images_u8.npy the label sets were chosen from
SMILE_SHA256 = "31f0b257d445736717fd30cc6a0713f3eb7b9c41214c14817f7d1d433497abfb"      # SMILE.py of the authors' repository
WRONG_MASKS = {371, 454, 3006, 3264}         # test images whose mask covers the scan area (found Dec 24)
CONTRASTS = (("raw6x4", "random"), ("raw6x4", "resnet6x4"), ("resnet6x4", "smile"))
TESTED = ("small_f1", "iou")                 # 3 contrasts x 2 quantities, Holm over the six
SHOWN = ("small_f1", "large_f1", "empty_f1", "all_f1", "iou")


# ---------------------------------------------------------------------------- selection (CPU, before any training)
def load_authors_smile(path):
    with open(path, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != SMILE_SHA256:
            raise SystemExit(f"{path} is not the authors' SMILE.py")
    spec = importlib.util.spec_from_file_location("authors_smile", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.SMILE


def embed(arm, x, seed):
    """x: pool rows (raw uint8 pixels, or ResNet18 features) -> 2D t-SNE."""
    if arm == "resnet6x4":
        from smile_core import _embed_tsne
        return _embed_tsne(x, seed)
    from sklearn.manifold import TSNE
    return TSNE(n_components=2, perplexity=30, random_state=seed).fit_transform(x.reshape(len(x), -1).astype(np.float32) / 255)


def pick(arm, x, seed, SMILE):
    """-> [(row position, cluster)] for 24 rows of x. The rows are shuffled first: SMILE.py always takes the FIRST member of a grid
    cell, so with the files in name order it would prefer low image ids."""
    perm = np.random.default_rng(seed).permutation(len(x))
    found = SMILE(n_clusters=N_CLUSTERS, k=PER_CLUSTER, random_state=seed).fit(embed(arm, x[perm], seed))
    out = [(int(perm[j]), int(c)) for c, js in sorted(found.items()) for j in js]
    if len(out) != BUDGET or len({j for j, _ in out}) != BUDGET:
        raise RuntimeError(f"{arm} seed {seed}: {len(out)} picks, {len({j for j, _ in out})} different images instead of {BUDGET}")
    return out


def split_roles(ids, seed):
    """18 training + 6 validation images, the counts of the finished 24-label models."""
    n_tr = mv.split_counts(BUDGET)[0]
    p = np.random.default_rng(42 + 7919 + 100003 * seed).permutation(np.asarray(ids, np.int64)).tolist()
    return p[:n_tr], p[n_tr:]


def select(args):
    SMILE, S = load_authors_smile(args.smile_py), ns.load_split(mv.SPLIT)
    pool = np.array(sorted(i for i, r in S.items() if r["split"] == "pool"))
    data = dict(raw6x4=np.load(os.path.join(args.data, "images_u8.npy"), mmap_mode="r")[pool], resnet6x4=np.load(args.features)[pool])
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            t0, got = time.time(), {int(pool[j]): c for j, c in pick(arm, data[arm], seed, SMILE)}
            for role, ids in zip(("train", "val"), split_roles(list(got), seed)):
                rows += [dict(arm=arm, seed=seed, role=role, order=o, id=i, cluster=got[i]) for o, i in enumerate(ids)]
            print(f"{arm} rs{seed}: {len(got)} images ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------------------- are these the images of the selection?
def fingerprint(X):
    """Mean grey value of 4 x 4 blocks per image, last row = mean of columns 254 and 255 over all images (they react to the resizing method)."""
    n, h, w = X.shape
    f = np.zeros((n + 1, 16), np.float32)
    for i in range(n):
        f[i] = np.asarray(X[i], np.float64).reshape(4, h // 4, 4, w // 4).mean((1, 3)).ravel()
    f[n, :2] = [np.asarray(X[:, :, c], np.float64).mean() for c in (w - 2, w - 1)]
    return f


def images_differ(X, ref):
    """-> reason or None. 0.1 grey values: the two most similar images differ by 0.20, another resizing method by 0.57 in column 255;
    another JPEG decoder or rounding stays far below."""
    if len(X) + 1 != len(ref):
        return f"{len(X)} images instead of {len(ref) - 1}"
    d = np.abs(fingerprint(X) - ref)
    bad = np.nonzero(d[:-1].max(1) > .1)[0]
    if len(bad):
        return f"{len(bad)} images differ or are in another order (first ids {bad[:5].tolist()}, largest difference {d[:-1].max():.2f})"
    return f"another resizing method (border columns differ by {d[-1, 0]:.2f} and {d[-1, 1]:.2f})" if d[-1].max() > .1 else None


def images(args):
    X = np.load(os.path.join(args.data, "images_u8.npy"), mmap_mode="r")
    same, why = hashlib.md5(X.tobytes()).hexdigest() == IMAGE_MD5, images_differ(X, np.load(PRINTS))
    print("images match the fingerprint of those the label sets were chosen from (tolerant):", why is None or why, "| identical in every pixel:", same)
    if why:
        raise SystemExit("wrong images: aborting training")


# ---------------------------------------------------------------------------- label sets and jobs
def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def load_labelsets(path=LABELS):
    """-> {(arm, seed): (train ids, val ids)}"""
    out = {}
    for r in read_csv(path):
        d = out.setdefault((r["arm"], int(r["seed"])), dict(train=[], val=[]))[r["role"]]
        if int(r["order"]) != len(d):
            raise ValueError(f"{path}: rows of {r['arm']} seed {r['seed']} are out of order")
        d.append(int(r["id"]))
    for k, d in out.items():
        if (len(d["train"]), len(d["val"])) != mv.split_counts(BUDGET) or len(set(d["train"] + d["val"])) != BUDGET:
            raise ValueError(f"{path}: label set {k} is incomplete or has repeats")
    return {k: (d["train"], d["val"]) for k, d in out.items()}


def label_ids(arm, seed, L):
    if arm == "anchor":
        return tuple(map(list, mv.label_ids(mv.load_labelsets(mv.LABELS), "random", seed, BUDGET)))
    return L[(arm, seed)]


def key(arm, seed):
    return f"{arm}_rs{seed}"


def jobs(seeds):
    return [(a, k) for k in seeds for a in (*ARMS, "anchor") if a != "anchor" or k == ANCHOR_SEED]


# ---------------------------------------------------------------------------- training
def train(args):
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
    S, L = ns.load_split(args.split_csv), load_labelsets()
    test = np.array(sorted(i for i, r in S.items() if r["split"] == "test"), np.int64)
    gt = [np.asarray(Y[i])[:, :mv.KEEP_W] > 0 for i in test]
    for d in ("per_image", "preds", "ckpt"):
        os.makedirs(os.path.join(args.out_root, d), exist_ok=True)
    todo, t00 = jobs([int(s) for s in args.seeds.split(",")]), time.time()
    for n, (arm, seed) in enumerate(todo, 1):
        name, (tr, va) = key(arm, seed), label_ids(arm, seed, L)
        assert all(S[i]["split"] == "pool" for i in tr + va), "a labelled image is not in the pool"
        cfg = alp.Config(arch=args.arch, seed=42, run_seed=seed, max_epochs=args.epochs,
                         lr_decay_epochs=tuple(int(v) for v in args.lr_decay.split(",") if v), patience=99,
                         use_best_checkpoint=False, max_samples_per_epoch=args.max_samples_per_epoch, num_workers=args.num_workers)
        t0 = time.time()
        print(f"=== [{n}/{len(todo)}] {name} (train {len(tr)} / val {len(va)})", flush=True)
        model, info = alp.train_unet(cfg, SimpleNamespace(train_ids=tr, val_ids=va), ROUND, meta["img_path"], meta["msk_path"], device)
        pred = np.asarray(predict(alp, model, X, test, device, cfg.amp)).astype(bool)
        rows = mv.score_rows(name, BUDGET, test, pred, gt, remove_small)
        packed = np.packbits(pred.reshape(len(test), -1), axis=1)
        torch.save(model.state_dict(), os.path.join(args.out_root, "ckpt", name + ".pth"))
        mv.write_atomic(os.path.join(args.out_root, "preds", name + ".npz"),
                        lambda fh: np.savez_compressed(fh, packed=packed, shape=pred.shape, ids=test, gt=np.packbits(np.stack(gt))), "wb")
        p = os.path.join(args.out_root, "per_image", name)

        def dump(fh):
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        mv.write_atomic(p + ".csv", dump, newline="")
        mv.write_atomic(p + ".json", lambda fh: json.dump(dict(
            arm=arm, seed=seed, recipe=recipe(args), train_ids=tr, val_ids=va, epochs=info["epochs"], train_seconds=info["train_seconds"],
            loss_curve=info["loss_curve"], pred_md5=mv.pack_md5(packed), csv_md5=mv.file_md5(p + ".csv")), fh))
        print(f"    done in {time.time() - t0:.0f}s | {(time.time() - t00) / 3600:.2f} h", flush=True)      # no score in the log
        del model
        alp.free()


# ---------------------------------------------------------------------------- validity
def recipe(args):
    return dict(arch=args.arch, epochs=args.epochs, lr_decay=args.lr_decay, patches_per_epoch=args.max_samples_per_epoch)


IMAGE = (256, 256)            # height, width of every Carinthia-S image
GT_MD5 = "aea2d2ccf1ea0ce13555717f9087ae91"            # packed test masks, columns 0-253; rebuilt from the masks of Zenodo 16895427
REAL = dict(arch="atomai", epochs=24, lr_decay="8,16", patches_per_epoch=8192)
# the other training settings: al_pipeline.Config defaults used by `train`; the finished models must have the same (config.json)
FIXED = dict(seed=42, nb_filters=32, patch_size=128, patches_per_image=200, fg_prob=.5, batch_size=32, lr=1e-3, patience=99,
             max_val_samples=2048, use_best_checkpoint=False, dice_weight=0.0, amp=True)


def unpack(b, sh):
    """np.packbits output -> bool masks of shape sh = (images, height, width), or None if the size does not fit. Two layouts: one row of
    bytes per image (axis=1, the predictions) and one flat array (axis=None, the ground truth)."""
    n, h, w = map(int, sh)
    if min(n, h, w) < 1 or b.shape not in ((n, (h * w + 7) // 8), ((n * h * w + 7) // 8,)):
        return None
    bits = np.unpackbits(b, axis=1)[:, :h * w] if b.ndim == 2 else np.unpackbits(b)[:n * h * w]
    return bits.reshape(n, h, w).astype(bool)


def problem(out_root, arm, seed, S, L, want):
    """-> (reason or None, rows) for one model. Scores are recomputed from the stored predictions."""
    from postproc_eval import remove_small
    name = key(arm, seed)
    p, z = os.path.join(out_root, "per_image", name), os.path.join(out_root, "preds", name + ".npz")
    if not all(map(os.path.exists, (p + ".csv", p + ".json", z))):
        return "missing", None
    P, J = read_csv(p + ".csv"), read_json(p + ".json")
    test = sorted(i for i, r in S.items() if r["split"] == "test")
    if J["csv_md5"] != mv.file_md5(p + ".csv"):
        return "score file changed after it was written", None
    if not csv_valid(P, test, BUDGET) or {x["run"] for x in P} != {name} or any(int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] for x in P):
        return "wrong run name, ids, label count or ground truth", None
    if (J["train_ids"], J["val_ids"]) != tuple(map(list, label_ids(arm, seed, L))):
        return "trained on other label ids", None
    if J["recipe"] != want or J["epochs"] != want["epochs"]:
        return "wrong training recipe", None
    try:
        with np.load(z) as Z:
            packed, shape, ids, gt = Z["packed"], tuple(Z["shape"]), Z["ids"].tolist(), Z["gt"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        return f"prediction file unreadable ({type(e).__name__})", None
    if mv.pack_md5(packed) != J["pred_md5"] or ids != test or len(shape) != 3 or shape[0] != len(test):
        return "prediction file does not match", None
    if want == REAL and shape[1:] != IMAGE:
        return "predictions have the wrong image size", None
    if want == REAL and hashlib.md5(gt.tobytes()).hexdigest() != GT_MD5:
        return "stored ground truth is not the test set of the dataset", None
    pred = unpack(packed, shape)
    if pred is None:
        return "prediction file does not match its shape", None
    masks = unpack(gt, (len(test), shape[1], min(shape[2], mv.KEEP_W)))
    if masks is None:
        return "stored ground truth has the wrong size", None
    again = mv.score_rows(name, BUDGET, test, pred, masks, remove_small)
    got = {int(x["id"]): x for x in P}
    if [int(x["id"]) for x in again] != test or any(float(got[x["id"]][c]) != float(x[c]) for x in again for c in x if c != "run"):
        return "scores do not come from the stored predictions", None
    if len(J["loss_curve"]) != want["epochs"] or not np.isfinite(np.array(J["loss_curve"], float)).all():
        return "incomplete, NaN or infinite loss curve", None
    return None, P


def check(args):
    """-> {(arm, seed): rows} of the valid models; writes stats/check.json. Prints no score."""
    out = os.path.join(args.out_root, "stats")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "check.json")):          # an older result must not survive a crash in this check
        os.remove(os.path.join(out, "check.json"))
    S, L = ns.load_split(args.split_csv), load_labelsets()
    want, M, bad = jobs([int(s) for s in args.seeds.split(",")]), {}, []
    for a, k in want:
        why, P = problem(args.out_root, a, k, S, L, recipe(args))
        if why:
            bad.append(f"{key(a, k)}: {why}")
        else:
            M[(a, k)] = P
    full = sorted(want) == sorted(jobs(SEEDS)) and recipe(args) == REAL
    with open(os.path.join(out, "check.json"), "w") as fh:
        json.dump(dict(all_valid=not bad, models_ok=len(M), models_expected=len(want), problems=bad, full_run=full), fh, indent=1)
    print(f"{len(M)} of {len(want)} models valid", *bad, sep="\n  ")
    return M, S, L, full and not bad


# ---------------------------------------------------------------------------- numbers
def reference(folder, arm, seed, S, old):
    """Per-image rows of a finished 24-label model of the new-split run, checked against the frozen split, the frozen label sets
    (`old`) and the recorded training settings of that run."""
    P = read_csv(os.path.join(folder, "eval", "per_image", f"{arm}_rs{seed}_r{ROUND:02d}.csv"))
    if not csv_valid(P, [i for i, r in S.items() if r["split"] == "test"], BUDGET) or any(
            int(x["gt_px"]) != S[int(x["id"])]["gt_px_crop"] for x in P):
        raise ValueError(f"{arm}_rs{seed}: wrong ids, budget or ground truth")
    if any(not 0 <= int(x[f"tp_a{a}"]) <= min(int(x[f"pred_px_a{a}"]), int(x["gt_px"])) for x in P for a in (0, 50)):
        raise ValueError(f"{arm}_rs{seed}: impossible pixel counts")
    name = f"{arm}_rs{seed}"
    state, conf, hist = (read_json(os.path.join(folder, "runs", name, f + ".json")) for f in ("state", "config", "history"))
    tr, va = mv.label_ids(old, arm, seed, BUDGET)
    if {x["run"] for x in P} != {name} or (state["train_ids"][:len(tr)], state["val_ids"][:len(va)]) != (list(tr), list(va)):
        raise ValueError(f"{name}: another run, or trained on other label ids")
    recorded = dict(arch=conf["arch"], epochs=conf["max_epochs"], lr_decay=",".join(map(str, conf["lr_decay_epochs"])),
                    patches_per_epoch=conf["max_samples_per_epoch"])
    h = hist[ROUND]
    if recorded != REAL or {k: conf[k] for k in FIXED} != FIXED or (conf["strategy"], conf["run_seed"]) != (arm, seed) or (
            h["strategy"], h["run_seed"], h["n_train"], h["n_val"], h["epochs"]) != (arm, seed, len(tr), len(va), REAL["epochs"]):
        raise ValueError(f"{name}: wrong arm, seed or training recipe")
    return P


def composition(ids, S):
    px = np.array([S[i]["gt_px_crop"] for i in ids])
    return dict(small=int(((px > 0) & (px <= 300)).sum()), empty=int((px == 0).sum()), over2400=int((px > 2400).sum()))


def analyse(M, S, a=50, drop=(), keep=None):
    """M: {(arm, seed): rows} for the four arms -> quantities per model, and the three contrasts."""
    arms = (*ARMS, "smile", "random")
    Q = {(m, k): ns.model_quantities([x for x in M[(m, k)] if int(x["id"]) not in drop], S, a, keep) for m in arms for k in SEEDS}
    C = {f"{x} - {y}": {q: ns.compare(np.array([Q[(x, k)][q] - Q[(y, k)][q] for k in SEEDS])) for q in SHOWN} for x, y in CONTRASTS}
    tested = [C[c][q] for c in C for q in TESTED]
    for d, p in zip(tested, holm([d["wilcoxon_p"] for d in tested])):
        d["holm_p"] = p
    return dict(quantities={f"{m}_rs{k}": v for (m, k), v in Q.items()}, contrasts=C)


def summary(M, S, L):
    """M also holds the finished smile / random models and the old random model as ("old", 10)."""
    small = {i for i, r in S.items() if r["split"] == "test" and ns.group(r["gt_px_crop"]) == "small"}
    variants = {"ign|50 (main)": {}, "ign|0 (no 50 px filter)": dict(a=0), "without the 4 known wrong masks": dict(drop=WRONG_MASKS),
                "small F1 without grey-pixel masks": dict(keep={i for i in small if not S[i]["grey"]})}
    res = {v: analyse(M, S, **kw) for v, kw in variants.items()}
    main, arms = res["ign|50 (main)"], (*ARMS, "smile", "random")
    new, ref = ({int(x["id"]): x for x in M[k]} for k in (("anchor", ANCHOR_SEED), ("old", ANCHOR_SEED)))
    same = sum(all(int(new[i][c]) == int(ref[i][c]) for c in ("pred_px_a0", "tp_a0", "pred_px_a50", "tp_a50")) for i in ref)
    qa, qb = (ns.model_quantities(list(d.values()), S, 50) for d in (new, ref))
    drift = abs(qa["small_f1"] - qb["small_f1"]) > DRIFT              # then every contrast with a finished arm carries a warning
    mark = lambda c: c + (" (!)" if drift and c.split(" - ")[1] in ("smile", "random") else "")
    ms = lambda v: f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"
    T = ["# One-shot 6 x 4 selection, 24 labels, new split (protocol: docs/results/oneshot6x4_protocol.md)", "",
         "Exploratory. 12 seeds, mean ± SD. `smile` and `random` are the finished models with 24 labels.", "",
         "| arm | " + " | ".join(SHOWN) + " | models with no prediction on half of the small images |", "|" + "---|" * (len(SHOWN) + 2)]
    for m in arms:
        q = [main["quantities"][f"{m}_rs{k}"] for k in SEEDS]
        T.append(f"| {m} | " + " | ".join(ms([x[c] for x in q]) for c in SHOWN) + f" | {sum(x['small_zero'] >= .5 for x in q)} of 12 |")
    if drift:
        T += ["", f"**(!) Warning:** the anchor differs from the finished model by more than {DRIFT} in small-defect F1 "
              f"({qa['small_f1']:.4f} vs {qb['small_f1']:.4f}). Contrasts with a finished arm mix two sessions."]
    for v, r in res.items():
        shown = ("small_f1",) if "grey" in v else SHOWN              # that variant only changes the small-defect images
        T += ["", f"## {v}", "", "| contrast | quantity | mean ± SD | 95 % CI | seeds higher | p (two-sided) | p (Holm, 6 tests) |", "|" + "---|" * 7]
        for c, d in r["contrasts"].items():
            for q in shown:
                x = d[q]
                T.append(f"| {mark(c)} | {q} | {x['mean']:+.4f} ± {x['sd']:.4f} | {x['t_ci95'][0]:+.4f} to {x['t_ci95'][1]:+.4f} | {x['wins']}/12 | "
                         + (f"{x['wilcoxon_p']:.4f} | {x['holm_p']:.4f} |" if q in TESTED else "not tested | |"))
        if "grey" in v:
            alone = holm([d["small_f1"]["wilcoxon_p"] for d in r["contrasts"].values()])
            T += ["", "The Holm column counts six tests, as in the protocol: the three above and the three pooled-IoU tests, which this variant does not change. "
                  "Holm over the three small-defect tests alone: " + ", ".join(f"{p:.4f}" for p in alone) + "."]
    old = mv.load_labelsets(mv.LABELS)
    sets = {**L, **{(s, k): mv.label_ids(old, s, k, BUDGET) for s in ("smile", "random") for k in SEEDS}}
    comp = {f"{m}_rs{k}": composition(sets[(m, k)][0] + sets[(m, k)][1], S) for m in arms for k in SEEDS}
    T += ["", "## Labelled images (mean of 24)", "", "| arm | small defect | empty | over 2400 px |", "|---|---|---|---|"]
    T += [f"| {m} | " + " | ".join(f"{np.mean([comp[f'{m}_rs{k}'][c] for k in SEEDS]):.1f}" for c in ("small", "empty", "over2400")) + " |" for m in arms]
    T += ["", "## Anchor: random_rs10 with 24 labels, trained again", "", f"{same} of {len(ref)} test images have identical pixel counts. "
          + ", ".join(f"{q}: {qa[q]:.4f} (finished run {qb[q]:.4f})" for q in SHOWN)]
    return dict(variants=res, composition=comp, anchor=dict(identical_images=same, drift=bool(drift), new=qa, old=qb)), "\n".join(T) + "\n"


def stats(args):
    out = os.path.join(args.out_root, "stats")
    for f in ("stats.json", "oneshot6x4_summary.md"):            # an earlier summary must not survive a failed check
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
    M, S, L, ok = check(args)
    if not ok:
        raise SystemExit("no summary: it is written only when all 25 models of the real run are valid")
    old = mv.load_labelsets(mv.LABELS)
    M.update({(s, k): reference(args.newsplit, s, k, S, old) for s in ("smile", "random") for k in SEEDS})
    M[("old", ANCHOR_SEED)] = M[("random", ANCHOR_SEED)]
    res, md = summary(M, S, L)
    with open(os.path.join(out, "stats.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(out, "oneshot6x4_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "images", "train", "check", "stats"])
    ap.add_argument("--data", default="", help="carinthia_s_full.pkl, or a folder with images_u8.npy + masks_u8.npy (select, images: folder)")
    ap.add_argument("--features", default="", help="select: ResNet18 features written by bench.py, row = image id")
    ap.add_argument("--smile_py", default="", help="select: SMILE.py from the authors' repository")
    ap.add_argument("--out", default=LABELS, help="select: label-set csv")
    ap.add_argument("--out_root", default="")
    ap.add_argument("--newsplit", default="", help="stats: unpacked results zip of the new-split run")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--split_csv", default=mv.SPLIT)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--arch", default="atomai", help="atomai | builtin (offline tests only)")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr_decay", default="8,16")
    ap.add_argument("--max_samples_per_epoch", type=int, default=8192)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()
    if args.cmd not in ("select", "images") and not args.out_root:
        ap.error("--out_root is required")
    dict(select=select, images=images, train=train, check=check, stats=stats)[args.cmd](args)


if __name__ == "__main__":
    main()
