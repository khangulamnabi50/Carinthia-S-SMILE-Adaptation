"""
class_analysis.py -- link the Carinthia-S class labels (1-6) to the existing results.
Protocol: docs/results/class_analysis_protocol.md (exploratory / post hoc).

  labels    label CSV -> class_labels.csv (pkl index = rank of filename) + the empty-mask order check
  analyse   Q1-Q4 from saved label sets (state.json) and saved per-image scores; needs numpy only
  figure    delta_f1_by_class.png from class_metrics_per_seed.csv
  verify    pixel-level order check: original image/mask files vs the pkl (needs the original zip, Pillow)
  features  Q5: t-SNE / silhouette / kNN class agreement of the ResNet18 features (needs scikit-learn, matplotlib)

Usage:
  python class_analysis.py labels --csv <label csv> --out_dir docs/results/class_analysis
  python class_analysis.py analyse --runs <V1>/runs docs/results/ten_seed/runs docs/results/v2/runs \
      --per_image <v2_out>/eval/per_image --out_dir docs/results/class_analysis
  python class_analysis.py verify --orig <folder with images/ and masks/> --cache_dir /tmp/cache --out_dir <out>
  python class_analysis.py features --features <resnet18_imagenet.npy> --out_dir <out>
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(REPO, "docs", "results")
MASK_STATS = os.path.join(RES, "empty_mask_check", "mask_stats.csv")
LABELS = os.path.join(RES, "class_analysis", "class_labels.csv")
ARMS = ("random", "smile", "smile6x4", "smilehyb", "smilelocal", "typiclust")
NAMES = dict(random="Random", smile="SMILE", smile6x4="SMILE-6x4", smilehyb="Hybrid", smilelocal="SMILE-Local",
             typiclust="TypiClust")
CLASSES = (1, 2, 3, 4, 5, 6)
F1_CLASSES = (3, 4)                 # >= 20 test images (protocol Q3)
THRESH = 300                        # small_defect_protocol.md, frozen
SHOW = (20, 50, 100)
N_RUNS, N_BUDGETS = 60, 11


def read(p, delimiter=","):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def write(p, rows):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------- labels
def cmd_labels(a):
    L = read(a.csv, ";")
    ms = read(a.mask_stats)
    assert len(L) == len(ms) and len({r["filename"] for r in L}) == len(L), "row count / duplicate filenames"
    assert [int(r["id"]) for r in ms] == list(range(len(ms))), "mask_stats ids are not 0..n-1"
    empty = np.array([int(r["gt_px"]) == 0 for r in ms])
    chk = {}
    for name, order in (("csv_order", L), ("filename_order", sorted(L, key=lambda r: r["filename"]))):
        c6 = np.array([int(r["label"]) == 6 for r in order])
        chk[name] = dict(n_empty=int(empty.sum()), n_class6=int(c6.sum()), empty_on_class6=int((empty & c6).sum()),
                         empty_on_other=int((empty & ~c6).sum()),
                         class6_nonempty_ids=[int(i) for i in np.where(c6 & ~empty)[0]] if name == "filename_order" else None)
    os.makedirs(a.out_dir, exist_ok=True)
    order = sorted(L, key=lambda r: r["filename"])
    write(os.path.join(a.out_dir, "class_labels.csv"),
          [dict(id=i, filename=r["filename"], label=int(r["label"]), split=m["split"], gt_px=int(m["gt_px"]))
           for i, (r, m) in enumerate(zip(order, ms))])
    json.dump(chk, open(os.path.join(a.out_dir, "order_check.json"), "w"), indent=1)
    print(json.dumps(chk, indent=1))


# ---------------------------------------------------------------------------- analyse
def load_sets(roots):
    """(arm, seed, budget) -> labelled ids. train_ids / val_ids are append-only, so a prefix is the earlier set."""
    out = {}
    for root in roots:
        for sp in sorted(glob.glob(os.path.join(root, "*_rs*", "state.json"))):
            arm, seed = os.path.basename(os.path.dirname(sp)).rsplit("_rs", 1)
            if arm not in ARMS:
                continue
            st = json.load(open(sp))
            for h in st["history"]:
                ids = st["train_ids"][:h["n_train"]] + st["val_ids"][:h["n_val"]]
                key = (arm, int(seed), h["n_labeled"])
                assert len(set(ids)) == h["n_labeled"], key
                assert key not in out, f"{key} found twice"
                out[key] = np.array(ids)
    return out


def load_scores(d):
    """(arm, seed, budget) -> dict of per-image arrays ordered by id."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*_rs*_r*.csv"))):
        P = sorted(read(p), key=lambda r: int(r["id"]))
        arm, seed = P[0]["run"].rsplit("_rs", 1)
        out[(arm, int(seed), int(P[0]["budget"]))] = {
            k: np.array([float(r[k]) for r in P]) for k in P[0] if k not in ("run", "budget")}
    return out


def paired(x, ref):
    d = np.asarray(x) - np.asarray(ref)
    return dict(delta=float(d.mean()), sd=float(d.std(ddof=1)), higher=int((d > 0).sum()), lower=int((d < 0).sum()))


def cmd_analyse(a):
    lab = read(a.labels)
    cls = np.array([int(r["label"]) for r in lab])
    px = np.array([int(r["gt_px"]) for r in lab])
    pool = np.array([r["split"] == "pool" for r in lab])
    sets, sc = load_sets(a.runs), load_scores(a.per_image)
    assert len(sets) == len(sc) == N_RUNS * N_BUDGETS and set(sets) == set(sc), (len(sets), len(sc))
    budgets = sorted({k[2] for k in sc})
    seeds = sorted({k[1] for k in sc})
    tid = sc[("random", 0, 4)]["id"].astype(int)
    assert np.array_equal(np.sort(tid), np.where(~pool)[0]), "per-image ids are not the test split"
    gt = sc[("random", 0, 4)]["gt_px"]
    assert all(np.array_equal(s["id"], tid) and np.array_equal(s["gt_px"], gt) for s in sc.values())
    tc = cls[tid]
    size = np.where(gt == 0, "empty", np.where(gt <= THRESH, "small", "large"))
    R = {}

    # known totals: label sets and scores must reproduce the committed v2 table
    mx = 0.0
    for r in read(os.path.join(RES, "v2", "eval", "v2_long.csv")):
        k = (r["strategy"], int(r["seed"]), int(r["budget"]))
        mx = max(mx, abs(sc[k]["f1_a50"].mean() - float(r["f1_all_a50"])),
                 abs(sc[k]["f1_a50"][size == "small"].mean() - float(r["f1_small_a50"])))
        if r["labelled_empty"] != "":
            assert int((px[sets[k]] == 0).sum()) == int(r["labelled_empty"]), k
            p = px[sets[k]]
            assert int(((p > 0) & (p <= THRESH)).sum()) == int(r["labelled_small"]), k
    R["check_vs_v2_long_max_abs_diff"] = mx
    assert mx < 1e-9, mx

    # Q1
    share = {c: float((cls[pool] == c).mean()) for c in CLASSES}
    comp, q1 = [], {}
    for (arm, s, b), ids in sorted(sets.items()):
        cnt = {c: int((cls[ids] == c).sum()) for c in CLASSES}
        comp.append(dict(strategy=arm, seed=s, budget=b, **{f"class{c}": cnt[c] for c in CLASSES},
                         n_classes=sum(v > 0 for v in cnt.values())))
    C = {(r["strategy"], r["seed"], r["budget"]): r for r in comp}
    for b in SHOW:
        q1[b] = dict(expected={c: b * share[c] for c in CLASSES})
        for arm in ARMS:
            q1[b][arm] = {}
            for key in [f"class{c}" for c in CLASSES] + ["n_classes"]:
                v = [C[(arm, s, b)][key] for s in seeds]
                rd = [C[("random", s, b)][key] for s in seeds]
                q1[b][arm][key] = dict(mean=float(np.mean(v)), min=min(v), max=max(v), **paired(v, rd))
    R["q1"] = q1

    # Q2 (all 4,591 images, full-width mask px)
    q2 = {}
    for c in CLASSES:
        p = px[(cls == c)]
        ne = p[p > 0]
        q2[c] = dict(n=len(p), n_empty=int((p == 0).sum()), n_small=int(((p > 0) & (p <= THRESH)).sum()),
                     q25=float(np.percentile(ne, 25)) if len(ne) else None,
                     median=float(np.median(ne)) if len(ne) else None,
                     q75=float(np.percentile(ne, 75)) if len(ne) else None)
    R["q2"] = q2

    # Q3
    def curve(arm, fn):
        return np.array([np.mean([fn(sc[(arm, s, b)]) for b in budgets]) for s in seeds])

    def f1_mean(m, col):
        return lambda S: S[col][m].mean()

    def iou(m, A):
        def f(S):
            tp, pp = S[f"tp_a{A}"][m].sum(), S[f"pred_px_a{A}"][m].sum()
            return tp / (pp + S["gt_px"][m].sum() - tp)
        return f

    def fpr(A):
        m = (tc == 6) & (gt == 0)
        return lambda S: (S[f"pred_px_a{A}"][m] > 0).mean()
    fns = {}
    for A in (50, 0):
        for c in F1_CLASSES:
            fns[f"f1_class{c}_a{A}"] = f1_mean(tc == c, f"f1_a{A}")
            fns[f"iou_class{c}_a{A}"] = iou(tc == c, A)
            for sz in ("small", "large"):
                m = (tc == c) & (size == sz)
                if m.sum() >= 5:
                    fns[f"f1_class{c}_{sz}_a{A}"] = f1_mean(m, f"f1_a{A}")
        fns[f"fpr_class6_a{A}"] = fpr(A)
        for c in (1, 2):                                             # listed only, no claim (protocol section 2)
            fns[f"f1_class{c}_a{A}"] = f1_mean(tc == c, f"f1_a{A}")
    q3, per_seed = {}, []
    for name, fn in fns.items():
        V = {arm: curve(arm, fn) for arm in ARMS}
        q3[name] = {arm: dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), **{f"vs_random_{k}": x for k, x in
                    paired(v, V["random"]).items()}) for arm, v in V.items()}
        per_seed += [dict(metric=name, strategy=arm, seed=s, value=float(v[i])) for arm, v in V.items()
                     for i, s in enumerate(seeds)]
    R["q3"] = q3

    # Added AFTER seeing Q3 (not in the protocol): does the pooled-IoU gain over Random come from class 4?
    R["iou_without_class4"] = {}
    for name, m in (("all 500 images", np.ones(len(tc), bool)), ("without class 4 (471 images)", tc != 4)):
        V = {arm: curve(arm, iou(m, 50)) for arm in ARMS}
        R["iou_without_class4"][name] = {arm: dict(mean=float(v.mean()), **paired(v, V["random"])) for arm, v in V.items()}

    # Q4: class x size on the test images, and who carries the small-image deficit
    R["q4_counts"] = {str(c): {z: int(((tc == c) & (size == z)).sum()) for z in ("small", "large", "empty")} for c in CLASSES}
    R["class6_nonempty_test_ids"] = [int(i) for i in tid[(tc == 6) & (gt > 0)]]
    mean_img = {arm: np.mean([sc[(arm, s, b)]["f1_a50"] for s in seeds for b in budgets], axis=0) for arm in ARMS}
    sm = size == "small"
    q4 = {}
    for arm in ARMS[1:]:
        d = mean_img[arm] - mean_img["random"]
        q4[arm] = dict(total_small_mean=float(d[sm].mean()))
        for c in CLASSES:
            m = sm & (tc == c)
            if m.any():
                ds, im = float(d[m].sum() / d[sm].sum()), float(m.sum() / sm.sum())
                q4[arm][str(c)] = dict(n=int(m.sum()), image_share=im, deficit_share=ds, mean_delta=float(d[m].mean()),
                                       concentrates=bool(m.sum() >= 5 and ds >= 1.5 * im))
    R["q4"] = q4

    os.makedirs(a.out_dir, exist_ok=True)
    write(os.path.join(a.out_dir, "composition.csv"), comp)
    write(os.path.join(a.out_dir, "class_metrics_per_seed.csv"), per_seed)
    write(os.path.join(a.out_dir, "test_images_by_class.csv"),
          [dict(id=int(i), label=int(c), gt_px_cols0_253=int(g), size=z,
                **{f"mean_f1_{arm}": round(float(mean_img[arm][j]), 6) for arm in ARMS})
           for j, (i, c, g, z) in enumerate(zip(tid, tc, gt, size))])
    json.dump(R, open(os.path.join(a.out_dir, "class_analysis.json"), "w"), indent=1)
    md = tables(R)
    open(os.path.join(a.out_dir, "class_tables.md"), "w").write(md)
    print(md)


def tables(R):
    o = ["# Per-class tables (generated by class_analysis.py; exploratory)", ""]
    for b in SHOW:
        q = R["q1"][b]
        o += [f"## Images per class in the label set at {b} labels: mean over 10 seeds (min-max)", "",
              "| | " + " | ".join(f"class {c}" for c in CLASSES) + " | classes covered |", "|---" * 8 + "|",
              "| Uniform draw, expected | " + " | ".join(f"{q['expected'][c]:.2f}" for c in CLASSES) + " | |"]
        for arm in ARMS:
            o.append(f"| {NAMES[arm]} | " + " | ".join(f"{q[arm][k]['mean']:.1f} ({q[arm][k]['min']}-{q[arm][k]['max']})"
                     for k in [f"class{c}" for c in CLASSES] + ["n_classes"]) + " |")
        o.append("")
    q = R["q1"][100]
    o += ["## Selection vs Random at 100 labels: mean difference (seeds higher / lower)", "",
          "| | " + " | ".join(f"class {c}" for c in CLASSES) + " |", "|---" * 7 + "|"]
    for arm in ARMS[1:]:
        o.append(f"| {NAMES[arm]} | " + " | ".join("{delta:+.1f} ({higher}/{lower})".format(**q[arm][f"class{c}"])
                 for c in CLASSES) + " |")
    o += ["", "## Defect size by class (all 4,591 images; px at 256 x 256)", "",
          "| class | images | empty | small (1-300) | small share | q25 | median | q75 |", "|---" * 8 + "|"]
    for c, v in R["q2"].items():
        o.append(f"| {c} | {v['n']} | {v['n_empty']} | {v['n_small']} | {v['n_small'] / v['n']:.1%} | {v['q25']:.0f} | "
                 f"{v['median']:.0f} | {v['q75']:.0f} |")
    o += ["", "## Test images, class x size (GT cropped to columns 0-253)", "", "| class | small | large | empty |", "|---" * 4 + "|"]
    o += [f"| {c} | {v['small']} | {v['large']} | {v['empty']} |" for c, v in R["q4_counts"].items()]
    o += ["", f"Non-empty class-6 test images: {R['class6_nonempty_test_ids'] or 'none'}", "",
          "## Curve means over 11 budgets, mean over 10 seeds; in brackets difference to Random and seeds higher / lower", "",
          "| metric | " + " | ".join(NAMES[x] for x in ARMS) + " |", "|---" * 7 + "|"]
    for m, v in R["q3"].items():
        o.append(f"| {m} | {v['random']['mean']:.3f} | " + " | ".join(
            f"{v[x]['mean']:.3f} ({v[x]['vs_random_delta']:+.3f}, {v[x]['vs_random_higher']}/{v[x]['vs_random_lower']})"
            for x in ARMS[1:]) + " |")
    o += ["", "## Share of the small-image F1 difference to Random carried by each class", "",
          "| arm | mean difference, 36 images | class | n | image share | difference share | mean difference | concentrates |",
          "|---" * 8 + "|"]
    for arm, v in R["q4"].items():
        for c, w in v.items():
            if c != "total_small_mean":
                o.append(f"| {NAMES[arm]} | {v['total_small_mean']:+.3f} | {c} | {w['n']} | {w['image_share']:.0%} | "
                         f"{w['deficit_share']:.0%} | {w['mean_delta']:+.3f} | {'yes' if w['concentrates'] else 'no'} |")
    o += ["", "## Added after seeing the results: pooled IoU (ign|50, curve mean) with and without class 4", "",
          "| test images | " + " | ".join(NAMES[x] for x in ARMS) + " |", "|---" * 7 + "|"]
    for m, v in R["iou_without_class4"].items():
        o.append(f"| {m} | {v['random']['mean']:.4f} | " + " | ".join(
            f"{v[x]['mean']:.4f} ({v[x]['delta']:+.4f}, {v[x]['higher']}/{v[x]['lower']})" for x in ARMS[1:]) + " |")
    return "\n".join(o) + "\n"


def cmd_figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V = {(r["metric"], r["strategy"], int(r["seed"])): float(r["value"])
         for r in read(os.path.join(a.out_dir, "class_metrics_per_seed.csv"))}
    panels = (("f1_class3_small_a50", "Class 3, small defects (35 images)"),
              ("f1_class3_large_a50", "Class 3, large defects (404 images)"),
              ("f1_class4_a50", "Class 4, all large (29 images)"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), dpi=200, sharey=True, sharex=True)
    for ax, (m, t) in zip(axes, panels):
        for y, arm in enumerate(ARMS[1:]):
            d = np.array([V[(m, arm, s)] - V[(m, "random", s)] for s in range(10)])
            ax.scatter(d, np.full(10, y), s=22, c="#9dc8f7", linewidths=0.6, edgecolors="white", zorder=2)
            ax.scatter(d.mean(), y, s=64, c="#1757ac", marker="D", linewidths=1, edgecolors="white", zorder=3)
            ax.annotate(f"{d.mean():+.3f}", (d.mean(), y), xytext=(0, 8), textcoords="offset points", ha="center",
                        fontsize=8, color="#333333")
        ax.axvline(0, color="#8a8a86", lw=1, zorder=1)
        ax.set_title(t, fontsize=10, loc="left")
        ax.set_yticks(range(5), [NAMES[x] for x in ARMS[1:]])
        ax.set_ylim(4.5, -0.7)
        ax.grid(axis="x", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[1].set_xlabel("Per-image F1 minus Random, same seed (curve mean, ign|50). Dots: 10 seeds, diamond: mean", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "delta_f1_by_class.png"))


# ---------------------------------------------------------------------------- verify (pixel level)
def cmd_verify(a):
    """Compare each original file (filename order) with the pkl image of the same index. Independent of the exact
    resize used for the pkl: 32x32 block means are correlated, and each original must match its own index best."""
    from PIL import Image
    lab = read(a.labels)
    X = np.load(os.path.join(a.cache_dir, "images_u8.npy"), mmap_mode="r")
    Y = np.load(os.path.join(a.cache_dir, "masks_u8.npy"), mmap_mode="r")
    n = len(lab)
    assert len(X) == len(Y) == n

    def index(sub, exts):
        f = {}
        for e in exts:
            for p in glob.glob(os.path.join(a.orig, "**", sub, "*" + e), recursive=True):
                f[os.path.splitext(os.path.basename(p))[0]] = p
        return f
    fi, fm = index("images", (".jpg", ".jpeg", ".png")), index("masks", (".png",))
    names = [r["filename"] for r in lab]
    miss = [x for x in names if x not in fi or x not in fm]
    assert not miss, f"{len(miss)} files not found under {a.orig}, e.g. {miss[:3]}"

    def thumb(g):
        return np.asarray(g, np.float32).reshape(32, 8, 32, 8).mean((1, 3)).ravel()

    def z(A):
        A = A - A.mean(1, keepdims=True)
        return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    T, P = np.empty((n, 1024), np.float32), np.empty((n, 1024), np.float32)
    frac, sizes, vals = np.empty(n), {}, set()
    for i, x in enumerate(names):
        with Image.open(fi[x]) as im:
            sizes[str(im.size)] = sizes.get(str(im.size), 0) + 1
            T[i] = thumb(im.convert("L").resize((256, 256), Image.BILINEAR))
        with Image.open(fm[x]) as im:
            m = np.asarray(im.convert("L"))
        vals |= set(np.unique(m).tolist())
        frac[i] = (m > 127).mean() if m.max() > 1 else (m > 0).mean()
        P[i] = thumb(X[i])
    T, P = z(T), z(P)
    own = (T * P).sum(1)
    S = [T[i:i + 512] @ P.T for i in range(0, n, 512)]
    best, top = np.concatenate([x.argmax(1) for x in S]), np.concatenate([x.max(1) for x in S])
    good = top - own < 0.002                                             # own index is best, or tied with a near-duplicate
    pf = np.array([np.asarray(Y[i]).mean() for i in range(n)])
    csv_rank = np.random.default_rng(0).permutation(n)                   # chance level for the same statistic
    ok = bool(good.mean() > 0.99 and own.min() > 0.9 and np.abs(frac - pf).max() < 0.01)
    res = dict(n=n, original_sizes=sizes, mask_values=sorted(vals)[:10], own_corr_min=float(own.min()),
               own_corr_median=float(np.median(own)), best_match_is_own_index=int((best == np.arange(n)).sum()), best_or_tied=int(good.sum()),
               not_own=[dict(id=int(i), best=int(best[i]), own_corr=float(own[i])) for i in np.where(~good)[0][:20]],
               mask_fraction_max_abs_diff=float(np.abs(frac - pf).max()),
               shuffled_corr_median=float(np.median((T * P[csv_rank]).sum(1))), order_confirmed=ok)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "order_verify.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("ORDER CONFIRMED" if ok else "ORDER NOT CONFIRMED -> do not use the class results")


# ---------------------------------------------------------------------------- features (Q5)
def cmd_features(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_samples
    from sklearn.neighbors import NearestNeighbors
    F = np.load(a.features).astype(np.float32)
    cls = np.array([int(r["label"]) for r in read(a.labels)])
    assert len(F) == len(cls), (F.shape, len(cls))
    s = silhouette_samples(F, cls, metric="cosine")
    perm = [float(silhouette_samples(F, np.random.default_rng(i).permutation(cls), metric="cosine").mean()) for i in range(5)]
    nb = NearestNeighbors(n_neighbors=11, metric="cosine").fit(F).kneighbors(F, return_distance=False)
    agree = np.array([(cls[[j for j in row if j != i][:10]] == cls[i]).mean() for i, row in enumerate(nb)])
    Z = (F - F.mean(0)) / (F.std(0) + 1e-8)                              # as smile_core: scale -> PCA 50 -> t-SNE
    E = TSNE(n_components=2, perplexity=30.0, init="pca", random_state=0).fit_transform(
        PCA(50, random_state=0).fit_transform(Z))
    res = dict(silhouette_overall=float(s.mean()), silhouette_macro=float(np.mean([s[cls == c].mean() for c in CLASSES])),
               silhouette_shuffled_labels=perm,
               per_class={str(c): dict(n=int((cls == c).sum()), silhouette=float(s[cls == c].mean()),
                                       knn10_same_class=float(agree[cls == c].mean()), base_rate=float((cls == c).mean()))
                          for c in CLASSES},
               note="t-SNE over all 4,591 images with one seed; SMILE itself embeds only the remaining pool at each step")
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "feature_classes.json"), "w"), indent=1)
    np.savetxt(os.path.join(a.out_dir, "tsne_xy.csv"), np.c_[np.arange(len(E)), cls, E], delimiter=",",
               header="id,label,x,y", comments="", fmt=["%d", "%d", "%.4f", "%.4f"])
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), dpi=200)             # one panel per class: 6 hues are not CVD-safe
    for ax, c in zip(axes.ravel(), CLASSES):
        ax.scatter(*E.T, s=2, c="#d9d8d3", linewidths=0)
        ax.scatter(*E[cls == c].T, s=3 if c == 3 else 12, c="#257de0", linewidths=0)
        ax.set_title(f"Class {c} (n = {(cls == c).sum()})", fontsize=10, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#e1e0d9")
    fig.suptitle("t-SNE of the ResNet18 features used by SMILE; blue = named class, grey = all images", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "tsne_by_class.png"))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "analyse", "figure", "verify", "features"])
    ap.add_argument("--csv")
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--mask_stats", default=MASK_STATS)
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--per_image")
    ap.add_argument("--orig")
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--features")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    dict(labels=cmd_labels, analyse=cmd_analyse, figure=cmd_figure, verify=cmd_verify, features=cmd_features)[a.cmd](a)


if __name__ == "__main__":
    main()
