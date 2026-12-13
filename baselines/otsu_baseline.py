"""
otsu_baseline.py -- CPU-only Otsu thresholding baseline + empty/non-empty mask breakdown
on the SAME 500-image test split as the AL study (make_splits(n, 500, 42) from smile_core.py).

Reads the uint8 memmap cache that the AL pipeline trains/evaluates on (build_cache output), so
pixels are identical to what the U-Net saw (model input = uint8 / 255).

Methods (all unsupervised per image except where stated):
  otsu_bright         defect = pixels  > Otsu threshold
  otsu_dark           defect = pixels <= Otsu threshold
  otsu_pool_polarity  one global polarity, chosen by mean defect-F1 on the POOL (uses pool GT for 1 bit;
                      test GT never touched). Equals bright or dark; reported so the choice is not test-tuned.
  otsu_ORACLE_polarity  per-image polarity chosen with TEST GT (upper bound for "Otsu + right polarity").
                      ORACLE -- not a valid baseline, only a ceiling.

Empty-mask convention (same as al_pipeline.evaluate): GT empty & pred empty -> F1 = 1; GT empty & pred
non-empty -> F1 = 0. See seg_metrics.py for subset definitions.

Usage (Colab, after the cache exists):
  python otsu_baseline.py --code_dir /content --cache_dir /content/cache --out_dir /content/drive/MyDrive/al_smile_runs/baselines/otsu
  # or let it build the cache from the pickle:
  python otsu_baseline.py --code_dir /content --pkl /content/drive/MyDrive/carinthia_s_full.pkl --cache_dir /content/cache --out_dir ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics import add_per_image_scores, breakdown, fmt_table, per_image_counts  # noqa: E402


def otsu_threshold_u8(img: np.ndarray) -> int:
    """Otsu on a uint8 image, 256-bin histogram. Returns t such that class0 = img <= t, class1 = img > t.
    Same convention and tie-breaking (first argmax) as skimage.filters.threshold_otsu on integer images.
    Constant image -> returns its value (prediction 'bright' is then empty)."""
    a = np.asarray(img)
    assert a.dtype == np.uint8, a.dtype
    lo, hi = int(a.min()), int(a.max())
    if lo == hi:
        return lo
    hist = np.bincount(a.ravel(), minlength=256)[lo:hi + 1].astype(np.float64)
    centers = np.arange(lo, hi + 1, dtype=np.float64)
    w1 = np.cumsum(hist)                       # weight of class <= t
    w2 = np.cumsum(hist[::-1])[::-1]           # weight of class >= t
    m1 = np.cumsum(hist * centers) / w1
    m2 = (np.cumsum((hist * centers)[::-1]) / w2[::-1])[::-1]
    var12 = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return int(centers[:-1][np.argmax(var12)])


def load_data(args):
    sys.path.insert(0, args.code_dir)
    from smile_core import build_cache, make_splits   # exact same split code as the AL study
    meta_p = os.path.join(args.cache_dir, "meta.json")
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
    elif args.pkl:
        meta = build_cache(args.pkl, args.cache_dir)
    else:
        raise FileNotFoundError(f"{meta_p} missing and --pkl not given")
    X = np.load(meta["img_path"], mmap_mode="r")
    Y = np.load(meta["msk_path"], mmap_mode="r")
    pool, test = make_splits(meta["n"], args.n_test, args.seed)
    return meta, X, Y, pool, test


def dataset_stats(Y, pool, test) -> dict:
    gt_px = np.array([int(np.count_nonzero(Y[i])) for i in range(len(Y))])
    npx = int(Y.shape[1] * Y.shape[2])

    def s(ids):
        g = gt_px[ids]
        return dict(n_images=int(len(ids)), n_empty_gt=int((g == 0).sum()),
                    frac_empty_gt=float((g == 0).mean()),
                    defect_pixel_fraction=float(g.sum() / (len(ids) * npx)),
                    defect_pixel_fraction_nonempty_mean=float((g[g > 0] / npx).mean()) if (g > 0).any() else None,
                    gt_px_median_nonempty=float(np.median(g[g > 0])) if (g > 0).any() else None)
    return dict(all=s(np.arange(len(Y))), pool=s(pool), test=s(test))


def otsu_rows(X, Y, ids, tag=""):
    """Per-image rows for bright and dark polarity (+ threshold)."""
    bright, dark, t0 = [], [], time.time()
    for k, i in enumerate(ids):
        if k % 500 == 0:
            print(f"   otsu {tag}: {k}/{len(ids)}  ({time.time() - t0:.0f}s)", flush=True)
        img, gt = np.asarray(X[i]), np.asarray(Y[i]) > 0
        t = otsu_threshold_u8(img)
        pb = img > t
        for lst, p in ((bright, pb), (dark, ~pb)):
            r = per_image_counts(p, gt)
            r.update(id=int(i), otsu_t=t)
            lst.append(add_per_image_scores(r))
    return bright, dark


def _prefer_bright(b, d) -> bool:
    """ORACLE per-image polarity: higher defect F1 wins; on a tie (e.g. empty GT, where both polarities
    score F1 = 0) the polarity with FEWER predicted pixels (= fewer FPs) wins; exact tie -> bright."""
    if b["defect_f1"] != d["defect_f1"]:
        return b["defect_f1"] > d["defect_f1"]
    return b["pred_px"] <= d["pred_px"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_dir", default="/content", help="folder containing smile_core.py")
    ap.add_argument("--cache_dir", default="/content/cache")
    ap.add_argument("--pkl", default=None)
    ap.add_argument("--out_dir", default="/content/drive/MyDrive/al_smile_runs/baselines/otsu")
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_pool", action="store_true", help="skip pool-side polarity selection")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    print("loading cache (builds it from the pickle if /cache/meta.json is missing: several minutes)", flush=True)
    meta, X, Y, pool, test = load_data(args)
    print(f"cache: n={meta['n']} {meta['h']}x{meta['w']}  pool={len(pool)} test={len(test)}  "
          f"test ids head={test[:5].tolist()}")

    stats = dataset_stats(Y, pool, test)
    print(f"dataset stats done ({time.time() - t0:.0f}s)", flush=True)
    print("empty GT masks:", {k: f"{v['n_empty_gt']}/{v['n_images']}" for k, v in stats.items()})

    tb, td = otsu_rows(X, Y, test, "test")
    oracle = [b if _prefer_bright(b, d) else d for b, d in zip(tb, td)]

    pool_choice = None
    if not args.skip_pool:
        pb, pd_ = otsu_rows(X, Y, pool, "pool")
        f_b, f_d = np.mean([r["defect_f1"] for r in pb]), np.mean([r["defect_f1"] for r in pd_])
        pool_choice = dict(pool_defect_f1_bright=float(f_b), pool_defect_f1_dark=float(f_d),
                           chosen="bright" if f_b >= f_d else "dark")
        print("pool polarity selection:", pool_choice)

    results = {"otsu_bright": breakdown(tb), "otsu_dark": breakdown(td)}
    if pool_choice:
        results["otsu_pool_polarity(" + pool_choice["chosen"] + ")"] = breakdown(tb if pool_choice["chosen"] == "bright" else td)
    results["otsu_ORACLE_polarity"] = breakdown(oracle)

    # per-image CSV (test)
    import csv
    with open(os.path.join(args.out_dir, "otsu_test_per_image.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "otsu_t", "gt_px", "gt_empty", "bright_pred_px", "bright_defect_f1", "bright_iou",
                    "dark_pred_px", "dark_defect_f1", "dark_iou", "oracle_polarity"])
        for b, d in zip(tb, td):
            w.writerow([b["id"], b["otsu_t"], b["gt_px"], int(b["gt_empty"]), b["pred_px"], f"{b['defect_f1']:.6f}",
                        f"{b['iou_img']:.6f}", d["pred_px"], f"{d['defect_f1']:.6f}", f"{d['iou_img']:.6f}",
                        "bright" if _prefer_bright(b, d) else "dark"])

    out = dict(split=dict(n_total=meta["n"], n_test=len(test), seed=args.seed,
                          test_ids_sha=__import__("hashlib").md5(test.tobytes()).hexdigest()),
               dataset_stats=stats, pool_polarity_selection=pool_choice,
               oracle_bright_share=float(np.mean([_prefer_bright(b, d) for b, d in zip(tb, td)])),
               oracle_tiebreak="higher defect F1; tie -> fewer predicted pixels (v2, Dec 13 2026)",
               results=results, runtime_s=round(time.time() - t0, 1),
               notes="'all' rows use al_pipeline.evaluate() definitions; subset rows report undefined pooled "
                     "metrics as null. ORACLE uses test GT and is an upper bound only.")
    json.dump(out, open(os.path.join(args.out_dir, "otsu_results.json"), "w"), indent=2)
    table = fmt_table(results)
    open(os.path.join(args.out_dir, "otsu_results.md"), "w").write(table + "\n")
    print("\n" + table)
    print(f"\nsaved -> {args.out_dir}  ({out['runtime_s']} s)")


if __name__ == "__main__":
    main()
