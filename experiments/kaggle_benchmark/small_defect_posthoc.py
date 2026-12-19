"""Descriptive follow-up to small_defect_eval.py (not part of the frozen protocol).

Reads small_defect_results.zip contents (small_defect_long.csv + per_image/*.csv) and writes
small_pooled.csv: per run x budget, over the 36 small (1-300 px) test images, ign|50:
pixel recall, pixel precision, pooled F1, mean per-image F1, image detection rate (>=1 TP px),
number of images with zero predicted px. Prints paired SMILE-Random per-budget stats (10 seeds)
and labelled small/empty counts at 50 and 100 labels.

Usage: python small_defect_posthoc.py <unzipped_dir> <out_csv>
"""
import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def pooled(d):
    rows = []
    for f in sorted(glob.glob(f"{d}/per_image/*.csv")):
        p = pd.read_csv(f)
        st, rs = p.run.iloc[0].split("_rs")
        for b, g in p.groupby("budget"):
            s = g[(g.gt_px >= 1) & (g.gt_px <= 300)]
            tp, gt, pr = s.tp_a50.sum(), s.gt_px.sum(), s.pred_px_a50.sum()
            rec, prec = tp / gt, (tp / pr if pr else 0.0)
            rows.append(dict(strategy=st, seed=int(rs), budget=int(b), n_small=len(s),
                             recall_px=rec, precision_px=prec,
                             f1_pooled=(2 * rec * prec / (rec + prec) if rec + prec else 0.0),
                             f1_img_mean=s.f1_a50.mean(), detect_rate=(s.tp_a50 > 0).mean(),
                             zero_pred=int((s.pred_px_a50 == 0).sum())))
    return pd.DataFrame(rows)


def paired(df, col, idx):
    a = df.pivot_table(index=idx, columns="strategy", values=col)
    return a["smile"] - a["random"]


def p2(x):
    x = np.asarray(x)
    return np.nan if np.all(x == 0) else wilcoxon(x).pvalue


def main(d, out):
    r = pooled(d)
    r.to_csv(out, index=False)
    lg = pd.read_csv(f"{d}/small_defect_long.csv")
    for col in ["labelled_small", "labelled_empty"]:
        for b in (50, 100):
            x = paired(lg[lg.budget == b], col, "seed")
            for name, ss in (("0-4", x.loc[0:4]), ("5-9", x.loc[5:9]), ("0-9", x)):
                print(f"{col} @{b} seeds {name}: mean D {ss.mean():+.2f}, SMILE fewer {int((ss < 0).sum())}/{len(ss)}, "
                      f"Wilcoxon 2-sided p {p2(ss):.4f}")
    for col in ["f1_img_mean", "recall_px", "precision_px", "detect_rate"]:
        print(col)
        for b, g in r.groupby("budget"):
            x = paired(g, col, "seed")
            print(f"  {b:>3}: SMILE {g[g.strategy=='smile'][col].mean():.3f} Random {g[g.strategy=='random'][col].mean():.3f} "
                  f"D {x.mean():+.3f} median {x.median():+.3f} SMILE higher {int((x > 0).sum())}/10 p {p2(x):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
