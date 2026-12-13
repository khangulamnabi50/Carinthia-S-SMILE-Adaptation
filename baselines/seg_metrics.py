"""
seg_metrics.py -- numpy re-implementation of al_pipeline.evaluate() + empty/non-empty breakdown.

Matches al_pipeline.evaluate() exactly (same definitions, same edge cases):
  * defect_f1_mean : per-image defect-class F1 (= Dice), averaged over images.
                     Edge case: GT empty AND pred empty -> F1 = 1.0 ("both empty -> perfect").
                     GT empty, pred non-empty -> F1 = 0.0.  GT non-empty, pred empty -> F1 = 0.0.
  * macro_f1_mean/std : per-image mean of (defect F1 + background F1), averaged over images (np.std, ddof=0).
  * precision / recall / iou : MICRO (pixels pooled over all images), denominators clamped with max(., 1),
                     i.e. a 0/0 case is reported as 0.0 -- exactly as evaluate() does.

Breakdown extras (NOT in evaluate(), clearly named):
  * For subsets (empty-GT / non-empty-GT) a pooled metric whose denominator is 0 is reported as None
    (undefined), not 0.0. On the empty-GT subset recall is always undefined (TP+FN = 0).
  * per_image_iou_mean : per-image IoU averaged (both-empty -> 1.0, same convention as F1).
  * empty_gt_any_fp_rate : share of empty-GT images where at least one pixel is predicted defect.
  * pred_fg_fraction_mean : mean predicted-defect pixel fraction.

Inputs are boolean (or 0/1) arrays of shape (H, W) per image.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np


def per_image_counts(pred: np.ndarray, gt: np.ndarray) -> Dict[str, int]:
    p, g = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    assert p.shape == g.shape, (p.shape, g.shape)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(p.size - tp - fp - fn)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, gt_px=tp + fn, pred_px=tp + fp, n_px=int(p.size))


def _f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else 1.0          # both empty -> perfect (as al_pipeline._f1)


def _iou(tp: float, fp: float, fn: float) -> float:
    d = tp + fp + fn
    return tp / d if d > 0 else 1.0


def add_per_image_scores(row: Dict) -> Dict:
    tp, fp, fn, tn = row["tp"], row["fp"], row["fn"], row["tn"]
    row["defect_f1"] = _f1(tp, fp, fn)
    row["background_f1"] = _f1(tn, fn, fp)
    row["macro_f1"] = (row["defect_f1"] + row["background_f1"]) / 2
    row["iou_img"] = _iou(tp, fp, fn)
    row["gt_empty"] = row["gt_px"] == 0
    row["pred_empty"] = row["pred_px"] == 0
    return row


def _safe(num: float, den: float) -> Optional[float]:
    return float(num / den) if den > 0 else None


def aggregate(rows: List[Dict], strict_undefined: bool) -> Dict:
    """strict_undefined=False -> evaluate()-identical (max(den,1)); True -> None when den == 0."""
    n = len(rows)
    if n == 0:
        return dict(n_images=0)
    TP = float(sum(r["tp"] for r in rows)); FP = float(sum(r["fp"] for r in rows)); FN = float(sum(r["fn"] for r in rows))
    macro = np.array([r["macro_f1"] for r in rows]); fdef = np.array([r["defect_f1"] for r in rows])
    if strict_undefined:
        prec, rec, iou = _safe(TP, TP + FP), _safe(TP, TP + FN), _safe(TP, TP + FP + FN)
    else:
        prec, rec, iou = TP / max(TP + FP, 1.0), TP / max(TP + FN, 1.0), TP / max(TP + FP + FN, 1.0)
    empt = [r for r in rows if r["gt_empty"]]
    return dict(
        n_images=n,
        macro_f1_mean=float(macro.mean()), macro_f1_std=float(macro.std()),
        defect_f1_mean=float(fdef.mean()),
        precision=prec, recall=rec, iou=iou,
        per_image_iou_mean=float(np.mean([r["iou_img"] for r in rows])),
        pred_fg_fraction_mean=float(np.mean([r["pred_px"] / r["n_px"] for r in rows])),
        n_gt_empty=len(empt),
        empty_gt_any_fp_rate=(float(np.mean([not r["pred_empty"] for r in empt])) if empt else None),
    )


def breakdown(rows: List[Dict]) -> Dict[str, Dict]:
    """'all' uses evaluate()-identical definitions; subsets mark undefined pooled metrics as None."""
    return {
        "all": aggregate(rows, strict_undefined=False),
        "non_empty_gt": aggregate([r for r in rows if not r["gt_empty"]], strict_undefined=True),
        "empty_gt": aggregate([r for r in rows if r["gt_empty"]], strict_undefined=True),
    }


def score_masks(preds: Iterable[np.ndarray], gts: Iterable[np.ndarray], ids: Iterable[int]) -> List[Dict]:
    out = []
    for i, p, g in zip(ids, preds, gts):
        r = per_image_counts(p, g)
        r["id"] = int(i)
        out.append(add_per_image_scores(r))
    return out


def fmt_table(results: Dict[str, Dict[str, Dict]]) -> str:
    """results[method][subset] -> markdown table."""
    cols = ["n_images", "defect_f1_mean", "iou", "precision", "recall", "macro_f1_mean",
            "per_image_iou_mean", "empty_gt_any_fp_rate"]
    lines = ["| method | subset | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]

    def f(v):
        if v is None:
            return "undef"
        return str(v) if isinstance(v, int) else f"{v:.4f}"

    for m, subs in results.items():
        for s, d in subs.items():
            lines.append(f"| {m} | {s} | " + " | ".join(f(d.get(c)) for c in cols) + " |")
    return "\n".join(lines)
