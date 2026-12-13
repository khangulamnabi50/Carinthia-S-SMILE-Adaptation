# Phase 2 / Step 1: CPU sanity baselines

| File | What it does | Needs |
| :--- | :--- | :--- |
| `seg_metrics.py` | numpy re-implementation of `al_pipeline.evaluate()` plus the empty/non-empty breakdown | numpy |
| `otsu_baseline.py` | Otsu on the fixed 500-image test split (`make_splits(n, 500, 42)`), dataset empty-mask counts | numpy, `smile_core.py` (+ sklearn/scipy via its imports) |
| `model_breakdown.py` | same breakdown for saved `unet_roundXX.pth` checkpoints, cross-checked against `history.json` | torch, `al_pipeline.py`, `smile_core.py` |
| `../notebooks/phase2_step1_baselines_cell.py` | one Colab cell that runs all of the above from Drive | Colab + Drive |

## Metric definitions (identical to `al_pipeline.evaluate()` for the `all` rows)

- **defect_f1_mean**: per-image defect F1 (= Dice), averaged over images. GT empty and pred empty gives 1.0. GT empty and pred non-empty gives 0.0.
- **macro_f1_mean / std**: per-image mean of defect F1 and background F1, averaged over images.
- **precision / recall / iou**: micro (pixels pooled over the subset), `max(den, 1)` clamp as in `evaluate()`.

## Breakdown rows (not in `evaluate()`)

- `non_empty_gt` / `empty_gt` subsets: a pooled metric whose denominator is 0 is reported as `null` ("undef") instead of 0. On `empty_gt`, recall is always undefined, and defect F1 is 1 only when the prediction is completely empty. So on that subset, `defect_f1_mean = 1 - empty_gt_any_fp_rate`.
- `empty_gt_any_fp_rate`: share of empty-GT images with at least one predicted defect pixel.
- `per_image_iou_mean`: per-image IoU averaged (both empty gives 1.0).

## Otsu variants

- `otsu_bright`: defect = `img > t`; `otsu_dark`: defect = `img <= t` (`t` = per-image Otsu on the uint8 cache, 256 bins; matches `skimage.filters.threshold_otsu`).
- `otsu_pool_polarity`: a single global polarity picked by mean defect F1 on the **pool** (test GT not used).
- `otsu_ORACLE_polarity`: per-image polarity picked with **test GT**. This is an upper bound only, not a baseline.

Otsu always splits a non-constant image into two classes, so it predicts defect pixels on every empty-GT image. Expect `empty_gt_any_fp_rate` close to 1 for Otsu. This is a property of the method, not a bug.
