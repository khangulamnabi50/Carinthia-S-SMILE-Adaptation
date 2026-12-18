# Small-defect check on all 10 seeds: protocol (fixed Dec 18 2026, before any ign|50 per-image data exist)

Origin: the exploratory split in `ten_seed.md` (seeds 5-9, raw scoring) suggested that SMILE's per-image F1 deficit
on non-empty images comes from the test images with small defects. The 300 px threshold and the direction were found by
looking at seeds 5-9. This document freezes them **before** the per-image `ign|50` scores of any seed are computed.
Seeds 0-4 (V1) were never looked at per image, so they are the **confirmation set**.

Code: `experiments/kaggle_benchmark/small_defect_eval.py`; cell: `notebooks/kaggle_small_defect_cell.py`.

## Fixed definitions

| Item | Setting |
| :--- | :--- |
| Models | the saved final-epoch checkpoints of all 20 runs (SMILE, Random × seeds 0-9), 11 budgets each = 220 models |
| Scoring | primary `ign|50`, exactly as `edge_eval.py`: prediction and GT cropped to columns 0-253, then predicted components < 50 px removed (8-connectivity). `ign|0` is computed next to it |
| Size groups | by the **cropped** GT of the 500 test images: *small* = 1-300 defect px, *large* = > 300 px, *empty* = 0 px. The threshold is fixed at 300 and will not be changed |
| Per-run quantity | mean per-image defect F1 over the small images, averaged over the 11 budgets (curve mean); same for large |
| Paired Δ | SMILE − Random, same seed |

## Tests

| | Seeds | Test | Rule |
| :--- | :--- | :--- | :--- |
| **C1 (confirmation)** | 0-4 | exact Wilcoxon signed-rank, **one-sided** (SMILE lower), on the small-image Δ | confirmed if p < 0.05. With n = 5 this happens only if SMILE is lower in 5/5 seeds (p = 0.031). Direction fixed from seeds 5-9 |
| C2 (descriptive) | 0-4 | same on the large-image Δ, two-sided | reported, no decision |
| All seeds | 0-9 | small and large Δ: mean ± SD, wins, exact Wilcoxon two-sided, paired bootstrap 95 % CI (10,000, rng 12345) | descriptive. Seeds 5-9 generated the hypothesis, so the n = 10 p-value is not confirmatory |

Also reported, without tests: per seed × budget small-image F1 and the number of small test images with zero predicted
pixels; the number of **labelled** small-defect images per run and budget (full-image mask px 1-300, from
`empty_mask_check/mask_stats.csv`); and a check that the per-image F1 averaged over all 500 images equals the committed
`edge_eval` `ign|50` value of every model. On GPU (same fp16 autocast as `edge_eval`) the max abs diff must be < 1e-9. On CPU the forward pass runs in fp32, so a few borderline pixels can flip; there the limit is 5e-3 (about 2 of 500 images changing) and the diff is reported. Above the limit, or with any model missing, the run is invalid.

## What can be claimed

- C1 confirmed: "In an independent set of 5 seeds, SMILE's F1 on small-defect test images (≤ 300 px) was lower than
  Random's in every seed", with the threshold disclosed as chosen on seeds 5-9.
- C1 not confirmed: the small-defect explanation stays an exploratory observation from seeds 5-9 only.
- Either way, the link to SMILE's label sets (fewer small-defect images) is correlational and is not tested here.

## Run steps (Kaggle)

1. New notebook → File → Import Notebook → `notebooks/kaggle_small_defect.ipynb` (one cell). Internet → On.
2. Accelerator: **None** (CPU; uses no GPU quota; estimate 3.5-6 h) or **GPU T4 x2** (estimate under 1.5 h; exact check).
   CPU time is from a measured 0.106 s per image for the AtomAI U-Net on 4 CPU threads outside Kaggle, × 220 checkpoints × 500 images.
3. + Add Input: the Carinthia-S dataset; Notebooks → Your Work → the V1 benchmark notebook; the 10-seed notebook.
4. Save Version → Save & Run All. If the last line says PAUSED, attach this notebook's own output and run again.
5. Download `small_defect_results.zip` from Output. `small_defect_summary.md` holds C1 and the tables.
