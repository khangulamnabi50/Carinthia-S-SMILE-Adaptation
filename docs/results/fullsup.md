# Full-supervision upper bound: results (Kaggle T4, Dec 17 2026)

Protocol (fixed before the run): `fullsup_protocol.md`. Code: `experiments/kaggle_benchmark/fullsup.py`, run by Anurag with `notebooks/kaggle_fullsup_cell.py`. All 9 trainings (3 arms × seeds 0-2) finished in one session. Files: `fullsup/fullsup_summary.md` (script output), `fullsup/fullsup_long.csv`, `fullsup/runs/*/{history,config}.json`. Checkpoints are only in the Kaggle output.

## Checks

- Every run: 3,273 train / 818 val (whole 4,091 pool), 24 epochs, same 500 test images as V1.
- `evaluate()` vs the numpy scorer: 0.0 for `v1proto` and `long4x`. For `clean` it is ≤ 1.7e-5, which is expected because `evaluate()` reads the mirrored masks there. Scoring always uses the original GT.
- Steps: 6,144 (`v1proto`, `clean`, ~554 s training each) and 24,576 (`long4x`, ~2,056 s). This is the same step count as V1 budgets 75 and 100 (~550 s).

## 1. Upper bound (primary: cols 254-255 ignored, A = 50; mean ± SD over 3 seeds)

| arm | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate |
|---|---|---|---|---|
| **v1proto** (V1 recipe, border kept) | **0.9516 ± 0.0011** | 0.9492 ± 0.0011 | **0.9244 ± 0.0022** | 0.0000 |
| clean (border mirrored at input) | 0.9503 ± 0.0003 | 0.9478 ± 0.0004 | 0.9224 ± 0.0021 | 0.0000 |
| long4x (4× steps) | 0.9590 ± 0.0009 | 0.9570 ± 0.0009 | 0.9380 ± 0.0012 | 0.0000 |

Raw full image (A = 0) for `v1proto`: F1 0.9185 ± 0.0099, empty-GT FP rate 0.69 ± 0.21. So even with all 4,091 labels the U-Net fires on the right-edge border of empty images. The border problem does not come from small label sets. Ignoring the border fixes it (ign A = 0: F1 0.9519, FP rate 0).

## 2. Pre-registered sensitivity rules

1. **`long4x` vs `v1proto`: the rule is triggered.** F1 is +0.0074 higher (about 7 seed-SDs) and IoU is +0.0136 higher (about 6 SDs). The final train loss is also lower (~0.011 vs ~0.015). So the matched-step ceiling is compute-limited. In the paper, call `v1proto` "the full-supervision upper bound **under the V1 training budget**", not the absolute ceiling. Report `long4x` next to it.
2. **`clean` vs `v1proto`:** F1 −0.0013, IoU −0.0020. That is about 1 SD, within noise at 3 seeds. Removing the border at the input does not change the ceiling. Eval-side exclusion stays sufficient, as `edge_eval.md` found for the AL checkpoints.

## 3. V1 curves as % of the upper bound (primary variant)

`v1proto` UB = F1 0.9516, IoU 0.9244. This is the fair reference, because AL models at ≥ 41 train images had the same 6,144 steps. Below about 40 labels the V1 models got fewer steps (e.g. 46 s at 4 labels), so those ratios mix data and compute.

| budget | SMILE F1 | % UB | Random F1 | % UB | SMILE IoU | % UB | Random IoU | % UB |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.9096 | 95.6 | 0.9103 | 95.7 | 0.8085 | 87.5 | 0.8143 | 88.1 |
| 12 | 0.9302 | 97.8 | 0.9187 | 96.5 | 0.8737 | 94.5 | 0.8442 | 91.3 |
| 24 | 0.9227 | 97.0 | 0.9411 | 98.9 | 0.8872 | 96.0 | 0.8840 | 95.6 |
| 50 | 0.9321 | 97.9 | 0.9404 | 98.8 | 0.9062 | 98.0 | 0.8892 | 96.2 |
| 75 | 0.9392 | 98.7 | 0.9419 | 99.0 | 0.9104 | 98.5 | 0.8796 | 95.2 |
| 100 | 0.9320 | 97.9 | 0.9470 | 99.5 | 0.9143 | 98.9 | 0.8938 | 96.7 |

All budgets: `fullsup/fullsup_summary.md` §2. Against `long4x` at 100 labels: SMILE F1 97.2 % / IoU 97.5 %, Random F1 98.7 % / IoU 95.3 %. That comparison mixes compute, because the AL models did not get 4× steps.

What this shows:

1. **100 labels (2.4 % of the pool) reach 97.9-99.5 % of the matched-budget ceiling on per-image F1 and 96.7-98.9 % on pooled IoU.** Even 4 labels give ~96 % on per-image F1 and ~88 % on pooled IoU. Pooled IoU is the metric with headroom at low budgets.
2. The metric split from earlier results holds against the ceiling. On per-image F1, Random is closer to UB at every budget ≥ 16. On pooled IoU, SMILE is closer at every budget ≥ 12 (98.9 % vs 96.7 % at 100).
3. The headroom left at 100 labels is small: 0.005-0.02 in F1, 0.01-0.03 in IoU. Strategy differences of the same size as the seed SDs (0.003-0.018) are therefore all that is left to find in this regime.

## How to report it (H4)

- Suggested sentence: "With 100 labelled images (2.4 % of the pool), both strategies reach 97.9-99.5 % (per-image F1) and 96.7-98.9 % (pooled IoU) of a fully supervised U-Net trained with the same recipe and number of optimiser steps (F1 0.952 ± 0.001, IoU 0.924 ± 0.002, 3 seeds). A 4× longer schedule raises the ceiling to F1 0.959 / IoU 0.938, so the reference is an upper bound under a matched training budget."
- Claim boundaries: 3 seeds for UB and 5 for V1, so no significance tests. The ratios divide by a UB mean and ignore UB SD (~0.001-0.002). Same-acquisition test set only. "Full supervision" = 3,273 train images (80 % of the pool).
