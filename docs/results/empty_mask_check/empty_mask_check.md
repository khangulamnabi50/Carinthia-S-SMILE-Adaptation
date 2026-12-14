# Empty-mask check: SMILE vs Random

Test set: 500 images, 24 with an empty GT mask. Per-image defect F1 of an empty-GT image is 1 only if the prediction is completely empty, so a single predicted pixel gives 0.

## A. Empty-GT test images that get >= 1 predicted pixel (out of 24), per seed

| budget | smile any FP | random any FP | smile FP >= 50 px | random FP >= 50 px |
|---|---|---|---|---|
| 4 | [23, 23, 24, 24, 22] | [24, 22, 22, 23, 23] | [0, 0, 0, 0, 0] | [0, 0, 0, 0, 0] |
| 8 | [23, 23, 22, 22, 23] | [22, 22, 0, 0, 22] | [22, 0, 0, 0, 0] | [0, 0, 0, 0, 0] |
| 12 | [21, 22, 23, 22, 23] | [0, 0, 0, 0, 23] | [0, 0, 22, 0, 22] | [0, 0, 0, 0, 22] |
| 16 | [23, 24, 22, 23, 23] | [0, 0, 1, 0, 23] | [0, 22, 0, 2, 22] | [0, 0, 0, 0, 20] |
| 20 | [22, 4, 24, 23, 4] | [22, 0, 0, 22, 0] | [19, 0, 20, 0, 0] | [3, 0, 0, 0, 0] |
| 24 | [8, 23, 23, 19, 22] | [1, 0, 23, 23, 0] | [0, 3, 22, 0, 0] | [0, 0, 0, 22, 0] |
| 30 | [22, 23, 23, 23, 0] | [23, 15, 2, 21, 22] | [0, 0, 22, 0, 0] | [0, 0, 0, 0, 21] |
| 40 | [22, 23, 23, 22, 23] | [23, 1, 23, 4, 0] | [0, 22, 22, 0, 0] | [0, 1, 0, 0, 0] |
| 50 | [23, 23, 23, 23, 22] | [22, 21, 19, 3, 23] | [2, 0, 2, 0, 0] | [0, 0, 0, 0, 0] |
| 75 | [22, 0, 23, 23, 0] | [0, 0, 0, 7, 0] | [0, 0, 23, 22, 0] | [0, 0, 0, 0, 0] |
| 100 | [0, 23, 23, 23, 23] | [2, 0, 23, 0, 23] | [0, 1, 0, 22, 0] | [0, 0, 1, 0, 0] |

Models (run × budget) with >= 20 of 24 empty-GT images flagged: smile 47/55, random 24/55; with 0 flagged: smile 4/55, random 21/55.

## B. Where the per-image F1 gap comes from (SMILE − Random, same seed; mean over seeds)

all = (476/500) × non-empty gap + (24/500) × empty gap

| budget | Δ F1 all | from non-empty images | from empty-GT images |
|---|---|---|---|
| 4 | -0.0043 | -0.0035 | -0.0008 |
| 8 | -0.0224 | -0.0036 | -0.0188 |
| 12 | -0.0239 | +0.0113 | -0.0352 |
| 16 | -0.0337 | +0.0027 | -0.0364 |
| 20 | -0.0262 | -0.0130 | -0.0132 |
| 24 | -0.0342 | -0.0150 | -0.0192 |
| 30 | -0.0157 | -0.0125 | -0.0032 |
| 40 | -0.0387 | -0.0139 | -0.0248 |
| 50 | -0.0165 | -0.0061 | -0.0104 |
| 75 | -0.0248 | -0.0004 | -0.0244 |
| 100 | -0.0225 | -0.0049 | -0.0176 |

(Labelled-set part skipped: no mask_stats.csv given.)

