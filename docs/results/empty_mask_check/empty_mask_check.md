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

## C. Empty-mask images in the labelled sets

Pool: 202 of 4091 images have an empty mask (4.94%). A random draw of n images is expected to contain n × that share.

| budget | smile: empty in labelled set, per seed | random: empty in labelled set, per seed | smile: defect-px fraction | random: defect-px fraction |
|---|---|---|---|---|
| 4 | [0, 0, 0, 0, 0] | [0, 0, 0, 0, 0] | 0.023 ± 0.003 | 0.030 ± 0.015 |
| 8 | [0, 0, 0, 1, 0] | [0, 1, 0, 0, 1] | 0.023 ± 0.005 | 0.027 ± 0.008 |
| 12 | [0, 0, 0, 1, 0] | [0, 2, 0, 0, 1] | 0.024 ± 0.003 | 0.022 ± 0.005 |
| 16 | [0, 0, 0, 1, 0] | [1, 2, 0, 0, 1] | 0.027 ± 0.002 | 0.021 ± 0.004 |
| 20 | [0, 0, 0, 1, 0] | [1, 2, 0, 1, 1] | 0.033 ± 0.009 | 0.021 ± 0.007 |
| 24 | [0, 0, 0, 1, 0] | [1, 2, 0, 1, 1] | 0.034 ± 0.009 | 0.022 ± 0.005 |
| 30 | [0, 0, 0, 1, 0] | [1, 4, 1, 2, 1] | 0.034 ± 0.009 | 0.021 ± 0.005 |
| 40 | [0, 0, 0, 1, 0] | [1, 4, 1, 3, 1] | 0.033 ± 0.005 | 0.022 ± 0.005 |
| 50 | [0, 0, 0, 1, 0] | [1, 4, 2, 4, 1] | 0.032 ± 0.004 | 0.023 ± 0.006 |
| 75 | [0, 0, 0, 1, 0] | [4, 6, 3, 5, 3] | 0.032 ± 0.006 | 0.025 ± 0.006 |
| 100 | [0, 0, 0, 1, 0] | [6, 7, 4, 7, 3] | 0.034 ± 0.009 | 0.025 ± 0.006 |

Pool defect-pixel fraction: 0.0259.

## D. Training-set empties vs empty-GT false positives

Spearman rho between 'empty images in the training set' and 'empty-GT test images with >= 1 predicted pixel', over all 110 run × budget models: rho = -0.339 (p = 0.000294). The models are not independent (same run, nested labelled sets), so read the p-value as descriptive only.

## E. Same question within each strategy (removes the strategy confound)

| strategy | training set | models | flag >= 20 of 24 | flag 0 | mean flagged |
|---|---|---|---|---|---|
| smile | 0 empty images | 45 | 38 | 4 | 19.6 |
| smile | >= 1 empty image | 10 | 9 | 0 | 22.3 |
| random | 0 empty images | 15 | 7 | 7 | 10.7 |
| random | >= 1 empty image | 40 | 17 | 14 | 10.9 |

