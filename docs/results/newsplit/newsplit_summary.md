# New split, seeds 10-21: pre-registered results (protocol: docs/results/newsplit_protocol.md)

| | Quantity (SMILE - Random) | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds | p | Holm | decision |
|---|---|---|---|---|---|---|---|---|
| **H1** | small-defect F1, curve mean | -0.0169 ± 0.0502 | [-0.0488, +0.0150] | [-0.0441, +0.0104] | lower 9/12 | 0.1018 (one-sided; two-sided 0.2036) | - | not confirmed |
| H2 | pooled IoU, AULC 4-50 | +0.0174 ± 0.0209 | [+0.0041, +0.0308] | [+0.0060, +0.0285] | higher 10/12 | 0.0269 | 0.0269 | SMILE higher |
| H3 | large-defect F1, curve mean, TOST ±0.01 | +0.0010 ± 0.0077 | [-0.0039, +0.0059] | [-0.0035, +0.0048] | higher 8/12 | 0.0010 | 0.0020 | equivalent |

## Sensitivity of H1 (no decision)

| variant | images | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | lower | one-sided p |
|---|---|---|---|---|---|---|
| ign\|0 (no min-area filter) | 80 | +0.0011 ± 0.0369 | [-0.0224, +0.0245] | [-0.0178, +0.0222] | 7/12 | 0.4250 |
| without grey-mask images | 60 | -0.0133 ± 0.0443 | [-0.0414, +0.0149] | [-0.0372, +0.0109] | 9/12 | 0.1018 |
| less look-alike half | 40 | -0.0251 ± 0.0510 | [-0.0575, +0.0073] | [-0.0543, +0.0013] | 9/12 | 0.0461 |
| more look-alike half | 40 | -0.0087 ± 0.0536 | [-0.0428, +0.0253] | [-0.0365, +0.0217] | 8/12 | 0.1697 |

## Descriptive differences (SMILE - Random)

| quantity | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | higher |
|---|---|---|---|---|
| small_recall | -0.0521 ± 0.0831 | [-0.1049, +0.0007] | [-0.0986, -0.0088] | 4/12 |
| small_precision | +0.0527 ± 0.0843 | [-0.0009, +0.1062] | [+0.0087, +0.1006] | 10/12 |
| small_zero | +0.0264 ± 0.0510 | [-0.0060, +0.0589] | [-0.0014, +0.0542] | 8/12 |
| all_f1 | -0.0005 ± 0.0079 | [-0.0055, +0.0045] | [-0.0049, +0.0037] | 6/12 |
| empty_f1 | -0.0019 ± 0.0090 | [-0.0076, +0.0039] | [-0.0074, +0.0019] | 1/12 |

## Means over seeds (descriptive)

| quantity | SMILE | Random |
|---|---|---|
| small_f1 | 0.7888 | 0.8057 |
| large_f1 | 0.9325 | 0.9314 |
| empty_f1 | 0.9975 | 0.9994 |
| all_f1 | 0.9242 | 0.9247 |
| iou | 0.8462 | 0.8264 |
| small_recall | 0.7923 | 0.8444 |
| small_precision | 0.8660 | 0.8133 |
| small_zero | 0.0521 | 0.0257 |
| iou_aulc | 0.8461 | 0.8286 |
| collapsed | 0.0000 | 0.0833 |
| lab_small_50 | 2.6667 | 3.8333 |
| lab_empty_50 | 2.1667 | 2.5000 |
| lab_small_100 | 4.8333 | 7.2500 |
| lab_empty_100 | 4.5000 | 4.9167 |
| collapsed models (of 132) | 0 | 1 |

## Small-defect F1 per seed

| seed | SMILE | Random |
|---|---|---|
| 10 | 0.7621 | 0.8373 |
| 11 | 0.8224 | 0.8483 |
| 12 | 0.7684 | 0.7931 |
| 13 | 0.7847 | 0.8037 |
| 14 | 0.7849 | 0.8087 |
| 15 | 0.8532 | 0.8551 |
| 16 | 0.8492 | 0.8041 |
| 17 | 0.7561 | 0.7532 |
| 18 | 0.7023 | 0.8185 |
| 19 | 0.7976 | 0.8180 |
| 20 | 0.8135 | 0.8392 |
| 21 | 0.7716 | 0.6897 |

## Small-defect F1 per budget (mean over seeds)

| budget | SMILE | Random |
|---|---|---|
| 4 | 0.7534 | 0.7514 |
| 8 | 0.7716 | 0.7766 |
| 12 | 0.7686 | 0.7963 |
| 16 | 0.8021 | 0.8135 |
| 20 | 0.7890 | 0.8154 |
| 24 | 0.7895 | 0.8183 |
| 30 | 0.7729 | 0.8085 |
| 40 | 0.8091 | 0.7906 |
| 50 | 0.7882 | 0.8262 |
| 75 | 0.8099 | 0.8314 |
| 100 | 0.8228 | 0.8350 |
