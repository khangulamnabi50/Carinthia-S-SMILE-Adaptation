# One-shot 6 x 4 selection, 24 labels, new split (protocol: docs/results/oneshot6x4_protocol.md)

Exploratory. 12 seeds, mean ± SD. `smile` and `random` are the finished models with 24 labels.

| arm | small_f1 | large_f1 | empty_f1 | all_f1 | iou | models with no prediction on half of the small images |
|---|---|---|---|---|---|---|
| raw6x4 | 0.8349 ± 0.0395 | 0.9336 ± 0.0083 | 1.0000 ± 0.0000 | 0.9289 ± 0.0070 | 0.8452 ± 0.0195 | 0 of 12 |
| resnet6x4 | 0.8142 ± 0.0456 | 0.9341 ± 0.0071 | 1.0000 ± 0.0000 | 0.9277 ± 0.0091 | 0.8480 ± 0.0273 | 0 of 12 |
| smile | 0.7895 ± 0.0603 | 0.9351 ± 0.0086 | 1.0000 ± 0.0000 | 0.9267 ± 0.0096 | 0.8498 ± 0.0179 | 0 of 12 |
| random | 0.8183 ± 0.0578 | 0.9346 ± 0.0051 | 1.0000 ± 0.0000 | 0.9285 ± 0.0056 | 0.8314 ± 0.0401 | 0 of 12 |

## ign|50 (main)

| contrast | quantity | mean ± SD | 95 % CI | seeds higher | p (two-sided) | p (Holm, 6 tests) |
|---|---|---|---|---|---|---|
| raw6x4 - random | small_f1 | +0.0166 ± 0.0687 | -0.0271 to +0.0603 | 10/12 | 0.1514 | 0.9082 |
| raw6x4 - random | large_f1 | -0.0010 ± 0.0074 | -0.0057 to +0.0037 | 6/12 | not tested | |
| raw6x4 - random | empty_f1 | +0.0000 ± 0.0000 | +0.0000 to +0.0000 | 0/12 | not tested | |
| raw6x4 - random | all_f1 | +0.0004 ± 0.0075 | -0.0043 to +0.0052 | 4/12 | not tested | |
| raw6x4 - random | iou | +0.0138 ± 0.0429 | -0.0134 to +0.0411 | 7/12 | 0.4238 | 1.0000 |
| raw6x4 - resnet6x4 | small_f1 | +0.0207 ± 0.0645 | -0.0203 to +0.0616 | 7/12 | 0.4238 | 1.0000 |
| raw6x4 - resnet6x4 | large_f1 | -0.0005 ± 0.0109 | -0.0075 to +0.0064 | 8/12 | not tested | |
| raw6x4 - resnet6x4 | empty_f1 | +0.0000 ± 0.0000 | +0.0000 to +0.0000 | 0/12 | not tested | |
| raw6x4 - resnet6x4 | all_f1 | +0.0012 ± 0.0116 | -0.0062 to +0.0086 | 6/12 | not tested | |
| raw6x4 - resnet6x4 | iou | -0.0028 ± 0.0353 | -0.0252 to +0.0196 | 4/12 | 0.7334 | 1.0000 |
| resnet6x4 - smile | small_f1 | +0.0247 ± 0.0730 | -0.0217 to +0.0711 | 9/12 | 0.1763 | 0.9082 |
| resnet6x4 - smile | large_f1 | -0.0010 ± 0.0101 | -0.0075 to +0.0054 | 5/12 | not tested | |
| resnet6x4 - smile | empty_f1 | +0.0000 ± 0.0000 | +0.0000 to +0.0000 | 0/12 | not tested | |
| resnet6x4 - smile | all_f1 | +0.0011 ± 0.0127 | -0.0070 to +0.0091 | 8/12 | not tested | |
| resnet6x4 - smile | iou | -0.0018 ± 0.0297 | -0.0207 to +0.0171 | 6/12 | 0.9697 | 1.0000 |

## ign|0 (no 50 px filter)

| contrast | quantity | mean ± SD | 95 % CI | seeds higher | p (two-sided) | p (Holm, 6 tests) |
|---|---|---|---|---|---|---|
| raw6x4 - random | small_f1 | +0.0144 ± 0.0709 | -0.0306 to +0.0594 | 8/12 | 0.2661 | 1.0000 |
| raw6x4 - random | large_f1 | -0.0011 ± 0.0073 | -0.0058 to +0.0035 | 6/12 | not tested | |
| raw6x4 - random | empty_f1 | -0.0017 ± 0.0059 | -0.0054 to +0.0020 | 0/12 | not tested | |
| raw6x4 - random | all_f1 | +0.0001 ± 0.0081 | -0.0051 to +0.0053 | 6/12 | not tested | |
| raw6x4 - random | iou | +0.0137 ± 0.0426 | -0.0134 to +0.0407 | 7/12 | 0.4238 | 1.0000 |
| raw6x4 - resnet6x4 | small_f1 | +0.0073 ± 0.0662 | -0.0348 to +0.0494 | 8/12 | 0.6221 | 1.0000 |
| raw6x4 - resnet6x4 | large_f1 | -0.0004 ± 0.0108 | -0.0072 to +0.0065 | 8/12 | not tested | |
| raw6x4 - resnet6x4 | empty_f1 | -0.0017 ± 0.0059 | -0.0054 to +0.0020 | 0/12 | not tested | |
| raw6x4 - resnet6x4 | all_f1 | +0.0002 ± 0.0109 | -0.0067 to +0.0071 | 5/12 | not tested | |
| raw6x4 - resnet6x4 | iou | -0.0026 ± 0.0353 | -0.0250 to +0.0198 | 4/12 | 0.7334 | 1.0000 |
| resnet6x4 - smile | small_f1 | +0.0144 ± 0.0630 | -0.0256 to +0.0544 | 8/12 | 0.2661 | 1.0000 |
| resnet6x4 - smile | large_f1 | -0.0012 ± 0.0106 | -0.0079 to +0.0056 | 5/12 | not tested | |
| resnet6x4 - smile | empty_f1 | +0.0034 ± 0.0079 | -0.0016 to +0.0084 | 2/12 | not tested | |
| resnet6x4 - smile | all_f1 | +0.0003 ± 0.0130 | -0.0079 to +0.0085 | 7/12 | not tested | |
| resnet6x4 - smile | iou | -0.0020 ± 0.0301 | -0.0211 to +0.0172 | 6/12 | 0.9097 | 1.0000 |

## without the 4 known wrong masks

| contrast | quantity | mean ± SD | 95 % CI | seeds higher | p (two-sided) | p (Holm, 6 tests) |
|---|---|---|---|---|---|---|
| raw6x4 - random | small_f1 | +0.0166 ± 0.0687 | -0.0271 to +0.0603 | 10/12 | 0.1514 | 0.9082 |
| raw6x4 - random | large_f1 | -0.0012 ± 0.0073 | -0.0058 to +0.0035 | 6/12 | not tested | |
| raw6x4 - random | empty_f1 | +0.0000 ± 0.0000 | +0.0000 to +0.0000 | 0/12 | not tested | |
| raw6x4 - random | all_f1 | +0.0003 ± 0.0079 | -0.0047 to +0.0053 | 4/12 | not tested | |
| raw6x4 - random | iou | +0.0138 ± 0.0429 | -0.0135 to +0.0411 | 7/12 | 0.4238 | 1.0000 |
| raw6x4 - resnet6x4 | small_f1 | +0.0207 ± 0.0645 | -0.0203 to +0.0616 | 7/12 | 0.4238 | 1.0000 |
| raw6x4 - resnet6x4 | large_f1 | -0.0008 ± 0.0108 | -0.0076 to +0.0061 | 8/12 | not tested | |
| raw6x4 - resnet6x4 | empty_f1 | +0.0000 ± 0.0000 | +0.0000 to +0.0000 | 0/12 | not tested | |
| raw6x4 - resnet6x4 | all_f1 | +0.0010 ± 0.0117 | -0.0065 to +0.0084 | 5/12 | not tested | |
| raw6x4 - resnet6x4 | iou | -0.0029 ± 0.0354 | -0.0254 to +0.0197 | 4/12 | 0.7334 | 1.0000 |
| resnet6x4 - smile | small_f1 | +0.0247 ± 0.0730 | -0.0217 to +0.0711 | 9/12 | 0.1763 | 0.9082 |
| resnet6x4 - smile | large_f1 | -0.0011 ± 0.0105 | -0.0078 to +0.0056 | 5/12 | not tested | |
| resnet6x4 - smile | empty_f1 | +0.0000 ± 0.0000 | +0.0000 to +0.0000 | 0/12 | not tested | |
| resnet6x4 - smile | all_f1 | +0.0011 ± 0.0131 | -0.0072 to +0.0094 | 8/12 | not tested | |
| resnet6x4 - smile | iou | -0.0018 ± 0.0299 | -0.0208 to +0.0172 | 6/12 | 0.9697 | 1.0000 |

## small F1 without grey-pixel masks

| contrast | quantity | mean ± SD | 95 % CI | seeds higher | p (two-sided) | p (Holm, 6 tests) |
|---|---|---|---|---|---|---|
| raw6x4 - random | small_f1 | +0.0172 ± 0.0621 | -0.0223 to +0.0566 | 8/12 | 0.3394 | 1.0000 |
| raw6x4 - resnet6x4 | small_f1 | +0.0204 ± 0.0552 | -0.0147 to +0.0555 | 7/12 | 0.2661 | 1.0000 |
| resnet6x4 - smile | small_f1 | +0.0207 ± 0.0659 | -0.0212 to +0.0625 | 7/12 | 0.2334 | 1.0000 |

The Holm column counts six tests, as in the protocol: the three above and the three pooled-IoU tests, which this variant does not change. Holm over the three small-defect tests alone: 0.7002, 0.7002, 0.7002.

## Labelled images (mean of 24)

| arm | small defect | empty | over 2400 px |
|---|---|---|---|
| raw6x4 | 1.8 | 2.5 | 4.2 |
| resnet6x4 | 1.7 | 2.0 | 4.9 |
| smile | 1.7 | 0.6 | 8.9 |
| random | 1.5 | 1.4 | 2.8 |

## Anchor: random_rs10 with 24 labels, trained again

704 of 1000 test images have identical pixel counts. small_f1: 0.8550 (finished run 0.8551), large_f1: 0.9392 (finished run 0.9392), empty_f1: 1.0000 (finished run 1.0000), all_f1: 0.9354 (finished run 0.9354), iou: 0.8656 (finished run 0.8656)
