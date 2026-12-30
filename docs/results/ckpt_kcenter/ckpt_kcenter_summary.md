# Last-epoch or best-validation weights, and K-Center (protocol: docs/results/ckpt_kcenter_protocol.md)

Exploratory. Mean over 24, 50 and 100 labels, 12 paired seeds.

## Does the choice of weights change SMILE-style minus Random?

| quantity | last epoch: mean ± SD | last epoch: 95 % CI | last epoch: seeds > 0 | best validation: mean ± SD | best validation: 95 % CI | best validation: seeds > 0 | change: mean ± SD | change: 95 % CI | change: seeds > 0 | p | p (Holm, 2 tests) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| small_f1 | -0.0268 ± 0.0446 | -0.0551 to +0.0015 | 4/12 | -0.0125 ± 0.0400 | -0.0379 to +0.0130 | 5/12 | +0.0143 ± 0.0221 | +0.0003 to +0.0284 | 8/12 | 0.0425 | 0.0850 |
| iou | +0.0135 ± 0.0210 | +0.0002 to +0.0269 | 10/12 | +0.0201 ± 0.0238 | +0.0050 to +0.0352 | 9/12 | +0.0066 ± 0.0137 | -0.0021 to +0.0153 | 8/12 | 0.1763 | 0.1763 |
| large_f1 | -0.0001 ± 0.0051 | -0.0034 to +0.0031 | 6/12 | +0.0032 ± 0.0080 | -0.0019 to +0.0084 | 8/12 | +0.0034 ± 0.0058 | -0.0003 to +0.0070 | 9/12 | not tested | |
| empty_f1 | -0.0068 ± 0.0331 | -0.0278 to +0.0142 | 1/12 | -0.0057 ± 0.0196 | -0.0181 to +0.0068 | 0/12 | +0.0011 ± 0.0147 | -0.0082 to +0.0105 | 1/12 | not tested | |
| all_f1 | -0.0026 ± 0.0064 | -0.0066 to +0.0015 | 5/12 | +0.0016 ± 0.0080 | -0.0036 to +0.0067 | 7/12 | +0.0041 ± 0.0049 | +0.0011 to +0.0072 | 10/12 | not tested | |

**small_f1:** same direction and same clarity under both weights. This is not proof that the weights do not matter.

**iou:** same direction and same clarity under both weights. This is not proof that the weights do not matter.

## The same change per budget

| quantity | labels | mean ± SD | 95 % CI | seeds > 0 |
|---|---|---|---|---|
| small_f1 | 24 | -0.0059 ± 0.0324 | -0.0265 to +0.0147 | 4/12 |
| small_f1 | 50 | +0.0218 ± 0.0586 | -0.0154 to +0.0590 | 5/12 |
| small_f1 | 100 | +0.0271 ± 0.0488 | -0.0039 to +0.0581 | 7/12 |
| iou | 24 | +0.0039 ± 0.0239 | -0.0113 to +0.0191 | 5/12 |
| iou | 50 | +0.0064 ± 0.0299 | -0.0126 to +0.0254 | 5/12 |
| iou | 100 | +0.0094 ± 0.0238 | -0.0057 to +0.0246 | 8/12 |

## Best-validation minus last-epoch weights per method

| method | weights | quantity | mean ± SD | 95 % CI | seeds > 0 |
|---|---|---|---|---|---|
| random | best | small_f1 | -0.0073 ± 0.0210 | -0.0207 to +0.0060 | 3/12 |
| random | best | iou | -0.0090 ± 0.0134 | -0.0175 to -0.0005 | 3/12 |
| random | best | large_f1 | -0.0055 ± 0.0053 | -0.0088 to -0.0021 | 2/12 |
| random | best | empty_f1 | +0.0023 ± 0.0079 | -0.0027 to +0.0073 | 1/12 |
| random | best | all_f1 | -0.0052 ± 0.0056 | -0.0088 to -0.0016 | 2/12 |
| random | large | small_f1 | +0.0025 ± 0.0133 | -0.0060 to +0.0110 | 7/12 |
| random | large | iou | +0.0028 ± 0.0058 | -0.0009 to +0.0065 | 8/12 |
| random | large | large_f1 | -0.0012 ± 0.0014 | -0.0021 to -0.0003 | 1/12 |
| random | large | empty_f1 | +0.0023 ± 0.0079 | -0.0027 to +0.0073 | 1/12 |
| random | large | all_f1 | -0.0007 ± 0.0019 | -0.0020 to +0.0005 | 3/12 |
| smile | best | small_f1 | +0.0070 ± 0.0245 | -0.0086 to +0.0226 | 7/12 |
| smile | best | iou | -0.0024 ± 0.0050 | -0.0056 to +0.0008 | 7/12 |
| smile | best | large_f1 | -0.0021 ± 0.0024 | -0.0036 to -0.0005 | 2/12 |
| smile | best | empty_f1 | +0.0034 ± 0.0118 | -0.0041 to +0.0109 | 1/12 |
| smile | best | all_f1 | -0.0011 ± 0.0030 | -0.0030 to +0.0008 | 3/12 |
| smile | large | small_f1 | +0.0030 ± 0.0124 | -0.0048 to +0.0109 | 8/12 |
| smile | large | iou | +0.0020 ± 0.0044 | -0.0008 to +0.0048 | 7/12 |
| smile | large | large_f1 | -0.0001 ± 0.0014 | -0.0010 to +0.0008 | 6/12 |
| smile | large | empty_f1 | +0.0011 ± 0.0139 | -0.0077 to +0.0099 | 1/12 |
| smile | large | all_f1 | +0.0002 ± 0.0023 | -0.0013 to +0.0017 | 6/12 |
| kcenter | best | small_f1 | +0.0497 ± 0.0374 | +0.0259 to +0.0735 | 11/12 |
| kcenter | best | iou | -0.0041 ± 0.0044 | -0.0069 to -0.0013 | 1/12 |
| kcenter | best | large_f1 | -0.0016 ± 0.0034 | -0.0038 to +0.0006 | 4/12 |
| kcenter | best | empty_f1 | +0.0368 ± 0.0738 | -0.0100 to +0.0837 | 3/12 |
| kcenter | best | all_f1 | +0.0044 ± 0.0051 | +0.0011 to +0.0076 | 9/12 |
| kcenter | large | small_f1 | +0.0282 ± 0.0322 | +0.0077 to +0.0487 | 10/12 |
| kcenter | large | iou | +0.0026 ± 0.0021 | +0.0013 to +0.0039 | 10/12 |
| kcenter | large | large_f1 | +0.0021 ± 0.0014 | +0.0012 to +0.0030 | 12/12 |
| kcenter | large | empty_f1 | +0.0102 ± 0.0589 | -0.0272 to +0.0476 | 2/12 |
| kcenter | large | all_f1 | +0.0046 ± 0.0043 | +0.0019 to +0.0073 | 10/12 |

## Large-validation diagnostic: epoch chosen on 300 extra images (`large`), outside the label budget, no test

These images are not part of any label budget. The result can suggest a noisy small validation set as a possible reason for a change, but does not prove it. It is not what a user with 24 to 100 labels would get.

| quantity | SMILE-style - Random: mean ± SD | SMILE-style - Random: 95 % CI | SMILE-style - Random: seeds > 0 | change (large - last): mean ± SD | change (large - last): 95 % CI | change (large - last): seeds > 0 |
|---|---|---|---|---|---|---|
| small_f1 | -0.0263 ± 0.0355 | -0.0489 to -0.0038 | 3/12 | +0.0005 ± 0.0188 | -0.0115 to +0.0125 | 7/12 |
| iou | +0.0127 ± 0.0176 | +0.0016 to +0.0239 | 9/12 | -0.0008 ± 0.0078 | -0.0058 to +0.0042 | 6/12 |
| large_f1 | +0.0010 ± 0.0046 | -0.0020 to +0.0039 | 7/12 | +0.0011 ± 0.0014 | +0.0002 to +0.0020 | 9/12 |
| empty_f1 | -0.0079 ± 0.0199 | -0.0205 to +0.0047 | 0/12 | -0.0011 ± 0.0161 | -0.0114 to +0.0091 | 1/12 |
| all_f1 | -0.0017 ± 0.0048 | -0.0047 to +0.0014 | 4/12 | +0.0009 ± 0.0027 | -0.0008 to +0.0026 | 8/12 |

| method and labels | mean epoch, small set | mean epoch, 300 images | mean distance in epochs |
|---|---|---|---|
| random 24 | 10.4 | 13.2 | 5.6 |
| random 50 | 11.1 | 9.4 | 4.5 |
| random 100 | 11.1 | 14.4 | 7.7 |
| smile 24 | 12.1 | 13.8 | 4.5 |
| smile 50 | 9.8 | 10.8 | 2.6 |
| smile 100 | 12.8 | 14.2 | 6.0 |
| kcenter 24 | 9.6 | 16.2 | 6.7 |
| kcenter 50 | 7.5 | 12.5 | 5.0 |
| kcenter 100 | 11.9 | 14.7 | 3.9 |

## K-Center (labelled images as centres), no test

Two K-Center label sets share 19.9 of 24 and 85.0 of 100 images on average (Random 3.1, SMILE-style 21.7 of 100). The spread over K-Center seeds therefore shows training and validation-split variation, hardly any selection variation.

| contrast | weights | quantity | mean ± SD | 95 % CI | seeds > 0 |
|---|---|---|---|---|---|
| kcenter - random | last | small_f1 | -0.1149 ± 0.0693 | -0.1589 to -0.0708 | 0/12 |
| kcenter - random | last | iou | +0.0172 ± 0.0290 | -0.0012 to +0.0356 | 10/12 |
| kcenter - random | last | large_f1 | -0.0122 ± 0.0059 | -0.0159 to -0.0084 | 1/12 |
| kcenter - random | last | empty_f1 | -0.0351 ± 0.0751 | -0.0829 to +0.0126 | 1/12 |
| kcenter - random | last | all_f1 | -0.0215 ± 0.0069 | -0.0259 to -0.0171 | 0/12 |
| kcenter - random | best | small_f1 | -0.0578 ± 0.0526 | -0.0913 to -0.0244 | 2/12 |
| kcenter - random | best | iou | +0.0221 ± 0.0289 | +0.0037 to +0.0404 | 10/12 |
| kcenter - random | best | large_f1 | -0.0083 ± 0.0082 | -0.0136 to -0.0031 | 3/12 |
| kcenter - random | best | empty_f1 | -0.0006 ± 0.0020 | -0.0018 to +0.0007 | 0/12 |
| kcenter - random | best | all_f1 | -0.0119 ± 0.0085 | -0.0173 to -0.0065 | 1/12 |
| kcenter - random | large | small_f1 | -0.0892 ± 0.0509 | -0.1215 to -0.0568 | 1/12 |
| kcenter - random | large | iou | +0.0170 ± 0.0238 | +0.0019 to +0.0321 | 11/12 |
| kcenter - random | large | large_f1 | -0.0088 ± 0.0061 | -0.0127 to -0.0049 | 1/12 |
| kcenter - random | large | empty_f1 | -0.0272 ± 0.0711 | -0.0724 to +0.0180 | 0/12 |
| kcenter - random | large | all_f1 | -0.0162 ± 0.0060 | -0.0199 to -0.0124 | 0/12 |
| kcenter - smile | last | small_f1 | -0.0881 ± 0.0753 | -0.1359 to -0.0402 | 1/12 |
| kcenter - smile | last | iou | +0.0037 ± 0.0117 | -0.0038 to +0.0111 | 6/12 |
| kcenter - smile | last | large_f1 | -0.0120 ± 0.0046 | -0.0150 to -0.0091 | 0/12 |
| kcenter - smile | last | empty_f1 | -0.0283 ± 0.0844 | -0.0820 to +0.0253 | 1/12 |
| kcenter - smile | last | all_f1 | -0.0189 ± 0.0097 | -0.0251 to -0.0127 | 0/12 |
| kcenter - smile | best | small_f1 | -0.0454 ± 0.0557 | -0.0808 to -0.0100 | 3/12 |
| kcenter - smile | best | iou | +0.0020 ± 0.0140 | -0.0070 to +0.0109 | 5/12 |
| kcenter - smile | best | large_f1 | -0.0116 ± 0.0064 | -0.0156 to -0.0076 | 0/12 |
| kcenter - smile | best | empty_f1 | +0.0051 ± 0.0199 | -0.0075 to +0.0178 | 1/12 |
| kcenter - smile | best | all_f1 | -0.0135 ± 0.0066 | -0.0177 to -0.0093 | 0/12 |
| kcenter - smile | large | small_f1 | -0.0629 ± 0.0533 | -0.0968 to -0.0290 | 1/12 |
| kcenter - smile | large | iou | +0.0043 ± 0.0102 | -0.0022 to +0.0107 | 7/12 |
| kcenter - smile | large | large_f1 | -0.0098 ± 0.0044 | -0.0126 to -0.0070 | 0/12 |
| kcenter - smile | large | empty_f1 | -0.0193 ± 0.0748 | -0.0668 to +0.0282 | 2/12 |
| kcenter - smile | large | all_f1 | -0.0145 ± 0.0062 | -0.0185 to -0.0105 | 0/12 |

## Means over seeds and budgets

| method | weights | small_f1 | iou | large_f1 | empty_f1 | all_f1 |
|---|---|---|---|---|---|---|
| random | last | 0.8283 ± 0.0326 | 0.8524 ± 0.0269 | 0.9417 ± 0.0039 | 0.9977 ± 0.0079 | 0.9354 ± 0.0042 |
| random | best | 0.8209 ± 0.0310 | 0.8434 ± 0.0283 | 0.9362 ± 0.0067 | 1.0000 ± 0.0000 | 0.9301 ± 0.0067 |
| random | large | 0.8308 ± 0.0259 | 0.8552 ± 0.0224 | 0.9405 ± 0.0043 | 1.0000 ± 0.0000 | 0.9346 ± 0.0045 |
| smile | last | 0.8015 ± 0.0369 | 0.8659 ± 0.0119 | 0.9415 ± 0.0044 | 0.9909 ± 0.0314 | 0.9328 ± 0.0054 |
| smile | best | 0.8085 ± 0.0305 | 0.8635 ± 0.0116 | 0.9395 ± 0.0041 | 0.9943 ± 0.0196 | 0.9317 ± 0.0042 |
| smile | large | 0.8045 ± 0.0357 | 0.8679 ± 0.0093 | 0.9414 ± 0.0039 | 0.9921 ± 0.0199 | 0.9330 ± 0.0048 |
| kcenter | last | 0.7134 ± 0.0573 | 0.8696 ± 0.0055 | 0.9295 ± 0.0040 | 0.9626 ± 0.0735 | 0.9138 ± 0.0059 |
| kcenter | best | 0.7631 ± 0.0392 | 0.8655 ± 0.0075 | 0.9279 ± 0.0044 | 0.9994 ± 0.0020 | 0.9182 ± 0.0038 |
| kcenter | large | 0.7416 ± 0.0394 | 0.8722 ± 0.0054 | 0.9316 ± 0.0032 | 0.9728 ± 0.0711 | 0.9185 ± 0.0037 |

## Sensitivity: ign|0 (no 50 px filter)

| quantity | SMILE-style - Random | mean ± SD | 95 % CI | seeds > 0 | p | p (Holm, 2 tests) |
|---|---|---|---|---|---|---|
| small_f1 | last epoch | -0.0137 ± 0.0387 | -0.0383 to +0.0109 | 4/12 | | |
| small_f1 | best validation | +0.0002 ± 0.0309 | -0.0195 to +0.0198 | 6/12 | | |
| small_f1 | change (best - last) | +0.0139 ± 0.0189 | +0.0019 to +0.0259 | 9/12 | 0.0342 | 0.0684 |
| iou | last epoch | +0.0136 ± 0.0210 | +0.0002 to +0.0269 | 10/12 | | |
| iou | best validation | +0.0202 ± 0.0240 | +0.0049 to +0.0354 | 9/12 | | |
| iou | change (best - last) | +0.0066 ± 0.0138 | -0.0022 to +0.0154 | 8/12 | 0.1763 | 0.1763 |

Direction or clarity of SMILE-style - Random differs between the two weights: small_f1.

## Sensitivity: without the 4 known wrong masks

| quantity | SMILE-style - Random | mean ± SD | 95 % CI | seeds > 0 | p | p (Holm, 2 tests) |
|---|---|---|---|---|---|---|
| small_f1 | last epoch | -0.0268 ± 0.0446 | -0.0551 to +0.0015 | 4/12 | | |
| small_f1 | best validation | -0.0125 ± 0.0400 | -0.0379 to +0.0130 | 5/12 | | |
| small_f1 | change (best - last) | +0.0143 ± 0.0221 | +0.0003 to +0.0284 | 8/12 | 0.0425 | 0.0850 |
| iou | last epoch | +0.0136 ± 0.0211 | +0.0002 to +0.0270 | 10/12 | | |
| iou | best validation | +0.0202 ± 0.0239 | +0.0050 to +0.0354 | 9/12 | | |
| iou | change (best - last) | +0.0066 ± 0.0138 | -0.0021 to +0.0154 | 8/12 | 0.1763 | 0.1763 |

Direction or clarity of SMILE-style - Random differs between the two weights: none.

## Labelled images

| labels | method | small defect | empty | over 2400 px |
|---|---|---|---|---|
| 24 | random | 1.50 | 1.42 | 2.75 |
| 24 | smile | 1.67 | 0.58 | 8.92 |
| 24 | kcenter | 0.17 | 0.00 | 21.25 |
| 50 | random | 3.83 | 2.50 | 5.58 |
| 50 | smile | 2.67 | 2.17 | 18.83 |
| 50 | kcenter | 0.17 | 0.00 | 45.17 |
| 100 | random | 7.25 | 4.92 | 13.08 |
| 100 | smile | 4.83 | 4.50 | 36.42 |
| 100 | kcenter | 0.50 | 0.00 | 88.33 |

## Last-epoch weights against the finished run (72 models)

Images with identical pixel counts per model: median 1000, lowest 49 of 1,000. Largest difference: small_f1 0.0493, iou 0.0043. Models off by more than 0.01: random_rs12_b050, random_rs17_b024, smile_rs20_b024.
