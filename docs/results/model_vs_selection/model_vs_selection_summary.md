# Model or selection: pre-registered results (protocol: docs/results/model_vs_selection_protocol.md)

Small-defect F1, mean over budgets 24 / 50 / 100, 12 paired seeds.

| | contrast | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds > 0 | one-sided p | Holm | decision |
|---|---|---|---|---|---|---|---|---|
| **M1** | model effect: ImageNet + Dice+BCE − scratch + BCE | +0.0391 ± 0.0359 | [+0.0163, +0.0619] | [+0.0198, +0.0586] | 10/12 | 0.0024 | 0.0049 | **confirmed** |
| **M2** | shrink of SMILE's deficit with the better model | +0.0239 ± 0.0611 | [-0.0149, +0.0627] | [-0.0111, +0.0557] | 8/12 | 0.1167 | 0.1167 | not shown |

| secondary | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds > 0 | Holm (two-sided) |
|---|---|---|---|---|---|
| ImageNet start (main effect) | +0.0080 ± 0.0257 | [-0.0083, +0.0243] | [-0.0057, +0.0218] | 8/12 | 0.3394 |
| Dice term (main effect) | +0.0311 ± 0.0160 | [+0.0210, +0.0413] | [+0.0222, +0.0396] | 11/12 | 0.0029 |
| start × loss | -0.0376 ± 0.0400 | [-0.0630, -0.0122] | [-0.0590, -0.0161] | 3/12 | 0.0420 |

| descriptive | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds > 0 |
|---|---|---|---|---|
| selection effect: Random − SMILE, mean over 4 models | +0.0178 ± 0.0292 | [-0.0008, +0.0363] | [+0.0019, +0.0331] | 8/12 |
| model effect − selection effect | +0.0213 ± 0.0203 | [+0.0085, +0.0342] | [+0.0104, +0.0323] | 9/12 |
| Random − SMILE with scratch + BCE | +0.0352 ± 0.0622 | [-0.0044, +0.0747] | [+0.0014, +0.0684] | 9/12 |
| Random − SMILE with ImageNet + Dice+BCE | +0.0113 ± 0.0321 | [-0.0092, +0.0317] | [-0.0068, +0.0280] | 8/12 |

| sensitivity | mean ± SD | paired-t 95 % CI | bootstrap 95 % CI | seeds > 0 | one-sided p |
|---|---|---|---|---|---|
| M1, no 50 px filter | +0.0323 ± 0.0284 | [+0.0143, +0.0504] | [+0.0176, +0.0481] | 11/12 | 0.0007 |
| M2, no 50 px filter | +0.0059 ± 0.0534 | [-0.0280, +0.0399] | [-0.0232, +0.0349] | 8/12 | 0.2593 |
| M1, without grey-mask images | +0.0400 ± 0.0320 | [+0.0197, +0.0603] | [+0.0228, +0.0576] | 10/12 | 0.0012 |
| M2, without grey-mask images | +0.0204 ± 0.0536 | [-0.0137, +0.0544] | [-0.0098, +0.0486] | 8/12 | 0.1167 |

## Cell means ± SD over seeds

| model | labels | small F1 | large F1 | empty F1 | all F1 | pooled IoU |
|---|---|---|---|---|---|---|
| scratch_bce | random | 0.8106 ± 0.0452 | 0.9396 ± 0.0039 | 0.9994 ± 0.0020 | 0.9322 ± 0.0056 | 0.8450 ± 0.0221 |
| scratch_bce | smile | 0.7755 ± 0.0560 | 0.9384 ± 0.0057 | 0.9994 ± 0.0020 | 0.9283 ± 0.0085 | 0.8538 ± 0.0115 |
| scratch_dicebce | random | 0.8445 ± 0.0129 | 0.9417 ± 0.0026 | 1.0000 ± 0.0000 | 0.9367 ± 0.0025 | 0.8510 ± 0.0212 |
| scratch_dicebce | smile | 0.8415 ± 0.0151 | 0.9415 ± 0.0026 | 1.0000 ± 0.0000 | 0.9363 ± 0.0029 | 0.8562 ± 0.0087 |
| imagenet_bce | random | 0.8307 ± 0.0321 | 0.9471 ± 0.0037 | 1.0000 ± 0.0000 | 0.9403 ± 0.0036 | 0.8619 ± 0.0282 |
| imagenet_bce | smile | 0.8090 ± 0.0326 | 0.9474 ± 0.0022 | 1.0000 ± 0.0000 | 0.9389 ± 0.0030 | 0.8748 ± 0.0101 |
| imagenet_dicebce | random | 0.8378 ± 0.0279 | 0.9468 ± 0.0033 | 1.0000 ± 0.0000 | 0.9407 ± 0.0039 | 0.8651 ± 0.0246 |
| imagenet_dicebce | smile | 0.8265 ± 0.0294 | 0.9477 ± 0.0022 | 0.9722 ± 0.0657 | 0.9392 ± 0.0048 | 0.8734 ± 0.0145 |

## Small-defect F1 per budget

| model | labels | 24 | 50 | 100 |
|---|---|---|---|---|
| scratch_bce | random | 0.8067 | 0.7990 | 0.8262 |
| scratch_bce | smile | 0.7748 | 0.7651 | 0.7865 |
| scratch_dicebce | random | 0.8424 | 0.8352 | 0.8559 |
| scratch_dicebce | smile | 0.8318 | 0.8453 | 0.8474 |
| imagenet_bce | random | 0.8270 | 0.8313 | 0.8338 |
| imagenet_bce | smile | 0.8046 | 0.8060 | 0.8164 |
| imagenet_dicebce | random | 0.8323 | 0.8369 | 0.8441 |
| imagenet_dicebce | smile | 0.8162 | 0.8212 | 0.8422 |
