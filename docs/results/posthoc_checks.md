# Post hoc checks (exploratory, written after the results were known; script: posthoc_checks.py)

## New split: pooled IoU, area from 4 to 50 labels, SMILE-style - Random

| check | mean ± SD | paired-t 95 % CI | seeds higher | p (uncorrected) |
|---|---|---|---|---|
| H2, main scoring | +0.0174 ± 0.0209 | [+0.0041, +0.0308] | 10/12 | two-sided p 0.0269 |
| H2, no 50 px filter | +0.0175 ± 0.0211 | [+0.0041, +0.0309] | 10/12 | two-sided p 0.0269 |
| H2, without the 4 wrong test masks | +0.0175 ± 0.0211 | [+0.0041, +0.0309] | 10/12 | two-sided p 0.0269 |
| H2, without class 4 | -0.0014 ± 0.0227 | [-0.0158, +0.0130] | 6/12 | two-sided p 0.7910 |
| H2, class 4 only | +0.0586 ± 0.0756 | [+0.0106, +0.1067] | 10/12 | two-sided p 0.0269 |

The two variants that both round to +0.0175: H2, no 50 px filter: +0.017475; H2, without the 4 wrong test masks: +0.017511;

## New split: large-defect F1, mean over 11 budgets, SMILE-style - Random

| check | mean ± SD | paired-t 95 % CI | seeds higher |
|---|---|---|---|
| H3, main scoring | +0.0010 ± 0.0077 | [-0.0039, +0.0059] | 8/12 |
| H3, without the 4 wrong test masks | +0.0012 ± 0.0079 | [-0.0039, +0.0062] | 8/12 |

H2, two-sided p without one seed: {10: 0.042, 11: 0.042, 12: 0.042, 13: 0.0537, 14: 0.042, 15: 0.0244, 16: 0.042, 17: 0.042, 18: 0.0537, 19: 0.0029, 20: 0.0322, 21: 0.0537}

Class-4 test images: 63
Class-4 images among the first 50 / 100 labels, smile: mean 11.2 / 22.7
Class-4 images among the first 50 / 100 labels, random: mean 3.2 / 5.9

The 8 wrong pool masks in the 24 label sets of 100 images (labelsets.csv; both studies use these sets):

* smile: 0
* random: 3: seed 14 image 584 (train, position 25); seed 14 image 2109 (val, position 4); seed 21 image 2852 (train, position 34)

## Model or selection: mean over 24, 50 and 100 labels

| check | mean ± SD | paired-t 95 % CI | seeds higher | p (uncorrected) |
|---|---|---|---|---|
| small F1, Dice term, random start | +0.0499 ± 0.0334 | [+0.0287, +0.0712] | 11/12 | two-sided p 0.0010 |
| small F1, Dice term, ImageNet start | +0.0123 ± 0.0138 | [+0.0035, +0.0211] | 9/12 | two-sided p 0.0122 |
| small F1, ImageNet + Dice - random start + Dice | -0.0108 ± 0.0183 | [-0.0224, +0.0008] | 5/12 | two-sided p 0.1294 |
| small F1, ImageNet - random start, BCE only | +0.0268 ± 0.0422 | [-0.0000, +0.0536] | 9/12 | two-sided p 0.0640 |
| small F1, ImageNet + Dice - random start + Dice, without seeds 11 and 18 | -0.0133 ± 0.0192 | [-0.0270, +0.0005] | 3/10 | two-sided p 0.0488 |
| M1, without seeds 11 and 18 | +0.0355 ± 0.0381 | [+0.0082, +0.0627] | 8/10 | two-sided p 0.0195 |
| M2, without seeds 11 and 18 | +0.0152 ± 0.0635 | [-0.0303, +0.0606] | 6/10 | two-sided p 0.5566 |
| large F1, ImageNet - random start, BCE only | +0.0082 ± 0.0038 | [+0.0058, +0.0107] | 12/12 | two-sided p 0.0005 |
| large F1, ImageNet + Dice - random start + Dice | +0.0057 ± 0.0023 | [+0.0042, +0.0071] | 12/12 | two-sided p 0.0005 |
| small F1, baseline deficit (Random - SMILE-style) | +0.0352 ± 0.0622 | [-0.0044, +0.0747] | 9/12 | two-sided p 0.0640 |
| small F1, baseline deficit, no 50 px filter | +0.0147 ± 0.0528 | [-0.0188, +0.0482] | 8/12 | two-sided p 0.4697 |

M1, one-sided p without one seed: {10: 0.0049, 11: 0.0049, 12: 0.0015, 13: 0.0049, 14: 0.0049, 15: 0.0024, 16: 0.0049, 17: 0.0049, 18: 0.0049, 19: 0.0049, 20: 0.0049, 21: 0.0015}

M2, one-sided p without one seed: {10: 0.0737, 11: 0.1826, 12: 0.0874, 13: 0.1826, 14: 0.1826, 15: 0.1392, 16: 0.1602, 17: 0.0337, 18: 0.1826, 19: 0.2065, 20: 0.103, 21: 0.1201}

Models with false defects on more than one of the 49 empty images (model, labels, seed, budget, images): [('imagenet_dicebce', 'smile', 11, 50, 21), ('imagenet_dicebce', 'smile', 18, 50, 28)]

## Holm correction over the five primary tests of three studies that share the 80 small test images

One-sided p: {'H1': 0.1018, 'P1': 0.0386, 'P2': 0.0757, 'M1': 0.0024, 'M2': 0.1167} 

Holm p: {'M1': 0.012, 'P1': 0.154, 'P2': 0.227, 'H1': 0.227, 'M2': 0.227}
