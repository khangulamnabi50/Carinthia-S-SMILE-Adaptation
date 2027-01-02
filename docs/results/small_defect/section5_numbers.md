# Numbers of section 5 (`small_defect.md`)

Written by `experiments/kaggle_benchmark/small_defect_section5.py`. Descriptive.

## SMILE - Random, curve mean

* ign|50, small (36 images): mean -0.1210, share of the all-500 difference -0.00871; seeds 0-9: -0.0680, -0.4128, -0.0961, -0.0863, -0.0152, -0.0359, -0.2867, -0.0495, -0.0588, -0.1002; seeds 0-4 one-sided p = 0.0312
* ign|50, large (440 images): mean +0.0022, share of the all-500 difference +0.00195; seeds 0-9: +0.0079, +0.0040, -0.0005, +0.0008, +0.0005, -0.0039, +0.0108, +0.0001, +0.0032, -0.0009
* ign|50, empty (24 images): mean -0.0087, share of the all-500 difference -0.00042; seeds 0-9: +0.0000, +0.0038, +0.0000, -0.0492, +0.0000, +0.0000, +0.0455, +0.0000, -0.0871, +0.0000
* ign|0, small (36 images): mean -0.0904, share of the all-500 difference -0.00651; seeds 0-9: -0.0582, -0.3401, -0.0367, -0.0901, +0.0040, -0.0262, -0.2629, -0.0155, -0.0064, -0.0718; seeds 0-4 one-sided p = 0.0625
* ign|0, large (440 images): mean +0.0023, share of the all-500 difference +0.00206; seeds 0-9: +0.0075, +0.0046, -0.0004, +0.0007, +0.0006, -0.0037, +0.0112, +0.0004, +0.0033, -0.0009
* ign|0, empty (24 images): mean -0.0261, share of the all-500 difference -0.00125; seeds 0-9: +0.0795, -0.0152, -0.0227, -0.1326, +0.0038, -0.0038, -0.0833, +0.0038, -0.1818, +0.0909

## 50 px filter, 36 small images x 110 models

* Smallest defects: 17, 46, 54 px.
* smile: 363 predictions removed completely; mean F1 lost 0.0470.
* random: 115 predictions removed completely; mean F1 lost 0.0165.

## Seed 3, small images, ign|50

| arm | labels | precision | recall | false px | most in one image | false px on empty images |
|---|---|---|---|---|---|---|
| smile | 30 | 0.446 | 0.924 | 4939 | 694 | 0 on 0 |
| smile | 40 | 0.211 | 0.963 | 15541 | 1114 | 0 on 0 |
| smile | 50 | 0.188 | 0.960 | 17830 | 1282 | 0 on 0 |
| smile | 75 | 0.555 | 0.886 | 3056 | 668 | 0 on 0 |
| smile | 100 | 0.873 | 0.698 | 437 | 145 | 1441 on 13 |
| random | 30 | 0.926 | 0.676 | 231 | 44 | 0 on 0 |
| random | 40 | 0.941 | 0.680 | 182 | 33 | 0 on 0 |
| random | 50 | 0.850 | 0.579 | 441 | 76 | 0 on 0 |
| random | 75 | 0.842 | 0.840 | 679 | 71 | 0 on 0 |
| random | 100 | 0.887 | 0.846 | 464 | 53 | 0 on 0 |

## Two images, 110 models per arm

* id 2465 (17 px), smile: mean F1 0.000; no predicted px in 109 models (ign|50), 107 (ign|0); at least one correct px in 0 (ign|0).
* id 2465 (17 px), random: mean F1 0.000; no predicted px in 110 models (ign|50), 108 (ign|0); at least one correct px in 0 (ign|0).
* id 4564 (56 px), smile: mean F1 0.328; no predicted px in 58 models (ign|50), 9 (ign|0); at least one correct px in 101 (ign|0).
* id 4564 (56 px), random: mean F1 0.616; no predicted px in 31 models (ign|50), 0 (ign|0); at least one correct px in 110 (ign|0).
