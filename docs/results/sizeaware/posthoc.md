# Size-aware selection: exploratory checks

Written by `experiments/kaggle_benchmark/sizeaware_posthoc.py` after the results were seen. No decision. 95 % paired-t intervals.

## P1: `sizesmile` - `smile`

* Small F1, one seed left out: one-sided p from 0.021 to 0.074, above .05 for 7 of 12 seeds.
* Large F1, mean over budgets: -0.0153 [-0.0256, -0.0050], 2/12 seeds higher.
* IoU guard, all test images: -0.0138, 90 % CI [-0.0268, -0.0008], not met.
* IoU guard, without the 4 known wrong masks: -0.0139, 90 % CI [-0.0269, -0.0008], not met.

## P2: `sizequota` - `random`

* Small F1, one seed left out: one-sided p from 0.021 to 0.139, above .05 for 10 of 12 seeds.
* Large F1, mean over budgets: -0.0105 [-0.0200, -0.0010], 2/12 seeds higher.
* IoU guard, all test images: +0.0118, 90 % CI [-0.0031, +0.0267], met.
* IoU guard, without the 4 known wrong masks: +0.0118, 90 % CI [-0.0031, +0.0267], met.

## Other

* `sizesmile` - `sizequota`, small F1: -0.0040 [-0.0326, +0.0246], 4/12 seeds higher.
* `entropy` and `random` at 4 labels (same label set and training seed): 12 of 12 checkpoint pairs have the same md5.
