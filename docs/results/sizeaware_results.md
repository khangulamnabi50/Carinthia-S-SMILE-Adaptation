# Size-aware selection on the new split: results

Runs Dec 24-26 2026, commit `cf5de41`, Kaggle T4 x2, two parts (10.31 h and 7.16 h). Protocol, frozen before the run: `sizeaware_protocol.md`. All tables:
`sizeaware/sizeaware_summary.md`, the numbers of the pre-registered analysis: `sizeaware/stats.json`, the exploratory ones: `sizeaware/posthoc.md` (written by
`experiments/kaggle_benchmark/sizeaware_posthoc.py`). The results of `smile` and `random` on this split were known before the new arms were trained (amendment 1).

## 1. Validity

396 of 396 new models and 264 of 264 reused models are valid. Package versions as in the new-split run.
Part 2 (all of `entropy`, the rest of `sizequota`) ran on a third Kaggle account. At 4 labels `entropy` and `random` share label set and training seed, and all 12 pairs of checkpoints
are bit-identical (md5). Every pair crosses accounts: all `entropy` models come from the third account, the reused `random` models from the first (seeds 10-19) and the second (seeds 20-21).

## 2. Pre-registered result (small-defect F1, mean over 11 budgets, 12 paired seeds)

| | Difference | Mean ± SD [95 % CI] | Seeds higher | p | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | `sizesmile` − `smile` | +0.0340 ± 0.0507 [+0.0018, +0.0661] | 7/12 | .0386 (one-sided) | **shown, IoU guard not met** |
| **P2** | `sizequota` − `random` | +0.0210 ± 0.0603 [−0.0173, +0.0594] | 9/12 | .0757 (one-sided) | not shown |
| S | `sizesmile` − `random` | +0.0170 ± 0.0550 [−0.0179, +0.0520] | 7/12 | .470 (Holm) | not shown |
| S | `entropy` − `random` | −0.0510 ± 0.0485 [−0.0818, −0.0201] | 1/12 | .0098 (Holm) | entropy lower |
| S | `sizequota` − `entropy` | +0.0720 ± 0.0359 [+0.0492, +0.0948] | 11/12 | .0029 (Holm) | quota higher |

**IoU guard** (pooled-IoU AULC, 90 % CI must stay above −0.01): P1 −0.0138 [−0.0268, −0.0008], **not met**: a loss above 0.01 cannot be ruled out. P2 +0.0118 [−0.0031, +0.0267], met.
Without the 4 test images with known wrong masks both guards come out the same.

**Reading (protocol, section 7: shown / not shown).** With a size quota whose threshold K = 6 was tuned on pool masks, SMILE-style selection scored higher on small defects than without
it. A gain over Random is not shown. P1 may not be called an improvement "without losing overall quality". The new-split run had not confirmed a small-defect deficit of
SMILE-style selection, so "repair" is not used.

## 3. How fragile P1 is

* Without the 50 px filter: +0.0176, one-sided p = .117. Without grey-mask images: +0.0273, p = .065.
* Leaving out one seed (exploratory): p from .021 to .074, above .05 for 7 of the 12 seeds.
* Cost on large defects (exploratory, not corrected): large F1 −0.0153 [−0.0256, −0.0050] for P1 and −0.0105 [−0.0200, −0.0010] for P2, each higher in only 2 of 12 seeds.

## 4. Limits

* **The SMILE step inside a size bin is nearly inactive.** A bin gets only 1 or 2 images per call, so each cluster gives one image and the Latin hypercube step never acts. `sizesmile` − `sizequota`
  is −0.004 in small F1 (exploratory). No claim about "SMILE diversity inside size bins".
* K was tuned with pool masks, so the method is not label-free and not shown to be ready for a new dataset.
* For `entropy` the arm and the Kaggle account cannot be separated (see section 1 for the evidence against an account effect).
* One dataset, in-distribution, one U-Net, 80 small test images shared with the other studies, up to 100 labels.
