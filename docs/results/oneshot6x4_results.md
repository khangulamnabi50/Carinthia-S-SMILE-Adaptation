# One-shot 6 × 4 selection, 24 labels: results

Run Dec 27 2026, commit `e404d74`, Kaggle T4 x2, 0.92 h. Protocol, frozen before the run: `oneshot6x4_protocol.md`. All tables:
`oneshot6x4/oneshot6x4_summary.md`, all numbers: `oneshot6x4/stats.json`. **Exploratory**: the test set and the results of `smile` and `random` had been seen.

## 1. Validity

25 of 25 models valid; every score computed again from the stored predictions; package versions as in the new-split run. On Dec 30 the `stats` step was repeated
and gave the same summary, and a separate script gave the same six contrasts and p-values from the per-image files.

## 2. Means at 24 labels (12 seeds, `ign|50`, mean ± SD)

| Arm | small F1 | large F1 | all F1 | pooled IoU |
| :--- | :--- | :--- | :--- | :--- |
| `raw6x4` | 0.8349 ± 0.0395 | 0.9336 ± 0.0083 | 0.9289 ± 0.0070 | 0.8452 ± 0.0195 |
| `resnet6x4` | 0.8142 ± 0.0456 | 0.9341 ± 0.0071 | 0.9277 ± 0.0091 | 0.8480 ± 0.0273 |
| `smile` (finished) | 0.7895 ± 0.0603 | 0.9351 ± 0.0086 | 0.9267 ± 0.0096 | 0.8498 ± 0.0179 |
| `random` (finished) | 0.8183 ± 0.0578 | 0.9346 ± 0.0051 | 0.9285 ± 0.0056 | 0.8314 ± 0.0401 |

Empty F1 is 1.0000 for every arm.

## 3. The six planned tests (exact two-sided Wilcoxon, Holm over six)

| Contrast | Quantity | Mean ± SD [95 % CI] | Seeds higher | p | Holm p |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `raw6x4` − `random` (authors' recipe against Random) | small F1 | +0.0166 ± 0.0687 [−0.0271, +0.0603] | 10/12 | .1514 | .9082 |
| | pooled IoU | +0.0138 ± 0.0429 [−0.0134, +0.0411] | 7/12 | .4238 | 1.0000 |
| `raw6x4` − `resnet6x4` (input) | small F1 | +0.0207 ± 0.0645 [−0.0203, +0.0616] | 7/12 | .4238 | 1.0000 |
| | pooled IoU | −0.0028 ± 0.0353 [−0.0252, +0.0196] | 4/12 | .7334 | 1.0000 |
| `resnet6x4` − `smile` (rule) | small F1 | +0.0247 ± 0.0730 [−0.0217, +0.0711] | 9/12 | .1763 | .9082 |
| | pooled IoU | −0.0018 ± 0.0297 [−0.0207, +0.0171] | 6/12 | .9697 | 1.0000 |

**No difference was shown.** This is not evidence that the arms are equal: the small-defect intervals reach from about −0.03 to +0.07. The sensitivity variants (no 50 px
filter, without the 4 known wrong masks, without grey-pixel masks) show no difference either (every Holm p over six tests at least .9082). The variant without grey-pixel masks changes
only the three small-defect tests; its Holm p-values still count all six (three small F1, three unchanged pooled IoU). Holm over its three small-defect tests alone gives at least .7002.
Bootstrap intervals of all contrasts are in `stats.json` (`boot_ci95`).

## 4. Drift between sessions

The anchor `random_rs10` agrees with the finished model (small F1 0.8550 and 0.8551, IoU 0.8656 both; 704 of 1,000 images with identical pixel counts), so the warning of
protocol section 7 does not apply. **One anchor is a weak check.** In a later repeat of the finished models (`ckpt_kcenter` run, Dec 29) two 24-label models moved more in small F1:
`random_rs17` by +0.038 and `smile_rs20` by +0.049.

Checked afterwards, not planned: with those repeated `random` and `smile` models in place of the finished ones the reading is the same.

| Contrast | Quantity | Finished models | Repeated models |
| :--- | :--- | :--- | :--- |
| `raw6x4` − `random` | small F1 | +0.0166, p = .1514 | +0.0138 [−0.0245, +0.0521], p = .1514 |
| | pooled IoU | +0.0138, p = .4238 | +0.0140 [−0.0134, +0.0414], p = .4238 |
| `resnet6x4` − `smile` | small F1 | +0.0247, p = .1763 | +0.0206 [−0.0232, +0.0644], p = .1763 |
| | pooled IoU | −0.0018, p = .9697 | −0.0017 [−0.0205, +0.0171], p = .9697 |

## 5. Limits

* One budget (24 labels), one dataset, in-distribution, one training recipe, 80 small test images. The 12 label sets of an arm come from one pool and are not independent samples.
* The label sets also differ in composition: `smile` holds 8.9 defects over 2,400 px, `resnet6x4` 4.9, `raw6x4` 4.2, `random` 2.8 (mean of 24).
* `raw6x4` is the authors' published selection code with raw-pixel input on our pool, with shuffled rows. It is not a replication of their study (protocol, section 6).
* **Known wrong masks among the labels.** 8 pool images have a mask that covers the scan area instead of the particle (found Dec 24). Two of them are in the new label sets: `raw6x4` seed 16
  (image 1351, training) and seed 15 (1351, validation); `resnet6x4` seeds 13 and 19 (1348, validation) and seed 15 (1351, validation). `smile` has none, `random` one (seed 14, 2109, validation).
  Validation images do not change the final-epoch weights, so only `raw6x4` seed 16 was trained with such a mask. It is also the lowest seed of that arm (small F1 0.7285).
  The effect on the score was not measured, and one seed does not show a cause.
* `raw6x4` − `smile` was not a planned contrast and is not tested.
