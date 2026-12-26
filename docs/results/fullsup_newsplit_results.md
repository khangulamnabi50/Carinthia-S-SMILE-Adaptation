# Full supervision on the new split: results

Run Dec 26 2026, commit `7ec3c16`, Kaggle T4 x2, 1.81 h. Protocol: `fullsup_newsplit_protocol.md` (frozen before the run). All tables: `fullsup_newsplit/fullsup_newsplit_summary.md`.
Descriptive only: 3 seeds, no tests.

## 1. Validity

* 19 of 19 models valid; scores recomputed from the stored predictions; no NaN loss; package versions as in the new-split run.
* **Anchor:** the finished model `random_rs10` with 100 labels, trained again here, has identical pixel counts on 1,000 of 1,000 test images. The label-budget scores and this reference can be compared directly.

## 2. Reference (`ign|50`, mean ± SD of seeds 10-12)

| Arm | small F1 | large F1 | all F1 | pooled IoU |
| :--- | :--- | :--- | :--- | :--- |
| `atomai` (main) | 0.8653 ± 0.0032 | 0.9514 ± 0.0009 | 0.9469 ± 0.0009 | 0.8848 ± 0.0049 |
| `atomai_long4x` | 0.8771 ± 0.0023 | 0.9614 ± 0.0006 | 0.9565 ± 0.0007 | 0.9187 ± 0.0023 |
| `scratch_bce` | 0.8350 ± 0.0252 | 0.9451 ± 0.0039 | 0.9390 ± 0.0054 | 0.8758 ± 0.0229 |
| `scratch_dicebce` | 0.8701 ± 0.0068 | 0.9526 ± 0.0010 | 0.9483 ± 0.0014 | 0.8787 ± 0.0008 |
| `imagenet_bce` | 0.8687 ± 0.0050 | 0.9574 ± 0.0011 | 0.9524 ± 0.0013 | 0.9137 ± 0.0012 |
| `imagenet_dicebce` | 0.8810 ± 0.0007 | 0.9581 ± 0.0006 | 0.9540 ± 0.0006 | 0.9081 ± 0.0130 |

Empty F1 is 1.0000 for every arm. Without the 50 px filter only `scratch_bce` marks empty images (0, 6 and 1 of 49).

## 3. 100 labels (12 seeds) as % of full supervision, AtomAI U-Net

First number: against `atomai`, the same training length (protocol). In brackets: against `atomai_long4x` (computed afterwards).

| Labels chosen by | small F1 | large F1 | all F1 | pooled IoU |
| :--- | :--- | :--- | :--- | :--- |
| SMILE | 95.1 (93.8) | 99.5 (98.5) | 99.2 (98.2) | 99.7 (96.0) |
| Random | 96.5 (95.2) | 99.5 (98.5) | 99.3 (98.3) | 98.4 (94.8) |
| Size quota + Random | 99.5 (98.2) | 99.3 (98.2) | 99.3 (98.3) | 99.0 (95.4) |
| Size quota + SMILE | 99.8 (98.5) | 99.1 (98.1) | 99.2 (98.2) | 99.0 (95.3) |
| Entropy | 92.1 (90.9) | 98.4 (97.3) | 98.0 (97.0) | 100.4 (96.7) |

* The entropy IoU above 100 % is reported as it is. It does not show that more labels hurt.
* The percentages depend on the training length: the 100-label models were not trained four times longer, so the bracketed gap mixes labels and training.
* The high quota percentages do not change the size-aware result: a gain over Random was not shown and the IoU guard of the SMILE comparison was not met.

## 4. Exploratory findings (not in the protocol)

1. **What is left on small defects is mostly the outline.** No main or long model scores F1 below 0.5 on any of the 80 small images. 72 % of the wrong pixels of `atomai` lie within 1 px of the
   mask outline and 91 % within 2 px. Growing a small mask by one pixel alone gives F1 0.858 against itself.
2. **Random and SMILE lose small F1 mainly through a few failed images.** At 100 labels, 2.6 (Random) and 4.1 (SMILE) of 80 small images have F1 below 0.5; with full supervision 0, with the quota 1.0 and 0.6.
   The SD over seeds is 0.041 and 0.053, against 0.019 and 0.010 with the quota.
3. **Pooled IoU depends strongly on single images.** Test image 1482 (mask 1,704 px) gets 20,566 to 42,098 predicted px from the three `atomai` models. Without it the main reference is 0.8978 instead of 0.8848, `atomai_long4x` 0.9207.
   Five images give two thirds of the pixel-error reduction of `atomai_long4x`. The new-split IoU result (H2) stays without image 1482: +0.0186 instead of +0.0174, 9 of 12 seeds.
4. **Known wrong masks confirmed.** Images 371, 454, 3264 and 3006 have the lowest mean F1 of all 1,000 over the 18 models. In 120, 75 and 577 the prediction also covers only part of the mask; the images must be looked at before calling these masks wrong.
5. **Paper 2 models.** Dice minus BCE in small F1, seeds 10-12: from scratch +0.064, +0.002, +0.040; with ImageNet start +0.011, +0.019, +0.008. Same direction as with few labels. The IoU of the ImageNet arms is higher
   (0.91 against 0.88), also without image 1482 (0.914-0.915 against 0.894-0.902).

## 5. Sentence for the paper

> With 100 labelled images, randomly chosen labels reached 99.3 % of the all-image F1, 96.5 % of the small-defect F1 and 98.4 % of the pooled IoU of full supervision with the same training length (3,591 labelled images, 3 seeds);
> four times longer training raised the full-supervision reference itself (small-defect F1 0.865 to 0.877, IoU 0.885 to 0.919).

Limits: 3 seeds against 12, one dataset, a test set shared by all studies; 2,873 of the 3,591 labelled images train the weights.
