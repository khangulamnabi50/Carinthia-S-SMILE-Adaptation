# Results: last-epoch or best-validation weights, and a corrected K-Center baseline

Dec 29 2026. Protocol, frozen before training: `docs/results/ckpt_kcenter_protocol.md`. All tables: `docs/results/ckpt_kcenter/ckpt_kcenter_summary.md`, all
numbers: `docs/results/ckpt_kcenter/stats.json`. **Exploratory**: the same 1,000 test images were analysed before.

108 of 108 models are valid (one Kaggle session, 2 × T4, code commit `00b3778`). Every score was computed again from the stored predictions. The four main
contrasts and their change were also computed by a second script that shares no code with the first; all agree to four decimals.

## 1. SMILE-style minus Random under both weights

Mean over 24, 50 and 100 labels, 12 paired seeds, 95 % paired-t interval. Exact Wilcoxon, Holm over two tests.

Each cell: mean ± SD, interval, seeds above 0.

| Quantity | Last epoch (main) | Best validation | Change (best − last) | p | Holm p |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Small-defect F1 | −0.0268 ± 0.0446 [−0.0551, +0.0015], 4/12 | −0.0125 ± 0.0400 [−0.0379, +0.0130], 5/12 | +0.0143 ± 0.0221 [+0.0003, +0.0284], 8/12 | .0425 | .0850 |
| Pooled IoU | +0.0135 ± 0.0210 [+0.0002, +0.0269], 10/12 | +0.0201 ± 0.0238 [+0.0050, +0.0352], 9/12 | +0.0066 ± 0.0137 [−0.0021, +0.0153], 8/12 | .1763 | .1763 |

* **A change was not shown** (both Holm p above .05). The direction is the same under both weights, and so is the side of 0 on which each interval lies, so the
  reversal rule of the protocol (section 6, rule 2) does not apply to the main scoring.
* **Without the 50 px filter it does apply to small defects.** There SMILE-style − Random goes from −0.0137 [−0.0383, +0.0109] with last-epoch weights to
  +0.0002 [−0.0195, +0.0198] with best-validation weights: the sign of the mean changes, the second mean is practically 0, and both intervals include 0. The change is
  +0.0139 [+0.0019, +0.0259], p = .0342, Holm p = .0684. The rule does not name a scoring, so the paper states this next to the main result: when small
  predicted components are kept, the sign of the mean small-defect difference is not stable between the two weights.
* Clarity also depends on the kind of interval. The protocol uses the paired-t interval. The bootstrap interval (`boot_ci95` in `stats.json`) for small defects excludes 0 with last-epoch
  weights, [−0.0521, −0.0040], and includes 0 with best-validation weights, [−0.0345, +0.0082].
* This is not evidence that the weights do not matter. The interval for small defects reaches +0.0284, as large as the difference itself.
* The IoU interval with last-epoch weights only just excludes 0 (+0.0002). It is not a tested result.
* Not tested (not planned in the protocol): in all-image F1 the change is +0.0041 [+0.0011, +0.0072], 10/12 seeds. SMILE-style − Random moves from
  −0.0026 [−0.0066, +0.0015] to +0.0016 [−0.0036, +0.0067]; both intervals include 0.

## 2. Each method: best-validation minus last-epoch weights (no test)

| Method | Small-defect F1 | Pooled IoU |
| :--- | ---: | ---: |
| Random | −0.0073 [−0.0207, +0.0060] | −0.0090 [−0.0175, −0.0005] |
| SMILE-style | +0.0070 [−0.0086, +0.0226] | −0.0024 [−0.0056, +0.0008] |
| K-Center | +0.0497 [+0.0259, +0.0735] | −0.0041 [−0.0069, −0.0013] |

Untested description of the pattern "best-validation weights degrade every strategy" (first README version):

* **Small-defect F1: the pattern is not there.** The intervals of Random and SMILE-style include 0, and the only large change is a gain of K-Center, which is one
  nearly fixed label set (section 4).
* **Pooled IoU and large-defect F1: the means of all three methods are lower** with best-validation weights, by at most 0.0090 (IoU: table above; large-defect F1: Random
  −0.0055, SMILE-style −0.0021, K-Center −0.0016). For IoU the intervals of Random and K-Center exclude 0, that of SMILE-style does not.

## 3. Large-validation diagnostic (300 extra images, outside the label budget, no test)

With the epoch chosen on 300 extra images, the change of SMILE-style − Random is +0.0005 [−0.0115, +0.0125] for small defects and
−0.0008 [−0.0058, +0.0042] for IoU.
The larger change with the small validation sets is not there. A noisy small validation set is a possible reason, not a proven one.
Limits of the 300 images: they were drawn within size classes, with the pool masks, and the most extreme defects are missing because K-Center and SMILE-style had
labelled them. Two of the 300 (ids 1348 and 2630) have a known wrong mask that covers the scan area instead of the particle; their effect on the chosen epochs was not measured.
With these weights SMILE-style − Random is −0.0263 [−0.0489, −0.0038] for small defects: about the same mean as with the last epoch, with an interval that excludes 0.

## 4. K-Center (greedy K-Center on fixed ResNet18 features, no test)

| Last-epoch weights | Random | SMILE-style | K-Center |
| :--- | ---: | ---: | ---: |
| Small-defect F1 | 0.8283 | 0.8015 | 0.7134 |
| Pooled IoU | 0.8524 | 0.8659 | 0.8696 |
| All-image F1 | 0.9354 | 0.9328 | 0.9138 |

* K-Center − Random for small defects: −0.1149 [−0.1589, −0.0708] with the last epoch, −0.0578 [−0.0913, −0.0244] with best-validation weights.
* K-Center − Random for IoU: +0.0172 [−0.0012, +0.0356] and +0.0221 [+0.0037, +0.0404].
* Its label sets hold, with 24 / 100 labels (mean over seeds): 0.17 / 0.50 small defects, 0 / 0 empty images, 21.25 / 88.33 defects over 2,400 px. That fits the low small-defect score; the cause was not tested.
* **One nearly fixed label set, trained 12 times:** two seeds share 19.9 of 24 and 85.0 of 100 images. The intervals show training and split variation, hardly any
  selection variation. They say nothing about K-Center with learned features.

## 5. Repeat of the finished run

The 72 SMILE-style and Random models were trained a second time with the same label sets and seeds. SMILE-style − Random with last-epoch weights:

| | Finished run | This run |
| :--- | ---: | ---: |
| Small-defect F1 | −0.0263 [−0.0544, +0.0018] | −0.0268 [−0.0551, +0.0015] |
| Pooled IoU | +0.0135 [+0.0003, +0.0268] | +0.0135 [+0.0002, +0.0269] |

39 of 72 models are identical in all pixel counts. Three differ by more than 0.01 in small-defect F1 (`random_rs12_b050` +0.0380, `random_rs17_b024` +0.0377,
`smile_rs20_b024` +0.0493); their IoU differs by at most 0.0015. The training is therefore not bit-identical on this GPU setup, and single small-defect
F1 scores (80 test images) moved by up to 0.0493 here. This is the largest value seen, not an upper bound. Conclusions must rest on the mean of 12 seeds. This is a repeat of the same seeds, not new evidence.

## 6. Per budget, chosen epochs and sensitivity

Change (best − last) of SMILE-style − Random per budget, no test:

| Labels (validation images) | Small-defect F1 | Pooled IoU |
| :--- | ---: | ---: |
| 24 (6) | −0.0059 [−0.0265, +0.0147] | +0.0039 [−0.0113, +0.0191] |
| 50 (11) | +0.0218 [−0.0154, +0.0590] | +0.0064 [−0.0126, +0.0254] |
| 100 (23) | +0.0271 [−0.0039, +0.0581] | +0.0094 [−0.0057, +0.0246] |

Sensitivity, SMILE-style − Random. "Differs" = the direction, or the side of 0 of the paired-t interval, is not the same under both weights (protocol, section 6, rule 2):

| Scoring, quantity | Last epoch | Best validation | Change | p | Holm p | Differs |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| No 50 px filter, small F1 | −0.0137 [−0.0383, +0.0109] | +0.0002 [−0.0195, +0.0198] | +0.0139 [+0.0019, +0.0259] | .0342 | .0684 | **yes** |
| No 50 px filter, pooled IoU | +0.0136 [+0.0002, +0.0269] | +0.0202 [+0.0049, +0.0354] | +0.0066 [−0.0022, +0.0154] | .1763 | .1763 | no |
| Without the 4 wrong test masks, small F1 | −0.0268 [−0.0551, +0.0015] | −0.0125 [−0.0379, +0.0130] | +0.0143 [+0.0003, +0.0284] | .0425 | .0850 | no |
| Without the 4 wrong test masks, pooled IoU | +0.0136 [+0.0002, +0.0270] | +0.0202 [+0.0050, +0.0354] | +0.0066 [−0.0021, +0.0154] | .1763 | .1763 | no |

None of the 4 test images is a small defect, so their small-defect row equals the main result. The chosen epochs of all 108 models are in `stats.json`
(`epochs`), their means in the summary.

## 7. Limits

* **Low precision with 12 seeds.** The SD of the change in small-defect F1 is 0.0221. An equivalence margin of ±0.01 would need about 0.0075 (protocol, section 4).
  So this run can neither show nor rule out a small change.
* The mean over 24, 50 and 100 labels mixes validation sets of 6, 11 and 23 images. The effect of the weights may differ between them (section 6).
* Same 1,000 test images as before, one dataset, one training recipe, 80 small test defects. "SMILE-style" is the iterative variant of this repository,
  not the authors' 6 × 4 selection.
* **Known wrong masks in the pool.** 8 pool images have a mask that covers the scan area instead of the particle (found Dec 24). The K-Center and SMILE-style label sets hold none, the 300 extra
  images hold two (1348, 2630), and the Random sets hold three: seed 14 (584 in training from 50 labels on, 2109 in validation at 24, 50 and 100 labels) and seed 21 (2852 in training from 50 labels on).
  So 4 of the 36 Random models were trained with such a mask, and in the 3 models of seed 14 it could influence the best-validation epoch. The effect on scores was not measured.
