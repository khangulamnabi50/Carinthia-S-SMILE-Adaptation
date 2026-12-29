# Results: last-epoch or best-validation weights, and a corrected K-Center baseline

Dec 29 2026. Protocol, frozen before training: `docs/results/ckpt_kcenter_protocol.md`. All tables: `docs/results/ckpt_kcenter/ckpt_kcenter_summary.md`, all
numbers: `docs/results/ckpt_kcenter/stats.json`. **Exploratory**: the same 1,000 test images were analysed before.

108 of 108 models are valid (one Kaggle session, 2 × T4, code commit `00b3778`). Every score was computed again from the stored predictions. The four main
contrasts and their change were also computed by a second script that shares no code with the first; all agree to four decimals.

## 1. SMILE-style minus Random under both weights

Mean over 24, 50 and 100 labels, 12 paired seeds, 95 % paired-t interval. Exact Wilcoxon, Holm over two tests.

| Quantity | Last epoch (main) | Best validation | Change (best − last) | p | Holm p |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Small-defect F1 | −0.027 [−0.055, +0.002] | −0.012 [−0.038, +0.013] | +0.014 [+0.000, +0.028] | .043 | .085 |
| Pooled IoU | +0.014 [+0.000, +0.027] | +0.020 [+0.005, +0.035] | +0.007 [−0.002, +0.015] | .176 | .176 |

* **A change was not shown** (both Holm p above .05). The direction is the same under both weights, and so is the side of 0 on which each interval lies, so the
  reversal rule of the protocol (section 6, rule 2) does not apply.
* This is not evidence that the weights do not matter. The interval for small defects reaches +0.028, as large as the difference itself.
* The IoU interval with last-epoch weights only just excludes 0 (+0.0002). It is not a tested result.

## 2. Each method: best-validation minus last-epoch weights (no test)

| Method | Small-defect F1 | Pooled IoU |
| :--- | ---: | ---: |
| Random | −0.007 [−0.021, +0.006] | −0.009 [−0.017, −0.000] |
| SMILE-style | +0.007 [−0.009, +0.023] | −0.002 [−0.006, +0.001] |
| K-Center | +0.050 [+0.026, +0.073] | −0.004 [−0.007, −0.001] |

So "best-validation weights degrade every strategy" (first README version) does not hold here: it depends on the method and on the metric.

## 3. Large-validation diagnostic (300 extra images, outside the label budget, no test)

With the epoch chosen on 300 extra images, the change of SMILE-style − Random is +0.000 [−0.011, +0.012] for small defects and −0.001 [−0.006, +0.004] for IoU.
The larger change with the small validation sets is not there. A noisy small validation set is a possible reason, not a proven one.
With these weights SMILE-style − Random is −0.026 [−0.049, −0.004] for small defects: about the same mean as with the last epoch, with an interval that excludes 0.

## 4. K-Center (greedy K-Center on fixed ResNet18 features, no test)

| Last-epoch weights | Random | SMILE-style | K-Center |
| :--- | ---: | ---: | ---: |
| Small-defect F1 | 0.828 | 0.801 | 0.713 |
| Pooled IoU | 0.852 | 0.866 | 0.870 |
| All-image F1 | 0.935 | 0.933 | 0.914 |

* K-Center − Random for small defects: −0.115 [−0.159, −0.071] with the last epoch, −0.058 [−0.091, −0.024] with best-validation weights.
* K-Center − Random for IoU: +0.017 [−0.001, +0.036] and +0.022 [+0.004, +0.040].
* Its label sets hold 0.2 small defects of 24 and 88 of 100 defects over 2,400 px. That fits the low small-defect score; the cause was not tested.
* **One nearly fixed label set, trained 12 times:** two seeds share 19.9 of 24 and 85.0 of 100 images. The intervals show training and split variation, hardly any
  selection variation. They say nothing about K-Center with learned features.

## 5. Repeat of the finished run

The 72 SMILE-style and Random models were trained a second time with the same label sets and seeds. SMILE-style − Random with last-epoch weights:

| | Finished run | This run |
| :--- | ---: | ---: |
| Small-defect F1 | −0.0263 [−0.0544, +0.0018] | −0.0268 [−0.0551, +0.0015] |
| Pooled IoU | +0.0135 [+0.0003, +0.0268] | +0.0135 [+0.0002, +0.0269] |

39 of 72 models are identical in all pixel counts. Three differ by more than 0.01 in small-defect F1 (`random_rs12_b050` +0.038, `random_rs17_b024` +0.038,
`smile_rs20_b024` +0.049); their IoU differs by at most 0.0015. The training is therefore not bit-identical on this GPU setup, and one model with 80 small test
images can move by up to 0.05. Conclusions must rest on the mean of 12 seeds. This is a repeat of the same seeds, not new evidence.

## 6. Limits

Same 1,000 test images as before, one dataset, one training recipe, 80 small test defects. "SMILE-style" is the iterative variant of this repository, not the
authors' 6 × 4 selection.
