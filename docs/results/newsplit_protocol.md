# New split, 12 new seeds: does SMILE's small-defect deficit replicate? (frozen before any run)

Written Dec 22 2026. Committed **before** any model is trained on this split. Any later change goes in the amendment log
(section 9) with its date and whether a result had been seen. It is independent of the conference that is chosen.

Code: `experiments/kaggle_benchmark/` (`make_newsplit.py`, `bench.py --split_csv`, `v2_eval.py score`, `newsplit_stats.py`).
Notebook: `notebooks/kaggle_newsplit.ipynb`. Run steps: `experiments/kaggle_benchmark/NEWSPLIT.md`.

## 1. Why

On the old split SMILE scored lower than Random on small defects (1-300 px): F1 0.673 vs 0.794, 0/10 seeds higher. Three
weaknesses remain: only 36 small test images; the 300 px threshold was chosen after looking at seeds 5-9; and many test
images look like pool images. This run repeats the comparison on images and seeds that played no part in finding the effect.

## 2. The split

File: `docs/results/newsplit/split_g1.csv` (md5 `e495ef87716dc10bd45514a62381a887`, checked by the notebook), built by
`make_newsplit.py` from the original Zenodo files. Facts below: `split_g1.json`.

| | Pool | Test |
| :--- | :--- | :--- |
| Images | 3,591 | **1,000** |
| Small defects (1-300 px) | 289 | **80** (old split: 36) |
| Large defects (> 300 px) | 3,125 | 871 |
| Empty masks | 177 | 49 |

Sizes use the mask cropped to columns 0-253, as in all earlier scoring.

* **Unseen test images.** No image of the old 500-image test set, and none of the 500-image dev set on which the 50 px filter
  was tuned, is in the new test set. All of them are in the pool. No trained model was ever scored on the new test images. Some of
  them were labelled training images in earlier runs; every model here is trained from scratch.
* **Grouping.** Images are linked if either rule holds; connected images form a group, and a group is never divided:
  1. *Repeat:* the high-passed, whitened images correlate at r ≥ 0.45 at some shift.
  2. *Look-alike:* plain image correlation ≥ 0.94 and mask IoU ≥ 0.5, both masks non-empty.
* **Draw.** Whole groups in random order (seed 20261222) until each class × size stratum has its proportional share.

**What the check of all 10,536,345 pairs showed.**

* Seven pairs (11 images) score r ≥ 0.52, and the six we viewed appear to show the same object again: 614/616/1012, 1040/3465,
  1861/3217, 2879/3731 and 2050/4385. Pairs from 0.49 down that we viewed are different objects, mostly tiny particles in the
  same scan square. The threshold 0.45 is therefore on the safe side. At 0.40 those tiny particles chain into one group of 64.
* The rules give 105 groups of two or more images (256 images, largest group 8). In the old split 31 linked pairs lay across
  pool and test. In the new split there are none.
* **Look-alikes remain.** 85 % of the new test images have a pool image with correlation > 0.8 and mask IoU > 0.3 (old split:
  87 %). These are different particles, centred on the same plain wafer background. Grouping at that level would join most of
  the dataset into one group, so no split can remove it. Results stay **in-distribution**.
* Not covered: repeats that are rotated, rescaled or taken with very different contrast.

The thresholds were set by looking at image pairs only, before the final draw. No model result was used.

## 3. What is trained

| Item | Setting |
| :--- | :--- |
| Arms | **SMILE** and **Random**, code unchanged |
| Seeds | **10-21** (12 new seeds, paired); seeds 0-9 are not reused or pooled |
| Budgets | 4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100 labels, in steps of 4 |
| Features | frozen ImageNet ResNet18, 512-d average pool, computed once |
| Model | AtomAI U-Net, 128 px patches, 24 epochs, lr 1e-3 × 0.1 at epochs 8 and 16, final-epoch weights |
| Input | raw images, border columns kept, as in V1 |
| Masks | any non-zero pixel = defect, as in V1 |

That is 24 runs and 264 models. Only the split and the seeds differ from V1.

## 4. Scoring

Exactly as v2 (`v2_eval.py`): columns 254-255 removed from prediction and mask, then predicted components under 50 px removed
(`ign|50`). The 300 px and 50 px values are carried over and will not be changed.

* **Small-defect F1** (per run): mean per-image F1 over the 80 small test images, averaged over the 11 budgets.
* **Large-defect F1:** the same over the 871 large images.
* **Pooled IoU:** ΣTP / Σ(TP + FP + FN) over all 1,000 images, area under the curve over budgets 4-50 divided by 46.

## 5. Hypotheses and tests (unit = seed, n = 12, Δ = SMILE − Random)

| | Hypothesis | Test | Decision |
| :--- | :--- | :--- | :--- |
| **H1 (primary)** | SMILE has lower small-defect F1 | exact Wilcoxon signed-rank, one-sided | confirmed if p < 0.05 |
| H2 (secondary) | pooled IoU differs | exact Wilcoxon, two-sided | Holm over H2 and H3, 0.05 |
| H3 (secondary) | large-defect F1 is equivalent within ±0.01 | paired-t TOST | Holm over H2 and H3, 0.05 |

H1 is the only primary test, so it is not corrected. It is one-sided because earlier seeds fixed the direction; the two-sided
p is reported too. For every Δ: mean ± SD, 95 % paired-t and bootstrap intervals, and the number of seeds.

**Sensitivity of H1 (reported, no decision):** without the 50 px filter; without the 20 small test images whose mask grows by
more than 10 % through grey pixels; and separately for the less and the more look-alike half of the small images (highest
repeat score with any pool image).

**Descriptive only:** small-defect recall and precision; share of small images with no prediction; collapsed models (at least half
of the small images with no prediction); all-image F1; F1 per budget; small and empty images labelled.

**Rules against bias**

* Sample size is fixed: no early stop and no extra seeds, whatever the numbers look like.
* `newsplit_stats.py` computes no comparison until all 264 models are complete and valid. The training log does show
  single-model test scores; they must not lead to any change.
* No model is excluded for a poor score, including collapsed ones. An interrupted run is continued from its last saved budget.
* A run is invalid if its split, labelled ids, ground truth, budgets or checkpoint md5 do not match. It is repaired and
  scored again, never dropped.

## 6. Power

From the old Δ (mean −0.121, SD 0.127, n = 10), simulated with normal differences and the exact one-sided test at n = 12:

| True effect | Power |
| :--- | :--- |
| as observed (−0.121) | 0.90 |
| three quarters (−0.091) | 0.72 |
| half (−0.060) | 0.43 |

First estimates are often too large, so the lower rows are realistic. The old Δ are also skewed by two seeds (−0.41, −0.29),
which the normal model only approximates. More test images reduce the image noise but not the variation between seeds.

## 7. How each outcome will be read

| H1 | Reading |
| :--- | :--- |
| Confirmed | The small-defect deficit replicates on unseen images and new seeds of Carinthia-S. |
| Not confirmed, mean Δ below 0 | Not shown. Report the interval and the power; do not write "no effect". |
| Not confirmed, mean Δ at or above 0 | The earlier deficit did not replicate. Then the message is that small test sets gave an unstable conclusion. |

If the grey-mask or no-filter variant has the opposite sign to the main result, the claim is limited to the main scoring.
Each outcome is reported. H2 and H3 are reported whatever H1 shows.

## 8. Limits

* One dataset, one U-Net, one training length, budgets up to 100 labels, in-distribution.
* The run tests *whether* the deficit exists, not *why*. Label counts are correlational.
* Features are frozen, so this is iterative sample selection, not active learning with model feedback.
* Later arms (for example forced small defects or entropy) may use this split, but each needs its own protocol. Once these results
  have been seen, the test set no longer counts as unseen for ideas based on them.

## 9. Amendment log

**Late entry (execution, Dec 24 2026; recorded Jan 1 2027, after the results were known).** Session 2 (seeds 20 and 21, 44 of the 264 models) ran on another Kaggle account than session 1 (seeds 10-19),
with the same code commit `99c3fa6` and the same GPU type. Split, seeds, training, scoring, hypotheses and thresholds are unchanged. Seen before session 2: no comparison, because `newsplit_stats.py` computes none
before all 264 models are complete. Session 1's log showed single-model test scores (section 5); whether anyone read them is not recorded. Should have been logged on Dec 24.

| Date | Change | Results seen? |
| :--- | :--- | :--- |
| 2026-12-22 | Protocol frozen | no (no model trained on this split) |
| 2026-12-22 (amendment 1, after Copilot's review, before the real run) | Analysis and notebook only: (a) a scored csv whose checkpoint is missing is invalid (a results zip without checkpoints is re-checked against the md5 list the live run wrote); (b) the exact Wilcoxon test is now also exact with ties: zeros dropped, average ranks, all 2^n sign patterns (without ties the p-value is unchanged); (c) the summary shows the bootstrap intervals; (d) the notebook uses one pinned code commit and stops if a resumed session used another. Split, seeds, training, hypotheses and thresholds are unchanged | no real run. Only the smoke test had been run (seeds 10-11, budgets 4 and 8, 2 epochs, discarded) |
| 2026-12-23 (disclosure, no change) | While checking the Paper 2 code, Claude counted the small-defect images among the 100 labels of each SMILE and Random label set of seeds 10-19, from the image ids in the committed `labelsets.csv` joined with the full-image mask size `gt_px` in `split_g1.csv` (small = 1-300 px). This is one of the descriptive quantities of section 5, looked at before the run was complete. It has no part in H1-H3. Split, seeds, training, scoring, hypotheses and thresholds are unchanged | the label counts by strategy, seeds 10-19 only; no model score and no F1 or IoU comparison was seen in this check |
