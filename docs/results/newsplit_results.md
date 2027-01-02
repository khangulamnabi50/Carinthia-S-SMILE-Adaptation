# SMILE-style against Random on the new split: results

Runs Dec 22-24 2026, commit `99c3fa6`, Kaggle T4 x2, two sessions. Protocol, frozen before the run: `newsplit_protocol.md`. All tables: `newsplit/newsplit_summary.md`,
all numbers: `newsplit/stats.json` (both written by the frozen `newsplit_stats.py`). `smile` is our **iterative SMILE-style selection**, not the authors' implementation (section 5).

## 1. Validity

264 of 264 models are valid: 2 arms, 12 new seeds (10-21), 11 budgets. Package versions as in V1. Session 2 (seeds 20 and 21) ran on another Kaggle account
with the same code commit. The protocol's amendment log
(section 9) has this as a late entry, written after the results were known; `model_vs_selection_protocol.md`, amendment 2, recorded it on Dec 25. Session 1's log showed
single-model scores, as the protocol says; no comparison was computed before all 264 models were complete. Both arms of a seed always ran in the same session.
H1 to H3 were computed again from the per-model scores by a second script; all agree to four decimals.

## 2. Pre-registered result (12 paired seeds)

"Pre-registered" means: hypotheses, tests and sample size were committed to this repository before training. There is no public registration.

| | SMILE-style − Random | Mean ± SD [95 % paired-t CI] | Bootstrap 95 % CI | Seeds higher | p | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **H1 (primary)** | small-defect F1, mean over 11 budgets | −0.0169 ± 0.0502 [−0.0488, +0.0150] | [−0.0441, +0.0104] | 3/12 | .1018 (one-sided); .2036 (two-sided) | **not confirmed** |
| H2 | pooled IoU, normalised area from 4 to 50 labels | +0.0174 ± 0.0209 [+0.0041, +0.0308] | [+0.0060, +0.0285] | 10/12 | .0269 (two-sided; Holm .0269) | SMILE-style higher in pooled IoU |
| H3 | large-defect F1, mean over 11 budgets, TOST ±0.01 | +0.0010 ± 0.0077 [−0.0039, +0.0059] | [−0.0035, +0.0048] | 8/12 | .0010 (TOST; Holm .0020) | equivalent |

Means, SMILE-style / Random: small F1 0.7888 / 0.8057, large F1 0.9325 / 0.9314, all-image F1 0.9242 / 0.9247.
Descriptive, no test: on small defects SMILE-style has lower recall (0.7923 / 0.8444) and higher precision (0.8660 / 0.8133), and leaves more small images without a prediction (5.2 % / 2.6 %).
It had labelled fewer small images (2.7 / 3.8 of 50, 4.83 / 7.25 of 100). One of the 132 Random models collapsed (seed 21, 40 labels: no prediction on 47 of the 80 small images) and stays in, as the protocol requires;
no SMILE-style model did.

**Reading (protocol, section 7: not confirmed, mean below 0).** Under the main scoring (50 px filter), the small-defect deficit was **not shown**; without the filter the mean
has the opposite sign (section 3). This is not "no effect": the interval reaches −0.0488. The planned power, simulated with normal differences, was 0.90 for the old effect, 0.72 for three quarters
of it and 0.43 for half of it; the old differences were skewed by two seeds (−0.41, −0.29), which that model only approximates. The old split had −0.121 ± 0.127 (10 seeds, 36 small test images). Pool, test images and seeds all changed, so the reason for the
smaller difference is unknown.

## 3. Sensitivity

| H1 variant | Images | Mean ± SD [95 % paired-t CI] | Bootstrap 95 % CI | Seeds lower | p (one-sided) |
| :--- | ---: | :--- | :--- | :--- | ---: |
| without the 50 px filter | 80 | +0.0011 ± 0.0369 [−0.0224, +0.0245] | [−0.0178, +0.0222] | 7/12 | .4250 |
| without images whose mask grows by more than 10 % through grey pixels | 60 | −0.0133 ± 0.0443 [−0.0414, +0.0149] | [−0.0372, +0.0109] | 9/12 | .1018 |
| less look-alike half | 40 | −0.0251 ± 0.0510 [−0.0575, +0.0073] | [−0.0543, +0.0013] | 9/12 | .0461 |
| more look-alike half | 40 | −0.0087 ± 0.0536 [−0.0428, +0.0253] | [−0.0365, +0.0217] | 8/12 | .1697 |

* Without the 50 px filter the mean has the opposite sign. As the protocol requires, every statement on H1 is limited to the main scoring.
* The .0461 of one half is one of four sensitivity checks, uncorrected and without a decision. It must not be quoted as a finding.

**How fragile H2 is (exploratory, not in the protocol; numbers: `posthoc_checks.md`).**

* Leaving out one seed gives an uncorrected two-sided p from .003 to .054; it is .054 without seed 13, 18 or 21. Without the 50 px filter H2 is nearly unchanged (+0.0175, p = .0269).
* The gain appears concentrated in defect class 4 (63 of the 1,000 test images). Without them the difference is −0.0014 [−0.0158, +0.0130]; on them alone it is +0.0586 [+0.0106, +0.1067].
* SMILE-style had also labelled more class-4 images: 11.2 against 3.2 of the first 50 labels, 22.7 against 5.9 of 100. This is an association; the run does not show that it causes the gain.
* H2 stands as the pre-registered secondary result on pooled IoU. Because of these checks it should not be generalised to better segmentation across defect classes.

## 4. Known wrong masks

In 12 images the mask covers the square scan area instead of the particle: test 371, 454, 3006, 3264 (all large), pool 584, 1015, 1348, 1351, 2109, 2421, 2630, 2852. They were found
after the run and stay in. The two groups act differently.

* **Test images.** None of the 4 has a small defect, so they do not enter the H1 score. They do enter H2 and H3. Post hoc, without them H2 is +0.0175, p = .0269, and H3 is +0.0012 [−0.0039, +0.0062]
  (`posthoc_checks.md`; the H2 value is a separate computation that happens to round to the same number as the check without the 50 px filter).
* **Pool images.** The 8 could be selected and so affect H1, H2 and H3. They were labelled only 3 times in the 24 label sets of 100 images, all in Random sets (two training images, seeds 14 and 21, and one validation image, seed 14) and never in a SMILE-style set (`posthoc_checks.md`).
  The effect on the scores was not measured. All 8 were also among the pool images that the selection clusters.

## 5. Limits

* **Not the authors' SMILE.** We use ImageNet ResNet18 features, PCA to 50 dimensions, t-SNE and a silhouette-chosen number of clusters, again at every step of at most 4 images. The authors used
  raw pixels without PCA (their email) and 6 clusters × 4 images. Do not write "SMILE reproduced" or "SMILE fails".
* **Not active learning with model feedback.** The features are frozen and selection never uses the trained segmentation model. The run evaluates iterative image selection.
  The features come from natural images and may miss cues that are specific to wafer defects.
* **Whether, not why.** The run tests if a difference exists. Label counts are correlational.
* **H2 may come from one defect class.** The pooled-IoU gain appears concentrated in class 4 (section 3, exploratory), so it must not be read as a gain across classes.
* **Wrong masks remain** in the data, 4 test and 8 pool images (section 4). H2 and H3 barely change without the 4 test images; the effect of the 8 pool images on selection and training was not measured.
* **Steps are not always 4 images.** Before budgets 30, 40, 50, 75 and 100 the last step takes 1 or 2.
* **Validation labels.** Part of each budget never updates the weights. Training + validation images at 4 to 100 labels: 3+1, 6+2, 9+3, 12+4, 15+5, 18+6, 23+7, 31+9, 39+11, 58+17, 77+23. All arms have the same counts.
* **One fixed training recipe.** 24 epochs, 128 px patches, learning rate 1e-3 × 0.1 at epochs 8 and 16, final-epoch weights, no early stopping. The validation loss is only logged. Nothing was tuned for this split.
* **Carried-over scoring.** The 300 px limit for "small" was chosen after looking at seeds 5-9 of the old split, and the 50 px filter was tuned on 500 old development images (now in the pool). Columns 254-255 are
  kept in training and removed in scoring. Every non-zero mask pixel counts as a defect, which enlarges some masks (section 3).
* **Mask quality.** The masks were made with SAM2 and checked by experts. The 12 wrong masks and the 20 small test masks enlarged by grey pixels show that errors remain.
* **Repeats that the split check cannot see.** Images that are rotated, rescaled or taken with very different contrast are not covered by the check, so such repeats across pool and test cannot be ruled out.
* **Image resizing.** The look-alike check that built the split (`make_newsplit.py`) resized with PIL `BILINEAR`; the training images use OpenCV `INTER_AREA`.
* **Seeds are the unit.** The intervals show training and selection variation. All seeds share one split, so the intervals leave out the choice of the split and of the 80 small test images.
* **The test set is no longer unseen.** No model was scored on it before this run, though some of its images were labelled training images in earlier runs. Ideas that come from these results need new test data.
* **Shared test images.** The same 80 images serve the size-aware study and the model-or-selection study. No correction across studies was planned. A Holm correction over their five primary tests
  (H1, P1, P2, M1, M2), computed post hoc as a sensitivity check (`posthoc_checks.md`), gives H1 p = .227; only M1 stays below .05 (.012).
  Raw one-sided p: H1 .1018, P1 .0386, P2 .0757, M1 .0024, M2 .1167. P1 and P2 come from the size-aware study, whose results are reported separately.
* One dataset, one U-Net, one training length, up to 100 labels, in-distribution: 85 % of the test images have a look-alike in the pool
  (correlation above 0.8 and mask IoU above 0.3).
