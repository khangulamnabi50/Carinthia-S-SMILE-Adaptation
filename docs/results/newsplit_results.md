# SMILE-style against Random on the new split: results

Runs Dec 22-24 2026, commit `99c3fa6`, Kaggle T4 x2, two sessions. Protocol, frozen before the run: `newsplit_protocol.md`. All tables: `newsplit/newsplit_summary.md`,
all numbers: `newsplit/stats.json` (both written by the frozen `newsplit_stats.py`). `smile` is our **iterative SMILE-style selection**, not the authors' implementation (section 5).

## 1. Validity

264 of 264 models are valid: 2 arms, 12 new seeds (10-21), 11 budgets. Package versions as in V1. Session 2 (seeds 20 and 21) ran on another Kaggle account
with the same code commit; the amendment log of the protocol does not say so, this file does. Both arms of a seed always ran in the same session.
H1 to H3 were computed again from the per-model scores by a second script; all agree to four decimals.

## 2. Pre-registered result (12 paired seeds)

"Pre-registered" means: hypotheses, tests and sample size were committed to this repository before training. There is no public registration.

| | SMILE-style − Random | Mean ± SD [95 % paired-t CI] | Seeds higher | p | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1 (primary)** | small-defect F1, mean over 11 budgets | −0.0169 ± 0.0502 [−0.0488, +0.0150] | 3/12 | .1018 (one-sided) | **not confirmed** |
| H2 | pooled IoU, normalised area from 4 to 50 labels | +0.0174 ± 0.0209 [+0.0041, +0.0308] | 10/12 | .0269 (two-sided, Holm) | SMILE-style higher in pooled IoU |
| H3 | large-defect F1, mean over 11 budgets, TOST ±0.01 | +0.0010 ± 0.0077 [−0.0039, +0.0059] | 8/12 | .0020 (Holm) | equivalent |

Means, SMILE-style / Random: small F1 0.7888 / 0.8057, large F1 0.9325 / 0.9314, all-image F1 0.9242 / 0.9247.

**Reading (protocol, section 7: not confirmed, mean below 0).** The small-defect deficit was **not shown**. This is not "no effect": the interval reaches −0.0488, and the power for a true effect
half as large as on the old split was only 0.43. The old split had −0.121 ± 0.127 (10 seeds, 36 small test images). Pool, test images and seeds all changed, so the reason for the
smaller difference is unknown.

## 3. Sensitivity

| H1 variant | Images | Mean ± SD [95 % CI] | p (one-sided) |
| :--- | ---: | :--- | ---: |
| without the 50 px filter | 80 | +0.0011 ± 0.0369 [−0.0224, +0.0245] | .4250 |
| without images whose mask grows by more than 10 % through grey pixels | 60 | −0.0133 ± 0.0443 [−0.0414, +0.0149] | .1018 |
| less look-alike half | 40 | −0.0251 ± 0.0510 [−0.0575, +0.0073] | .0461 |
| more look-alike half | 40 | −0.0087 ± 0.0536 [−0.0428, +0.0253] | .1697 |

* Without the 50 px filter the mean has the opposite sign. As the protocol requires, every statement on H1 is limited to the main scoring.
* The .0461 of one half is one of four sensitivity checks, uncorrected and without a decision. It must not be quoted as a finding.

**How fragile H2 is (exploratory, not in the protocol; numbers: `posthoc_checks.md`).**

* Leaving out one seed gives p from .003 to .054; it is .054 without seed 13, 18 or 21. Without the 50 px filter H2 is unchanged (+0.0175, p = .0269).
* The gain sits in defect class 4 (63 of the 1,000 test images). Without them the difference is −0.0014 [−0.0158, +0.0130]; on them alone it is +0.0586 [+0.0106, +0.1067].
  At 100 labels SMILE-style had labelled 22.7 class-4 images on average, Random 5.9.
* H2 is therefore no evidence that SMILE-style selection segments better in general.

## 4. Known wrong masks

In 12 images the mask covers the square scan area instead of the particle: test 371, 454, 3006, 3264 (all large), pool 584, 1015, 1348, 1351, 2109, 2421, 2630, 2852. They were found
after the run and stay in. They cannot affect the H1 score, because none of the 4 test images has a small defect. Post hoc check: without the 4 test images H2 is +0.0175, p = .0269 (`posthoc_checks.md`; a
separate computation that happens to round to the same value as the check without the 50 px filter).

## 5. Limits

* **Not the authors' SMILE.** We use ImageNet ResNet18 features, PCA to 50 dimensions, t-SNE and a silhouette-chosen number of clusters, again at every step of at most 4 images. The authors used
  raw pixels without PCA (their email) and 6 clusters × 4 images. Do not write "SMILE reproduced" or "SMILE fails".
* **Not active learning with model feedback.** The features are frozen and selection never uses the trained segmentation model. The run evaluates iterative image selection.
* **H2 comes from one defect class.** The pooled-IoU gain sits in class 4 (section 3), so it is no evidence of a gain across classes.
* **Wrong masks remain** in the data, 4 test and 8 pool images (section 4). H2 does not depend on the 4 test images; the effect of the 8 pool images on selection and training was not measured.
* **Steps are not always 4 images.** Before budgets 30, 40, 50, 75 and 100 the last step takes 1 or 2.
* **Validation labels.** 24 labels are 18 training + 6 validation images, 50 are 39 + 11, 100 are 77 + 23. The validation loss is only logged. All arms have the same counts.
* **Repeats that the split check cannot see.** Images that are rotated, rescaled or taken with very different contrast are not covered by the check, so such repeats across pool and test cannot be ruled out.
* **Image resizing.** The look-alike check that built the split (`make_newsplit.py`) resized with PIL `BILINEAR`; the training images use OpenCV `INTER_AREA`.
* **Seeds are the unit.** The intervals show training and selection variation, not the choice of the 80 small test images.
* **Shared test images.** The same 80 images serve the size-aware study and the model-or-selection study. No correction across studies was planned. A Holm correction over their five primary tests
  (H1, P1, P2, M1, M2), computed post hoc as a sensitivity check (`posthoc_checks.md`), gives H1 p = .227; only M1 stays below .05 (.012).
* One dataset, one U-Net, one training length, up to 100 labels, in-distribution: 85 % of the test images have a look-alike in the pool.
