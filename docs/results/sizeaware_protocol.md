# Paper 1: size-aware image selection for small defects (frozen before any run)

Written Dec 23 2026, before any model of the new arms was trained. Changes go in section 9 with date and what had been seen.

Code: `experiments/kaggle_benchmark/` (`sizeaware.py`, `bench.py`, `v2_eval.py score`, `sizeaware_stats.py`), tests in `tests/`.
Notebook: `notebooks/kaggle_sizeaware.ipynb`. Run steps: `experiments/kaggle_benchmark/TWO_PAPERS.md`.

**What is known at freeze time.** The new-split run (`newsplit_protocol.md`) supplies the SMILE and Random runs used here. 220 of its
264 models exist, and its logs show single-model test scores. No SMILE-vs-Random comparison on this split has been computed or looked at.
If anyone opens one before this file is on `main`, that must be written in section 9.

## 1. Question

On the old split, SMILE scored lower than Random on small defects (1-300 px): F1 0.673 vs 0.794, 0/10 seeds higher (`small_defect.md`).
SMILE also labelled fewer small-defect images (2.0 vs 10.1 at 100 labels).

1. Does spreading the labels over **estimated defect sizes** repair SMILE's small-defect deficit?
2. Does the same quota improve on plain Random?

**What the old data suggest, stated in advance.** For Random, small-defect F1 hardly changed between 4 and 100 labels (0.77 at 4,
0.82 at 24, 0.82 at 100) while the number of labelled small-defect images rose from 0.5 to 10. TypiClust labelled 8.2 of them at
100 and still scored 0.77. So more small-defect images alone may not help. Question 2 may well end as "not shown". Question 1 has more room.

## 2. Arms

| Arm | Rule | Status |
| :--- | :--- | :--- |
| `random`, `smile` | as in `newsplit_protocol.md` | reused, not retrained |
| **`sizesmile`** | size quota, SMILE inside a size bin | new |
| **`sizequota`** | size quota, uniform random inside a size bin | new |
| `entropy` | model feedback: the most uncertain images | new, literature baseline |

* **Quota.** Images are labelled in the same steps as before (4 or fewer). Every pick goes to the size bin with the fewest labels so far,
  ties at random. SMILE inside a bin is the unchanged `run_smile`; a bin with fewer than 30 unlabelled images uses random picks.
* **Entropy.** The first 4 labels are the same draw as Random. After that, the model of the previous budget scores each pool image by the
  mean of its 50 highest pixel entropies (columns 0-253), and the highest are labelled. The 50 equals the frozen 50 px filter. A mean over
  the whole image would favour large defects. This arm looks at the model; the others do not.

## 3. Size estimate (no label, no model)

Blur (sigma 1), take pixels further than **K = 6** robust units (median absolute deviation + 0.5) from the image median, keep the largest
connected component touching the central half of the image, count its pixels. Bins in px: 0; 1-149; 150-299; 300-599; 600-1199; 1200-2399;
2400-4799; 4800 and more. File: `docs/results/sizeaware/size_proxy.csv` (all 4,591 images, md5 in the notebook), made from the original
Zenodo images by `sizeaware.py`.

**K was not chosen blindly.** On *pool* images of this split, with their masks, K = 4, 6, 8, 12 separated small from large defects with AUROC
0.94, 0.96, 0.96, 0.90, and K = 6 gave the best mask overlap. No test image was used for this choice, but a user without any mask could not have made
it. The paper must say so. Simulated `sizequota` label sets on the pool (300 draws for K = 6, 100 for the others, 2,000 for Random), mean count:

| | small-defect images at 50 / 100 labels | empty at 50 / 100 | > 2400 px at 50 / 100 |
| :--- | :--- | :--- | :--- |
| Random | 4.1 / 7.9 | 2.5 / 4.9 | 6.8 / 13.8 |
| **K = 6** | **9.5 / 18.9** | 6.0 / 12.0 | 11.8 / 23.7 |
| K = 4 | 13.9 / 28.2 | 6.0 / 12.1 | 8.2 / 16.2 |
| K = 8 | 6.7 / 13.3 | 5.8 / 11.8 | 14.9 / 29.5 |
| K = 12 | 2.6 / 5.0 | 4.4 / 9.2 | 19.5 / 38.9 |

The quota therefore also adds empty and very large images; the experiment tests the whole rule, not "more small images" alone.

## 4. Training and scoring

Identical to the new-split run: split `split_g1.csv` (3,591 pool, 1,000 test with 80 small, 871 large, 49 empty), seeds 10-21, budgets 4-100,
AtomAI U-Net, 24 epochs, final weights, scoring `ign|50` by `v2_eval.py`. New: 3 arms × 12 seeds × 11 budgets = 396 models.
Runs go arm by arm: `sizesmile`, `sizequota`, `entropy`.

## 5. Tests (unit = seed, n = 12, paired; quantity = small-defect F1 averaged over the 11 budgets)

| | Hypothesis | Test |
| :--- | :--- | :--- |
| **P1 (primary)** | `sizesmile` > `smile` | exact one-sided Wilcoxon, 0.05 |
| **P2 (primary, second)** | `sizequota` > `random` | the same, **tested only if P1 is significant** (fixed sequence) |
| S (secondary) | `sizesmile` vs `random`; `entropy` vs `random`; `sizequota` vs `entropy` | exact two-sided, Holm over three |

**Guard.** P1 or P2 may be called an improvement "without losing overall quality" only if the 90 % paired-t interval of the pooled-IoU AULC
(4-50 labels, arm − parent) stays above −0.01. Sensitivity without decision: no 50 px filter; without the 20 small test images with
large grey mask areas. Everything else is descriptive.

**Rules against bias.** Fixed sample size, no early stop. `sizeaware_stats.py` computes nothing until all 396 new and 264 parent models are
complete and valid. No model is dropped for a poor score. The new-split result is reported from its own protocol and is not re-tested here.

## 6. Power (simulated: normal differences, n = 12, one-sided 0.05)

| True gain | P1, SD 0.13 (old spread of arm − SMILE) | P2, SD 0.05 (√2 × old spread of Random) |
| :--- | :--- | :--- |
| 0.12 (whole old deficit) | 0.88 | > 0.99 |
| 0.06 (half) | 0.41 | 0.98 |
| 0.04 | 0.24 | 0.81 |
| 0.03 | - | 0.58 |

P2 values ignore the P1 gate. Gains below about 0.04 over Random will probably be missed.

## 7. Reading the outcome

| P1 | P2 | Message |
| :--- | :--- | :--- |
| shown | shown | The size quota repairs SMILE and also beats Random on small defects of Carinthia-S. |
| shown | not shown | The quota repairs diversity sampling; a gain over Random is not shown. |
| not shown | not tested | Spreading labels over estimated sizes was not shown to repair the deficit. Report intervals, not "no effect". |

If the new-split run does not confirm SMILE's deficit, P1 has little to repair; the paper then reports both results as they are.

## 8. Limits and closest work

One dataset, one U-Net, up to 100 labels, in-distribution. K was tuned with pool masks. The test images come from the same dataset, not from new wafers.

**Not new here:** threshold masks as proxies for selection, used by Nath et al. ([arXiv 2209.06285](https://arxiv.org/abs/2209.06285)); cluster-then-pick
one-shot selection, Jin et al. ([doi 10.1016/j.knosys.2022.108278](https://doi.org/10.1016/j.knosys.2022.108278)); balancing small and large objects in the
loss, SOSNet ([doi 10.1109/TNNLS.2023.3338732](https://doi.org/10.1109/TNNLS.2023.3338732)); rareness-aware selection for semiconductor segmentation,
Cai et al. ([arXiv 2507.17359](https://arxiv.org/abs/2507.17359)). A smallest-first rule was worse than Random in Bonkovic et al.
([doi 10.3390/electronics15061196](https://doi.org/10.3390/electronics15061196)); ours is a quota, not smallest-first.
**Our claim is limited to:** a quota over defect size estimated before labelling, with its effect measured separately on small defects.

## 9. Amendment log

| Date | Change | Results seen? |
| :--- | :--- | :--- |
| 2026-12-23 | Protocol frozen | none of the new arms trained; no comparison on this split seen |
| 2026-12-24 | **Amendment 1, who runs it and what is now known** (account and split into two parts asked for by Anurag; details below the table). Code commit, arms, seeds, budgets, training, scoring, tests and the rule "nothing is compared before all models are complete and valid" are unchanged; the notebook file is unchanged. | none of the new arms trained; the new-split SMILE and Random results **have been seen** |
| 2026-12-25 | **Amendment 2, part 2 on a third account** (asked for by Anurag; details below). Code commit, notebook file, arms, seeds, budgets, training, scoring, tests and the no-comparison rule are unchanged. | part 1 checked for validity only; no arm averaged or compared |
| 2026-12-30 | No change to the study. Amendment 2 now says that part 2 did run on the third account, and point 4 (a withdrawal clause that no longer applies) is replaced by what the run showed. | yes, all 396 models analysed on Dec 26 |

**Amendment 1, details**

1. **Account and parts.** All 396 models run on the Kaggle account of Anurag's brother, who runs them himself in his own login. The run
   is split by time, not by result: the notebook starts no training that it *estimates* to end after 10.2 h, saves, and part 2 continues from that output. We
   expect about 10.5 h for part 1 and 9 h for part 2. Training alone is 18 runs per GPU × 53 min = 15.9 h; the new-split sessions (20 runs in 10.45 h, 4 runs in
   2.13 h) add about 9 min per run for test evaluation, selection and scoring. The extra cost of entropy scoring was not measured.
   The results zip of part 1 holds per-image test scores. Until part 2 is complete, only its validity is checked (`check.json`, session info,
   losses, log); no arm is averaged or compared.
   Of the reused SMILE and Random runs, seeds 10-19 were trained on Anurag's account and seeds 20-21 on his brother's, with
   the same code commit, library versions and ResNet18 feature file.
2. **The parent results are known.** The new-split run was completed and analysed on Dec 24, after this protocol was frozen and before any
   model of the new arms was trained. SMILE's small-defect deficit was not confirmed: SMILE − Random −0.017 ± 0.050, lower in 9/12 seeds,
   one-sided p = 0.102, 95 % CI [−0.049, +0.015] (means 0.789 and 0.806). The whole new-split output was seen, not only this test: pooled-IoU AULC
   +0.017 (the quantity of the guard), large-defect F1, the sensitivity variants, F1 per budget, results per class and counts of labelled images. So the last paragraph of section 7 applies: **P1 has little to repair**, and "not shown" is a
   likely outcome. The hypotheses, their order and the thresholds are kept. In the paper this is the second experiment, after the
   new-split comparison.
3. **Labels and training images.** Missing from this protocol: the frozen pipeline sets aside part of the labelled images as a
   validation split that never updates the weights. "50 labels" means 39 training + 11 validation images, and "100 labels" 77 + 23. All arms
   have the same counts, so the comparison stays fair, but the paper must report both numbers.
4. **Known wrong masks.** In 4 large test images (ids 371, 454, 3006, 3264) and 8 pool images (584, 1015, 1348, 1351, 2109, 2421, 2630, 2852)
   the mask covers the square scan area instead of the particle. The screen covered class 3 and this pattern only. All of them stay in,
   as in the parent runs. The 4 test images do not enter small-defect F1; the IoU guard is also reported without them, with no decision.
   This extra number is exploratory: the masks were screened on Dec 24, after the parent results were known, and the parent IoU without
   these 4 images had already been looked at (same conclusion).
   The pinned `sizeaware_stats.py` does not print it. It is computed once, after the pre-registered summary exists, from the same per-image csv
   files: drop the rows of these 4 ids, then apply the unchanged `newsplit_stats.per_run` (`iou_aulc`) and `sizeaware_stats.guard`.
5. **Wording that must be narrower than sections 1, 3 and 7** (the frozen text above is left as it was).
   * "No label, no model" in the title of section 3 is true for each image: its size is estimated without its mask. It is not true for the whole rule,
     because the threshold K = 6 (a grey-level cut, not a cluster count) was chosen with the masks of the pool. The size arms therefore had tuning
     help that SMILE, Random and entropy did not have. The paper calls it a *retrospective study with a threshold tuned on pool masks* and does not call the method label-free or
     ready for a new dataset. Test masks were not used.
   * "Repairs" in the questions and in the outcome table means only what P1 tests: *higher small-defect F1 than SMILE*. A significant P1 does not show that the
     whole deficit is gone.

**Amendment 2, details**

1. **Account.** Amendment 1 said that all 396 models run on the account of Anurag's brother. Part 1 (235 models, 10.31 h) did. Part 2 (161 models)
   was planned on the Kaggle account of a second brother, who runs it himself in his own login, to use his GPU quota, and ran there (7.16 h, finished Dec 26). The reason is time, not a result: part 1
   was checked for validity only.
2. **What is on which account.** Part 1 holds all 12 `sizesmile` seeds, `sizequota` seeds 10-17, and the first 7 and 8 budgets of `sizequota` seeds 18 and 19.
   Part 2 holds the rest of `sizequota` and **all of `entropy`**. So P1 (`sizesmile` against the reused SMILE runs) uses no model of part 2. P2 mixes both parts, and for
   `entropy` the arm and the account cannot be separated. The paper states this.
3. **Checks.** The second account first runs the smoke test. The real run starts only if the log shows `env identical to V1`, 2 x Tesla T4, the feature file md5
   `1d1295297603f265c1dde9dbeeddedde` and all 264 reused models. These checks make an account effect unlikely; they do not make runs bit-identical.
4. **What the finished run showed (added Dec 30, after the results were seen).** Commit, library versions and feature md5 were the same in part 2, and all 396 new models are valid.
   At 4 labels `entropy` and Random share label set and training seed: all 12 pairs of checkpoints are bit-identical (md5), although they were trained on different accounts.
