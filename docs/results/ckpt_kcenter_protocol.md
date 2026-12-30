# Last-epoch or best-validation weights, and a corrected K-Center baseline (frozen before any training)

Written Dec 27 2026. No model of this study was trained when this file was committed. Later changes go in section 8, with the date and what had been seen.

Code: `experiments/kaggle_benchmark/ckpt_kcenter.py`, `src/smile_core.py` (K-Center), `src/al_pipeline.py` (`train_unet`), tests in `tests/test_ckpt_kcenter.py`.
Notebook: `notebooks/kaggle_ckpt_kcenter.ipynb`. Run steps: `experiments/kaggle_benchmark/TWO_PAPERS.md`.

**Exploratory.** The finished new-split run (SMILE-style and Random, last-epoch weights) has been analysed, and the same 1,000 test images are used here.
The plan was reviewed by two other AI models before it was frozen. Neither saw this file.

## 1. Questions

1. The finished runs score the weights of the last epoch. The method paper used the weights with the lowest validation loss. **Does this choice change
   SMILE-style minus Random?** The best-validation weights of the finished runs were never saved, so this needs new training.
2. How does a K-Center baseline that follows Sener and Savarese (ICLR 2018, Algorithm 1) score on this split?

## 2. Design

3 label sources × 24, 50, 100 labels × seeds 10-21 = **108 trainings**. Each gives three scored sets of weights:

| Weights | Epoch | Role |
| :--- | :--- | :--- |
| `last` | 24 | main result, as in all finished runs |
| `best` | lowest loss on the run's own validation images (6, 11 or 23 images); an epoch counts only if it is better by more than 1e-4 | secondary, compared with `last` |
| `large` | same rule on 300 extra images | large-validation diagnostic, outside the label budget: is the small validation set the reason for a change? |

* **SMILE-style and Random:** the frozen label sets of the finished run (`docs/results/model_vs_selection/labelsets.csv`), same training seeds.
* **K-Center:** `docs/results/ckpt_kcenter/kcenter_labelsets.csv` (md5 `376cc62182f77298a08edf46003e7360`), section 3.
* **Training:** unchanged for all. AtomAI U-Net, BCE, 128 px patches, 24 epochs, Adam 1e-3 with ×0.1 after 8 and 16 epochs, new random weights per model.
  About a quarter of the labels are held out for validation and never train the weights (24 = 18 + 6, 50 = 39 + 11, 100 = 77 + 23). Validation crops are fixed.
* **Scoring:** columns 254-255 removed, predicted components under 50 px removed, 1,000 test images (80 small, 871 large, 49 empty).

### Large-validation diagnostic (300 extra images)

`docs/results/ckpt_kcenter/large_val.csv` (md5 `4819ccd932ee764c3493b049f71161b8`). Pool images only, no test image. None of them is in any label set of this
study, so all 108 models use exactly the same set. They were drawn at random within four size classes, to get the size mix of the pool; the masks were used
for this. Seven fixed crops per image give 2,100 patches; the small sets give 1,200 to 2,048.

* Their loss is computed after each epoch without drawing a random number. The training, `last` and `best` are the same with and without them (tested).
* The simulation stays intact: the images remain in the pool, and selection, training images and the small validation sets do not use their masks. No run has
  labelled one of them, so nothing has to be removed per run.
* **They cost 300 extra labels. A model with 24 labels would really need 324.** `large` is therefore never a main result, never a method for 24 to 100 labels, and is
  always called "large-validation diagnostic (outside the label budget)". It is less noisy than the small sets, not free of noise, and not an oracle: it does
  not know the test scores.
* Not chosen: a larger validation share inside the label budget. It would leave fewer training images and break the comparison with all finished runs.
* Limit: the most extreme defects are missing, because K-Center and SMILE-style labelled them.

## 3. K-Center

**Error found on Dec 26.** The old function started every step from a random image and ignored the images labelled before. Algorithm 1 uses the labelled images as
the first centres. The K-Center results of Report 1 belong to that restarted variant. Now all labelled images are centres, only the very first image is random,
and the features are standardised with the statistics of the whole pool at every step.

**CPU test, passed before the freeze:** (a) with one labelled point the farthest point is chosen for every seed; (b) six steps of four give the same 24 images as
one call and as an independent slow implementation; (c) the same loop reproduces the 12 finished Random label sets image by image.

**Differences from the paper that remain:** fixed ImageNet ResNet18 features instead of features of the trained model, and standardised features. Name in the
paper: "greedy K-Center on fixed ResNet18 features". The features were computed again on a CPU from the Zenodo originals; the file is what counts.

**What the label sets look like (looked at before training):**

| Mean of two seeds / per set | K-Center | SMILE-style | Random |
| :--- | ---: | ---: | ---: |
| images shared by two seeds, of 24 | 19.9 | 2.3 | 0.2 |
| images shared by two seeds, of 100 | 85.0 | 21.7 | 3.1 |
| small defects in 24 / in 100 | 0.2 / 0.5 | 1.7 / 4.8 | 1.5 / 7.3 |
| empty images in 24 / in 100 | 0 / 0 | 0.6 / 4.5 | 1.4 / 4.9 |
| defects over 2,400 px in 24 / in 100 | 21.3 / 88.3 | 8.9 / 36.4 | 2.8 / 13.1 |

With fixed features the farthest images are the same for almost every start. **The 12 K-Center runs are therefore 12 trainings on nearly one label set.** Their
spread shows variation from training and from the training / validation split, hardly any from selection. K-Center gets no significance test.

## 4. Analysis (unit = seed, n = 12, paired, mean over the three budgets)

* **Tested:** (SMILE-style − Random with `best`) − (SMILE-style − Random with `last`), for **small-defect F1** and **pooled IoU**. Exact two-sided Wilcoxon, Holm
  over these two.
* **Always shown next to each other:** SMILE-style − Random with `last` and with `best`, mean ± SD, 95 % paired-t interval, seeds above 0.
* Without a test: the same change per budget; `best` − `last` and `large` − `last` for each method; the change with `large`; the chosen epochs; K-Center − Random and
  K-Center − SMILE-style; large-defect, empty-image and all-image F1.
* Sensitivity: without the 50 px filter; without the 4 test images with known wrong masks.
* No equivalence margin. With 12 seeds a margin of ±0.01 F1 would need an SD of the change of about 0.0075; an SD of 0.0157 would succeed in only 16 % of cases
  even if the true change were 0 (simulation). The SD of the change is unknown before the run.

## 5. Check against the finished run

`last` of SMILE-style and Random is compared with the 72 finished models: images with identical pixel counts, and the difference in both metrics. An earlier repeat
of `random_rs10` with 24 labels had identical counts on 704 of 1,000 images and metrics within 0.0001. Models that differ by more than 0.01 are listed.

## 6. How the result may be used

1. `last` stays the main result, because it was fixed before the finished run. `best` stands next to it in the same table.
2. If the direction of SMILE-style − Random differs between `last` and `best`, or its 95 % interval excludes 0 for only one of them, **this is discussed in the main
   text and in the conclusion**, not in a footnote, and every claim names the weights. The code prints this case.
3. If the Holm p is below 0.05: "in an exploratory check, the choice of weights changed the difference by ...". If not: "a change was not shown", with the
   interval. Never "robust", "equal" or "no effect".
4. K-Center: "one nearly fixed label set, trained 12 times", with the shared-image numbers. Its interval must not be read as covering selection, and its width is not
   compared with that of the other methods. No statement on K-Center with learned features.
5. `large` only explains, in its own table and apart from the main results. If a change with `best` is not there with `large`, a noisy small validation set is a possible reason, not a proven one.
6. The older comparison of both weights (Report 1, 3 seeds) is not used as evidence for unequal effects: after 20 labels the label sets of SMILE and K-Center
   had changed as well.
7. The result is reported whatever it is.

## 7. Rules

* The smoke test (6 models, 2 epochs) comes first. Its numbers are discarded.
* The log prints no test score. The analysis runs only when all 108 models are valid. `check` tests label ids, recipe, checksums, losses and chosen epochs, and computes
  every score again from the stored predictions. No model is dropped or repeated because of its score.
* If a session ends early, the next one continues with the valid models. All sessions use the same code commit.
* This run has no go / no-go decision after a few seeds: the SD of 3 seeds is too uncertain (95 % range: 0.5 to 6.3 times the estimate).

## 8. Amendments

| Date | Change | Results seen? |
| :--- | :--- | :--- |
| 2026-12-27 | Protocol frozen | no model of this study trained |
| 2026-12-29 | No change. Run complete (108 of 108 valid), results in `docs/results/ckpt_kcenter_results.md` | yes |
| 2026-12-29 | After a code review: p-values that this protocol does not plan are no longer written to `stats.json` (no table had shown them), and `train` / `resume` stop at invalid files instead of skipping them. No number, label set or training step changed | yes |
| 2026-12-30 | After another code review (Gemini), checks and text only: the summary shows both weights, Holm p and the outcome of section 6, rule 2 for every sensitivity (without the 50 px filter the sign of the small-defect mean changes); known wrong pool masks disclosed; stricter checks of stored predictions and of the finished score files. Section 3 rounds the exact means 21.25 and 7.25 up to 21.3 and 7.3; the summary now prints two decimals. `stats.json`, label sets, models and the two planned tests are unchanged | yes |
