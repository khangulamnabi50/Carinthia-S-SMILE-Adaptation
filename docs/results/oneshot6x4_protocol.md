# One-shot 6 × 4 selection on wafers, 24 labels: protocol (frozen before any training)

Written Dec 26 2026, before any model of this run was trained. Changes go in section 8 with date and what had been seen.

Code: `experiments/kaggle_benchmark/oneshot6x4.py`, tests in `tests/`. Notebook: `notebooks/kaggle_oneshot6x4.ipynb`.

## 1. Why

Paper 1 cannot say it tested the authors' SMILE, because our SMILE arm differs from theirs in two ways:

1. **Allocation.** Ours picks 4 images per step and clusters again each time. On the old split (seeds 0-9), 274 of 280 steps took at most one image per
   cluster, so the Latin hypercube step had no effect. The authors' `SMILE.py` takes 4 images from each of 6 clusters.
2. **Input.** Ours uses ImageNet ResNet18 features with PCA. The authors ran t-SNE on flattened raw grey pixels, without an encoder and without PCA
   (author e-mail, Dec 26 2026).

This run adds both steps, one after the other. It is **exploratory**: the test set and all results of the comparison arms have been seen. Nothing here
can confirm or cancel a pre-registered result of Paper 1.

## 2. Arms (24 labels, seeds 10-21, new split)

| Arm | Input of the clustering | Rule | Models |
| :--- | :--- | :--- | :--- |
| **`raw6x4`** | raw pixels (256 × 256, flattened) → t-SNE | authors' `SMILE.py`, 6 clusters × 4 at once | 12 new |
| **`resnet6x4`** | ResNet18 features → standardise → PCA 50 → t-SNE, as in `smile` | authors' `SMILE.py`, 6 clusters × 4 at once | 12 new |
| `smile` | the same ResNet18 embedding, computed again at every step | ours, 4 images per step | 12 finished |
| `random` | none | uniform | 12 finished |
| `anchor` | labels of `random_rs10` | trained again to compare this session with the finished run | 1 new |

`smile` → `resnet6x4` changes the rule. `resnet6x4` → `raw6x4` changes the input.

* **t-SNE:** scikit-learn 1.6.1, perplexity 30, otherwise the library defaults. This is the setting of the authors' demo notebook. Their Supporting
  Information gives no t-SNE or SMILE setting.
* **Seeds.** The demo uses `random_state = 42`; here the run seed is used for t-SNE and K-Means, to have 12 label sets.
* **`SMILE.py`** is used unchanged (sha256 `31f0b257…97abfb`). It is not copied into this repository.
* **Row order is shuffled per seed (our choice).** `SMILE.py` keeps the first image of each grid cell. On a pool of 3,591 files in name order this prefers
  low image ids: in a trial with seeds 10 and 11, most of the picks had an id below 500. The authors' pool had 67 images. The trial used no model.
* **Validation split:** 18 training + 6 validation images, the counts of the finished 24-label models.

## 3. The label sets are fixed already

`docs/results/oneshot6x4/labelsets.csv` (md5 `a49da1ee28b618139a8ac547e27a48d6`) holds all 24 sets with cluster numbers. They were made on a CPU from the
original Zenodo images, resized to 256 × 256 with OpenCV `INTER_AREA`, as for the dataset file (`carinthia_s_full.pkl`). The ResNet18 features were computed again with the same network and code, because the
feature file of the finished runs was not kept in the results zip. t-SNE reacts to tiny numerical differences, so a repeat on another computer can give other
images; the file is what counts.

Composition, looked at before training (mean per 24 labels; the masks were not used for the choice):

| Arm | small defects (1-300 px) | empty | over 2,400 px |
| :--- | :--- | :--- | :--- |
| `raw6x4` | 1.8 | 2.5 | 4.2 |
| `resnet6x4` | 1.7 | 2.0 | 4.9 |
| `smile` | 1.7 | 0.6 | 8.9 |
| `random` | 1.5 | 1.4 | 2.8 |
| pool share × 24 | 1.9 | 1.2 | 3.3 |

So the 6 × 4 rule labels more empty images and fewer very large defects than our iterative version.

## 4. Training and scoring

Unchanged: AtomAI U-Net, BCE, 128 px patches, 24 epochs, Adam 1e-3 with ×0.1 after 8 and 16 epochs, final-epoch weights, and the training seed of the
finished 24-label model with the same run seed. Scoring `ign|50`: columns 254-255 removed, predicted components under 50 px removed, 1,000 test images
(80 small, 871 large, 49 empty).

## 5. Analysis (unit = seed, n = 12, paired)

Three contrasts: **`raw6x4` − `random`** (the authors' recipe against Random), **`raw6x4` − `resnet6x4`** (input), **`resnet6x4` − `smile`** (rule).

* Tested for each: **small-defect F1** and **pooled IoU** at 24 labels, exact two-sided Wilcoxon. Holm over these six tests.
* Reported without a test: large-defect, empty-image and all-image F1. For everything: mean ± SD, 95 % paired-t interval, seeds higher.
* Sensitivity, always printed: without the 50 px filter; without the 4 test images with known wrong masks; small F1 without grey-pixel masks.
* Also printed: models with no prediction on at least half of the small images, labelled small / empty / very large images, and the anchor.

**What 12 seeds can show.** At 24 labels the finished `smile` − `random` differences have SD 0.043 (small F1) and 0.036 (pooled IoU). With the same SD, the
95 % interval is about ± 0.027 and ± 0.023 wide. Smaller effects will probably stay open.

## 6. How the result may be used

1. If a Holm p is below 0.05: "In an exploratory comparison at 24 labels, … higher / lower", with interval and both scorings.
2. If not: "not shown", with the interval. Never "equal" and never "no effect".
3. `raw6x4` may be called "the authors' published selection code with raw-pixel input, applied to our pool", with the shuffled rows and the seeds named. It is still
   not a replication of their study: other material, pool size, image size, U-Net training and no human correction loop.
4. The result is reported whatever it is. It does not change the name "iterative SMILE-style selection" for our own arm.
5. Nothing is said about other budgets.

## 7. Rules and limits

* One session. The log prints no test score. `check` tests label ids, recipe, checksums, finite loss and recomputes every score from the stored
  predictions. The comparison is computed afterwards, only when all 25 models are valid. No model is dropped or repeated because of its score.
  A broken session is run again completely.
* If the anchor differs from the finished model by more than 0.01 in small-defect F1, this is stated next to every contrast with a finished arm.
  `raw6x4` − `resnet6x4` lies within one session and is not affected.
* The 12 label sets of an arm come from the same pool and nearly the same embedding, so they are not independent samples of images.
* One dataset, in-distribution, one budget, one model. The test set is shared with Papers 1 and 2.

## 8. Amendment log

| Date | Change | Results seen? |
| :--- | :--- | :--- |
| 2026-12-26 | Protocol and label sets frozen | no model of this run trained; all results of `smile` and `random` on this split seen |
| 2026-12-27 | Code review (CodeRabbit), checks only: the notebook stops if the images are not those the label sets were chosen from; `check` refuses a prediction file of the wrong size; `stats` checks label ids, seed and recipe of the finished `smile` / `random` models and prints the anchor warning of section 7. Label sets, training and analysis are unchanged | no model of the real run trained |
| 2026-12-27 | Second code review (CodeRabbit, Gemini), checks only: `atomai` is pinned to 0.8.1, the version of the finished runs; `stats` also compares the remaining training settings of the finished models; a damaged prediction file, a wrong run name or a short loss curve is refused; the table without grey-pixel masks shows small F1 only (the other quantities do not change there). Label sets, training and tests are unchanged | no model of the real run trained |
| 2026-12-27 | **Label sets replaced.** The first sets were chosen from images resized with PIL `BILINEAR`; the dataset file and all finished models use OpenCV `INTER_AREA`. The image check stopped the smoke test before any training. Same code, seeds and settings; on average 9.7 (`raw6x4`) and 5.3 (`resnet6x4`) of 24 images per set are the same as before. The notebook now compares the images with a stored fingerprint (`image_fingerprint.npy`) | no model of the real run trained |
| 2026-12-27 | No change. Run complete (25 of 25 valid), results in `docs/results/oneshot6x4_results.md` | yes |
| 2026-12-30 | After another code review (Gemini), checks and text only: size check of packed predictions for any image size, repeated picks refused, files closed, a note on the Holm count of the variant without grey-pixel masks, known wrong masks among the labels disclosed. The six planned tests, `stats.json`, label sets and models are unchanged | yes |
| 2027-01-01 | After Copilot's review, checks only: in the real recipe the stored predictions must be 256 x 256 and the stored ground truth must be that of the dataset (checksum, rebuilt from the original Zenodo masks). All 25 models still pass; tests, `stats.json`, label sets and models are unchanged | yes |
