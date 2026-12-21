# Per-class analysis: protocol (fixed Dec 21 2026, before any per-class result was computed)

**Status: exploratory / post hoc.** All models, label sets and aggregate results already existed, and the small-defect
deficit of SMILE was already known. Nothing here is confirmatory and no p-values are reported.

Known when this was written: the class counts of the label CSV, the order check in section 1, the class counts of the
pool and test split, and all published results (`small_defect.md`, `v2.md`). Not yet looked at: class × defect size,
class composition of any label set, F1 or IoU of any class.

## 1. Linking labels to pkl indices

The label CSV (`image_path;mask_path;filename;label`, 4,591 rows) is sorted by class. The pkl has no filenames, and it is
**not** in CSV order. Hypothesis: pkl index = rank of `filename` in ascending order. Evidence, using the committed
`empty_mask_check/mask_stats.csv` (defect px per pkl index):

| Order tested | empty masks (226) on a class-6 row | class-6 rows (227) with a non-empty mask |
| :--- | :--- | :--- |
| CSV row order | 8 | 219 |
| ascending filename | **226** | **1** |

This is strong evidence for the filename order, but indirect: it does not test swaps between two images of non-empty
classes. A pixel-level check against the original files is a separate step (notebook cell). **All class results are
conditional on it.** The one class-6 row with a non-empty mask is kept as class 6 and is named in the results.

## 2. Data

| Class | Pool (4,091) | Test (500) | Use |
| :--- | :--- | :--- | :--- |
| 1 | 50 | 5 | selection yes; F1 listed only, no claim |
| 2 | 6 | 2 | selection counts; F1 listed only, no claim |
| 3 | 3,569 | 439 | all analyses |
| 4 | 260 | 29 | all analyses |
| 5 | 4 | 0 | selection counts; no test image |
| 6 (no defect) | 202 | 25 | selection; false-positive rate |

Models: 6 strategies (Random, SMILE, SMILE-6x4, Hybrid, SMILE-Local, TypiClust) × 10 seeds × 11 budgets = 660 final-epoch
models. Per-image scores: the session-3 v2 output (`eval/per_image`, GPU, same scoring code for all). Scoring: primary
`ign|50`, `ign|0` as a sensitivity check. Label sets: `state.json` of each run.
Class labels were never used in selection or training.

## 3. Questions and fixed summaries

Seeds are the unit (n = 10), paired by seed against Random. Report mean, SD and wins.

* **Q1 Selection.** Images of each class in the label set at 20, 50 and 100 labels; the expected count for a uniform draw,
  budget × pool share; number of distinct classes covered. Wording rule: "selects fewer (more) than Random" only if the
  sign holds in at least 9 of 10 seeds at 100 labels.
* **Q2 Defect size by class.** Median and quartiles of defect px, share of small images (1-300 px, frozen threshold).
* **Q3 F1 by class.** Per-image F1 averaged over the class and the 11 budgets, and pooled class IoU. Classes with ≥ 20 test
  images only (3 and 4). Class 6: share of images with any predicted px. The one non-empty class-6 mask is left out of
  the false-positive rate if it is in the test set.
* **Q4 Is the small-defect deficit one class?** Cross the 36 small test images (cropped GT, 1-300 px) with class. For
  each class, compare its share of the summed SMILE − Random deficit on those images with its share of the images.
  "Concentrates in class c" only if deficit share ≥ 1.5 × image share **and** the cell has ≥ 5 images. Also report the
  difference on *large* images within each class, to separate class from size.
* **Q5 Feature space.** ResNet18 features used by SMILE: t-SNE coloured by class, silhouette with class labels (overall and per
  class, 512-d cosine), 10-nearest-neighbour class agreement against the class base rate. Needs a Kaggle CPU run, because the
  feature array is not in the repo.

## 4. Claim boundaries

One dataset, one split, one U-Net. Class is confounded with defect size and with class frequency. Links between selection
and F1 are correlational. Classes 1, 2 and 5 are too rare in the test set for any performance statement.
