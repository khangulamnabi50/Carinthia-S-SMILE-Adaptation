# Per-class analysis of the Carinthia-S results (Dec 21 2026)

**Exploratory / post hoc.** Protocol, frozen before any per-class number was computed:
[`class_analysis_protocol.md`](class_analysis_protocol.md). All tables: [`class_analysis/class_tables.md`](class_analysis/class_tables.md).
Code: `experiments/kaggle_benchmark/class_analysis.py`. No model was retrained. The analysis uses the saved label sets of
60 runs and the saved per-image scores of 660 models (6 strategies × 10 seeds × 11 budgets, `ign|50`, curve means).

**Bottom line.** SMILE's two known effects sit in different classes:

1. Its small-defect deficit is entirely inside **class 3**, the 87 % majority class. It is an effect of defect *size*, not of class:
   on large class-3 defects SMILE equals Random.
2. Most of its pooled-IoU advantage comes from **class 4**, 29 of the 500 test images with large defects. Without class 4
   the advantage falls from +0.0135 to +0.0045 (6/10 seeds).

**All of this depends on the filename order of the pkl (section 1), which still needs a pixel-level check.**

![F1 difference to Random by class and size](class_analysis/delta_f1_by_class.png)

## 1. Labels and image order

The pkl is not in the order of the label CSV. It matches ascending filename order: all 226 empty masks fall on class-6
rows, against 8 in CSV order. This is strong but indirect evidence, because swaps between two non-empty images would not show.
`notebooks/kaggle_class_check.ipynb` compares the pixels with the original files.

Class 6 has 227 images and 226 empty masks. The extra one is **image 2465** (test set), labelled "no defect" but with a
17 px mask. It is the image every full-supervision seed missed in `failure_cases.md`. The mask may be an annotation
leftover; this was not checked by eye.

| Class | All | Pool | Test | Median defect px | Small (1-300 px) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 55 | 50 | 5 | 5,377 | 1 |
| 2 | 8 | 6 | 2 | 1,400 | 0 |
| 3 | 4,008 | 3,569 | 439 | 1,094 | 364 (9.1 %) |
| 4 | 289 | 260 | 29 | 4,848 | 3 (1.0 %) |
| 5 | 4 | 4 | 0 | 1,758 | 0 |
| 6 (no defect) | 227 | 202 | 25 | 17 (one image) | 1 |

So 364 of the 369 small-defect images are class 3. Class 4 defects are about four times larger (median).

## 2. What each strategy labels (100 labels, mean over 10 seeds)

| | class 1 | class 2 | class 3 | class 4 | class 5 | class 6 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Uniform draw, expected | 1.2 | 0.15 | 87.2 | 6.4 | 0.10 | 4.9 |
| Random | 1.4 | 0.1 | 87.7 | 5.8 | 0.2 | 4.8 |
| SMILE | 0.7 | 0.0 | 84.8 | **13.5** | 0.2 | **0.8** |
| SMILE-6x4 | 0.4 | 0.7 | 87.0 | 11.2 | 0.2 | 0.5 |
| Hybrid 3+1 | 0.9 | 0.5 | 84.6 | 11.2 | 0.3 | 2.5 |
| SMILE-Local | 0.8 | 0.5 | 76.1 | **20.2** | 0.4 | 2.0 |
| TypiClust | 1.0 | 0.0 | 92.8 | 4.0 | 0.0 | 2.2 |

* **Class 6:** SMILE labels fewer than Random in 10/10 seeds. This restates the known "few empty masks" result.
* **Class 4:** SMILE labels about twice as many on average, but in 8/10 seeds, so it misses the 9/10 wording rule of the
  protocol. SMILE-6x4 (9/10), Hybrid (9/10) and SMILE-Local (10/10) meet it.
* **Classes 2 and 5:** no conclusion. A random draw of 100 is expected to contain 0.15 and 0.10 of them, so every strategy
  is near zero and "SMILE avoids rare classes" can be neither shown nor excluded.
* **Coverage:** SMILE's 100 labels cover 3.2 of the 6 classes on average, Random's 4.1. Diversity in feature space did not
  give more class diversity here.

## 3. F1 and IoU by class (difference to Random, seeds higher / lower)

| Metric | Random | SMILE | SMILE-6x4 | Hybrid 3+1 | SMILE-Local | TypiClust |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Class 3 F1, small (35) | 0.816 | −0.124 (0/10) | −0.224 (1/9) | −0.116 (2/8) | −0.064 (0/10) | −0.118 (0/10) |
| Class 3 F1, large (404) | 0.946 | +0.001 (6/4) | +0.001 (7/3) | +0.000 (4/6) | −0.002 (4/6) | −0.004 (1/9) |
| Class 3 IoU (439) | 0.892 | +0.004 (7/3) | +0.006 (7/3) | +0.002 (5/5) | +0.001 (5/5) | −0.014 (0/10) |
| Class 4 F1 (29) | 0.916 | +0.021 (8/2) | +0.030 (7/3) | +0.021 (7/3) | +0.037 (7/3) | +0.033 (8/2) |
| Class 4 IoU (29) | 0.803 | +0.043 (8/2) | +0.058 (7/3) | +0.048 (7/3) | +0.087 (8/2) | +0.077 (8/2) |

* The class-3 deficit does not meet the protocol's "concentrates in one class" rule (deficit share 100 %, image share
  97 %), because nearly all small test images are class 3 anyway. Class and small size cannot be separated on this test
  set. Within class 3, the deficit is on small defects only.
* TypiClust labels *fewer* class-4 images than Random (4.0 vs 5.8) and still scores higher on class 4. The number of
  class-4 labels therefore does not by itself explain the class-4 gain.
* Class 6: at `ign|50` false-positive rates are low for all strategies (0.1-3.3 %).
* `ign|0` gives the same signs for every row above. The SMILE small-defect difference is then −0.093 (1/9).
* Classes 1 (5 images) and 2 (2 images) are in the generated tables only. No claim is made; class 5 has no test image.

**Added after seeing these results (not in the protocol):** pooled IoU with and without the 29 class-4 images.

| Test images | Random | SMILE | SMILE-6x4 | Hybrid 3+1 | SMILE-Local | TypiClust |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| All 500 | 0.8585 | +0.0135 (8/2) | +0.0191 (8/2) | +0.0136 (7/3) | +0.0226 (8/2) | +0.0101 (7/3) |
| Without class 4 (471) | 0.8753 | +0.0045 (6/4) | +0.0072 (8/2) | +0.0034 (6/4) | +0.0035 (7/3) | −0.0091 (1/9) |

These are curve means over all 11 budgets, not the AULC over 4-50 labels used in `ten_seed.md` and `v2.md`.

## 4. Checks

* F1 over all 500 and over the 36 small images, for all 660 models: identical to the committed `v2/eval/v2_long.csv` (max abs difference 0.0).
* Labelled small and empty counts equal the committed ones for every model that has them.
* The `verify` and `features` steps were tested on synthetic images only: a correct order was confirmed, and an order with
  102 images displaced was rejected.

## 5. Open

* Pixel-level order check, and t-SNE / silhouette by class (Q5): run `notebooks/kaggle_class_check.ipynb` (Kaggle, CPU).
  Until the order is confirmed, do not put class results in the paper.

## 6. What can be claimed

* One dataset, one split, one U-Net, 10 seeds, no tests. Class 4 rests on 29 images.
* Class is confounded with defect size. Links between selection and F1 are correlational.
* Labels: Carinthia-S, Kofler & Hasić, [doi:10.5281/zenodo.16895427](https://doi.org/10.5281/zenodo.16895427), CC BY 4.0.
  `class_labels.csv` adds the pkl index, split and measured defect px.
