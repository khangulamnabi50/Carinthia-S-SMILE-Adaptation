# Empty-mask check: why per-image F1 favours Random but pooled IoU favours SMILE

Data: the Kaggle v1 benchmark (`docs/results/kaggle_benchmark.md`), 5 seeds × 11 budgets × {SMILE, Random} = 110 models, on the same 500 test images (24 of them have an empty GT mask).
Script: `experiments/kaggle_benchmark/empty_mask_check.py`. Full tables: `empty_mask_check/empty_mask_check.md` and `.csv` (sections A to E).

## Metric background

In `al_pipeline.evaluate()` the per-image defect F1 of an empty-GT image is 1.0 only if the prediction is completely empty. One predicted pixel gives 0.0. Each such image therefore carries a weight of 1/500 = 0.002 in the per-image mean, whatever the number of wrong pixels. Pooled IoU counts pixels, so a few false-positive pixels barely move it. Metrics Reloaded discusses this behaviour (images without a target structure, and per-image versus pooled aggregation) as a known pitfall of overlap metrics: Maier-Hein, Reinke et al., *Nature Methods* 2024, doi:10.1038/s41592-023-02151-z (arXiv:2206.01653).

## Test side (done, from the results zip)

1. **Most of the per-image F1 gap comes from the 24 empty-GT images.** Split as all = (476/500) × non-empty gap + (24/500) × empty gap, the curve-mean gap (SMILE − Random) of −0.0239 is about −0.0185 from the empty-GT images and −0.0054 from the 476 non-empty images (means over the 11 budget rows in table B of the full tables).
2. **SMILE models flag empty images more often.** 47 of 55 SMILE models flag at least 20 of the 24 empty-GT images, against 24 of 55 Random models. 4 of 55 SMILE models flag none, against 21 of 55 Random models.
3. **Most flagged predictions are tiny.** In the models that flag anything, the median predicted area on an empty-GT image is a few pixels (median of per-model medians: 3.5 px for SMILE, 1.5 px for Random, out of 65,536 px). In 23 of 51 SMILE models and 25 of 34 Random models, every flagged prediction is under 10 px. Some models predict a larger blob (≥ 50 px) on almost every empty image. That happens in some runs of both strategies (for example, `smile_rs2` at 12 and 75 labels, and `random_rs4` at 12 and 16 labels).
4. The behaviour is all-or-nothing per model: a model flags either almost all 24 empty images or almost none. This points to a systematic model output (for example, a few pixels that fire on every image), not to image-specific errors. **This is a hypothesis; it has not been checked**, because the per-image CSVs do not store where the pixels are.

## Labelled side (from `mask_stats.csv`, Kaggle CPU cell, Dec 14)

`mask_stats.csv` (in `empty_mask_check/`) agrees with the Otsu step's counts: 226 of 4,591 masks are empty (202 in the pool, i.e. 4.94%, and 24 in the test set). The pool defect-pixel fraction is 0.0259.

5. **SMILE almost never selects empty-mask images.** Across all 5 seeds and all budgets up to 100 labels, SMILE's labelled sets contain at most 1 empty image (only seed 3 has one). Random's contain 3 to 7 at 100 labels, close to the 100 × 4.94% ≈ 4.9 expected from a random draw.
6. **SMILE selects more defect-heavy images.** From 20 labels on, the defect-pixel fraction of SMILE's labelled sets is 0.032 to 0.034 (mean over seeds), against 0.021 to 0.025 for Random and 0.0259 for the pool.
7. Over all 110 models, the number of empty images in the training set correlates negatively with the number of empty-GT test images that get flagged: Spearman rho = −0.34. This value mixes the two strategies, and the models are not independent, so it is descriptive only.
8. **Within each strategy, empty training images do not explain the false positives.** Random models with no empty training image flag 10.7 of 24 empty-GT images on average (15 models). Random models with at least one empty training image flag 10.9 (40 models). SMILE models flag about 20 or more in both groups (table E). The rho in point 7 therefore mostly reflects the difference between the strategies, not a per-model effect.

**Reading:** SMILE's diversity sampling on ResNet18 features avoids "nothing here" images and favours images with more defect area. Its models then fire on most empty-GT test images, usually with a few pixels. The data does **not** support the simple explanation "SMILE models never see an empty mask". Within Random, seeing 1 to 7 empty images does not change the behaviour. A plausible alternative is the higher defect-pixel share of SMILE's labelled sets (point 6), which would push the U-Net towards predicting defects. This is **untested**: it needs a controlled experiment, for example adding a fixed number of empty images to SMILE's selection, or a minimum-area post-processing evaluation.

## What this does and does not show

- It shows that the per-image F1 ranking is driven mostly by 24 of the 500 images, often by predictions of only a few pixels. Report per-image F1 on the non-empty images, pooled IoU, and the empty-GT false-positive rate side by side. Do not report one number alone.
- It does not show that SMILE is better or worse. With 5 seeds there are no significance claims (see `kaggle_benchmark.md`).
- A minimum-area post-processing step would remove predicted components smaller than N pixels, for example with `skimage.morphology.remove_small_objects`. It must be evaluated on **all** test images, so it needs the saved checkpoints (Kaggle output). The 23 + 25 models whose empty-image predictions are all under 10 px suggest it would change the per-image F1 noticeably. This is not measured yet.
