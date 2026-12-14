# Empty-mask check: why per-image F1 favours Random but pooled IoU favours SMILE

Data: the Kaggle v1 benchmark (`docs/results/kaggle_benchmark.md`), 5 seeds × 11 budgets × {SMILE, Random} = 110 models, on the same 500 test images (24 of them have an empty GT mask).
Script: `experiments/kaggle_benchmark/empty_mask_check.py`. Full tables: `empty_mask_check/empty_mask_check.md` and `.csv`.

## Metric background

In `al_pipeline.evaluate()` the per-image defect F1 of an empty-GT image is 1.0 only if the prediction is completely empty. One predicted pixel gives 0.0. Each such image therefore carries a weight of 1/500 = 0.002 in the per-image mean, whatever the number of wrong pixels. Pooled IoU counts pixels, so a few false-positive pixels barely move it. Metrics Reloaded discusses this behaviour (images without a target structure, and per-image versus pooled aggregation) as a known pitfall of overlap metrics: Maier-Hein, Reinke et al., *Nature Methods* 2024, doi:10.1038/s41592-023-02151-z (arXiv:2206.01653).

## Test side (done, from the results zip)

1. **Most of the per-image F1 gap comes from the 24 empty-GT images.** Split as all = (476/500) × non-empty gap + (24/500) × empty gap, the curve-mean gap (SMILE − Random) of −0.0239 is about −0.0185 from the empty-GT images and −0.0054 from the 476 non-empty images (means over the 11 budget rows in table B of the full tables).
2. **SMILE models flag empty images more often.** 47 of 55 SMILE models flag at least 20 of the 24 empty-GT images, against 24 of 55 Random models. 4 of 55 SMILE models flag none, against 21 of 55 Random models.
3. **Most flagged predictions are tiny.** In the models that flag anything, the median predicted area on an empty-GT image is a few pixels (median of per-model medians: 3.5 px for SMILE, 1.5 px for Random, out of 65,536 px). In 23 of 51 SMILE models and 25 of 34 Random models, every flagged prediction is under 10 px. Some models predict a larger blob (≥ 50 px) on almost every empty image. That happens in some runs of both strategies (for example, `smile_rs2` at 12 and 75 labels, and `random_rs4` at 12 and 16 labels).
4. The behaviour is all-or-nothing per model: a model flags either almost all 24 empty images or almost none. This points to a systematic model output (for example, a few pixels that fire on every image), not to image-specific errors. **This is a hypothesis; it has not been checked**, because the per-image CSVs do not store where the pixels are.

## Labelled side (pending: needs `mask_stats.csv`)

The question is whether SMILE's labelled sets contain fewer empty-mask images than Random's, so that SMILE models never learn to output an empty mask. This needs the GT mask sizes. Run `notebooks/kaggle_mask_stats_cell.py` on Kaggle (CPU) and send back `mask_stats.csv`. Then:

```
python experiments/kaggle_benchmark/empty_mask_check.py analyse --runs bench_out/runs \
    --mask_stats mask_stats.csv --out_dir docs/results/empty_mask_check
```

This adds the empty-image counts per run and budget, the defect-pixel fraction of each labelled set compared with the pool, and the Spearman correlation (`scipy.stats.spearmanr`) between empty images in the training set and empty-GT false positives. The script rebuilds the labelled set at every budget from `state.json` and checks it against `n_train` / `n_val` in `history.json`. The check passed for all 110 models.

## What this does and does not show

- It shows that the per-image F1 ranking is driven mostly by 24 of the 500 images, often by predictions of only a few pixels. Report per-image F1 on the non-empty images, pooled IoU, and the empty-GT false-positive rate side by side. Do not report one number alone.
- It does not show that SMILE is better or worse. With 5 seeds there are no significance claims (see `kaggle_benchmark.md`).
- A minimum-area post-processing step would remove predicted components smaller than N pixels, for example with `skimage.morphology.remove_small_objects`. It must be evaluated on **all** test images, so it needs the saved checkpoints (Kaggle output). The 23 + 25 models whose empty-image predictions are all under 10 px suggest it would change the per-image F1 noticeably. This is not measured yet.
