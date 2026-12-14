# Otsu baseline + empty / non-empty breakdown (Phase 2, Step 1)

**Run:** Colab CPU, Dec 13 2026, `baselines/otsu_baseline.py` (code as of PR #2), test split `make_splits(4591, 500, 42)`.
**Raw output:** `/content/drive/MyDrive/al_smile_runs/baselines/otsu/otsu_results.{json,md}` (Drive).
Metric definitions are in [`baselines/README.md`](../../baselines/README.md). The `all` rows are computed exactly like `al_pipeline.evaluate()`.

## Test-set results (500 images: 476 non-empty GT, 24 empty GT)

| method | subset | n | defect F1 (per-img mean) | IoU (micro) | precision | recall | macro F1 | per-img IoU | empty-GT any-FP rate |
|---|---|---|---|---|---|---|---|---|---|
| otsu_bright | all | 500 | 0.0181 | 0.0094 | 0.0095 | 0.3585 | 0.0276 | 0.0094 | 1.0000 |
| otsu_bright | non_empty_gt | 476 | 0.0190 | 0.0098 | 0.0100 | 0.3585 | 0.0281 | 0.0098 | undef |
| otsu_bright | empty_gt | 24 | 0.0000 | 0.0000 | 0.0000 | undef | 0.0177 | 0.0000 | 1.0000 |
| otsu_dark | all | 500 | 0.4622 | 0.3577 | 0.4471 | 0.6415 | 0.7229 | 0.3216 | 1.0000 |
| otsu_dark | non_empty_gt | 476 | 0.4855 | 0.3671 | 0.4619 | 0.6415 | 0.7346 | 0.3378 | undef |
| otsu_dark | empty_gt | 24 | 0.0000 | 0.0000 | 0.0000 | undef | 0.4922 | 0.0000 | 1.0000 |
| otsu_pool_polarity (= dark) | all | 500 | 0.4622 | 0.3577 | 0.4471 | 0.6415 | 0.7229 | 0.3216 | 1.0000 |

The pool-selected polarity is **dark** (chosen on the 4,091 pool images; test GT not used), so its rows are identical to `otsu_dark`.

**ORACLE row withdrawn.** The first run broke F1 ties toward *bright*. On empty-GT images both polarities score F1 = 0, so the oracle picked bright there, which predicts most of the image. That is why the reported oracle row had the same per-image F1 as dark (0.4622) but a lower pooled IoU and precision (0.1757 / 0.1948). The tie-break now prefers the polarity with fewer predicted pixels. Re-run with `FORCE_OTSU = True` to get the corrected oracle row. Per-image F1 is unchanged by the fix (0.4622 all / 0.4855 non-empty), so for per-image F1 the oracle adds nothing over fixed dark polarity.

## What this shows (claim boundaries apply: single dataset, in-distribution test split)

1. **Defects are darker than background.** Fixed dark polarity scores 0.4622 per-image F1; bright scores 0.0181.
2. **The U-Net learns far more than intensity thresholding.** Otsu dark reaches 0.4622 defect F1. The lowest 3-seed mean in `study_v1` Table A at 20 labels is 0.8553 (K-Center), and the 50-label SMILE mean is 0.9440. Otsu over-segments: recall 0.64, precision 0.45.
3. **Empty masks are 24 / 500 = 4.8 % of the test set.** Under `evaluate()` each empty image counts as F1 = 1 (prediction completely empty) or 0 (any FP pixel). That moves `defect_f1_mean` by up to 0.048 on its own, which is larger than the SMILE − Random gap at 50 labels (+0.0183). The U-Net's empty-GT behaviour is therefore needed before interpreting Table A. That is `baselines/model_breakdown.py`, not run yet (needs the saved checkpoints, ideally on a GPU).
4. Otsu predicts defect pixels on 100 % of empty-GT images. This is expected: Otsu always splits a non-constant image into two classes.

## Dataset statistics (full count, `otsu_results.json` → `dataset_stats`)

| split | images | empty GT | empty % | defect-pixel fraction | mean defect fraction (non-empty imgs) | median defect px (non-empty) |
|---|---|---|---|---|---|---|
| all | 4,591 | 226 | 4.92 % | 2.59 % | 2.72 % | 1,155 |
| pool | 4,091 | 202 | 4.94 % | 2.59 % | 2.72 % | 1,152 |
| test | 500 | 24 | 4.80 % | 2.56 % | 2.69 % | 1,173.5 |

(Exact values: all 0.049227 / 0.025858; pool 0.049377 / 0.025887; test 0.048 / 0.025623.) Pool and test have very similar empty-mask rates and defect fractions.

**Correction to Report 1.** Report 1 and the docs stated about 6.7 % empty masks (sampled audit) and about 2.50 % defect pixels (`meta.json` `fg_fraction_est`, from every ~23rd image). The full count gives **4.92 % (226 / 4,591)** and **2.59 %**. Phase 2 writing should use the measured values.
