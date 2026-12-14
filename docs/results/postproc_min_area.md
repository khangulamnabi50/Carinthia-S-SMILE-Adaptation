# Minimum-area post-processing on the saved checkpoints (Dec 14 2026)

What was done: all 110 Version 1 checkpoints (5 seeds × 11 budgets × {SMILE, Random}, final-epoch weights, no retraining) were re-predicted exactly like `evaluate()`. Predicted 8-connected components smaller than A pixels were then removed (same operation as `skimage.morphology.remove_small_objects`). Code: `experiments/kaggle_benchmark/postproc_eval.py`. Full tables: `postproc/postproc_summary.md`, `postproc/postproc_long.csv`.

Check: with A = 0 the test metrics reproduce `history.json` exactly (max abs diff 0.0, all 110 models).

## Choice of A (test set not used)

The dev set is 500 pool images that are unlabelled in every run's final state, drawn with seed 2026 (ids in `postproc/dev_set.json`). One global A was chosen for all models by the highest mean dev per-image F1:

| A (px) | 0 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| mean dev per-image F1 | 0.8755 | 0.9055 | 0.9106 | 0.9136 | 0.9152 | 0.9012 |

**A = 50 px** (0.08% of a 256×256 image). The dev labels come from the pool. In a real active-learning loop they would not be free, so A is a design choice made with held-out data, not an AL result.

## Results (test, 500 images; 5 seeds, no significance claims)

| | raw (A = 0) | filtered (A = 50) |
|---|---|---|
| Per-image F1, mean over all 55 models: SMILE / Random | 0.8893 / 0.9132 | 0.9154 / 0.9307 |
| Curve-mean Δ per-image F1 (SMILE − Random), seeds SMILE higher | −0.0239 ± 0.0163, 0/5 | −0.0153 ± 0.0156, 1/5 |
| ... part from the 24 empty-GT images | −0.0185 | −0.0078 |
| ... part from the 476 non-empty images | −0.0054 | −0.0075 |
| Curve-mean Δ pooled IoU, seeds SMILE higher | +0.0174 ± 0.0086, 5/5 | +0.0175 ± 0.0085, 5/5 |
| Models with zero empty-GT false positives: SMILE / Random | 4/55 / 21/55 | 37/55 / 49/55 |

1. **Filtering helps both strategies.** Per-image F1 rises on average by +0.026 for SMILE and +0.018 for Random, almost entirely because empty-GT images become correct. Non-empty F1 drops slightly (for example, at 100 labels from 0.9393 to 0.9336 for SMILE and from 0.9445 to 0.9443 for Random), because small true defects are removed too. Pooled IoU barely changes.
2. **About a third of the raw F1 gap disappears** (−0.0239 → −0.0153). The share from empty-GT images falls from −0.0185 to −0.0078. These were the speckle false positives.
3. **What remains is real and has two parts.** First, 12 of 55 SMILE models (against 2 of 55 Random) still flag at least 80% of the empty-GT images, because they predict blobs of 50 px or more there; these are the large-blob models listed in `empty_mask_check.md`. Second, the non-empty gap becomes slightly more negative (−0.0075).
4. **Pooled IoU still favours SMILE in 5/5 seeds**, unchanged by filtering. The disagreement between metrics remains. Per-image F1 (mean over images) favours Random; pooled IoU (pixel-weighted) favours SMILE.

## How to report it

Report raw and filtered side by side, state that A = 50 was chosen on a held-out pool dev set, and keep per-image F1 on non-empty images, pooled IoU and the empty-GT false-positive rate as separate rows. Do not claim that either strategy is better overall: with 5 seeds no difference is significant, and the two metrics disagree.
