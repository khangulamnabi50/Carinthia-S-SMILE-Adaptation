# Best-val epoch vs final epoch: what the saved histories show (Dec 20 2026, descriptive)

Files: [`best_vs_final/best_vs_final_checkpoint.csv`](best_vs_final/best_vs_final_checkpoint.csv) (321 rows, one per run × budget)
and the same table as `.xlsx` with an arm summary sheet. Built from `history.json` only, with no retraining.

| Source | Runs |
| :--- | :--- |
| 10-seed extension (`ten_seed/runs`) | SMILE + Random, seeds 5-9, 11 budgets each |
| v2 session 1 (Kaggle, Dec 19-20; interim, not committed elsewhere yet) | SMILE-6x4 seeds 0-9; SMILE-Hybrid 3+1 seeds 0-9 (rs8 6 budgets, rs9 7 budgets) |

V1 seeds 0-4 are not included, because the repo holds only their `long.csv` and no per-epoch history.

## Mean over models (val loss is the training-time validation split of the labelled images)

| arm | models | mean best epoch | best epoch = 24 | mean best val loss | mean final val loss | mean gap (final − best) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 55 | 12.8 | 3 | 0.0410 | 0.0514 | 0.0104 |
| SMILE | 55 | 7.8 | 1 | 0.0561 | 0.0904 | 0.0343 |
| SMILE-6x4 | 110 | 10.2 | 0 | 0.0629 | 0.0916 | 0.0288 |
| SMILE-Hybrid 3+1 | 101 | 11.8 | 6 | 0.0487 | 0.0655 | 0.0168 |

## Caveats

1. **Best-epoch test scores are not available.** Every run (V1, 10-seed, v2) used `use_best_checkpoint=False`, which
   saves only final-epoch weights. The best-val weights stayed in memory and were never written to disk. Comparing
   them on the test set needs retraining under a new protocol.
2. The validation split is tiny at low budgets (1 image at budget 4, 2 at budget 8), so the best epoch there is noisy.
   This is the reason the protocols use final-epoch weights.
3. The larger final-minus-best gap for SMILE is a validation-loss observation only, on different val images per run.
   It is not evidence about test performance.
4. The test columns are final-epoch scores: `ign|50` from v2 `eval/v2_long.csv`, raw from `history.json`.
