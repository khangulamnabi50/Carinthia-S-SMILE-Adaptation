# Phase 2 / Step 2 results: SMILE vs Random on Carinthia-S (Kaggle T4, Dec 13-14 2026)

Protocol: `experiments/kaggle_benchmark/README.md`. In short: 500 fixed test images (`make_splits(4591, 500, 42)`), frozen ImageNet ResNet18 features (our own choice), acquisition steps of 4, AtomAI U-Net (2.37M params), 24 epochs, final-epoch weights, run seeds 0-4, budgets 4-100.
Environment: Kaggle Tesla T4, Python 3.13.16, torch 2.11.0+cu130, sklearn 1.6.1, atomai 0.8.1 (`kaggle_benchmark_v1/env_versions.json`).

Completeness: all 10 runs (SMILE and Random × 5 seeds) finished all 11 budgets in one session. Every round trained for 24 epochs. `evaluate()` and the breakdown agree exactly (max abs diff 0.0). U-Net training took about 54 min per run (sum of `train_seconds`). The session's total wall-clock time was not recorded.

Full tables: `kaggle_benchmark_v1/summary.md` (mean ± SD over seeds; all / non-empty GT / empty GT). Raw rows: `kaggle_benchmark_v1/long.csv`.

## Main observations (5 seeds; no significance claims)

The paired difference is SMILE − Random for the same seed. A curve mean is the mean over all 11 budgets.

| Metric (test, all 500) | Curve-mean Δ (mean ± SD over 5 seeds) | Seeds where SMILE > Random |
| :--- | :---: | :---: |
| Per-image defect F1 | −0.0239 ± 0.0163 | 0/5 |
| Pooled IoU | +0.0174 ± 0.0086 | 5/5 |

1. **Per-image defect F1 favours Random at every budget** (mean Δ between −0.004 and −0.039; SMILE wins 0-2 of 5 seeds per budget).
2. **Much of that gap comes from the 24 empty-GT test images.** Each of them scores either 1 (clean prediction) or 0 (any false-positive pixel). SMILE models predict defects on most of them: the empty-GT false-positive rate is 0.57-0.97 for SMILE and 0.06-0.95 for Random, varying a lot between seeds. On the 476 non-empty images the per-image F1 gap is small and mixed: Δ goes from −0.016 to +0.012, and SMILE wins 1-4 of 5 seeds per budget.
3. **Pooled IoU favours SMILE** at 9 of 11 budgets (all except 4 and 8), and in the curve mean in 5/5 seeds. This comes mainly from higher pixel recall (for example, at 100 labels recall is 0.951 vs 0.932 and precision is 0.958 vs 0.956; means over seeds).
4. More labels help both strategies only modestly after about 12-16 labels. Per-image F1 is 0.86-0.87 at 4 labels and 0.91-0.94 at 75-100 labels.

## How to read this (claim boundaries)

- With 5 seeds, the smallest possible two-sided Wilcoxon p is 0.0625, so none of these differences can be called significant. Report them as seed-paired trends.
- The result depends on the metric. Per-image F1 treats each empty-GT image as a pass or fail, while pooled IoU weights by pixels. Both should be reported side by side.
- These numbers are **not directly comparable to study_v1** (Report 1). Features (ResNet18 vs U-Net `net.bn`), the acquisition step (4 vs 10) and the budgets all differ. In this setup, the Report 1 observation "SMILE best at 50 labels" (per-image F1) is not reproduced: at 50 labels, Δ F1 = −0.0165 ± 0.0262 (1/5 seeds) and Δ IoU = +0.0169 ± 0.0112 (5/5 seeds).
- The results are in-distribution only: one dataset, with near-duplicate neighbours between pool and test (KNOWN_ISSUES §2.6).

## Open questions (not yet checked)

- Do SMILE's labelled sets contain fewer empty-mask images than Random's? That would explain the empty-GT false positives. It needs the masks (`state.json` train/val ids + `masks_u8.npy`).
- Run `baselines/model_breakdown.py` on the saved checkpoints in the Kaggle output to confirm the empty-GT behaviour per image.
