# Re-scoring with the right-edge scan border excluded (Dec 17 2026)

**This is a preprocessing/evaluation correction for a documented acquisition artefact. It is not a model result and not a win for either strategy.** Background, sources and the a-priori decisions are in `edge_artefact.md`.

What was done: `experiments/kaggle_benchmark/edge_eval.py` (Kaggle, run by Anurag on Dec 17) on all 110 Version 1 checkpoints (5 seeds × 11 budgets × {SMILE, Random}, final-epoch weights, no retraining). Columns 254-255 (the right-edge black border documented by the dataset authors) are removed from prediction **and** GT before scoring. A = 50 px stays frozen from `postproc_min_area.md`. Both choices were fixed before this run. Nothing was tuned on the test set.

Files: `edge_eval/edge_eval_summary.md` (full script output), `edge_eval/edge_eval_long.csv` (every model, variant and subset), `edge_eval/settings.json`.

## Checks

- `full`, A = 0 reproduces `history.json` exactly (max abs diff 0.0, all 110 models).
- `full`, A = 50 reproduces `postproc_min_area.md` (mean F1 SMILE 0.9154 / Random 0.9307, curve Δ −0.0153).
- Test GT in the removed columns: 3 of 500 images, 350 of 839,613 defect pixels (0.04%). All 24 empty-GT images stay empty after the crop.

## 1. Main result (primary row: columns 254-255 ignored, A = 50)

Mean over the 55 models of each strategy:

| strategy | variant | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate | large-blob models (FP rate ≥ 0.8) |
|---|---|---|---|---|---|---|
| SMILE | full image, A = 50 (old) | 0.9154 | 0.9221 | 0.8807 | 0.2182 | 12/55 |
| SMILE | **cols 254-255 ignored, A = 50** | **0.9254** | 0.9221 | 0.8818 | 0.0091 | 0/55 |
| Random | full image, A = 50 (old) | 0.9307 | 0.9300 | 0.8632 | 0.0553 | 2/55 |
| Random | **cols 254-255 ignored, A = 50** | **0.9333** | 0.9300 | 0.8637 | 0.0008 | 0/55 |

Paired SMILE − Random, curve mean (mean over budgets, then mean ± SD over 5 seeds):

| variant | Δ per-image F1 (SMILE higher) | part from 24 empty-GT imgs | part from 476 non-empty imgs | Δ pooled IoU (SMILE higher) |
|---|---|---|---|---|
| full image, A = 0 (raw) | −0.0239 ± 0.0163 (0/5) | −0.0185 | −0.0054 | +0.0174 ± 0.0086 (5/5) |
| full image, A = 50 | −0.0153 ± 0.0156 (1/5) | −0.0078 | −0.0075 | +0.0175 ± 0.0085 (5/5) |
| cols 254-255 ignored, A = 0 | −0.0060 ± 0.0108 (2/5) | −0.0008 | −0.0052 | +0.0182 ± 0.0083 (5/5) |
| **cols 254-255 ignored, A = 50 (primary)** | **−0.0079 ± 0.0109 (1/5)** | −0.0004 | −0.0075 | **+0.0181 ± 0.0081 (5/5)** |

What this shows:

1. **The empty-image part of the F1 gap is almost gone** (−0.0078 → −0.0004). On the empty-GT test images, the remaining false positives after A = 50 were the border line. With the border excluded, 1/55 SMILE and 1/55 Random models still have any FP there (SMILE rs3 at 100 labels, 1,313 px; Random rs1 at 40 labels, 150 px).
2. **The per-image F1 gap shrinks from −0.0153 to −0.0079 ± 0.0109**, with SMILE higher in 1/5 seeds. What remains comes from the **non-empty images (−0.0075)**, which the border fix does not touch (non-empty F1 is unchanged: SMILE 0.9221, Random 0.9300).
3. **Pooled IoU still favours SMILE: +0.0181 ± 0.0081, 5/5 seeds**, almost unchanged. The two metrics still disagree: per-image F1 slightly favours Random, pooled IoU favours SMILE.
4. The border affected SMILE models more often (16/55 vs 5/55 models had the line after A = 50, `gate_eval.md`). So the correction helps SMILE more. This is a property of the trained models, not evidence that SMILE selects better.

Per-budget tables: `edge_eval/edge_eval_summary.md`, sections 3 and 4.

## 2. Does training also need the fix? (pre-registered rule)

Rule from `edge_artefact.md` §4, fixed before the run: if the `clean` variant (border mirrored at the input, then scored like `ign`) changes the curve-mean Δ by less than one seed-SD and each strategy's mean non-empty F1 by less than 0.005, the eval-side fix is enough for the existing checkpoints.

| A = 50 | ign | clean | change | threshold |
|---|---|---|---|---|
| Δ per-image F1 | −0.0079 | −0.0075 | 0.0004 | < 0.0109 (SD) |
| Δ pooled IoU | +0.0181 | +0.0183 | 0.0002 | < 0.0081 (SD) |
| non-empty F1, SMILE / Random | 0.9221 / 0.9300 | 0.9221 / 0.9300 | 0.0000 / 0.0000 | < 0.005 |

**Result: the rule is met.** For the comparison on these checkpoints, excluding the border at evaluation is enough. Retraining is not needed for this question.

Exploratory only (not part of the rule; the mirrored input is itself something the models never saw): without A = 50, mirroring cuts SMILE's FP pixels on the empty-GT images *outside* columns 254-255 from 2,269 to 30. Some interior false positives next to the border therefore seem to be triggered by it. A = 50 already removes most of them. As decided in `edge_artefact.md`, any **new** training run should remove the border at the input from the start.

## 3. How to report it

- Name it a correction for a documented artefact (Kofler et al. 2024, Zenodo [doi:10.5281/zenodo.10715190](https://doi.org/10.5281/zenodo.10715190)). Say that the ignored columns and A = 50 were fixed before the re-scoring, and show the old full-image rows next to the corrected ones.
- Suggested sentence: "After excluding the documented 2-3 px right-edge scan border from scoring (both strategies identically), SMILE and Random are close: per-image F1 Δ −0.008 ± 0.011 (SMILE higher in 1/5 seeds), pooled IoU Δ +0.018 ± 0.008 (5/5). The remaining F1 difference comes from images that contain defects."
- Claim boundaries: 5 seeds, so no significance claims (the minimum two-sided Wilcoxon p with 5 pairs is 0.0625). In-distribution test set only. No claim that either strategy is better overall.
- Limitations that stay open: empty masks = class 6 is not verified; row 0 and the framing squares are not corrected (row 0 FP pixels after A = 50: 0 for both strategies).
