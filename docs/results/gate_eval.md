# Label-free fixes for false positives on empty-GT images (Dec 14 2026)

What was done: `experiments/kaggle_benchmark/gate_eval.py` (PR #13) on all 110 Version 1 checkpoints (5 seeds × 11 budgets × {SMILE, Random}, final-epoch weights, no retraining), on top of the frozen A = 50 px filter (`postproc_min_area.md`). Four candidate fixes:

- **gate**: image-level max-probability gate.
- **cgate**: component-level max-probability gate.
- **prior**: Saerens et al. 2002 prior-shift correction, using EM on the unlabelled dev pool.
- **prior + gate / cgate**: the combinations.

tau was chosen on the same seed-2026 pool dev set as A (the code asserts the ids are identical). The primary fix was also declared on dev. The test set was not used for any choice.

Check: the raw test metrics reproduce `history.json` exactly (max abs diff 0.0, all 110 models).

Files: `gate/gate_summary.md` (full script output), `gate/gate_long_chosen.csv` (all models for the reported methods), `gate/empty_fp_columns.csv` (per model: FP pixels on the 24 empty-GT test images, in column 255 vs elsewhere; pi_t, pi_n), and `gate/heat_{smile,random}.png`.

## 1. The gates and the prior correction do not fix the problem

Mean dev per-image F1 over all models rises only from 0.9152 (A50) to at most 0.9175. The best tau for every variant is 0.99, which is the edge of the pre-set grid.

Test results, mean over the 55 models of each strategy:

| strategy | method | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate | large-blob models (FP rate ≥ 0.8) |
|---|---|---|---|---|---|---|
| SMILE | A50 | 0.9154 | 0.9221 | 0.8807 | 0.2182 | 12/55 |
| SMILE | cgate 0.99 + A50 | 0.9166 | 0.9212 | 0.8810 | 0.1758 | 9/55 |
| SMILE | prior + cgate 0.99 + A50 (primary, dev-declared) | 0.9159 | 0.9195 | 0.8803 | 0.1561 | 8/55 |
| Random | A50 | 0.9307 | 0.9300 | 0.8632 | 0.0553 | 2/55 |
| Random | cgate 0.99 + A50 | 0.9313 | 0.9287 | 0.8637 | 0.0182 | 1/55 |
| Random | prior + cgate 0.99 + A50 (primary) | 0.9313 | 0.9287 | 0.8638 | 0.0174 | 1/55 |

Paired SMILE − Random curve mean (5 seeds):

| method | Δ per-image F1 (SMILE higher) | Δ pooled IoU (SMILE higher) |
|---|---|---|
| A50 | −0.0153 ± 0.0156 (1/5) | +0.0175 ± 0.0085 (5/5) |
| cgate 0.99 + A50 | −0.0147 ± 0.0156 (0/5) | +0.0173 ± 0.0077 (5/5) |
| prior + cgate 0.99 + A50 (primary) | −0.0154 ± 0.0147 (0/5) | +0.0165 ± 0.0085 (5/5) |

The gates help both strategies a little, and Random slightly more. Non-empty F1 drops slightly. The F1 gap does not close.

**Why the gate cannot work:** the remaining false components are confident. On the dev set, 82.9% of SMILE's false components (and 57.6% of Random's) have a max probability ≥ 0.99. In nearly every true component (99.8% for SMILE, 99.6% for Random) the max probability is also ≥ 0.99.

**Why the prior correction does not work:** pi_n/pi_t ranges from 0.47 to 1.26 for SMILE and from 0.51 to 2.26 for Random. There is no consistent "SMILE over-predicts defects" shift, and the correction slightly lowers F1. The hypothesis that the defect-heavy labelled set biases the model is not supported in this form.

## 2. Diagnosis: the remaining false positives are a line in the last image column

FP pixels on the 24 empty-GT test images after A = 50, pooled over all models:

| strategy | FP px total | in column x = 255 | models with any FP | models with ≥ 90% of their FP px in x = 255 | models with ≥ 50 FP px outside x = 255 |
|---|---|---|---|---|---|
| SMILE | 46,674 | 45,240 (96.9%) | 18/55 | 16/18 | 2/55 |
| Random | 9,819 | 9,656 (98.3%) | 6/55 | 5/6 | 1/55 |

The heat maps (`gate/heat_*.png`) show a single vertical line on the right edge. On a flagged image the line is on average about 133 px long for SMILE models and about 91 px for Random models. A 1-px line of that length passes the 50 px filter, so this is what the remaining "large blobs" are.

**Interpretation (hypothesis, not yet checked):**
- Only the right edge is affected, not all four. A zero-padding effect of the convolutions would usually show up on every edge. The images are 256 px, which is divisible by 16, so `pad16` adds no padding.
- The models are very confident about the line.

Both points suggest that the training data teaches it, for example masks or images with an artefact in the last column. `experiments/kaggle_benchmark/edge_check.py` (CPU, data only) checks this. For the first and last columns and rows it reports grey-value statistics, columns identical to their neighbour, masks with defect pixels or full-height lines in that column, and the share of SMILE vs Random labelled images with defect pixels in column 255.

## 3. What this means

- **For the thesis:** a large part of SMILE's per-image F1 deficit after A = 50 comes from a column-255 line in a minority of models (16 of 55 SMILE models vs 5 of 55 Random), not from defect-free images being "hard". Once `edge_check` confirms whether the data causes it, the fix belongs in data cleaning, applied identically to both strategies. Post-processing tuned on the outputs is not the right place for it.
- **Hybrid SMILE + random (SMILE+R25):** not worth the ~4.5 h T4 now. The problem it was meant to address (coverage of defect-free images) is not what produces the false positives.
- Claim boundaries as before: 5 seeds, so no significance claims (the minimum two-sided Wilcoxon p with 5 pairs is 0.0625). In-distribution only.
