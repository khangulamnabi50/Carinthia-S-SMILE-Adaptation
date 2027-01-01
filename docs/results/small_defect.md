# Small-defect check, all 10 seeds: results (Kaggle CPU run, Dec 18 2026)

Protocol (frozen before the run): [`small_defect_protocol.md`](small_defect_protocol.md). Raw outputs:
[`small_defect/`](small_defect/) (`small_defect_summary.md`, `small_defect_stats.json`, `small_defect_long.csv`;
the 220 per-image csv files are only in `small_defect_results.zip`, 8.5 MB, not committed).
Descriptive follow-up (not in the protocol): `experiments/kaggle_benchmark/small_defect_posthoc.py` ->
[`small_defect/small_pooled.csv`](small_defect/small_pooled.csv).

Validity: 220/220 models scored on CPU (fp32); max |per-image F1 mean − committed `edge_eval` ign|50| = 0.0019
(limit 5e-3) -> run valid. Test groups (cropped GT, cols 0-253): small 1-300 px = 36, large = 440, empty = 24.

## 1. Pre-registered result

**C1 CONFIRMED.** Seeds 0-4 (never looked at per image), small-image F1 curve mean, SMILE − Random:
−0.068, −0.413, −0.096, −0.086, −0.015. SMILE lower in 5/5, exact one-sided Wilcoxon p = 0.031.
C2 (large images, seeds 0-4): +0.008, +0.004, −0.0005, +0.001, +0.0005; two-sided p = 0.125 (no decision).

Claim allowed: "In an independent set of 5 seeds, SMILE's F1 on small-defect test images (≤ 300 px) was lower than
Random's in every seed." The 300 px threshold and the direction were chosen on seeds 5-9 (post hoc), disclose this.

## 2. Label sets (descriptive; the selection link is correlational and was not a pre-registered test)

Labelled images in the selected set (full-image mask px; small = 1-300 px, empty = 0 px). Ranges over seeds.

| | budget | SMILE seeds 0-4 | Random seeds 0-4 | SMILE seeds 5-9 (post hoc) | Random seeds 5-9 (post hoc) | SMILE fewer, 0-9 | Wilcoxon 2-sided, 0-9 |
|---|---|---|---|---|---|---|---|
| small-defect imgs | 50 | 0-2 | 2-8 | 0-3 | 3-9 | 9/10 (1 tie) | 0.0039 |
| small-defect imgs | 100 | 2 (all seeds) | 5-12 | 0-3 | 7-12 | 10/10 | 0.0020 |
| empty imgs | 50 | 0-1 | 1-4 | 0-2 | 1-4 | 10/10 | 0.0020 |
| empty imgs | 100 | 0-1 | 3-7 | 0-3 | 3-7 | 10/10 | 0.0020 |

Seeds 0-4 alone reproduce the direction in 5/5 for every row (n = 5 minimum two-sided p = 0.0625). Note: for empty
images at 100 labels, "SMILE 0-1" holds for seeds 0-4; in seeds 5-9 SMILE has 0-3 (smile_rs6 = 3).
The n = 10 p-values are descriptive, because seeds 5-9 generated the hypothesis.

## 3. Small-defect metrics by budget (descriptive, 10 seeds, ign|50, 36 small test images)

Mean over seeds; Δ = SMILE − Random paired by seed; p = exact Wilcoxon two-sided, uncorrected per budget (11 budgets).
Per-image F1 is the protocol metric; pixel recall/precision are pooled over the 36 images; detect = share of the 36
images with ≥ 1 true-positive pixel. No component-level (per-defect) metric: the per-image files hold only px counts.

| budget | F1 SMILE | F1 Random | Δ F1 (median) | SMILE higher | p | recall S / R | precision S / R | detect S / R |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.739 | 0.773 | −0.033 (−0.035) | 3/10 | 0.32 | 0.796 / 0.830 | 0.837 / 0.840 | 0.906 / 0.922 |
| 8 | 0.717 | 0.766 | −0.049 (−0.021) | 4/10 | 0.38 | 0.751 / 0.839 | 0.878 / 0.829 | 0.869 / 0.919 |
| 12 | 0.753 | 0.740 | +0.013 (−0.005) | 5/10 | 0.70 | 0.797 / 0.822 | 0.866 / 0.829 | 0.906 / 0.889 |
| 16 | 0.751 | 0.800 | −0.049 (−0.028) | 4/10 | 0.16 | 0.788 / 0.887 | 0.870 / 0.810 | 0.903 / 0.956 |
| 20 | 0.660 | 0.801 | −0.142 (−0.066) | 2/10 | 0.010 | 0.738 / 0.865 | 0.729 / 0.833 | 0.817 / 0.953 |
| 24 | 0.692 | 0.820 | −0.128 (−0.041) | 2/10 | 0.027 | 0.739 / 0.871 | 0.764 / 0.839 | 0.822 / 0.967 |
| 30 | 0.611 | 0.804 | −0.193 (−0.058) | 1/10 | 0.006 | 0.701 / 0.868 | 0.687 / 0.823 | 0.761 / 0.956 |
| 40 | 0.587 | 0.809 | −0.222 (−0.093) | 2/10 | 0.014 | 0.697 / 0.868 | 0.713 / 0.835 | 0.750 / 0.956 |
| 50 | 0.549 | 0.798 | −0.249 (−0.104) | 1/10 | 0.004 | 0.664 / 0.853 | 0.751 / 0.826 | 0.728 / 0.947 |
| 75 | 0.731 | 0.800 | −0.069 (−0.068) | 3/10 | 0.027 | 0.770 / 0.861 | 0.813 / 0.827 | 0.903 / 0.944 |
| 100 | 0.608 | 0.818 | −0.210 (−0.124) | 1/10 | 0.006 | 0.643 / 0.873 | 0.844 / 0.804 | 0.758 / 0.969 |

Curve mean (11 budgets), 10 seeds, mean ± SD:

| metric (small imgs) | SMILE | Random | Δ ± SD | SMILE higher | Wilcoxon 2-sided |
|---|---|---|---|---|---|
| per-image F1 | 0.673 ± 0.124 | 0.794 ± 0.034 | −0.121 ± 0.127 | 0/10 | 0.0020 |
| pixel recall | 0.735 ± 0.150 | 0.858 ± 0.055 | −0.123 ± 0.173 | 1/10 | 0.0195 |
| pixel precision | 0.796 ± 0.109 | 0.827 ± 0.040 | −0.031 ± 0.102 | 5/10 | 0.43 |
| image detect rate | 0.829 ± 0.150 | 0.943 ± 0.037 | −0.114 ± 0.158 | 1/10 | 0.0098 |

Reading: on average the deficit is a **recall / miss** problem; mean precision is similar (SMILE higher at 8-16 and
100 labels). One exception (section 5): smile_rs3 over-segments small defects at 30-75 labels.

## 4. Where it comes from (exploratory, threshold chosen after looking)

- "Collapse" = a model with zero predicted px on ≥ 18 of the 36 small images. SMILE 13/110 models
  (rs1 b8, b20-50; rs2 b100; rs6 b30-50, b100; rs9 b50, b100), Random 1/110 (rs4 b12).
- Without collapsed models SMILE is still lower: mean small F1 0.742 vs 0.799. So it is a consistent shift plus
  rare large failures, not only outliers. Medians in section 3 are about half the size of the means.
- Collapse is not explained by the count of small labels alone: smile_rs4 has 0 small labels up to 40 and does not
  collapse; smile_rs6 recovers at 75 labels with 0 small labels. Seed-level training instability is part of it.
- On large images SMILE is on par or slightly higher (curve-mean Δ +0.0022 ± 0.0044, 7/10, p = 0.19).

## 5. Additions after cross-checking an external analysis (Dec 19, all descriptive, from the same zip)

All numbers of this section: [`small_defect/section5_numbers.md`](small_defect/section5_numbers.md), written by
`experiments/kaggle_benchmark/small_defect_section5.py` from the per-image files of the zip.

- **Exact split of the all-500 Δ** (10-seed curve mean, SMILE − Random, group mean Δ × group share):
  small 36/500 × (−0.1210) = −0.00871; large 440/500 × (+0.0022) = +0.00195; empty 24/500 × (−0.0087) = −0.00042;
  sum −0.00718 = the all-500 Δ. The small images carry more than the whole net gap; large images partly offset it.
  The empty-image term comes from 4 seeds (3, 6, 8 non-zero, 1 tiny) and uses the both-empty = 1 convention.
- **Scoring sensitivity of C1.** Under `ign|0` (no 50 px filter), seeds 0-4 Δ = −0.058, −0.340, −0.037, −0.090,
  **+0.004** -> SMILE lower in 4/5, one-sided exact p = 0.0625. C1 holds under the pre-registered `ign|50` scoring
  only; report both.
- **Cost of the 50 px filter on small defects.** Small test images whose prediction is non-empty at `ign|0` but
  removed to 0 px by A = 50: SMILE 363 image-model cases, Random 115 (of 3,960 each). Mean small-image F1 lost to the
  filter: SMILE 0.047, Random 0.0165, i.e. −0.031 of the −0.121 small Δ (matches `ign|0` −0.090 vs `ign|50` −0.121).
  2 of the 36 small test images have GT < 50 px (17 and 46 px), so a correct prediction there is removed by
  construction. A = 50 was tuned on the dev set for overall F1, not for small defects: a limitation to state.
- **Over-segmentation failure (smile_rs3).** Small-image pixel precision 0.45 / 0.21 / 0.19 / 0.56 at 30 / 40 / 50 / 75
  labels with recall 0.92 / 0.96 / 0.96 / 0.89 (e.g. 15,541 FP px vs 4,302 GT px at 40). FPs are spread over many images (largest
  single image 1,114 px). Zero FP on empty images at 30-75; at 100 labels 1,441 FP px on 13/24 empty images. Random rs3
  precision 0.84-0.94 at the same budgets. So SMILE shows two failure modes: missed small defects (several seeds)
  and, in one seed, bloated small-defect masks.
- **Per test image** (mean over 110 models per arm, ign|50): id 2465 (17 px) F1 0 for both (no model hits a
  correct pixel, even at ign|0; 108/110 Random and 107/110 SMILE models predict zero px); id 4564 (56 px) Random 0.616 vs SMILE 0.328 (zero px: 31 vs 58
  models; at ign|0 0 vs 9, so 49 SMILE and 31 Random cases are filter removals).
- Not used as evidence: dropping seeds 1 and 6 (8/8 negative, p = 0.0078) is an outcome-based exclusion; per
  (seed, budget) pair counts and Spearman correlations pooled over budgets treat dependent models as independent.

## Claim boundaries

- Confirmatory: C1 only (seeds 0-4, small-image per-image F1, one-sided).
- Everything with seeds 5-9 or n = 10, the per-budget p-values (11 uncorrected tests), recall/precision/detect and the
  collapse split is descriptive or post hoc.
- Selection -> small-defect miss is a correlation; no intervention (e.g. forcing small-defect labels) was run.
- In-distribution test set (500 imgs, seed 42 split) only; final-epoch checkpoints; ign|50 scoring.
