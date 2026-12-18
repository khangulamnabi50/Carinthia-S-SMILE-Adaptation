# 10-seed paired statistics (scoring: cols 254-255 ignored, A = 50; 500 test images)

Complete runs (20): random_rs0, random_rs1, random_rs2, random_rs3, random_rs4, random_rs5, random_rs6, random_rs7, random_rs8, random_rs9, smile_rs0, smile_rs1, smile_rs2, smile_rs3, smile_rs4, smile_rs5, smile_rs6, smile_rs7, smile_rs8, smile_rs9.
Incomplete runs (left out): none.
Δ = A − B for the same seed. Bootstrap: 10000 resamples of seeds (rng 12345). TOST margin ±0.01.

## Primary tests (seeds 0-9, SMILE − Random; protocol: docs/results/ten_seed_protocol.md)

| test | n | mean Δ ± SD | wins | 95 % bootstrap CI | p | Holm p |
|---|---|---|---|---|---|---|
| H1 IoU AULC 4-50, Wilcoxon two-sided | 10 | +0.0137 ± 0.0238 | 8/10 | [-0.0001, +0.0284] | 0.0840 | 0.1680 |
| H2 F1 curve mean, TOST ±0.01 (paired t) | 10 | -0.0071 ± 0.0075 | 1/10 | [-0.0121, -0.0034] | 0.1287 (90 % t-CI [-0.0115, -0.0028]) | 0.1680 |

H2 equivalence holds only if the TOST p < 0.05, i.e. the 90 % t-CI lies inside ±0.01. Wilcoxon-based TOST p = 0.0420 (secondary).

## All curve-level comparisons

| A − B | seeds | summary | n | mean Δ ± SD | wins | 95 % t-CI | 95 % bootstrap CI | Wilcoxon p | TOST p (t) |
|---|---|---|---|---|---|---|---|---|---|
| smile - random | seeds 0-9 (primary) | IoU AULC 4-50 (H1) | 10 | +0.0137 ± 0.0238 | 8/10 | [-0.0034, +0.0307] | [-0.0001, +0.0284] | 0.0840 | 0.6810 |
| smile - random | seeds 0-9 (primary) | F1 curve mean, 11 budgets (H2) | 10 | -0.0071 ± 0.0075 | 1/10 | [-0.0125, -0.0018] | [-0.0121, -0.0034] | 0.0059 | 0.1287 |
| smile - random | seeds 0-9 (primary) | F1 AULC 4-50 | 10 | -0.0088 ± 0.0111 | 1/10 | [-0.0168, -0.0008] | [-0.0161, -0.0033] | 0.0059 | 0.3723 |
| smile - random | seeds 0-9 (primary) | IoU curve mean, 11 budgets | 10 | +0.0135 ± 0.0213 | 8/10 | [-0.0018, +0.0287] | [+0.0007, +0.0257] | 0.0840 | 0.6901 |
| smile - random | seeds 0-4 (V1) | IoU AULC 4-50 (H1) | 5 | +0.0190 ± 0.0211 | 4/5 | [-0.0072, +0.0451] | [+0.0042, +0.0380] | 0.1250 | 0.8029 |
| smile - random | seeds 0-4 (V1) | F1 curve mean, 11 budgets (H2) | 5 | -0.0079 ± 0.0109 | 1/5 | [-0.0215, +0.0057] | [-0.0172, -0.0005] | 0.1875 | 0.3458 |
| smile - random | seeds 0-4 (V1) | F1 AULC 4-50 | 5 | -0.0097 ± 0.0150 | 1/5 | [-0.0283, +0.0089] | [-0.0232, -0.0009] | 0.1875 | 0.4843 |
| smile - random | seeds 0-4 (V1) | IoU curve mean, 11 budgets | 5 | +0.0181 ± 0.0081 | 5/5 | [+0.0081, +0.0281] | [+0.0118, +0.0244] | 0.0625 | 0.9562 |
| smile - random | seeds 5-9 (new) | IoU AULC 4-50 (H1) | 5 | +0.0084 ± 0.0276 | 4/5 | [-0.0259, +0.0426] | [-0.0124, +0.0329] | 0.4375 | 0.4501 |
| smile - random | seeds 5-9 (new) | F1 curve mean, 11 budgets (H2) | 5 | -0.0064 ± 0.0021 | 0/5 | [-0.0090, -0.0037] | [-0.0081, -0.0048] | 0.0625 | 0.0096 |
| smile - random | seeds 5-9 (new) | F1 AULC 4-50 | 5 | -0.0079 ± 0.0073 | 0/5 | [-0.0169, +0.0011] | [-0.0144, -0.0034] | 0.0625 | 0.2777 |
| smile - random | seeds 5-9 (new) | IoU curve mean, 11 budgets | 5 | +0.0088 ± 0.0300 | 3/5 | [-0.0285, +0.0461] | [-0.0137, +0.0336] | 0.6250 | 0.4666 |

## Per budget, smile − random, seeds 0-9 (primary)

| budget | Δ F1 mean (wins) | F1 95 % boot CI | F1 Wilcoxon p | Δ IoU mean (wins) | IoU 95 % boot CI | IoU Wilcoxon p |
|---|---|---|---|---|---|---|
| 4 | +0.0058 (5/10) | [-0.0080, +0.0225] | 0.8457 | +0.0022 (5/10) | [-0.0182, +0.0252] | 1.0000 |
| 8 | +0.0001 (7/10) | [-0.0105, +0.0088] | 0.4922 | +0.0162 (8/10) | [-0.0068, +0.0393] | 0.1934 |
| 12 | +0.0012 (5/10) | [-0.0099, +0.0120] | 0.9219 | +0.0258 (7/10) | [+0.0008, +0.0510] | 0.1602 |
| 16 | -0.0020 (4/10) | [-0.0083, +0.0043] | 0.6953 | +0.0278 (8/10) | [+0.0043, +0.0515] | 0.0840 |
| 20 | -0.0061 (4/10) | [-0.0173, +0.0034] | 0.4316 | +0.0205 (7/10) | [+0.0057, +0.0384] | 0.0371 |
| 24 | -0.0088 (5/10) | [-0.0224, +0.0010] | 0.4922 | +0.0155 (6/10) | [-0.0030, +0.0376] | 0.2324 |
| 30 | -0.0139 (2/10) | [-0.0299, -0.0010] | 0.0645 | -0.0024 (7/10) | [-0.0244, +0.0182] | 0.6953 |
| 40 | -0.0142 (2/10) | [-0.0264, -0.0041] | 0.0273 | +0.0221 (5/10) | [-0.0074, +0.0648] | 0.6250 |
| 50 | -0.0186 (1/10) | [-0.0327, -0.0064] | 0.0137 | -0.0033 (7/10) | [-0.0263, +0.0145] | 0.7695 |
| 75 | -0.0036 (1/10) | [-0.0063, -0.0006] | 0.0371 | +0.0185 (6/10) | [-0.0014, +0.0399] | 0.1934 |
| 100 | -0.0186 (1/10) | [-0.0295, -0.0078] | 0.0098 | +0.0051 (7/10) | [-0.0088, +0.0188] | 0.4316 |

Per-budget p-values are descriptive (22 tests per pair, no correction). Test set is in-distribution only. With n = 5 seeds the smallest two-sided exact Wilcoxon p is 0.0625; with n = 10 it is 0.0020.
