# Label-free fixes for false positives on empty-GT images (saved V1 checkpoints, no retraining)

Models: 110. Max |raw test metrics − history.json|: 0.00e+00. A = 50 px fixed (from postproc_min_area.md).

## Choice of tau (dev set only, test never used)

Mean dev per-image F1 over all models. gate = image-level, cgate = component-level.

| method \ tau | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|---|---|---|
| gate | 0.9152 | 0.9152 | 0.9152 | 0.9156 | 0.9159 | 0.9160 | 0.9171 |
| cgate | 0.9152 | 0.9152 | 0.9152 | 0.9156 | 0.9159 | 0.9160 | 0.9171 |
| prior+gate | 0.9152 | 0.9152 | 0.9152 | 0.9156 | 0.9160 | 0.9163 | 0.9175 |
| prior+cgate | 0.9152 | 0.9152 | 0.9152 | 0.9156 | 0.9161 | 0.9163 | 0.9175 |

**Chosen tau:** gate = 0.99, cgate = 0.99, prior+gate = 0.99, prior+cgate = 0.99 (0.5 = no gate; ties go to the smaller tau).

**Primary fix (highest mean dev F1 among A50 and the chosen variants, decided before looking at test): prior+cgate0.99+A50**

## Prior-shift estimates (Saerens EM on the unlabelled dev pool)

| strategy | mean train defect px | mean pi_t (model, own train imgs) | mean pi_n (EM, dev pool) | min / max pi_n/pi_t |
|---|---|---|---|---|
| smile | 0.0302 | 0.0364 | 0.0282 | 0.47 / 1.26 |
| random | 0.0205 | 0.0278 | 0.0326 | 0.51 / 2.26 |

EM is only trustworthy if the outputs are roughly calibrated; a ratio far from 1 (e.g. > 3 or < 0.33) means the correction should not be interpreted.

## Test, mean over all models of a strategy (5 seeds × budgets)

| strategy | method | F1 all | F1 non-empty | pooled IoU | empty-GT FP rate | large-blob models (FP rate ≥ 0.8) |
|---|---|---|---|---|---|---|
| smile | raw | 0.8893 | 0.9259 | 0.8803 | 0.8371 | 47/55 |
| smile | A50 | 0.9154 | 0.9221 | 0.8807 | 0.2182 | 12/55 |
| smile | prior+A50 | 0.9147 | 0.9203 | 0.8801 | 0.1962 | 10/55 |
| smile | gate0.99+A50 | 0.9166 | 0.9212 | 0.8808 | 0.1758 | 9/55 |
| smile | cgate0.99+A50 | 0.9166 | 0.9212 | 0.8810 | 0.1758 | 9/55 |
| smile | prior+gate0.99+A50 | 0.9159 | 0.9195 | 0.8802 | 0.1561 | 8/55 |
| smile | prior+cgate0.99+A50 | 0.9159 | 0.9195 | 0.8803 | 0.1561 | 8/55 |
| random | raw | 0.9132 | 0.9315 | 0.8629 | 0.4508 | 24/55 |
| random | A50 | 0.9307 | 0.9300 | 0.8632 | 0.0553 | 2/55 |
| random | prior+A50 | 0.9302 | 0.9298 | 0.8632 | 0.0614 | 2/55 |
| random | gate0.99+A50 | 0.9312 | 0.9286 | 0.8631 | 0.0182 | 1/55 |
| random | cgate0.99+A50 | 0.9313 | 0.9287 | 0.8637 | 0.0182 | 1/55 |
| random | prior+gate0.99+A50 | 0.9312 | 0.9287 | 0.8632 | 0.0174 | 1/55 |
| random | prior+cgate0.99+A50 | 0.9313 | 0.9287 | 0.8638 | 0.0174 | 1/55 |

## Paired SMILE − Random curve mean (mean over budgets per seed, then mean ± SD over seeds)

| method | Δ per-image F1 (SMILE higher) | Δ F1 non-empty | Δ pooled IoU (SMILE higher) |
|---|---|---|---|
| raw | -0.0239 ± 0.0163 (0/5) | -0.0056 ± 0.0095 (2/5) | +0.0174 ± 0.0086 (5/5) |
| A50 | -0.0153 ± 0.0156 (1/5) | -0.0079 ± 0.0116 (1/5) | +0.0175 ± 0.0085 (5/5) |
| prior+A50 | -0.0155 ± 0.0157 (0/5) | -0.0095 ± 0.0109 (1/5) | +0.0169 ± 0.0094 (5/5) |
| gate0.99+A50 | -0.0146 ± 0.0155 (0/5) | -0.0074 ± 0.0133 (2/5) | +0.0176 ± 0.0082 (5/5) |
| cgate0.99+A50 | -0.0147 ± 0.0156 (0/5) | -0.0075 ± 0.0134 (2/5) | +0.0173 ± 0.0077 (5/5) |
| prior+gate0.99+A50 | -0.0154 ± 0.0146 (0/5) | -0.0092 ± 0.0126 (1/5) | +0.0170 ± 0.0091 (5/5) |
| prior+cgate0.99+A50 | -0.0154 ± 0.0147 (0/5) | -0.0092 ± 0.0128 (1/5) | +0.0165 ± 0.0085 (5/5) |

## Diagnosis (A = 50, test empty-GT images; descriptive only)

Border band = 8 px (0.121 of the image area).

| strategy | models flagging ≥1 empty img | mean flagged / 24 | FP px share in border band (pooled) |
|---|---|---|---|
| smile | 18/55 | 5.2 | 1.000 |
| random | 6/55 | 1.3 | 0.989 |

Component max-probability on the dev set (A = 50), components touching GT vs not (share per bin):

| strategy | max-prob bin | true comps | false comps |
|---|---|---|---|
| smile | [0.5, 0.7) | 0.000 | 0.029 |
| smile | [0.7, 0.8) | 0.000 | 0.016 |
| smile | [0.8, 0.9) | 0.000 | 0.025 |
| smile | [0.9, 0.95) | 0.000 | 0.024 |
| smile | [0.95, 0.99) | 0.002 | 0.078 |
| smile | [0.99, 1.0) | 0.998 | 0.829 |
| random | [0.5, 0.7) | 0.000 | 0.016 |
| random | [0.7, 0.8) | 0.000 | 0.067 |
| random | [0.8, 0.9) | 0.000 | 0.122 |
| random | [0.9, 0.95) | 0.001 | 0.069 |
| random | [0.95, 0.99) | 0.003 | 0.150 |
| random | [0.99, 1.0) | 0.996 | 0.576 |

Heat maps of FP pixels on the empty-GT test images: `heat_<strategy>.png`.

5 seeds: no significance claims (minimum two-sided Wilcoxon p with 5 pairs is 0.0625).
pi_t is an approximation (patch sampling with fg_prob 0.5 during training); the prior correction is a test of the 'defect-heavy labelled set' hypothesis, not an exact Bayes adjustment.
