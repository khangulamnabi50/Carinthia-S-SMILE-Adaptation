# 10-seed SMILE vs Random results (seeds 0-9, Kaggle T4, Dec 17-18 2026)

Protocol, fixed before seeds 5-9 were run: `ten_seed_protocol.md`. Raw files: `ten_seed/` (stats, edge_eval scores
for the new seeds, histories and label sets of the 10 new runs). Seeds 0-4 are the V1 runs (`kaggle_benchmark.md`,
scored in `edge_eval/edge_eval_long.csv`). All numbers use the primary scoring `ign|50`: columns 254-255 void in
prediction and GT, min-area A = 50, all 500 test images. Δ = SMILE − Random for the same seed.

## Run checks

| Check | Result |
| :--- | :--- |
| Completeness | 10/10 new runs (SMILE and Random × seeds 5-9) finished all 11 budgets in one session, 9.72 h wall-clock (`ten_seed/session_info.json`) |
| Environment | identical to V1 for every recorded package (torch 2.11.0+cu130, torchvision 0.26.0, numpy 2.1.3, sklearn 1.6.1, scipy 1.16.3, atomai 0.8.1, Python 3.13.16); `env_diff_vs_v1` is empty |
| Features | the V1 ResNet18 array was copied in; its metadata JSON is byte-identical to V1's (`ten_seed/features_resnet18_imagenet.json`). The md5 was printed in the notebook log, which is not in the zip |
| Scoring consistency | `edge_eval.py` full-image A = 0 vs `history.json`: max abs diff 0.0 on all 110 new checkpoints; `evaluate()` vs breakdown: 0.0 |
| Training time | 51.7-51.9 min of U-Net training per run (V1: 54.1-54.6) |

## Primary tests (n = 10 seeds)

| Hypothesis | Quantity | Mean Δ ± SD | SMILE higher | 95 % bootstrap CI | Test | p | Holm p | Outcome |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| H1 | pooled IoU, AULC budgets 4-50 | +0.0137 ± 0.0238 | 8/10 | [−0.0001, +0.0284] | exact Wilcoxon, two-sided | 0.084 | 0.168 | **not supported** at α = 0.05 |
| H2 | per-image F1, curve mean over 11 budgets | −0.0071 ± 0.0075 | 1/10 | [−0.0121, −0.0034] | TOST ±0.01, paired t | 0.129 | 0.168 | **equivalence not shown**: 90 % t-CI [−0.0115, −0.0028] crosses −0.01 |

The Wilcoxon-based TOST for H2 gives p = 0.042. It was declared secondary in the protocol, so it does not change
the H2 outcome.

## What the data do show (secondary, not pre-registered as primary)

1. **Per-image F1 is lower with SMILE, consistently.** On the H2 quantity, a plain two-sided exact Wilcoxon gives
   p = 0.0059 (SMILE higher in 1/10 seeds). The t-CI [−0.0125, −0.0018] and the bootstrap CI exclude 0. In the new
   seeds alone the deficit replicates: −0.0064 ± 0.0021, SMILE lower in 5/5. The size is small, about 0.7 F1 points.
   This test was not one of the two primary tests. Report it as a secondary finding next to the failed equivalence.
2. **After the border fix the F1 gap comes from the non-empty images.** The contribution of the 24 empty-GT images
   to the curve-mean Δ F1 is between −0.004 and +0.002 per seed. On the 476 non-empty images Δ F1 is −0.0071 ± 0.0082
   (SMILE higher in 1/10, Wilcoxon p = 0.0098). With `ign|50` the empty-GT false-positive rate is 0.025 for SMILE and
   0.017 for Random, averaged over the 55 new models of each strategy.
3. **The IoU advantage is smaller and less stable than in V1.** Curve-mean Δ IoU was +0.0181 ± 0.0081 (5/5) in seeds
   0-4 and is +0.0088 ± 0.0300 (3/5) in seeds 5-9. Seed 5 favours Random (−0.030) and seed 6 favours SMILE (+0.053).
   Over 10 seeds: +0.0135 ± 0.0213 (8/10), Wilcoxon p = 0.084. Pixel recall is higher with SMILE (curve mean
   +0.0117 ± 0.0218, 9/10, p = 0.049) and precision is about equal (+0.0033, 5/10). This matches V1: SMILE's IoU gain,
   where it shows, comes from recall.
4. **Per budget** (22 descriptive tests, no correction): Δ F1 is negative at every budget from 16 on. Its bootstrap CI
   excludes 0 at 30, 40, 50, 75 and 100 (for example, at 100 labels −0.0186, SMILE higher in 1/10). Δ IoU is positive
   at 9 of 11 budgets. Its bootstrap CI excludes 0 only at 12, 16 and 20 labels (+0.021 to +0.028).
5. **SMILE varies more between seeds.** At 50 labels: SMILE F1 0.9249 ± 0.0212 vs Random 0.9435 ± 0.0055. At 100 labels:
   0.9293 ± 0.0168 vs 0.9479 ± 0.0033. For example, smile_rs5 drops to IoU 0.814 at 50 labels after 0.902 at 40.

## Exploratory (post hoc, Dec 18): where the non-empty F1 gap comes from in seeds 5-9

Not pre-registered. The 300 px size threshold was chosen after looking at the data. Input: raw per-image CSVs
(full image, A = 0), seeds 5-9 only. The V1 per-image CSVs for seeds 0-4 exist only in the V1 Kaggle output.
Script: `experiments/kaggle_benchmark/small_defect_split.py`; rows: `ten_seed/small_defect_split.csv`.

Of the 476 non-empty test images, 36 have ≤ 300 defect px and 440 have more. Means over seeds 5-9:

| budget | Δ F1 non-empty | from ≤ 300 px (36) | from > 300 px (440) | SMILE F1 ≤ 300 | Random F1 ≤ 300 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | +0.0072 | −0.0025 | +0.0097 | 0.767 | 0.800 |
| 24 | +0.0027 | −0.0004 | +0.0031 | 0.821 | 0.826 |
| 30 | −0.0144 | −0.0121 | −0.0023 | 0.662 | 0.822 |
| 50 | −0.0269 | −0.0222 | −0.0047 | 0.536 | 0.829 |
| 100 | −0.0159 | −0.0116 | −0.0043 | 0.653 | 0.807 |
| mean of 11 | −0.0039 | −0.0058 | +0.0019 | | |

- On the > 300 px images there is no consistent difference: per-seed curve-mean Δ is −0.004 to +0.011, and the
  Wilcoxon p is 0.81. The small-defect Δ is negative in 5/5 seeds (Wilcoxon p = 0.0625, the minimum for n = 5).
- The small-defect loss is concentrated in two runs at a few budgets. smile_rs6 has small-defect F1 0.047 at
  30 labels and 0.041 at 50, with 28 and 31 of the 36 images having **zero** predicted pixels; random_rs6 is at 0.840
  at 50 labels. smile_rs9 has 0.331 at 50 (no zero-prediction images; the predictions are poor) and 0.424 at 100
  (9 images with zero predictions). Both recover at 75 labels (0.762, 0.831). Across all Random runs from 30 labels
  on, small-defect F1 stays between 0.74 and 0.84.
- Labelled sets: at 100 labels SMILE has 0-3 small-defect (≤ 300 px) images, Random 7-12. smile_rs6 has **none** at
  any budget up to 100. This fits the earlier finding that SMILE picks defect-heavy images (`empty_mask_check.md`).
  It does not fully explain the collapse: smile_rs6 still has no small-defect labels at 75 labels and recovers there,
  and smile_rs7/rs8 have 2 small-defect labels and do not collapse. Seed-level training instability is part of it.
- Unknown under the primary scoring: A = 50 removes predicted blobs under 50 px, which may hit small defects
  differently. Checking `ign|50` per image needs the checkpoints (Kaggle output), for all 10 seeds.

How to use it: as a hypothesis-generating observation ("SMILE's label sets under-sample small defects; in 2 of 5
new seeds the model then misses most small defects at mid budgets"), not as a confirmed mechanism or a claim that
SMILE is equal to Random on large defects.

## How to state it (claim boundaries)

- Supported: "Over 10 paired seeds, SMILE did not improve pooled-IoU AULC significantly (Δ +0.014, p = 0.084). Its
  per-image F1 was slightly but consistently lower (Δ −0.007, 1/10 seeds, Wilcoxon p = 0.006, secondary), and
  equivalence within ±0.01 could not be shown."
- Not supported: "SMILE beats Random" on any pre-registered metric; "SMILE and Random are equivalent" (H2 failed).
- The thesis one-liner "SMILE on par with Random; ranking metric-dependent" should become: "SMILE is not better than
  Random; on per-image F1 it is slightly worse, on pooled IoU slightly better in most seeds but not significantly."
- The test set is in-distribution only (one dataset, near-duplicate neighbours between pool and test). Seeds 0-4 were
  seen before H1 and H2 were written, so seeds 5-9 are the clean replication. They replicate the F1 deficit but
  only weakly replicate the IoU gain.
- The features are our own choice (frozen ImageNet ResNet18). The paper does not name its SMILE feature extractor.

## Not done

- The optional TypiClust arm (`ARM = "typiclust"`, about 10 h) has not been run.
- No per-class (6 classes) breakdown yet.
