# v2 protocol: can a change to SMILE's selection remove its small-defect deficit on Carinthia-S? (frozen before any v2 run)

Written Dec 19 2026. This file is committed **before** any v2 arm is trained. Any later change goes in the
amendment log at the end, with its date and whether any v2 result had been seen. Code: `experiments/kaggle_benchmark/`
(`bench.py` + `v2_arms.py` for training/selection, `v2_eval.py` for scoring, `v2_stats.py` for the tests),
Kaggle notebook `notebooks/kaggle_v2.ipynb` (= `notebooks/kaggle_v2_cell.py`), run steps `experiments/kaggle_benchmark/V2.md`.

## 1. Why

On Carinthia-S the 10-seed benchmark (`ten_seed.md`) found no IoU advantage for SMILE over Random (H1 not supported)
and a consistently lower per-image F1. The small-defect check (`small_defect.md`, C1 confirmed on seeds 0-4) located
the F1 deficit in the 36 test images with 1-300 defect px: small-image F1 curve mean SMILE 0.673 vs Random 0.794
(Δ −0.121 ± 0.127, 0/10 seeds), mostly lower pixel **recall** (0.735 vs 0.858), and SMILE's label sets contain fewer
small-defect images (at 100 labels 0-3 vs 5-12). Large-defect images show no difference.

v2 tests four pre-specified selection changes, each aimed at one candidate cause. They are compared with the
**existing** SMILE and Random runs (seeds 0-9), which are not retrained.

| Arm | Change (everything else = V1) | Candidate cause it addresses |
| :--- | :--- | :--- |
| **SMILE-6x4** (`smile6x4`) | t-SNE k-means with the authors' fixed **n_clusters = 6** instead of silhouette-chosen k (2-10); k = 4 images per step as in V1 | silhouette k too small, so a few large clusters dominate and rare small-defect images are never picked |
| **SMILE-Hybrid 3+1** (`smilehyb`) | in each step of 4: 3 SMILE + 1 uniform random from the remaining pool (ratio 1:3 fixed a priori, not tuned) | SMILE's space-filling picks miss the bulk of the distribution; a random share restores it |
| **SMILE-Local** (`smilelocal`) | SMILE on ResNet18 last-conv features **max-pooled** over space (512-d) instead of global-average-pooled | global avg pool dilutes defects that cover < 0.5 % of the image, so the features barely see them |
| **TypiClust** (`typiclust`) | Hacohen et al., ICML 2022, ported in `typiclust.py`, same frozen avg-pool ResNet18 features | literature low-budget baseline (not a SMILE fix) |

## 2. What stays exactly as V1 / the 10-seed extension

| Item | Setting |
| :--- | :--- |
| Data, split | Carinthia-S 4,591 imgs 256×256, `make_splits(4591, 500, 42)`: 4,091 pool / 500 test (asserted) |
| Model, training | AtomAI U-Net, 128 px patches, 24 epochs, lr 1e-3 ×0.1 at epochs 8 and 16, patience 99, **final-epoch** weights, 8,192 patches/epoch, AMP, same `bench.py` defaults and AtomAI install line |
| Schedule | steps of 4 from the remaining pool, train + evaluate at budgets 4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100 |
| Seeds | run seeds 0-9; `sel_seed_base = 42·1000 + 100003·seed`, same val-split RNG and training seed as SMILE/Random of the same seed |
| Input | raw images, border columns 254-255 **kept at the input** (as V1, so the comparators stay valid) |
| Selection features | the **V1 array itself** (`bench_out/features/resnet18_imagenet.npy`, copied from the V1 notebook output, md5 printed) for SMILE-6x4, Hybrid and TypiClust; SMILE-Local computes its max-pool array with the same preprocessing (gray/255 → bilinear 224 antialias → 3 ch → ImageNet mean/std) |
| SMILE internals | StandardScaler → PCA 50 → t-SNE 2-D (perplexity 30, PCA init) → k-means → spread ranking → quota round-robin → maximin LHS, `smile_core.run_smile` unchanged |
| Test set | the 500 test images are used **only** for the final scoring of saved checkpoints; nothing is chosen on them |

What may differ and is recorded, not prevented: the Kaggle image versions (`env_versions*.json`, compared with V1)
and, if `N_GPUS = 2`, two runs training at the same time on the two T4s of one session. GPU training is not
bit-deterministic in V1 either (`cudnn.benchmark = True`); this is the same kind of noise, disclosed in the paper.

### Exact arm definitions

* **SMILE-6x4.** `run_smile(features, batch=k, n_clusters=6)`. With 4 picks per step and 6 clusters, the quota
  rule gives one pick to each of the 4 highest-spread clusters per step (all 6 when a cluster is re-ranked in later
  steps). The authors' `SMILE.py` takes k = 4 from each of 6 clusters (24 images) in one call on a 67-image pool;
  that literal "24 at once" reading cannot follow our 4-label schedule and is **not** tested. Disclose this.
* **SMILE-Hybrid 3+1.** Cumulative rule: after the step that reaches n labels, exactly ⌊n/4⌋ of them were picked at
  random. A step from n₀ to n₀+k takes r = ⌊(n₀+k)/4⌋ − ⌊n₀/4⌋ random and k − r SMILE picks. SMILE runs first on the
  whole remaining pool; the r random picks are drawn uniformly from the pool minus those SMILE picks
  (`np.random.default_rng([selection seed, 1])`). Random share at budgets 4/8/…/24/30/40/50/75/100 =
  1/2/…/6/7/10/12/18/25.
* **SMILE-Local.** `torchvision.models.resnet18(IMAGENET1K_V1)`, `avgpool` replaced by `AdaptiveMaxPool2d(1)`,
  `fc` removed → 512-d = max over the 7×7 layer4 map. Everything after the features is V1 SMILE (silhouette k).
* **TypiClust.** `typiclust.py` as committed (deviations from the authors' code in its docstring: ImageNet ResNet18
  instead of self-supervised features, exact NN instead of faiss, seeded k-means).

## 3. Scoring (all arms and the comparators, same code and device)

All 4 × 10 × 11 = 440 new checkpoints **and** the 220 SMILE/Random checkpoints (V1 output seeds 0-4, 10-seed output
seeds 5-9) are scored by `v2_eval.py` in the v2 notebook on GPU (fp16 autocast, as `edge_eval.py`). The per-image
computation is the one of `small_defect_eval.py` (validated against `edge_eval.py`): prediction and GT cropped to
columns 0-253, predicted components < A px removed (8-connectivity), A = 50 primary (frozen in `postproc_eval.py`
on the seed-2026 dev set), A = 0 as sensitivity.

Size groups by the cropped GT of the 500 test images: **small** = 1-300 px (36 images), large > 300 px (440),
empty (24). Threshold fixed at 300 in `small_defect_protocol.md`; not changed.

Per run (= arm × seed) quantities:

* `small_f1` = mean per-image defect F1 over the 36 small images, averaged over the 11 budgets (curve mean);
* `iou_aulc` = pooled IoU over all 500 images (ΣTP / Σ(TP+FP+FN), cropped), trapezoid AULC over budgets 4-50 ÷ 46,
  exactly as H1 in `ten_seed_protocol.md`;
* descriptive: all-500 per-image F1 curve mean, IoU curve mean, small-image pixel recall / precision, number of
  small test images with 0 predicted px, number of "collapsed" models (≥ 18/36 small images with 0 predicted px),
  labelled small-defect and empty images per budget (from `empty_mask_check/mask_stats.csv`).

**Validity check (run is invalid if it fails):** the re-scored comparators must reproduce the committed `edge_eval`
values (`ign|50`, all 500 images, F1 and pooled IoU) for all 220 models with max |diff| < 5e-3, and every arm must
have all 11 budgets for all 10 seeds. The max diff is reported. Every per-image csv must hold exactly the 500 test
ids once, one budget equal to that round's `history.json` entry, and a sidecar md5 equal to the checkpoint on disk;
any other csv is listed as invalid, makes the run invalid, and is re-scored on the next session (amendment 2). Further hard checks: Hybrid random counts equal ⌊n/4⌋
at every budget; SMILE-6x4 used 6 clusters in every step; the recomputed avg-pool features equal the V1 array
(reported; the V1 array is used either way).

## 4. Hypotheses, tests and decision rule (unit = run seed, n = 10, paired by seed)

Pairing by seed means the two runs share the split, the val-split RNG, the training seed and the selection seed base;
their label sets differ.

| | Quantity | Comparison | Test | Rule |
| :--- | :--- | :--- | :--- | :--- |
| **P (primary)** | `small_f1`, ign\|50 | arm − SMILE, for each of the 4 arms | exact Wilcoxon signed-rank, **one-sided** (arm higher) | Holm over the 4 arms, α = 0.05 |
| **G (guard)** | `iou_aulc` 4-50, ign\|50 | arm − Random | non-inferiority, margin 0.01: lower bound of the one-sided 95 % paired-t interval (= lower end of the 90 % two-sided CI) > −0.01 | must hold |
| G2 (trade-off) | `iou_aulc` 4-50, ign\|50 | arm − SMILE | same non-inferiority test | "without losing IoU vs SMILE" only if met |
| S1 | `small_f1`, ign\|50 | arm − Random | exact Wilcoxon two-sided; gap closure = 1 − mean(arm − Random)/mean(SMILE − Random), paired bootstrap 95 % CI | Holm over the 4 arms; descriptive |
| S2 | `small_f1`, ign\|50 | arm − Random | TOST equivalence, margin ±0.03 (≈ ¼ of the current −0.121 gap), paired t | Holm over the 4 arms (amendment 2); "no longer different from Random" only if Holm-adjusted TOST p < 0.05 |
| S3 | `iou_aulc`, all-500 F1 curve mean, IoU curve mean | arm − Random and arm − SMILE | mean ± SD, wins, paired-t and bootstrap 95 % CI (10,000, rng 12345), exact Wilcoxon two-sided | descriptive, no correction |
| Sens. | P repeated with ign\|0 | arm − SMILE | as P | if the P decision differs, the claim is labelled "ign\|50 only" |

Every comparison is also shown for seeds 0-4 and 5-9 separately (descriptive). With n = 10 the smallest one-sided
exact Wilcoxon p is 1/1024 (10/10 wins) and Holm-adjusted p < 0.05 for the first-ranked arm needs raw p < 0.0125,
i.e. roughly ≥ 9/10 wins with typical rank patterns. The SMILE − Random small-F1 Δ has SD 0.127 over seeds, so a
real but modest improvement may not reach this; that outcome is reported as "not shown", not as "no effect".

**Decision per arm.** *Reduces SMILE's small-defect deficit* = P significant after Holm **and** G met.
The guard is against Random, not SMILE: SMILE's IoU AULC advantage over Random was not significant (H1, +0.0137 ±
0.0238, p 0.084), so an arm that moves toward Random could fail a vs-SMILE guard by that non-significant amount alone.
G2 reports that trade-off separately.
*Closes the gap to Random* additionally needs S2 (TOST) significant after Holm. G is not corrected across arms: it
is a safety condition that must hold **in addition** to P (an intersection-union rule), so requiring it can only make
a positive decision rarer. Gap closure (S1) is descriptive and is reported as "not estimable" when
|mean(SMILE − Random)| < 0.02 or the bootstrap 95 % CI of that denominator includes 0; bootstrap resamples whose
denominator has the wrong sign or |value| < 0.01 are dropped and counted in the table. Everything else is descriptive. TypiClust is in
the P family (conservative); its main reading is S1/S3 against Random as a literature baseline.

All four arms are reported, whatever their result. If an arm has fewer than 10 complete seeds, its row is marked
**incomplete, not the pre-registered analysis** and gets no decision.

## 5. Tuning and the dev set

No hyperparameter is chosen in v2: n_clusters = 6 and k = 4 are the authors', the 1:3 ratio and max pooling are
fixed here, A = 50 and the 300 px threshold are frozen from earlier protocols. If something must be tuned later
(only through an amendment), it is tuned on the seed-2026 pool dev set (`docs/results/postproc/dev_set.json`,
500 pool images unlabelled in every V1 run), never on the 500 test images. Smoke tests use synthetic data or 2 epochs
and their numbers are not reported.

## 6. What can and cannot be claimed

* In-distribution Carinthia-S test split only; one U-Net, one training budget (24 epochs); budgets 4-100.
* A positive arm supports "this change to SMILE's selection removes (part of) its small-defect deficit on Carinthia-S",
  not a mechanism. The mechanism columns (labelled small-defect images, recall, collapses) are correlational.
* The 300 px threshold and the direction of the deficit were found on seeds 5-9; v2 uses all 10 seeds for SMILE
  and Random, which were also used to find the deficit. The arm − SMILE comparison is new; the SMILE − Random gap
  it is measured against is not an independent estimate. Disclose.
* No per-component (object-level) metric: per-image pixel counts only.
* Selection-only arms; label-efficiency of the U-Net itself is not changed. A backbone/loss change is a different
  study (it would lift all arms).

## 7. Compute plan (Kaggle T4)

Measured: one run (11 budgets) = 52-55 min of U-Net training on one T4 (V1 `long.csv` 54-55 min, 10-seed `history.json` 51.7-51.9 min); the 10-seed session did
10 runs + re-scoring of 55 checkpoints in 9.72 h (`ten_seed/session_info.json`). Selection costs are small
(t-SNE per step as V1; TypiClust ~1 s per step).

| | 1 GPU (`N_GPUS = 1`, measured basis) | 2 GPUs (`N_GPUS = 2`, default, **not measured**) |
| :--- | :--- | :--- |
| one arm, 10 seeds | ~9.5-10 h | ~5-6.5 h if the two T4s give 1.5-1.9× throughput (4 CPU cores are shared; data loading may limit it) |
| all 4 arms | ~38-40 h (4 sessions, > 1 week of the ~30 h weekly quota) | ~21-26 h (3 sessions) |
| re-scoring 660 checkpoints | estimated 1-3 h in total, spread over the sessions | about half |

The notebook trains arm by arm (6x4 → Hybrid → Local → TypiClust), stops training cleanly at 10.4 h, scores what is
finished until 11.6 h, and continues in the next session when its own output is attached. The real train seconds per
budget are written to `history.json`, so session 1 gives the true 2-GPU throughput.

## Amendment log

| Date | Change | v2 results seen? |
| :--- | :--- | :--- |
| 2026-12-19 | Protocol frozen | no (no v2 run exists) |
| 2026-12-19 (same day, before any Kaggle run; found while testing `v2_stats.py` on synthetic numbers) | Guard G changed from "vs SMILE" to "vs Random"; the vs-SMILE IoU test kept as G2 (trade-off, reported) | no |
| 2026-12-19 (amendment 2, before any Kaggle run; from an external code review) | S2 Holm-adjusted over the 4 arms; gap-closure "not estimable" rule; per-image csv integrity rule (500 ids, budget, checkpoint md5); atomic checkpoint / history writes in `bench.py`; TypiClust docstring discloses float64 + bincount | no |
