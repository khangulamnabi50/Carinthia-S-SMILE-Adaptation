# 10-seed extension of the V1 SMILE vs Random benchmark: protocol (fixed before seeds 5-9 are run)

Written Dec 17 2026, before any seed-5-9 result exists. Code: `experiments/kaggle_benchmark/bench.py` (training),
`edge_eval.py` (scoring), `ten_seed_stats.py` (statistics), `notebooks/kaggle_ten_seed_cell.py` (the Kaggle cell).
Run steps: `experiments/kaggle_benchmark/TEN_SEEDS.md`.

## Why

V1 (`kaggle_benchmark.md`, Dec 14) has 5 seeds. With n = 5 the smallest two-sided exact Wilcoxon p is 0.0625, so no
SMILE vs Random difference can reach p < 0.05. Seeds 5-9 are added under the same frozen protocol so that all 10
seeds can be pooled for paired tests (n = 10: smallest two-sided exact p = 0.0020).

## What stays exactly as in V1

| Item | Setting | How it is guaranteed |
| :--- | :--- | :--- |
| Split | `make_splits(4591, 500, 42)`, 4,091 pool / 500 test | same code, asserted in `bench.py` |
| Features for selection | frozen ImageNet ResNet18, 512-d | the **V1 array itself** (`bench_out/features/resnet18_imagenet.npy` from the V1 notebook output) is copied in; the cell refuses to run without it and prints its md5 |
| Model, training | AtomAI U-Net, 24 epochs, lr 1e-3 ×0.1 at 8 and 16, patience 99, final-epoch weights, 8,192 patches/epoch | same `bench.py` defaults, same AtomAI install line |
| Schedule | steps of 4, budgets 4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100 | same |
| Input | **raw images, border columns included** (as V1) | see next section |
| Selection / training seeds | derived from `run_seed` exactly as in V1 (`sel_seed_base = 42·1000 + 100003·run_seed`) | seeds 5-9 never collide with 0-4 |
| SMILE / Random code path | unchanged | verified on a synthetic run: `main` and this branch pick identical labelled ids and write byte-identical `bench_config.json` for SMILE and Random |
| Scoring | `edge_eval.py`, primary `ign|50`: columns 254-255 void in prediction and GT, min-area A = 50 (frozen from `postproc_eval.py`) | same script that produced the V1 `ign|50` numbers |

What may differ, and is recorded rather than prevented: the Kaggle image (torch, sklearn, ... versions). The cell
compares them with `kaggle_benchmark_v1/env_versions.json` and writes the difference to `session_info.json`. GPU
training is not bit-deterministic in V1 either (`cudnn.benchmark = True`), so this adds noise of the same kind,
not a protocol change. Report it in the paper.

## Border at input: kept as V1 (decision)

`edge_eval.md` recommended dropping the border at the input for *new* training runs. For this extension that would
break comparability with seeds 0-4, so it is **not** done:

1. Seeds 0-4 were trained on the raw input. Pooled paired tests treat the 10 seeds as exchangeable draws of one
   protocol; seeds 5-9 trained on a cropped or mirrored input would be a second protocol.
2. The border also enters the **selection features** (the ResNet18 sees the whole image, and the border is 2 px for
   class 6 vs 3 px for classes 1-5 per the dataset description). Dropping it would change which images SMILE picks,
   not only the training input.
3. The evidence that it would not matter is limited: the `clean` diagnostic in `edge_eval.md` (re-scoring only) and
   the full-supervision `clean` arm in `fullsup.md` (F1 0.9503 vs 0.9516, 3 seeds, all 4,091 labels). Neither tests
   training at 4-100 labels.

The border is handled at scoring time, exactly as for the V1 primary row.

## Hypotheses and tests (unit = run seed, paired SMILE − Random)

Scoring for everything below: `ign|50`, all 500 test images.

| | Quantity per run | Test | Decision rule |
| :--- | :--- | :--- | :--- |
| **H1** (primary) | pooled IoU, AULC over budgets 4-50 (trapezoid ÷ 46) | exact two-sided Wilcoxon signed-rank | p < 0.05 (Holm over H1, H2 also shown) |
| **H2** (primary) | per-image-mean defect F1, mean over all 11 budgets | TOST equivalence, margin ±0.01, paired t | equivalent if TOST p < 0.05 (90 % t-CI inside ±0.01); Wilcoxon-based TOST shown as secondary |
| secondary | F1 AULC 4-50, IoU curve mean, every budget for F1 and IoU | mean ± SD, wins, paired-t 95 % CI, paired bootstrap 95 % CI (10,000 resamples of seeds, rng 12345), exact Wilcoxon p | descriptive, no correction (22 per-budget tests) |

Every comparison is reported for seeds 0-9 (primary), 0-4 (V1) and 5-9 (new seeds alone). Disclosure: H1 and H2 were
written (Dec 17, conference-paper plan; not yet confirmed by the supervisor) after seeds 0-4 were seen, so seeds 0-4
are not an independent test of them. Seeds 5-9 alone are the clean replication; the n = 10 analysis is the
pre-specified primary one. If fewer than 10 seeds finish, `stats.md` says so in bold and the analysis is not the
pre-registered one.

## Optional arm: TypiClust (literature baseline)

Hacohen, Dekel & Weinshall, "Active Learning on a Budget: Opposite Strategies Suit High and Low Budgets", ICML 2022.
Ported from the authors' code (`experiments/kaggle_benchmark/typiclust.py`; deviations listed in its docstring).
It uses the **same** frozen ResNet18 features as SMILE (the authors use self-supervised SimCLR/DINO features), so
the comparison isolates the selection rule. Selection costs about a second per step, but every arm needs the same
U-Net training (~54 min per seed), so TypiClust for seeds 0-9 is a separate ~9.5 h session. It is secondary:
TypiClust − Random and SMILE − TypiClust get the same table as above, with no primary hypothesis.
