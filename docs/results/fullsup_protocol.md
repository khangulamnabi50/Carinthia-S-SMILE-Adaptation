# Full-supervision upper bound: protocol (fixed before the run, Dec 17 2026)

**Status: protocol + code only. No results yet.** Results go in `docs/results/fullsup.md` after Anurag's Kaggle run.

Code: `experiments/kaggle_benchmark/fullsup.py`, Kaggle cell `notebooks/kaggle_fullsup_cell.py`.

## Question

How good does the same AtomAI U-Net get when all 4,091 pool images are labelled? This ceiling lets the paper state the V1 curves as "x % of full supervision" (hypothesis H4 in the conference plan).

## What is fixed, and why

| item | setting | reason / source |
|---|---|---|
| split | `make_splits(4591, 500, 42)`: same 4,091 pool / 500 test | same test images as every V1 model |
| labels | whole pool revealed once, `val_frac = 0.2` → ~3,273 train / ~818 val | AL models also train on 80 % of their labels; val is only logged (final-epoch weights) |
| model + loss | AtomAI U-Net, 128 px patches, 200 patches/image, `fg_prob 0.5`, BCE, Adam 1e-3 | identical to `bench.py` (V1) |
| schedule | 24 epochs, lr ×0.1 at epochs 8 and 16, patience 99, final-epoch weights | V1 recipe; a shortened form of the authors' 1e-3 → 1e-4 → 1e-5 step schedule (`navaratna_replication_map.md`) |
| optimizer steps | `max_samples_per_epoch = 8192` → 6,144 steps | the same step count every V1 model with ≥ 41 train images had (budgets 75 and 100 trained ~550 s on a T4, `kaggle_benchmark_v1/long.csv`). So the primary arm changes only the number of distinct labelled images |
| primary metric | cols 254-255 ignored in prediction and GT, min-area A = 50 | both frozen before this run (`edge_eval.md`, `postproc_min_area.md`); border = documented scan artefact (Kofler et al. 2024, Zenodo [10.5281/zenodo.10715190](https://doi.org/10.5281/zenodo.10715190)); excluding it follows the "void" convention of PASCAL VOC (Everingham et al., IJCV 2010, [10.1007/s11263-009-0275-4](https://doi.org/10.1007/s11263-009-0275-4)) and Cityscapes (Cordts et al., CVPR 2016, [arXiv:1604.01685](https://arxiv.org/abs/1604.01685)) |
| also reported | full image A = 0 (= `evaluate()`), full A = 50, ign A = 0; all / non-empty / empty-GT subsets | same tables as earlier results |
| seeds | 0, 1, 2 | 3 seeds: mean ± SD only, no significance tests |

Why a matched recipe: AL comparisons are only meaningful when every model is trained the same way (Munjal et al., CVPR 2022, [arXiv:2002.09564](https://arxiv.org/abs/2002.09564); Mittal et al., [arXiv:1912.05361](https://arxiv.org/abs/1912.05361)). We found no standard that says how many steps a full-supervision reference must get, so the matched-step choice is ours. The `long4x` arm tests it.

## Arms

| arm | input | steps | used for |
|---|---|---|---|
| `v1proto` | original (border kept, like V1) | 6,144 | **primary**: the upper bound for "% of UB" next to the V1 curves |
| `clean` | cols 254-255 mirrored from 252-251 (images + masks, train + test; `edge_eval.clean_input`) | 6,144 | follows the edge_eval rule that new training runs remove the border at the input; shows whether the ceiling depends on the border. Not mixed with V1 numbers, because V1 was trained with the border |
| `long4x` | original | 24,576 (4×) | saturation check. If `long4x` is clearly above `v1proto` (more than one seed-SD), the paper must say "upper bound under the V1 training budget" instead of "ceiling" |

Decision rule, fixed now: the paper's H4 number is `v1proto`, primary variant. `clean` and `long4x` are reported as sensitivity rows.

## Checks built into the script

- `v1proto`/`long4x`: `evaluate()` and the numpy scorer must agree (max abs diff ≤ 1e-6), else the run stops.
- `clean` cache: interior columns 0-253 unchanged; cols 254/255 equal original 252/251.
- PoolState: no train/val overlap, no test id in the pool, every pool id labelled.

## Compute estimate (estimate, not measured for this script)

From V1 `train_seconds` at budgets 75/100 (~550 s per 6,144 steps on a T4): `v1proto` and `clean` ~10-12 min per seed each (training + test eval), `long4x` ~37-40 min per seed. Total ~3 h for all 9 trainings plus ~5-10 min setup (pickle → memmap cache, AtomAI install). One 12 h Kaggle session ([Kaggle docs](https://www.kaggle.com/docs/notebooks)) is enough; the script stops cleanly at `--time_limit_h` and resumes when the previous output is attached.

## Claim boundaries

In-distribution test set only (same Carinthia-S acquisition). 3 seeds. GPU training is not bit-deterministic (`cudnn.benchmark`). "Full supervision" here means the 4,091-image pool with an 80/20 split, not all 4,591 images.
