# Phase 2 / Step 2: SMILE vs Random benchmark (Kaggle T4, resumable)

Files:

| File | What it does |
| :--- | :--- |
| `bench.py` | the benchmark (features, selection, training, evaluation, resume) |
| `empty_mask_check.py` | empty-mask analysis (`docs/results/empty_mask_check.md`) |
| `postproc_eval.py` | minimum-area post-processing on saved checkpoints; area chosen on a held-out pool dev set, never on test (`../../notebooks/kaggle_postproc_cell.py`) |
| `gate_eval.py` | label-free fixes for empty-GT false positives on saved checkpoints: image-level and component-level max-probability gate, Saerens prior-shift correction, FP heat-map diagnosis; tau chosen on the same pool dev set as A, never on test (`../../notebooks/kaggle_gate_cell.py`) |
| `edge_check.py` | data-only check (CPU) whether the last image column (x = 255) is an image/mask artefact; motivated by `docs/results/gate_eval.md` (`../../notebooks/kaggle_edge_cell.py`) |
| `edge_eval.py` | re-scores the saved checkpoints with the documented right-edge scan border (columns 254-255) excluded from prediction and GT, A = 50 frozen; plus a mirrored-border input diagnostic and FP location on empty-GT images (`docs/results/edge_artefact.md`, `../../notebooks/kaggle_edge_eval_cell.py`) |
| `typiclust.py` | optional TypiClust arm (Hacohen et al., ICML 2022), port of the authors' selection rule on the same frozen ResNet18 features (`--strategies typiclust`) |
| `ten_seed_stats.py` | 10-seed paired statistics on the `ign|50` scores: H1 Wilcoxon, H2 TOST ±0.01, paired bootstrap CIs (`docs/results/ten_seed_protocol.md`) |
| `TEN_SEEDS.md` | run steps + GPU-time estimate for seeds 5-9 (`../../notebooks/kaggle_ten_seed.ipynb`) |
| `make_newsplit.py`, `newsplit_stats.py`, `NEWSPLIT.md` | group-aware split with 1,000 unseen test images, SMILE vs Random on seeds 10-21: split builder, pre-registered tests, run steps (`docs/results/newsplit_protocol.md`, `../../notebooks/kaggle_newsplit.ipynb`) |
| `summarize.py` | mean ± SD tables over seeds, paired deltas vs Random, all / non-empty / empty GT |
| `../../notebooks/kaggle_smile_benchmark.ipynb` | the single Kaggle cell (same code as `../../notebooks/kaggle_smile_benchmark_cell.py`) |
| `../../src/smile_core.py`, `../../src/al_pipeline.py` | the Phase-1 pipeline, copied unchanged from the project files (md5 `0cb0a39f…`, `f0199a88…`) |

## Protocol

Same as `study_v1` unless marked **new**.

| Item | Setting |
| :--- | :--- |
| Split | `make_splits(4591, 500, 42)`: 4,091 pool / 500 test, identical for every run |
| Model | AtomAI U-Net (`arch="atomai"`, no silent fallback to the built-in U-Net), 128 px patches, 200 patches per image, `fg_prob` 0.5, batch 32 |
| Training | 24 epochs, lr 1e-3, ×0.1 at epochs 8 and 16, patience 99, **final-epoch weights** (no best-val checkpoint), val share 0.2 per acquired batch (base-image level) |
| Metrics | `al_pipeline.evaluate()` (stored as `test`, same format as study_v1) plus `seg_metrics.breakdown()` for all / non-empty GT / empty GT, plus a per-image CSV for every evaluated budget |
| Strategies | SMILE as in `smile_core.run_smile` (t-SNE, silhouette k in 2..10, spread ranking, maximin LHS) and Random. K-Center is optional |
| Features (**new**) | frozen ImageNet ResNet18 (torchvision `IMAGENET1K_V1`), grey image resized to 224 and repeated to 3 channels, 512-d global average pool, computed once. This is our own disclosed choice: the paper does not name its SMILE feature extractor. It also removes the Phase-1 cold start (untrained `net.bn` at round 0) |
| Schedule (**new**) | labels are acquired in steps of 4 (the paper's k = 4). The U-Net is trained and evaluated at budgets 4, 8, 12, 16, 20, 24 (the paper's 6 × 4 = 24), then 30, 40, 50 (Report 1 budgets), then 75, 100. The last step before 30, 40 and 50 takes 2 images, and the last step before 75 and 100 takes 1 |
| Seeds | `run_seed` 0 to 4 (changes selection and training randomness, never the test split) |

Why training only at the budgets is enough: the features are frozen, so selection never looks at the U-Net. Retraining after every step of 4 would give exactly the same selected images. Only the evaluation points cost GPU time.

What is still different from the paper (state this in the report): silhouette-chosen k with an exact budget instead of the repo's fixed `n_clusters=6, k=4`; 256 px Carinthia-S images and 128 px patches; 24 epochs instead of early stopping at patience 100; a 500-image test set instead of 30; Random is our baseline (the paper compares against manual, ensemble and Otsu).

## Run time (estimate, not yet measured on Kaggle)

From study_v1 throughput on a Colab T4 (about 25 min for a 4-round Random run), one training here takes about 2 min at 4 labels and up to about 9 min from 50 labels on (an epoch is capped at 8,192 patches). SMILE adds a t-SNE per acquisition step (28 steps to reach 100), roughly 0.5 to 1 min each.

| Run | Estimate |
| :--- | :--- |
| Random, one seed, budgets 4 to 100 | ~55 min |
| SMILE, one seed, budgets 4 to 100 | ~70 to 80 min |
| All 10 runs (2 strategies × 5 seeds) | ~11 to 13 h, so plan **2 Kaggle sessions** (~13 of your 30 GPU hours per week) |
| Optional K-Center, 5 seeds | another ~5 h |

The script prints `train XXs` and `total X.XX h` after every budget, so the first session tells us the real numbers. Runs go seed by seed (smile_rs0, random_rs0, smile_rs1, ...), so even a cut-off session leaves paired SMILE/Random results.

## Step by step (Kaggle)

### A. One-time setup

1. Sign in at kaggle.com. Verify your phone number (profile picture → Settings → Phone Verification). Without it Kaggle gives no GPU and no Internet.
2. Download `carinthia_s_full.pkl` from your Google Drive to your PC.
3. Create the private dataset: kaggle.com → **Datasets** → **+ New Dataset** → drag `carinthia_s_full.pkl` in → title `carinthia-s-full` → keep it **Private** → **Create**. Wait until processing finishes.
4. Create the notebook: kaggle.com → **Code** → **+ New Notebook** → **File → Import Notebook** → upload `notebooks/kaggle_smile_benchmark.ipynb` from this repo (GitHub → the file → **Download raw file**).
5. In the right-hand panel: **Session options → Accelerator → GPU T4 x2**, **Internet → On**. Then **+ Add Input → Datasets → Your Datasets → carinthia-s-full**.

### B. 5-minute smoke test (interactive)

6. In the cell, set `SMOKE = True` and press Shift+Enter. Expected: `GPU: Tesla T4`, `atomai 0.8.x`, `[model] arch=atomai params=2.37M`, `[features] resnet18_imagenet: (4591, 512)`, then two `TEST n=4` / `TEST n=8` lines per strategy, then `DONE`.
7. If it fails, copy the last 30 lines of output and send them in the thread.

### C. Real run, session 1

8. Set `SMOKE = False`. Click **Save Version** (top right) → **Save & Run All (Commit)** → **Save**. You can close the browser: it runs in the background for up to 12 h and the script stops itself at 11 h.
9. Progress: **Your Work → the notebook → the running version → Logs**.

### D. Session 2 (resume)

10. When session 1 finishes, open the notebook editor again → **+ Add Input → Notebooks → Your Work →** this same notebook (this attaches its output). Keep the dataset input.
11. **Save Version → Save & Run All (Commit)** again. The cell copies the previous `bench_out/runs` and continues: finished budgets are skipped, a half-finished run continues from its last saved step.
12. Repeat D if `last_session_status.json` still shows `paused`.

### E. Send back

13. Open the finished version → **Output** tab → download **`bench_out_results.zip`** (tables, histories, per-image CSVs, no checkpoints) and upload it in the thread. The full `bench_out/` (with checkpoints, about 1 GB) stays in the Kaggle output.

## Outputs

`bench_out/summary/summary.md` holds the tables. `bench_out/runs/<strategy>_rs<seed>/` has the same layout as study_v1 (`config.json`, `state.json`, `history.json`, `unet_roundXX.pth`), so `baselines/model_breakdown.py` runs on it without changes. `history.json` entries also carry `breakdown` (all / non-empty / empty GT).

Claim boundaries: 5 seeds still gives no significance (the minimum two-sided Wilcoxon p for 5 pairs is 0.0625); results are in-distribution only (one dataset, near-duplicate neighbours between pool and test).

## Offline smoke test (no GPU, no Internet)

```
python experiments/kaggle_benchmark/bench.py --data fake.pkl --cache_dir /tmp/c --out_root /tmp/o \
  --budgets 4,8,10 --seeds 0,1 --epochs 2 --lr_decay 1 --feature_weights none --max_samples_per_epoch 256
```
`--feature_weights none` uses a random-init ResNet18 and is for testing the code only.
