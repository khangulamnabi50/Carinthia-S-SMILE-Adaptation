# Running the 10-seed extension on Kaggle (seeds 5-9, optional TypiClust)

Protocol and decisions: `docs/results/ten_seed_protocol.md`. Cell: `notebooks/kaggle_ten_seed.ipynb`
(same code as `notebooks/kaggle_ten_seed_cell.py`).

## GPU time

| Session | What | Estimate | Basis |
| :--- | :--- | :--- | :--- |
| 1 (required) | SMILE + Random, seeds 5-9 (10 runs × 11 budgets) + re-scoring + stats | **~9.5-10.5 h** | V1 measured 54.1-54.6 min of U-Net training per run (9.04 h for 10 runs, `kaggle_benchmark_v1/long.csv`) and finished all 10 runs inside its 11 h limit in one session; re-scoring 55 checkpoints is an estimate (~10-25 min) |
| 2 (optional) | TypiClust, seeds 0-9 (10 runs) | ~9.5-10 h | same training cost per run; TypiClust selection itself takes about 1 s per step |

Kaggle limits: a session can run for 12 h, and the weekly GPU quota is 30 h or more (kaggle.com/docs/notebooks,
kaggle.com/docs/efficient-gpu-usage). Session 1 uses about a third of a week's quota; sessions 1 + 2 about two thirds.
Do them in different sessions (one after the other, or in different weeks).

If a session is cut short: training stops cleanly before 11 h (`TIME_LIMIT_H`), the re-scoring stops before
11.6 h, and everything finished so far is in the output. Runs go seed by seed (smile_rs5, random_rs5, smile_rs6, ...),
so a cut-off still leaves complete SMILE/Random pairs. Continue with step D below.

## A. One-time setup (about 5 min)

1. Merge the PR first (so `BRANCH = "main"` works). If you want to run before merging, set
   `BRANCH = "claude/project-thread-xyy9tm"` in the cell.
2. GitHub → `notebooks/kaggle_ten_seed.ipynb` → **Download raw file**.
3. kaggle.com → **Code** → **+ New Notebook** → **File → Import Notebook** → upload that file. It has one cell.
4. Right-hand panel → **Session options**: **Accelerator → GPU T4 x2**, **Internet → On**.
5. **+ Add Input → Datasets → Your Datasets →** your Carinthia-S dataset (the one with `carinthia_s_full.pkl`).
6. **+ Add Input → Notebooks → Your Work →** the V1 benchmark notebook (`notebook1842433cbf`, Version 1). The cell
   needs its `bench_out/features/resnet18_imagenet.npy`; this is what makes seeds 5-9 select from the exact V1 features.

## B. Smoke test (interactive, ~10-15 min)

1. In the cell set `SMOKE = True` and press **Run** (the play button), not Save.
2. It should end with `SMOKE OK -> set SMOKE = False and Save & Run All`. The line `env differs from V1: {...}`
   is information, not an error (a newer Kaggle image). If you see a Traceback, copy the last 30 lines into the thread.
3. **Stop the interactive session** (power icon, top right), otherwise it keeps using GPU quota.

## C. Real run (session 1)

1. Set `SMOKE = False`, keep `ARM = "core"`.
2. **Save Version** (top right) → **Save & Run All (Commit)** → **Save**. You can close the browser; it runs on Kaggle.
3. When the version is finished (~10 h), open it → **Output** → download **`bench10_results.zip`** and upload it in the
   thread. It holds `stats/stats.md` (the 10-seed tests), `edge_eval/edge_eval_summary.md`, `summary/`, and
   `session_info.json` (time, environment).

## D. If session 1 did not finish (last line says `PAUSED`)

1. **Edit** the notebook → **+ Add Input → Notebooks → Your Work →** this notebook (its latest version's output).
   Keep the dataset and the V1 notebook attached.
2. **Save Version → Save & Run All** again. It continues where it stopped (`resumed smile_rs7: 6 budgets done` etc.).

## E. Optional: TypiClust (session 2)

1. **Edit** → attach this notebook's own output (as in D), keep the other two inputs.
2. Set `ARM = "typiclust"` → **Save Version → Save & Run All**.
3. The stats then also include TypiClust − Random and SMILE − TypiClust. Download `bench10_results.zip` again.
