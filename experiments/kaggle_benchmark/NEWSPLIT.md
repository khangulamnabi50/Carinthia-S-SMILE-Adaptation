# Running the new-split confirmation on Kaggle (SMILE vs Random, seeds 10-21)

Protocol, frozen before any run: `docs/results/newsplit_protocol.md`. Cell: `notebooks/kaggle_newsplit.ipynb`
(same code as `notebooks/kaggle_newsplit_cell.py`). Code: `bench.py --split_csv` (training), `v2_eval.py score` (scoring),
`newsplit_stats.py` (tests), `make_newsplit.py` (how the split file was made; not needed on Kaggle).

**Time:** 24 runs, about 13 h on GPU T4 x2 (v2 measured 40 runs in 21.94 h; scoring 1,000 instead of 500 test images adds
some time, not measured). Plan 2 sessions; the weekly GPU quota is about 30 h.

## 1. Setup (once)

1. Merge the PR first. GitHub → `notebooks/kaggle_newsplit.ipynb` → **Download raw file**.
2. Kaggle → **Create → New Notebook → File → Import Notebook** → upload it.
3. **Accelerator → GPU T4 x2**, **Internet → On**.
4. **+ Add Input** → your Carinthia-S dataset (`carinthia_s_full.pkl`). No older notebook output is needed.

## 2. Smoke test (interactive)

Set `SMOKE = True` and press **Run**. The last line must be `SMOKE OK`. An assertion about masks or `split_g1.csv` means the
data do not match the frozen split: stop and send the log. Then **stop the session**, or the quota keeps running.

## 3. Real run

1. Set `SMOKE = False` → **Save Version → Save & Run All (Commit)**.
2. Last line `PAUSED`: upload `newsplit_results.zip` in the thread, then **+ Add Input → Notebooks → Your Work → this
   notebook** and **Save & Run All** again.
3. Last line `DONE`: upload `newsplit_results.zip`. `stats/newsplit_summary.md` is the pre-registered result.

The notebook uses one pinned code commit (`CODE_COMMIT`) and stops if an attached earlier session used another. Use the same
notebook for every session.

No SMILE-vs-Random comparison is printed before all 24 runs are complete. The training log does show each model's test F1;
do not stop, extend or change the run because of it.
