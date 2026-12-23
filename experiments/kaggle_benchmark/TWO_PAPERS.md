# Running Paper 1 and Paper 2 on Kaggle

| | Paper 1: size-aware selection | Paper 2: model or selection? |
| :--- | :--- | :--- |
| Protocol | `docs/results/sizeaware_protocol.md` | `docs/results/model_vs_selection_protocol.md` |
| Notebook | `notebooks/kaggle_sizeaware.ipynb` | `notebooks/kaggle_model_vs_selection.ipynb` |
| Inputs | dataset + finished new-split output | dataset only |
| Work | 36 runs, 396 models | 288 models |
| Time on T4 x2 | about 19 h (from 53 min per run in the new-split session), 2 sessions | not measured; rough guess 18-21 h, 2 sessions. The smoke test only checks that it runs |

The two notebooks do not depend on each other and are run by two different people, each on their own Kaggle account.
Do not run one paper on two accounts.

## Order

1. Merge the pull request that adds the protocols. Until then, open no new-split result.
2. New-split session 2 (`NEWSPLIT.md`) until its last line is `DONE`. Upload the zip in the thread.
3. **Paper 1:** smoke test, then the real run.
4. **Paper 2, part 1** (seeds 10-19, 240 models): any time, it does not wait for steps 2-3 (protocol, amendment 1). It ends with `PART 1 DONE`.
   **Part 2** (seeds 20-21, 48 models) needs the label sets from step 2. They are added to `labelsets.csv` in a small pull request, and
   `LABELS_COMMIT` in the notebook is set to that commit. `CODE_COMMIT` stays the same. Part 2 runs with the output of part 1 attached.

## Steps (both notebooks)

1. GitHub → the `.ipynb` file → **Download raw file**. Kaggle → **Create → New Notebook → File → Import Notebook**.
2. **Accelerator → GPU T4 x2**, **Internet → On** (Kaggle asks for phone verification once).
3. **+ Add Input** → the dataset with `carinthia_s_full.pkl`. Paper 1 also: **Notebooks → Your Work** → the finished new-split notebook.
4. Set `SMOKE = True` (already set in the Paper 2 notebook) → **Run**. The last line must start with `SMOKE OK`. Then **stop the session**, or the quota keeps running.
5. Set `SMOKE = False` → **Save Version → Save & Run All (Commit)**.
6. Last line `PAUSED`: send the results zip, then **+ Add Input → Notebooks → Your Work → this notebook** and **Save & Run All** again.
7. Paper 2 only, last line `PART 1 DONE`: send the results zip, keep the output, do not run again until the part 2 notebook comes.
8. Last line `DONE`: send the results zip. The summary inside `stats/` is the pre-registered result.

Any assertion that says "stop" means the data or code differ from the frozen files: send the log, change nothing.
The training log shows test scores of single models. Do not stop, extend or change a run because of them.
