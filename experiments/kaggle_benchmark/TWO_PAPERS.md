# Running Paper 1 and Paper 2 on Kaggle

| | Paper 1: size-aware selection | Paper 2: model or selection? |
| :--- | :--- | :--- |
| Protocol | `docs/results/sizeaware_protocol.md` | `docs/results/model_vs_selection_protocol.md` |
| Notebook | `notebooks/kaggle_sizeaware.ipynb` | `notebooks/kaggle_model_vs_selection.ipynb` |
| Inputs | dataset + finished new-split output | dataset only |
| Work | 36 runs, 396 models | 288 models |
| Time on T4 x2 | about 19 h of session time on both GPUs, 2 sessions (15.9 h training at 53 min per run, plus evaluation, selection and scoring as in the new-split sessions) | not measured; rough guess 18-21 h, 2 sessions. The smoke test only checks that it runs |

Both notebooks run on the Kaggle account of Anurag's brother, who runs them himself (Paper 1: protocol, amendment 1).
Exception: part 2 of Paper 1 ran on a second brother's account, run by him (done Dec 26; protocol, amendment 2; the steps used are below).
Never run two sessions of the same notebook at once, and never the same part on two accounts.

## Order

1. Merge the pull request that adds the protocols (done Dec 23).
2. New-split session 2 (`NEWSPLIT.md`) until its last line is `DONE`. Upload the zip in the thread (done Dec 24).
3. **Paper 1:** smoke test, then the real run in two parts (below).
4. **Paper 2, part 1** (seeds 10-19, 240 models): any time, it does not wait for steps 2-3 (protocol, amendment 1). It ends with `PART 1 DONE`.
   **Part 2** (seeds 20-21, 48 models) needs the label sets from step 2. They are added to `labelsets.csv` in a small pull request, and
   `LABELS_COMMIT` in the notebook is set to that commit. `CODE_COMMIT` stays the same. Part 2 runs with the output of part 1 attached.

## Paper 1 in two parts

The unchanged notebook makes the split itself: part 1 stops cleanly after about 10.5 h (`PAUSED`), part 2 resumes and ends with `DONE`.

| | Inputs | Expected GPU time |
| :--- | :--- | :--- |
| Smoke test | dataset + finished new-split output | not measured on a GPU |
| Part 1 | the same | about 10.5 h; start it with at least 12 h of quota left |
| Part 2 | the same + the output of part 1 | about 9 h (estimate); start it with at least 12 h of quota left |

* The smoke test also passes without the new-split output, so look for two lines in its log: `SMILE / Random runs: /kaggle/input/...`
  (not `not attached`) and `276 of 660 models ready (12 new)`. The second one shows that all 264 reused models and their checkpoints were found.
  On the same line, `first: [...]` must start with `sizesmile_...`. Problems of the reused runs are listed first, so a `smile_...` or `random_...`
  entry there means the attached new-split output is damaged: do not start the real run. (Open items of the new arms are normal in the smoke test.)
* Part 2 must print `resumed ...` lines, not `fresh start`. If it prints `fresh start`, stop it: the output of part 1 is not attached.
  Attach only the latest output of this notebook, never two. The line `env identical to V1` should appear in both parts; if not, report it.
* **Do not open the scores of part 1.** After `PAUSED`, only `stats/check.json`, `session_info_*.json`, the losses and the log are checked. No average or
  comparison of the arms from the csv files before part 2 prints `DONE`.
* Paper 2 part 2 (about 2 h) uses the same weekly quota. Run it after Paper 1 part 1 if at least 3 h are left, otherwise after the weekly reset.

### Part 2 on the second brother's account

1. The owners share three things with his Kaggle username (view access, not public): the dataset with `carinthia_s_full.pkl`, the finished new-split notebook and
   the size-aware notebook whose last version ended with `PAUSED`. Nobody runs the size-aware notebook on the first account any more.
2. He imports the same `.ipynb` file in his own login and adds these three as inputs.
3. `SMOKE = True` -> **Run** (about 5 min). Needed in the log: `x 2`, `env identical to V1`, `SMILE / Random runs: /kaggle/input/...`,
   `features md5 1d1295297603f265c1dde9dbeeddedde`, `276 of 660 models ready (12 new)`, `SMOKE OK`. Send the log, stop the session.
4. `SMOKE = False` -> **Save & Run All** with at least 12 h of quota left. The log must show `resumed 22 runs`, the same
   `features md5` as in step 3 (the notebook only prints it; if it differs, cancel the run), `sizesmile: seeds to train none` and
   `sizequota: seeds to train [18, 19, 20, 21]`. If it shows `fresh start`, cancel it: part 1 is not attached.

## Steps (both notebooks)

1. GitHub → the `.ipynb` file → **Download raw file**. Kaggle → **Create → New Notebook → File → Import Notebook**.
2. **Accelerator → GPU T4 x2**, **Internet → On** (Kaggle asks for phone verification once).
3. **+ Add Input** → the dataset with `carinthia_s_full.pkl`. Paper 1 also: **Notebooks → Your Work** → the finished new-split notebook.
4. Set `SMOKE = True` (already set in the Paper 2 notebook) → **Run**. The last line must start with `SMOKE OK`. Then **stop the session**, or the quota keeps running.
5. Set `SMOKE = False` → **Save Version → Save & Run All (Commit)**.
6. Last line starts with `PAUSED`: send the results zip, then **+ Add Input → Notebooks → Your Work → this notebook** and **Save & Run All** again.
7. Paper 2 only, last line `PART 1 DONE`: send the results zip, keep the output, do not run again until the part 2 notebook comes.
8. Last line starts with `DONE`: send the results zip. The summary inside `stats/` is the pre-registered result.

Any assertion that says "stop" means the data or code differ from the frozen files: send the log, change nothing.
The training log shows test scores of single models. Do not stop, extend or change a run because of them.

## Last-epoch or best-validation weights, and K-Center (Paper 1, exploratory)

Protocol `docs/results/ckpt_kcenter_protocol.md`, notebook `notebooks/kaggle_ckpt_kcenter.ipynb`. 108 models, three scored weights each.

* Input: only the dataset. After a `PAUSED` run also this notebook's own output.
* Time: about 8 h on T4 x2 (estimate: 6.4 h training from logged times, the rest for the extra validation loss, scoring and setup). The smoke test takes about 10 minutes.
  No training starts after 10.4 h of the session.
* Steps 1-6 above. `SMOKE = True` is already set; send its log before the real run. The real run ends with `DONE` or `PAUSED`: send `ckpt_kcenter_results.zip`.
* The log shows no test score. The comparison is computed afterwards:
  `python ckpt_kcenter.py stats --out_root <this zip, unpacked> --newsplit <newsplit_results_session2_final.zip, unpacked>`.

## Full supervision on the new split (reference for both papers)

Protocol `docs/results/fullsup_newsplit_protocol.md`, notebook `notebooks/kaggle_fullsup_newsplit.ipynb`. 19 models, one session.

* Account: Anurag's own (it holds the dataset; nothing has to be shared). Input: only the dataset, no older notebook output.
* Time: about 2 h on T4 x2 (estimate from the training times of the finished runs, 521 s and 367 s per model at 100 labels; not measured).
  Start the real run with at least 3 h of quota left. There is no resume: a broken session is run again.
* Steps 1-5 above. `SMOKE = True` is already set; send its log before the real run. The real run ends with `DONE`: send `fullsup_newsplit_results.zip`.
* The percentages against the label budgets are computed afterwards from the zips of the finished runs:
  `python fullsup_newsplit.py stats --out_root <this zip> --newsplit <zip> --sizeaware <zip> --mvs <zip>` (unpacked folders).

## One-shot 6 × 4 selection (Paper 1, exploratory)

Protocol `docs/results/oneshot6x4_protocol.md`, notebook `notebooks/kaggle_oneshot6x4.ipynb`. 25 models, one session.

* Input: only the dataset, no older notebook output.
* **Done Dec 27 2026** (25 of 25 models valid): `docs/results/oneshot6x4_results.md`.
* Time: 0.92 h on T4 x2 (measured; the estimate before the run was 1.5 h). Start with at least 2.5 h of
  quota left. There is no resume: a broken session is run again.
* Steps 1-5 above. `SMOKE = True` is already set; send its log before the real run. The real run ends with `DONE`: send `oneshot6x4_results.zip`.
* The log shows no test score. The comparison is computed afterwards:
  `python oneshot6x4.py stats --out_root <this zip, unpacked> --newsplit <newsplit_results_session2_final.zip, unpacked>`.
