# ============================================================================
#  Phase 2 / Step 1 -- CPU sanity baselines (paste into ONE Colab or Kaggle cell)
#   (a) Otsu baseline on the fixed 500-image test split (bright / dark / pool-chosen / ORACLE polarity)
#   (b) empty vs non-empty GT counts (pool, test) + Otsu metrics split by empty / non-empty
#   (c) [optional, needs torch] the same breakdown for the saved study_v1 / study_v2 U-Net checkpoints,
#       cross-checked against the evaluate() numbers in each run's history.json
#  CPU runtime is enough for (a)+(b). (c) runs on CPU too, just slower.
# ============================================================================
import os, sys, shutil, subprocess, json

BRANCH   = "main"
REPO_DIR = "/content/carinthia-s-smile-adaptation"
PKL      = "/content/drive/MyDrive/carinthia_s_full.pkl"
CACHE    = "/content/cache"
CODE     = "/content"                                   # smile_core.py / al_pipeline.py live here
OUT      = "/content/drive/MyDrive/al_smile_runs/baselines"
RUN_ROOTS = {"v1": "/content/drive/MyDrive/al_smile_runs/study_v1/random500",
             "v2_bestckpt": "/content/drive/MyDrive/al_smile_runs/study_v2_bestckpt/random500"}
DO_MODEL_BREAKDOWN = True
FORCE_OTSU = False          # True -> recompute Otsu even if results exist on Drive

from google.colab import drive
if not os.path.exists("/content/drive/MyDrive"):
    drive.mount("/content/drive")
for f in ("smile_core.py", "al_pipeline.py"):           # same copies the AL runs used
    if not os.path.exists(f"{CODE}/{f}"):
        shutil.copy(f"/content/drive/MyDrive/al_code/{f}", f"{CODE}/{f}")
shutil.rmtree(REPO_DIR, ignore_errors=True)          # always fresh clone (old clone = old code)
if True:
    subprocess.run(["git", "clone", "-b", BRANCH, "--depth", "1",
                    "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO_DIR], check=True)
B = f"{REPO_DIR}/baselines"

def sh(args):                                           # stream child output live (line by line)
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(args)}")

import torch
print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
if DO_MODEL_BREAKDOWN and not torch.cuda.is_available():
    print("WARNING: no GPU -> model breakdown runs on CPU (~1-3 min per checkpoint, ~72 checkpoints). "
          "It is resumable: interrupt any time and re-run later.")

# (a) + (b)  Otsu + empty/non-empty breakdown  (~1-2 min on CPU incl. pool polarity selection)
if os.path.exists(f"{OUT}/otsu/otsu_results.json") and not FORCE_OTSU:
    print("Otsu results already on Drive -> skipping (delete the file to recompute)")
else:
  sh([sys.executable, f"{B}/otsu_baseline.py", "--code_dir", CODE, "--pkl", PKL,
      "--cache_dir", CACHE, "--out_dir", f"{OUT}/otsu"])

# (c)  saved-model breakdown (no retraining). Resumable: finished checkpoints are skipped on re-run.
if DO_MODEL_BREAKDOWN:
    for tag, root in RUN_ROOTS.items():
        if os.path.isdir(root):
            sh([sys.executable, f"{B}/model_breakdown.py", "--code_dir", CODE, "--cache_dir", CACHE,
                            "--runs", f"{root}/*_rs*", "--out_dir", f"{OUT}/model_breakdown_{tag}"])
        else:
            print("skip (not found):", root)

print("\nDONE. Send back these files:")
for p in [f"{OUT}/otsu/otsu_results.json", f"{OUT}/otsu/otsu_results.md"] + \
         [f"{OUT}/model_breakdown_{t}/model_breakdown.csv" for t in RUN_ROOTS]:
    print(("  OK  " if os.path.exists(p) else "  --  ") + p)
