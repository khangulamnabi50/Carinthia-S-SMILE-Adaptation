# ============================================================================
#  Empty-mask check, data part (ONE Kaggle cell, CPU is enough: Accelerator = None)
#  Input: your private Carinthia-S dataset (carinthia_s_full.pkl). Internet = On (for git clone).
#  Output: /kaggle/working/mask_stats.csv  (4,591 rows: id, gt_px, n_px, split; ~60 KB)
#  -> download it (right panel: Output / Files -> mask_stats.csv) and upload it in the thread.
# ============================================================================
import glob, os, shutil, subprocess, sys
REPO = "/kaggle/working/repo"
shutil.rmtree(REPO, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "--depth", "1",
                "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO], check=True)
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
subprocess.run([sys.executable, f"{REPO}/experiments/kaggle_benchmark/empty_mask_check.py", "stats",
                "--data", pk[0], "--cache_dir", "/tmp/cache", "--out", "/kaggle/working/mask_stats.csv"], check=True)
shutil.rmtree(REPO, ignore_errors=True)
print(open("/kaggle/working/mask_stats.csv").read()[:300])
