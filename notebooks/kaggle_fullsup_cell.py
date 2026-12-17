# ============================================================================
#  Full-supervision upper bound (all 4,091 pool images) -- ONE Kaggle cell, resumable
#  Settings: Accelerator = GPU T4 x2 (only 1 GPU is used), Internet = On, Persistence = Files (optional)
#  Input 1 (required): your private Kaggle Dataset with carinthia_s_full.pkl
#  Input 2 (only if a previous session stopped early): the OUTPUT of the previous version of THIS notebook
#  Output: /kaggle/working/fullsup_out (with checkpoints) + /kaggle/working/fullsup_results.zip (small, send this)
#  Protocol + sources: docs/results/fullsup_protocol.md
#  Time (ESTIMATE from V1 train_seconds, not measured for this script): v1proto + clean ~1-1.5 h, long4x ~2 h more.
# ============================================================================
import glob, json, os, shutil, subprocess, sys

BRANCH       = "main"                     # use the PR branch name here if the PR is not merged yet
ARMS         = "v1proto,clean,long4x"     # v1proto = primary; drop ",long4x" to save ~2 h of GPU
SEEDS        = "0,1,2"
TIME_LIMIT_H = 11.0                       # Kaggle stops a session at 12 h; we stop cleanly before that
SMOKE        = False                      # True = ~5 min test on 300 images before the real run

REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/fullsup_smoke" if SMOKE else "/kaggle/working/fullsup_out"

def sh(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(args)}")

# 1) GPU + AtomAI (no-deps install keeps Kaggle's torch untouched; same as the V1 benchmark cell)
import torch, numpy, torchvision
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then restart the session"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai"])
open("/tmp/pin.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}\n")
sh([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])
import atomai  # noqa: F401
print("atomai", atomai.__version__)

# 2) code
shutil.rmtree(REPO, ignore_errors=True)
sh(["git", "clone", "-q", "-b", BRANCH, "--depth", "1",
    "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])

# 3) data
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
print("data:", pk[0])

# 4) resume: copy finished runs from a previous version's output (attached as input)
for hp in glob.glob(f"/kaggle/input/**/{os.path.basename(OUT)}/runs/fullsup_*_rs*/history.json", recursive=True):
    rd = os.path.dirname(hp)
    if os.path.exists(f"{rd}/unet_round00.pth") and not os.path.exists(f"{OUT}/runs/{os.path.basename(rd)}/history.json"):
        shutil.copytree(rd, f"{OUT}/runs/{os.path.basename(rd)}", dirs_exist_ok=True)
        print("resumed", os.path.basename(rd))

# 5) run
S = f"{REPO}/experiments/kaggle_benchmark/fullsup.py"
args = [sys.executable, S, "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT,
        "--arms", ARMS, "--seeds", SEEDS, "--time_limit_h", str(TIME_LIMIT_H)]
if SMOKE:
    args = [sys.executable, S, "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT, "--arms", "v1proto,clean",
            "--seeds", "0", "--limit_images", "300", "--n_test", "100", "--epochs", "2", "--lr_decay", "1",
            "--samples_scale", "0.1", "--time_limit_h", "1"]
sh(args)

# 6) small zip without checkpoints -> download from the Output tab and upload in the thread
small = f"{OUT}_results"
shutil.rmtree(small, ignore_errors=True)
shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("*.pth"))
shutil.make_archive("/kaggle/working/fullsup_results" if not SMOKE else small, "zip", small)
shutil.rmtree(small); shutil.rmtree(REPO, ignore_errors=True)
print(open(f"{OUT}/last_session_status.json").read())
print("DONE -> download /kaggle/working/fullsup_results.zip" if not SMOKE else "SMOKE OK -> set SMOKE = False and run again")
