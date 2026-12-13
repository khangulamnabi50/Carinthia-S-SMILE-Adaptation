# ============================================================================
#  Phase 2 / Step 2 -- SMILE vs Random benchmark on Carinthia-S  (ONE Kaggle cell)
#  Kaggle settings: Accelerator = GPU T4 x2 (only 1 GPU is used), Internet = ON.
#  Input 1 (required): your private Kaggle Dataset with carinthia_s_full.pkl
#  Input 2 (from session 2 on): the OUTPUT of the previous version of THIS notebook (for resume)
#  Full guide: experiments/kaggle_benchmark/README.md
# ============================================================================
import glob, json, os, shutil, subprocess, sys, time

BRANCH       = "main"
STRATEGIES   = "smile,random"             # optional 3rd: "smile,random,kcenter"
SEEDS        = "0,1,2,3,4"
BUDGETS      = "4,8,12,16,20,24,30,40,50,75,100"
TIME_LIMIT_H = 11.0                       # Kaggle kills a run at 12 h; we stop cleanly before that
SMOKE        = False                      # True = 5-min test (2 budgets, 2 epochs) before the real run

REPO = "/kaggle/working/repo"             # deleted at the end so it is not part of the output
OUT  = "/kaggle/working/bench_smoke" if SMOKE else "/kaggle/working/bench_out"
CACHE = "/tmp/cache"                      # local disk, not part of the output

def sh(args, check=True):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() and check:
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(args)}")

# 1) GPU check
import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then restart the session"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

# 2) AtomAI WITHOUT its pinned deps (keeps Kaggle's torch untouched), then the few extra deps it imports
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai"])
import numpy, torchvision
open("/tmp/pin.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}\n")
sh([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])
import atomai  # noqa: F401  (fails here, early, if something is missing)
print("atomai", atomai.__version__)

# 3) fresh clone of the code
shutil.rmtree(REPO, ignore_errors=True)
sh(["git", "clone", "-q", "-b", BRANCH, "--depth", "1",
    "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])

# 4) find the dataset under /kaggle/input
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
npy = glob.glob("/kaggle/input/**/images_u8.npy", recursive=True)
DATA = pk[0] if pk else (os.path.dirname(npy[0]) if npy else None)
assert DATA, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
print("data:", DATA)

# 5) resume: copy the previous session's output (attached as input) into /kaggle/working
if not os.path.exists(f"{OUT}/runs"):
    tag = os.path.basename(OUT)
    prev = sorted(glob.glob(f"/kaggle/input/**/{tag}/runs", recursive=True))
    best = {}
    for runs in prev:                                   # several inputs -> per run keep the most complete copy
        for rd in glob.glob(f"{runs}/*_rs*"):
            hp = f"{rd}/history.json"
            n = len(json.load(open(hp))) if os.path.exists(hp) else 0
            k = os.path.basename(rd)
            if k not in best or n > best[k][0]:
                best[k] = (n, rd)
    if prev:
        shutil.copytree(os.path.dirname(prev[0]), OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("runs"))
    for k, (n, rd) in best.items():
        shutil.copytree(rd, f"{OUT}/runs/{k}", dirs_exist_ok=True)
        print(f"resumed {k}: {n} budgets done")
    if not best:
        print("no previous output attached -> starting fresh")

# 6) run (resumable; stops cleanly before TIME_LIMIT_H)
B = f"{REPO}/experiments/kaggle_benchmark"
args = [sys.executable, f"{B}/bench.py", "--data", DATA, "--cache_dir", CACHE, "--out_root", OUT,
        "--strategies", STRATEGIES, "--seeds", SEEDS, "--budgets", BUDGETS, "--time_limit_h", str(TIME_LIMIT_H)]
if SMOKE:
    args = [sys.executable, f"{B}/bench.py", "--data", DATA, "--cache_dir", CACHE, "--out_root", OUT,
            "--strategies", "smile,random", "--seeds", "0", "--budgets", "4,8", "--epochs", "2",
            "--lr_decay", "1", "--time_limit_h", "1"]
sh(args)

# 7) tables + a small results zip (no checkpoints) that is easy to download and send back
sh([sys.executable, f"{B}/summarize.py", "--out_root", OUT])
small = f"{OUT}_results"
shutil.rmtree(small, ignore_errors=True)
shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("*.pth", "*.npz", "*.npy"))
shutil.make_archive(small, "zip", small)
shutil.rmtree(small)
shutil.rmtree(REPO, ignore_errors=True)
print(f"\nDONE. Download {small}.zip from the Output tab and send it back.")
print(open(f"{OUT}/last_session_status.json").read())
