# ============================================================================
#  10-seed benchmark: SMILE vs Random seeds 5-9 under the FROZEN V1 protocol (ONE Kaggle cell, resumable)
#  + border-ignored re-scoring (ign|50) + paired 10-seed statistics (Wilcoxon, TOST, paired bootstrap)
#  Settings: Accelerator = GPU T4 x2 (only 1 GPU is used), Internet = On.
#  Input 1 (required): your private Kaggle Dataset with carinthia_s_full.pkl
#  Input 2 (required): the OUTPUT of Version 1 of the benchmark notebook (gnkhan/notebook1842433cbf), for its
#                      features/resnet18_imagenet.npy -> seeds 5-9 select from EXACTLY the V1 features
#  Input 3 (only from session 2 on): the OUTPUT of the previous version of THIS notebook (resume)
#  Output: /kaggle/working/bench10_out (checkpoints) + /kaggle/working/bench10_results.zip (small, send this)
#  Protocol: docs/results/ten_seed_protocol.md      Run steps: experiments/kaggle_benchmark/TEN_SEEDS.md
#  Time (from V1's measured train_seconds: 54 min per run): core 10 runs ~9.5-10 h, fits one 12 h session.
# ============================================================================
import glob, json, os, shutil, subprocess, sys, time
T0 = time.time()

BRANCH       = "main"                     # use the PR branch name here if the PR is not merged yet
ARM          = "core"                     # "core" = SMILE + Random seeds 5-9 (this is the experiment)
                                          # "typiclust" = OPTIONAL TypiClust seeds 0-9 (a 2nd session, ~9.5 h)
TIME_LIMIT_H = 11.0                       # training stops cleanly before this; Kaggle kills a session at 12 h
SMOKE        = False                      # True = ~10 min test (2 budgets, 2 epochs, seed 5) before the real run

STRATEGIES, SEEDS = {"core": ("smile,random", "5,6,7,8,9"),
                     "typiclust": ("typiclust", "0,1,2,3,4,5,6,7,8,9")}[ARM]
BUDGETS = "4,8,12,16,20,24,30,40,50,75,100"                       # V1, unchanged
REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/bench10_smoke" if SMOKE else "/kaggle/working/bench10_out"

def sh(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(args)}")

# 1) GPU + AtomAI (identical install to the V1 cell: no-deps keeps Kaggle's torch untouched)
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
B = f"{REPO}/experiments/kaggle_benchmark"

# 3) environment vs V1 (a newer Kaggle image is a disclosed deviation, not a stop)
import sklearn, scipy
v1 = json.load(open(f"{REPO}/docs/results/kaggle_benchmark_v1/env_versions.json"))
now = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
           sklearn=sklearn.__version__, scipy=scipy.__version__, atomai=atomai.__version__, python=sys.version.split()[0])
diff = {k: (v1.get(k), v) for k, v in now.items() if v1.get(k) != v}
print("env differs from V1:" if diff else "env identical to V1 for", diff or list(now))

# 4) data
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
print("data:", pk[0])

# 5) resume from a previous version of THIS notebook (attached as input): runs + edge_eval models
tag = os.path.basename(OUT)
if not os.path.exists(f"{OUT}/runs"):
    best = {}
    for rd in glob.glob(f"/kaggle/input/**/{tag}/runs/*_rs*", recursive=True):
        hp = f"{rd}/history.json"
        n = len(json.load(open(hp))) if os.path.exists(hp) else 0
        k = os.path.basename(rd)
        if k not in best or n > best[k][0]:
            best[k] = (n, rd)
    for k, (n, rd) in best.items():
        shutil.copytree(rd, f"{OUT}/runs/{k}", dirs_exist_ok=True)
        print(f"resumed {k}: {n} budgets done")
    for m in glob.glob(f"/kaggle/input/**/{tag}/edge_eval/models/*.json", recursive=True):
        os.makedirs(f"{OUT}/edge_eval/models", exist_ok=True)
        shutil.copy(m, f"{OUT}/edge_eval/models/")
    print("fresh start" if not best else f"resumed {len(best)} runs")

# 6) V1 features (frozen protocol: the exact array V1 selected from)
os.makedirs(f"{OUT}/features", exist_ok=True)
if not os.path.exists(f"{OUT}/features/resnet18_imagenet.npy"):
    f1 = [p for p in glob.glob("/kaggle/input/**/bench_out/features/resnet18_imagenet.npy", recursive=True)]
    assert f1, ("V1 features not found. + Add Input -> Notebooks -> Your Work -> the V1 benchmark notebook "
                "(its output has bench_out/features/resnet18_imagenet.npy)")
    for ext in (".npy", ".json"):
        shutil.copy(f1[0].replace(".npy", ext), f"{OUT}/features/resnet18_imagenet{ext}")
    print("V1 features copied from", f1[0])
import hashlib
print("features md5:", hashlib.md5(open(f"{OUT}/features/resnet18_imagenet.npy", "rb").read()).hexdigest())

# 7) train + evaluate (bench.py, unchanged V1 protocol; seed-major, so a cut-off still leaves PAIRED runs)
args = [sys.executable, f"{B}/bench.py", "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT,
        "--strategies", STRATEGIES, "--seeds", SEEDS, "--budgets", BUDGETS, "--time_limit_h", str(TIME_LIMIT_H)]
if SMOKE:
    args = [sys.executable, f"{B}/bench.py", "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT,
            "--strategies", STRATEGIES, "--seeds", SEEDS.split(",")[0], "--budgets", "4,8", "--epochs", "2",
            "--lr_decay", "1", "--time_limit_h", "1"]
sh(args)
status = json.load(open(f"{OUT}/last_session_status.json"))
print("training status:", status)

# 8) border-ignored re-scoring of every new checkpoint (edge_eval.py: cols 254-255 void, A = 50 frozen)
stop_at = T0 + 11.6 * 3600
sh([sys.executable, f"{B}/edge_eval.py", "--runs", f"{OUT}/runs", "--data", pk[0], "--cache_dir", CACHE,
    "--out_dir", f"{OUT}/edge_eval", "--stop_at", str(stop_at)])

# 9) paired statistics: V1 seeds 0-4 (committed csv) + this notebook's seeds
new_long = f"{OUT}/edge_eval/edge_eval_long.csv"
if os.path.exists(new_long) and not SMOKE:
    sh([sys.executable, f"{B}/ten_seed_stats.py", "--long", f"{REPO}/docs/results/edge_eval/edge_eval_long.csv",
        new_long, "--out_dir", f"{OUT}/stats"])
sh([sys.executable, f"{B}/summarize.py", "--out_root", OUT])
json.dump(dict(env_now=now, env_diff_vs_v1={k: list(v) for k, v in diff.items()}, arm=ARM, strategies=STRATEGIES,
               seeds=SEEDS, status=status, hours=round((time.time() - T0) / 3600, 2)),
          open(f"{OUT}/session_info.json", "w"), indent=2)

# 10) small zip without checkpoints / features -> download from the Output tab and upload in the thread
small = f"{OUT}_results"
shutil.rmtree(small, ignore_errors=True)
shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("*.pth", "*.npy", "*.npz"))
zip_name = "/kaggle/working/bench10_results" if not SMOKE else small
shutil.make_archive(zip_name, "zip", small)
shutil.rmtree(small); shutil.rmtree(REPO, ignore_errors=True)
done = all(v == "done" for v in status.values())
print(f"\nsession {(time.time() - T0) / 3600:.2f} h | training {'COMPLETE' if done else 'PAUSED -> run a new version with this output attached'}")
print("SMOKE OK -> set SMOKE = False and Save & Run All" if SMOKE else f"DONE -> download {zip_name}.zip")
