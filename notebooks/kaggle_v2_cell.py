# ============================================================================
#  v2 protocol: 4 new selection arms x 10 seeds on Carinthia-S (ONE Kaggle cell, resumable, multi-session)
#  Arms: SMILE-6x4, SMILE-Hybrid 3+1, SMILE-Local (max-pool feats), TypiClust. Comparators = the EXISTING
#  SMILE / Random runs (V1 seeds 0-4 + 10-seed seeds 5-9), re-scored here with the same code (not retrained).
#  Protocol (frozen before any run): docs/results/v2_protocol.md     Run steps: experiments/kaggle_benchmark/V2.md
#  Settings: Accelerator = GPU T4 x2, Internet = On, Persistence = off is fine.
#  Inputs (all sessions): 1) Carinthia-S dataset (carinthia_s_full.pkl)
#                         2) V1 benchmark notebook output (bench_out/: features + SMILE/Random seeds 0-4 checkpoints)
#                         3) 10-seed notebook output (bench10_out/: SMILE/Random seeds 5-9 checkpoints)
#                         4) from session 2 on: the output of the previous version of THIS notebook (resume)
#  Output: /kaggle/working/v2_out (checkpoints, keep for resume) + /kaggle/working/v2_results.zip (small, send this)
# ============================================================================
import glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()

BRANCH       = "main"            # PR branch name here if the PR is not merged yet
N_GPUS       = 2                 # 2 = one run per T4 at the same time (T4 x2); 1 = exactly the V1 setting
ARMS         = ["smile6x4", "smilehyb", "smilelocal", "typiclust"]   # trained in this order, arm by arm
TRAIN_STOP_H = 10.4              # no training starts that would end after this (session hours)
SCORE_STOP_H = 11.6              # no checkpoint scoring starts after this; Kaggle kills the session at 12 h
SMOKE        = False             # True = ~15-25 min test of every arm (2 budgets, 2 epochs) + scoring check

SEEDS   = list(range(10))
BUDGETS = "4,8,12,16,20,24,30,40,50,75,100"                     # V1, unchanged
REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/v2_smoke" if SMOKE else "/kaggle/working/v2_out"
TAG = os.path.basename(OUT)


def sh(args, prefix="", env=None):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore", **(env or {})})
    for line in p.stdout:
        print(prefix + line, end="", flush=True)
    return p.wait()


def sh_ok(args):
    if sh(args):
        raise RuntimeError(f"failed: {' '.join(args)}")


def parallel(jobs):
    """jobs = [(prefix, args, env)] -> run at the same time, stream output with a prefix, return exit codes."""
    codes = [None] * len(jobs)
    def go(i, j):
        codes[i] = sh(j[1], j[0], j[2])
    th = [threading.Thread(target=go, args=(i, j)) for i, j in enumerate(jobs)]
    [t.start() for t in th]; [t.join() for t in th]
    return codes


# 1) GPU + AtomAI (identical install to the V1 / 10-seed cells)
import torch, numpy, torchvision
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then restart the session"
n_vis = torch.cuda.device_count()
if N_GPUS > n_vis:
    print(f"only {n_vis} GPU visible -> N_GPUS = {n_vis}")
    N_GPUS = n_vis
print("GPU:", torch.cuda.get_device_name(0), "x", n_vis, "| torch", torch.__version__, "| N_GPUS used", N_GPUS)
sh_ok([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai"])
open("/tmp/pin.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}\n")
sh_ok([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])
import atomai  # noqa: F401
print("atomai", atomai.__version__)

# 2) code
shutil.rmtree(REPO, ignore_errors=True)
sh_ok(["git", "clone", "-q", "-b", BRANCH, "--depth", "1",
       "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])
B = f"{REPO}/experiments/kaggle_benchmark"
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
print("code commit", commit)

# 3) environment vs V1 (a newer Kaggle image is a disclosed deviation, not a stop)
import sklearn, scipy
v1 = json.load(open(f"{REPO}/docs/results/kaggle_benchmark_v1/env_versions.json"))
now = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
           sklearn=sklearn.__version__, scipy=scipy.__version__, atomai=atomai.__version__, python=sys.version.split()[0])
diff = {k: (v1.get(k), v) for k, v in now.items() if v1.get(k) != v}
print("env differs from V1:" if diff else "env identical to V1 for", diff or list(now))

# 4) inputs
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
v1_runs = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/bench_out/runs/smile_rs0", recursive=True)})
t10_runs = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/bench10_out/runs/smile_rs5", recursive=True)})
print("data:", pk[0], "| V1 runs:", v1_runs, "| 10-seed runs:", t10_runs)
assert v1_runs, "V1 output missing: + Add Input -> Notebooks -> Your Work -> the V1 benchmark notebook"
if not t10_runs:
    print("!! 10-seed output (bench10_out) NOT attached: seeds 5-9 comparators cannot be re-scored; "
          "training still runs, but the final analysis needs it attached")

# 5) resume from a previous version of THIS notebook: runs (keep the longest copy), features, scored csv files
if not os.path.exists(f"{OUT}/runs"):
    best = {}
    for rd in glob.glob(f"/kaggle/input/**/{TAG}/runs/*_rs*", recursive=True):
        hp = f"{rd}/history.json"
        n = len(json.load(open(hp))) if os.path.exists(hp) else 0
        k = os.path.basename(rd)
        if k not in best or n > best[k][0]:
            best[k] = (n, rd)
    for k, (n, rd) in sorted(best.items()):
        shutil.copytree(rd, f"{OUT}/runs/{k}", dirs_exist_ok=True)
        print(f"resumed {k}: {n} budgets done")
    for sub in ("features", "eval/per_image"):
        for f in glob.glob(f"/kaggle/input/**/{TAG}/{sub}/*", recursive=True):
            os.makedirs(f"{OUT}/{sub}", exist_ok=True)
            if not os.path.exists(f"{OUT}/{sub}/{os.path.basename(f)}"):
                shutil.copy(f, f"{OUT}/{sub}/")
    print("fresh start" if not best else f"resumed {len(best)} runs")
os.makedirs(f"{OUT}/runs", exist_ok=True)

# 6) features: the V1 avg-pool array itself (frozen); SMILE-Local max-pool array computed once and then carried over
os.makedirs(f"{OUT}/features", exist_ok=True)
if not os.path.exists(f"{OUT}/features/resnet18_imagenet.npy"):
    f1 = glob.glob("/kaggle/input/**/bench_out/features/resnet18_imagenet.npy", recursive=True)
    assert f1, "V1 features not found in the V1 output (bench_out/features/resnet18_imagenet.npy)"
    for ext in (".npy", ".json"):
        shutil.copy(f1[0].replace(".npy", ext), f"{OUT}/features/resnet18_imagenet{ext}")
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
feat_info = {"v1_avg_md5": md5(f"{OUT}/features/resnet18_imagenet.npy")}
print("V1 features md5:", feat_info["v1_avg_md5"])
common = ["--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT]
smoke_args = ["--budgets", "4,8", "--epochs", "2", "--lr_decay", "1"] if SMOKE else ["--budgets", BUDGETS]
sh_ok([sys.executable, f"{B}/bench.py", *common, "--strategies", ",".join(ARMS), "--features_only"])
feat_info["maxpool_md5"] = md5(f"{OUT}/features/resnet18_imagenet_maxpool.npy")
# check (reported, not a stop): recompute the avg-pool features in this environment and compare with the V1 array
if not os.path.exists(f"{OUT}/features/avg_recompute_check.json"):
    sh_ok([sys.executable, f"{B}/bench.py", "--data", pk[0], "--cache_dir", CACHE, "--out_root", "/tmp/featcheck",
           "--strategies", "smile", "--features_only"])
    a = numpy.load(f"{OUT}/features/resnet18_imagenet.npy"); b = numpy.load("/tmp/featcheck/features/resnet18_imagenet.npy")
    json.dump(dict(max_abs_diff=float(numpy.abs(a - b).max()), allclose_rtol1e3=bool(numpy.allclose(a, b, rtol=1e-3, atol=1e-4))),
              open(f"{OUT}/features/avg_recompute_check.json", "w"))
feat_info["avg_recompute_check"] = json.load(open(f"{OUT}/features/avg_recompute_check.json"))
print("features:", feat_info)

# 7) training, arm by arm; N_GPUS workers per arm (seeds split round-robin), each on its own GPU
def run_complete(arm, k, n_budgets):
    hp = f"{OUT}/runs/{arm}_rs{k}/history.json"
    return os.path.exists(hp) and len(json.load(open(hp))) >= n_budgets

n_b = 2 if SMOKE else len(BUDGETS.split(","))
seeds = SEEDS[:max(1, N_GPUS)] if SMOKE else SEEDS
deadline = T0 + TRAIN_STOP_H * 3600
status = {}
for arm in ARMS:
    todo = [k for k in seeds if not run_complete(arm, k, n_b)]
    if not todo:
        print(f"[{arm}] all {len(seeds)} seeds complete -> skip"); status[arm] = "done"; continue
    if time.time() > deadline - 1800:
        status[arm] = "not started (time)"; break
    print(f"\n==================== {arm}: seeds {todo} on {N_GPUS} GPU(s) ====================")
    jobs = []
    for g in range(N_GPUS):
        ss = todo[g::N_GPUS]
        if ss:
            jobs.append((f"[{arm} g{g}] ", [sys.executable, f"{B}/bench.py", *common, "--strategies", arm,
                         "--seeds", ",".join(map(str, ss)), "--deadline", str(deadline), "--tag", f"_{arm}_g{g}",
                         *smoke_args], {"CUDA_VISIBLE_DEVICES": str(g)}))   # bench defaults = V1 (num_workers 2)
    codes = parallel(jobs)
    if any(codes):
        raise RuntimeError(f"{arm}: a training worker failed (exit codes {codes}); see the log above")
    status[arm] = "done" if all(run_complete(arm, k, n_b) for k in seeds) else "paused"
    if status[arm] == "paused":
        break
print("training status:", status)

# 8) scoring (v2_eval.py): new arms + comparators, one shard per GPU, until SCORE_STOP_H
roots = [f"{OUT}/runs"] + v1_runs + t10_runs
ev = [sys.executable, f"{B}/v2_eval.py"]
stop_at = T0 + SCORE_STOP_H * 3600
only = ["--only", r"^((smile|random)_rs0|(%s)_rs\d+)$" % "|".join(ARMS)] if SMOKE else []
codes = parallel([(f"[score g{g}] ", ev + ["score", "--runs", *roots, "--data", pk[0], "--cache_dir", CACHE,
                   "--out_dir", f"{OUT}/eval", "--shard", str(g), "--n_shards", str(N_GPUS), "--stop_at", str(stop_at), *only],
                   {"CUDA_VISIBLE_DEVICES": str(g)}) for g in range(N_GPUS)])
if any(codes):
    raise RuntimeError(f"scoring failed (exit codes {codes})")
sh_ok(ev + ["summarize", "--runs", *roots, "--out_dir", f"{OUT}/eval"])
sh_ok([sys.executable, f"{B}/v2_stats.py", "--long", f"{OUT}/eval/v2_long.csv", "--check", f"{OUT}/eval/v2_check.json",
       "--out_dir", f"{OUT}/stats"])

# 9) disk guard: Kaggle keeps at most ~20 GB of /kaggle/working
du = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk("/kaggle/working") for f in fs) / 1e9
print(f"/kaggle/working = {du:.1f} GB")
if du > 18:
    print("!! output close to the 20 GB limit: tell Claude in the thread before the next session")

# 10) session info + small zip (no checkpoints / features / selection files) -> download + upload in the thread
json.dump(dict(commit=commit, env_now=now, env_diff_vs_v1={k: list(v) for k, v in diff.items()}, n_gpus=N_GPUS,
               training_status=status, features=feat_info, inputs=dict(v1=v1_runs, ten_seed=t10_runs),
               hours=round((time.time() - T0) / 3600, 2), output_gb=round(du, 2), smoke=SMOKE),
          open(f"{OUT}/session_info_{int(T0)}.json", "w"), indent=2)
small = f"{OUT}_results"
shutil.rmtree(small, ignore_errors=True)
shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("*.pth", "*.npy", "*.npz"))
zip_name = "/kaggle/working/v2_smoke_results" if SMOKE else "/kaggle/working/v2_results"
shutil.make_archive(zip_name, "zip", small)
shutil.rmtree(small); shutil.rmtree(REPO, ignore_errors=True)
chk = json.load(open(f"{OUT}/eval/v2_check.json"))
done = all(v == "done" for v in status.values()) and len(status) == len(ARMS)
print(f"\nsession {(time.time() - T0) / 3600:.2f} h | training {'COMPLETE' if done else 'PAUSED'} | "
      f"scored models {chk['n_models']} | comparator check {chk['comparator_max_abs_diff']} ({chk['n_checked']} checked)")
if SMOKE:
    print("SMOKE OK -> set SMOKE = False and Save & Run All" if chk["n_checked"] >= 2 and chk["comparator_max_abs_diff"] < 5e-3
          else "SMOKE: comparator check did not pass -> send the log in the thread")
else:
    print(f"DONE -> download {zip_name}.zip" + ("" if done else " and run a new version with this output attached (PAUSED)"))
