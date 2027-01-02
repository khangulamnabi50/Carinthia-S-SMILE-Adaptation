# ============================================================================
#  Last-epoch or best-validation weights, and K-Center with the labelled images as centres (Paper 1, exploratory)
#  108 models, ONE Kaggle cell, about 8 h (estimate), resumable
#  Protocol (frozen before any training): docs/results/ckpt_kcenter_protocol.md
#  Settings: Accelerator = GPU T4 x2, Internet = On.
#  Inputs: 1) the Carinthia-S dataset (carinthia_s_full.pkl)   2) only after a PAUSED run: this notebook's own output
#  Output: /kaggle/working/ckpt_kcenter_results.zip (send this)
# ============================================================================
import csv, glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()

CODE_COMMIT = "00b3778f33d8f39c2fcc99a602944f75c8a5faa1"    # pinned
SMOKE       = True              # True = short test (seeds 10 and 11, 2 epochs, 6 models); its numbers mean nothing. False = real run
TRAIN_STOP_H = 10.4             # no training starts that would end after this (session hours); Kaggle ends the session at 12 h

SPLIT_MD5  = "e495ef87716dc10bd45514a62381a887"     # frozen split file
FROZEN_MD5 = {"model_vs_selection/labelsets.csv": "b840b94100aec02332ecd0e48fda84ce",
              "ckpt_kcenter/kcenter_labelsets.csv": "376cc62182f77298a08edf46003e7360",
              "ckpt_kcenter/large_val.csv": "4819ccd932ee764c3493b049f71161b8"}      # label sets, extra validation images
REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/ckpt_kcenter_smoke" if SMOKE else "/kaggle/working/ckpt_kcenter_out"
TAG = os.path.basename(OUT)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()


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
    codes = [1] * len(jobs)              # stays 1 if a worker cannot even start
    def go(i, j):
        codes[i] = sh(j[1], j[0], j[2])
    th = [threading.Thread(target=go, args=(i, j)) for i, j in enumerate(jobs)]
    [t.start() for t in th]; [t.join() for t in th]
    return codes


# 1) GPU + the model library (torch, torchvision and numpy stay as Kaggle ships them)
import torch, numpy, torchvision
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then restart the session"
n_gpus = min(2, torch.cuda.device_count())
print("GPU:", torch.cuda.get_device_name(0), "x", n_gpus, "| torch", torch.__version__)
if n_gpus < 2:
    print("!! only one GPU: the real run would take about twice as long. Better: Settings -> Accelerator -> GPU T4 x2")
from importlib.metadata import version      # what pip itself sees (torch.__version__ can carry an extra +cu label)
open("/tmp/pin.txt", "w").write("".join(f"{p}=={version(p)}\n" for p in ("torch", "torchvision", "numpy", "scipy", "scikit-learn")))
sh_ok([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai==0.8.1"])      # the version of the finished runs
sh_ok([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])

# 2) code + frozen split
shutil.rmtree(REPO, ignore_errors=True)
sh_ok(["git", "init", "-q", REPO])
sh_ok(["git", "-C", REPO, "fetch", "-q", "--depth", "1",
       "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", CODE_COMMIT])
sh_ok(["git", "-C", REPO, "checkout", "-q", "FETCH_HEAD"])
SCRIPT, SPLIT = f"{REPO}/experiments/kaggle_benchmark/ckpt_kcenter.py", f"{REPO}/docs/results/newsplit/split_g1.csv"
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
assert commit == CODE_COMMIT, f"wrong code commit {commit}"
assert md5(SPLIT) == SPLIT_MD5, "split_g1.csv is not the frozen file: stop and tell Claude in the thread"
for f, h in FROZEN_MD5.items():
    assert md5(f"{REPO}/docs/results/{f}") == h, f"{f} is not the frozen file: stop and tell Claude"
print("code commit", commit, "| frozen split and label sets OK")

# 3) environment vs V1 (a newer Kaggle image is a disclosed deviation, not a stop)
import atomai, scipy, sklearn
v1 = json.load(open(f"{REPO}/docs/results/kaggle_benchmark_v1/env_versions.json"))
now = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__, sklearn=sklearn.__version__,
           scipy=scipy.__version__, atomai=atomai.__version__, python=sys.version.split()[0])
diff = {k: (v1.get(k), v) for k, v in now.items() if v1.get(k) != v}
print("env differs from V1:" if diff else "env identical to V1 for", diff or list(now))

# 4) data + check that this pkl is the one the split was made for (defect pixels of every image, full and cropped)
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
assert len(pk) == 1 or len({md5(p) for p in pk}) == 1, f"different carinthia_s_full.pkl files attached, remove the wrong one: {pk}"
sys.path.insert(0, f"{REPO}/src")
import smile_core
meta = smile_core.build_cache(pk[0], CACHE)
Y = numpy.load(meta["msk_path"], mmap_mode="r")
rows = list(csv.DictReader(open(SPLIT, newline="")))
bad = [r["id"] for r, m in zip(rows, Y) if (int((m > 0).sum()), int((m[:, :254] > 0).sum())) != (int(r["gt_px"]), int(r["gt_px_crop"]))]
assert len(rows) == len(Y) and not bad, f"{len(bad)} masks differ from the split file (first ids {bad[:5]}): stop, tell Claude"
print(f"data OK: {len(Y)} masks match the split file | pool {sum(r['split'] == 'pool' for r in rows)} / "
      f"test {sum(r['split'] == 'test' for r in rows)}")

sh_ok([sys.executable, SCRIPT, "images", "--data", CACHE])      # stops if the images are not those the label sets were chosen from

# 5) finished models of an earlier session of this notebook (only valid ones; same code commit)
size = ["--budgets", "24", "--epochs", "2", "--max_samples_per_epoch", "512", "--lr_decay", "1"] if SMOKE else []
GROUPS = ["10", "11"] if SMOKE else ["10,12,14,16,18,20", "11,13,15,17,19,21"]
SEEDS = ["--seeds", ",".join(GROUPS)]
os.makedirs(OUT, exist_ok=True)
for prev in sorted({os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{TAG}/per_image", recursive=True)}):
    cp = f"{prev}/code_commit.txt"
    old = open(cp).read().strip() if os.path.exists(cp) else "unknown"
    assert old == CODE_COMMIT, f"{prev} was made with other code ({old}): stop and tell Claude in the thread"
    sh_ok([sys.executable, SCRIPT, "resume", "--source_root", prev, "--out_root", OUT, *SEEDS, *size])
open(f"{OUT}/code_commit.txt", "w").write(CODE_COMMIT)

# 6) training + scoring (no score is printed); each GPU has its own seeds
jobs = [(f"[g{g}] ", [sys.executable, SCRIPT, "train", "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT, "--seeds", k,
                      "--deadline", str(T0 + TRAIN_STOP_H * 3600), *size], {"CUDA_VISIBLE_DEVICES": str(g % n_gpus)}) for g, k in enumerate(GROUPS)]
codes = parallel(jobs) if n_gpus > 1 else [c for j in jobs for c in parallel([j])]
if any(codes):
    raise RuntimeError(f"a worker failed (exit codes {codes}); send the log in the thread")

# 7) validity check only; the comparison is computed later from the zip, never here
sh_ok([sys.executable, SCRIPT, "check", "--out_root", OUT, *SEEDS, *size])

# 8) session info + small zip (scores and predictions; the weights stay in the notebook output)
from importlib.metadata import distributions
times = {os.path.basename(p)[:-5]: json.load(open(p))["train_seconds"] for p in sorted(glob.glob(f"{OUT}/per_image/*.json"))}
du = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs) / 1e9
json.dump(dict(commit=commit, split_md5=SPLIT_MD5, frozen_md5=FROZEN_MD5, env_now=now, env_diff_vs_v1={k: list(v) for k, v in diff.items()},
               n_gpus=n_gpus, train_seconds=times, packages={str(d.metadata["Name"]).lower(): d.version for d in distributions()},
               hours=round((time.time() - T0) / 3600, 2), output_gb=round(du, 2), smoke=SMOKE),
          open(f"{OUT}/session_info_{int(T0)}.json", "w"), indent=2)
name = "ckpt_kcenter_smoke_results" if SMOKE else "ckpt_kcenter_results"
shutil.rmtree(f"/tmp/{name}", ignore_errors=True)
shutil.copytree(OUT, f"/tmp/{name}", ignore=shutil.ignore_patterns("*.pth", "*.tmp"))
shutil.make_archive(f"/kaggle/working/{name}", "zip", f"/tmp/{name}")
shutil.rmtree(REPO, ignore_errors=True)
chk = json.load(open(f"{OUT}/stats/check.json"))
print(f"\nsession {(time.time() - T0) / 3600:.2f} h | {chk['models_ok']} of {chk['models_expected']} models valid | mean training "
      f"{sum(times.values()) / max(len(times), 1):.0f} s | {du:.1f} GB")
if SMOKE:
    print("SMOKE OK -> send the log in the thread, stop this session" if chk["complete_and_valid"] else "SMOKE FAILED -> send the log in the thread")
elif chk["complete_and_valid"]:
    print(f"DONE -> send {name}.zip")
elif chk["problems"]:
    print(f"NOT VALID -> send {name}.zip and the log, change nothing")
else:
    print(f"PAUSED -> send {name}.zip, attach this notebook's own output, Save & Run All again")
