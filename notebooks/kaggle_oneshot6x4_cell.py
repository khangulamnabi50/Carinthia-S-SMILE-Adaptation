# ============================================================================
#  One-shot 6 x 4 selection (raw pixels and ResNet18), 24 labels, 1,000 test images
#  25 models, ONE Kaggle cell, ONE session of about 1.5 h (estimate). No resume: if a session breaks, run the notebook again.
#  Protocol (frozen before any training): docs/results/oneshot6x4_protocol.md
#  Settings: Accelerator = GPU T4 x2, Internet = On.   Input: only the Carinthia-S dataset (carinthia_s_full.pkl)
#  Output: /kaggle/working/oneshot6x4_results.zip (send this)
# ============================================================================
import csv, glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()

CODE_COMMIT = "88551193f6a6744ffb88eaa8f531f2c44d2d6def"    # pinned
SMOKE       = True              # True = short test (seeds 10 and 11, 2 epochs, 5 models); its numbers mean nothing. False = real run

SPLIT_MD5  = "e495ef87716dc10bd45514a62381a887"     # frozen split file
LABEL_MD5  = "932f6df65c2f6dfd296e8bac54fa5085"     # frozen label sets
IMAGE_MD5  = "14e50a9dcad3b8f551dd8bbdd10bf627"     # the 256 x 256 images the label sets were chosen from
REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/oneshot6x4_smoke" if SMOKE else "/kaggle/working/oneshot6x4_out"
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
    print("!! only one GPU: the real run would take about 2.5 h instead of 1.5. Better: Settings -> Accelerator -> GPU T4 x2")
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
SCRIPT, SPLIT = f"{REPO}/experiments/kaggle_benchmark/oneshot6x4.py", f"{REPO}/docs/results/newsplit/split_g1.csv"
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
assert commit == CODE_COMMIT, f"wrong code commit {commit}"
assert md5(SPLIT) == SPLIT_MD5, "split_g1.csv is not the frozen file: stop and tell Claude in the thread"
assert md5(f"{REPO}/docs/results/oneshot6x4/labelsets.csv") == LABEL_MD5, "labelsets.csv is not the frozen file: stop and tell Claude"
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

same_images = hashlib.md5(numpy.load(meta["img_path"]).tobytes()).hexdigest() == IMAGE_MD5
print("images identical to those the label sets were chosen from:", same_images)
assert same_images, ("the images differ from those the label sets were chosen from: restart the session (this rebuilds the cache); "
                     "if it stops here again, send the log to Claude and train nothing")

# 5) training + scoring (no score is printed); the seeds are divided over the two GPUs.
shutil.rmtree(OUT, ignore_errors=True)
GROUPS = ["10", "11"] if SMOKE else ["10,11,12,13,14,15", "16,17,18,19,20,21"]
size = ["--epochs", "2", "--max_samples_per_epoch", "512", "--lr_decay", "1"] if SMOKE else []
jobs = [(f"[g{g}] ", [sys.executable, SCRIPT, "train", "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT, "--seeds", k, *size],
         {"CUDA_VISIBLE_DEVICES": str(g % n_gpus)}) for g, k in enumerate(GROUPS)]
codes = parallel(jobs) if n_gpus > 1 else [c for j in jobs for c in parallel([j])]
if any(codes):
    raise RuntimeError(f"a worker failed (exit codes {codes}); send the log in the thread")

# 6) validity check only; the comparison is computed later from the zip, never here
sh_ok([sys.executable, SCRIPT, "check", "--out_root", OUT, "--seeds", ",".join(GROUPS), *size])

# 7) session info + small zip (scores and predictions; the weights stay in the notebook output)
from importlib.metadata import distributions
times = {os.path.basename(p)[:-5]: json.load(open(p))["train_seconds"] for p in sorted(glob.glob(f"{OUT}/per_image/*.json"))}
json.dump(dict(commit=commit, split_md5=SPLIT_MD5, label_md5=LABEL_MD5, same_images=same_images, env_now=now, env_diff_vs_v1={k: list(v) for k, v in diff.items()}, n_gpus=n_gpus,
               train_seconds=times, ckpt_md5={os.path.basename(p): md5(p) for p in sorted(glob.glob(f"{OUT}/ckpt/*.pth"))},
               packages={str(d.metadata["Name"]).lower(): d.version for d in distributions()},
               hours=round((time.time() - T0) / 3600, 2), smoke=SMOKE), open(f"{OUT}/session_info.json", "w"), indent=2)
name = "oneshot6x4_smoke_results" if SMOKE else "oneshot6x4_results"
shutil.rmtree(f"/tmp/{name}", ignore_errors=True)
shutil.copytree(OUT, f"/tmp/{name}", ignore=shutil.ignore_patterns("*.pth", "*.tmp"))
shutil.make_archive(f"/kaggle/working/{name}", "zip", f"/tmp/{name}")
shutil.rmtree(REPO, ignore_errors=True)
chk = json.load(open(f"{OUT}/stats/check.json"))
print("training seconds:", times)
print(f"\nsession {(time.time() - T0) / 3600:.2f} h | {chk['models_ok']} of {chk['models_expected']} models valid")
if SMOKE:
    print("SMOKE OK -> send the log in the thread, stop this session" if chk["all_valid"] else "SMOKE FAILED -> send the log in the thread")
else:
    print(f"DONE -> send {name}.zip" if chk["all_valid"] else f"NOT VALID -> send {name}.zip and the log, change nothing")
