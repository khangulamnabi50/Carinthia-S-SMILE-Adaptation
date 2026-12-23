# ============================================================================
#  Paper 1: size-aware image selection (3 new arms x 12 seeds), new split.  ONE Kaggle cell, resumable, 2 sessions expected
#  Protocol (frozen before any run): docs/results/sizeaware_protocol.md     Run steps: experiments/kaggle_benchmark/TWO_PAPERS.md
#  Settings: Accelerator = GPU T4 x2, Internet = On.
#  Inputs: 1) Carinthia-S dataset (carinthia_s_full.pkl)
#          2) the FINISHED output of the new-split notebook (folder newsplit_out; not needed for the smoke test)
#          3) from session 2 on: the output of the previous version of THIS notebook (resume)
#  Output: /kaggle/working/sizeaware_out (checkpoints, keep for resume) + /kaggle/working/sizeaware_results.zip (send this)
# ============================================================================
import csv, glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()

CODE_COMMIT  = "cf5de4100c228fc7885fd9a2a8244068415f55e2"   # pinned: every session must use exactly this code
N_GPUS       = 2                 # each GPU works through its own seeds, arm by arm
TRAIN_STOP_H = 10.2              # no training starts that would end after this (session hours)
SCORE_STOP_H = 11.6              # no checkpoint scoring starts after this; Kaggle kills the session at 12 h
SMOKE        = False             # True = short test (seeds 10-11, 2 budgets, 2 epochs); its numbers mean nothing

SEEDS      = list(range(10, 22))
ARMS       = ["sizesmile", "sizequota", "entropy"]
BUDGETS    = "4,8,12,16,20,24,30,40,50,75,100"
SPLIT_MD5  = "e495ef87716dc10bd45514a62381a887"     # frozen split file
PROXY_MD5  = "8b38cba6288e80d92ce4dff91f708987"     # frozen size estimates
NEWSPLIT_COMMIT = "99c3fa63ba7604a357fc7a19b4812a58c4ac3541"     # code of the SMILE / Random runs that are reused
REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/sizeaware_smoke" if SMOKE else "/kaggle/working/sizeaware_out"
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
    codes = [None] * len(jobs)
    def go(i, j):
        codes[i] = sh(j[1], j[0], j[2])
    th = [threading.Thread(target=go, args=(i, j)) for i, j in enumerate(jobs)]
    [t.start() for t in th]; [t.join() for t in th]
    return codes


# 1) GPU + AtomAI (identical install to the V1 / v2 cells)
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

# 2) code + frozen files
shutil.rmtree(REPO, ignore_errors=True)
sh_ok(["git", "init", "-q", REPO])
sh_ok(["git", "-C", REPO, "fetch", "-q", "--depth", "1",
       "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", CODE_COMMIT])
sh_ok(["git", "-C", REPO, "checkout", "-q", "FETCH_HEAD"])
B, SPLIT = f"{REPO}/experiments/kaggle_benchmark", f"{REPO}/docs/results/newsplit/split_g1.csv"
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
assert commit == CODE_COMMIT, f"wrong code commit {commit}"
for rd in {os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{TAG}/runs", recursive=True)}:     # attached sessions
    cp = f"{rd}/code_commit.txt"
    prev = open(cp).read().strip() if os.path.exists(cp) else "unknown"
    assert prev == CODE_COMMIT, f"{rd} was made with other code ({prev}): stop and tell Claude in the thread"
PROXY = f"{REPO}/docs/results/sizeaware/size_proxy.csv"
assert md5(SPLIT) == SPLIT_MD5 and md5(PROXY) == PROXY_MD5, "a frozen file differs: stop and tell Claude in the thread"
print("code commit", commit, "| frozen split + size estimates OK")

# 3) environment vs V1 (a newer Kaggle image is a disclosed deviation, not a stop)
import sklearn, scipy
v1 = json.load(open(f"{REPO}/docs/results/kaggle_benchmark_v1/env_versions.json"))
now = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
           sklearn=sklearn.__version__, scipy=scipy.__version__, atomai=atomai.__version__, python=sys.version.split()[0])
diff = {k: (v1.get(k), v) for k, v in now.items() if v1.get(k) != v}
print("env differs from V1:" if diff else "env identical to V1 for", diff or list(now))

# 4) data + check that this pkl is the one the split was made for (defect pixels of every image, full and cropped)
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
sys.path.insert(0, f"{REPO}/src")
import smile_core
meta = smile_core.build_cache(pk[0], CACHE)
Y = numpy.load(meta["msk_path"], mmap_mode="r")
rows = list(csv.DictReader(open(SPLIT, newline="")))
bad = [r["id"] for r, m in zip(rows, Y) if (int((m > 0).sum()), int((m[:, :254] > 0).sum())) != (int(r["gt_px"]), int(r["gt_px_crop"]))]
assert len(rows) == len(Y) and not bad, f"{len(bad)} masks differ from the split file (first ids {bad[:5]}): stop, tell Claude"
print(f"data OK: {len(Y)} masks match the split file | pool {sum(r['split'] == 'pool' for r in rows)} / "
      f"test {sum(r['split'] == 'test' for r in rows)}")

# 4b) the committed size estimates belong to these images (ids in the same order): compare on 300 images
sys.path.insert(0, B)
import sizeaware
from scipy.stats import spearmanr
X = numpy.load(meta["img_path"], mmap_mode="r")
prox = [int(r["px_k6"]) for r in csv.DictReader(open(PROXY, newline=""))]
ii = numpy.linspace(0, len(X) - 1, 300).astype(int)
rho = spearmanr([prox[i] for i in ii], [sizeaware.estimate_size(X[i])[0] for i in ii]).statistic
print(f"size estimates vs this pkl: Spearman {rho:.3f} on 300 images")
assert rho > 0.9, "the size file does not fit these images: stop and tell Claude in the thread"

# 4c) finished new-split run = SMILE and Random runs of the comparison
BASE = None
for d in sorted(glob.glob("/kaggle/input/**/newsplit_out", recursive=True)):
    cp, kp = f"{d}/code_commit.txt", f"{d}/stats/check.json"
    if os.path.exists(cp) and os.path.exists(kp) and open(cp).read().strip() == NEWSPLIT_COMMIT \
            and json.load(open(kp))["complete_and_valid"]:
        BASE = d
assert BASE or SMOKE, ("finished newsplit_out not found: finish the new-split notebook first (last line DONE), then "
                       "'+ Add Input' -> Notebooks -> Your Work -> that notebook")
print("SMILE / Random runs:", BASE or "not attached (smoke test)")

# 5) resume from a previous version of THIS notebook; features come from the new-split output when attached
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
    old = [(sub, f) for sub in ("features", "eval/per_image") for f in glob.glob(f"/kaggle/input/**/{TAG}/{sub}/*", recursive=True)]
    old += [("features", f) for f in glob.glob(f"{BASE}/features/resnet18_imagenet.*")] if BASE else []
    for sub, f in old:
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)
        if not os.path.exists(f"{OUT}/{sub}/{os.path.basename(f)}"):
            shutil.copy(f, f"{OUT}/{sub}/")
    print("fresh start" if not best else f"resumed {len(best)} runs")
os.makedirs(f"{OUT}/runs", exist_ok=True)
open(f"{OUT}/code_commit.txt", "w").write(CODE_COMMIT)          # written before training, checked on resume

# 6) features (frozen ImageNet ResNet18): copied, or computed once
common = ["--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT, "--split_csv", SPLIT, "--n_test", "1000", "--proxy_csv", PROXY]
sh_ok([sys.executable, f"{B}/bench.py", *common, "--strategies", "sizesmile", "--features_only"])
feat_md5 = md5(f"{OUT}/features/resnet18_imagenet.npy")
print("features md5", feat_md5)

# 7) training, arm by arm
smoke_args = ["--budgets", "4,8", "--epochs", "2", "--lr_decay", "1"] if SMOKE else ["--budgets", BUDGETS]
n_b = 2 if SMOKE else len(BUDGETS.split(","))
seeds = SEEDS[:2] if SMOKE else SEEDS
deadline = T0 + TRAIN_STOP_H * 3600


def n_done(s, k):
    hp = f"{OUT}/runs/{s}_rs{k}/history.json"
    return len(json.load(open(hp))) if os.path.exists(hp) else 0


for arm in ARMS:
    todo = [k for k in seeds if n_done(arm, k) < n_b]
    print(f"{arm}: seeds to train", todo or "none")
    codes = parallel([(f"[g{g}] ", [sys.executable, f"{B}/bench.py", *common, "--strategies", arm, "--seeds",
                       ",".join(map(str, todo[g::N_GPUS])), "--deadline", str(deadline), "--tag", f"_{arm}_g{g}", *smoke_args],
                      {"CUDA_VISIBLE_DEVICES": str(g)}) for g in range(N_GPUS) if todo[g::N_GPUS]])
    if any(codes):
        raise RuntimeError(f"a training worker failed (exit codes {codes}); see the log above")
    if any(n_done(arm, k) < n_b for k in seeds):
        break                                                   # time is up: later arms wait for the next session

# 8) scoring, one shard per GPU, then the pre-registered analysis (prints NO comparison before everything is complete)
codes = parallel([(f"[score g{g}] ", [sys.executable, f"{B}/v2_eval.py", "score", "--runs", f"{OUT}/runs", "--data", pk[0],
                   "--cache_dir", CACHE, "--out_dir", f"{OUT}/eval", "--shard", str(g), "--n_shards", str(N_GPUS),
                   "--stop_at", str(T0 + SCORE_STOP_H * 3600)], {"CUDA_VISIBLE_DEVICES": str(g)}) for g in range(N_GPUS)])
if any(codes):
    raise RuntimeError(f"scoring failed (exit codes {codes})")
base = BASE or "/tmp/no_newsplit"
sh_ok([sys.executable, f"{B}/sizeaware_stats.py", "--runs", f"{OUT}/runs", "--per_image", f"{OUT}/eval/per_image",
       "--base_runs", f"{base}/runs", "--base_per_image", f"{base}/eval/per_image", "--out_dir", f"{OUT}/stats"])

# 9) session info + small zip (no checkpoints / features / selection files) -> download + upload in the thread
du = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk("/kaggle/working") for f in fs) / 1e9
if du > 18:
    print("!! output close to the 20 GB limit: tell Claude in the thread before the next session")
json.dump(dict(commit=commit, split_md5=SPLIT_MD5, proxy_md5=PROXY_MD5, env_now=now, env_diff_vs_v1={k: list(v) for k, v in diff.items()},
               n_gpus=N_GPUS, features_md5=feat_md5, budgets_done={f"{s}_rs{k}": n_done(s, k) for s in ARMS for k in seeds},
               hours=round((time.time() - T0) / 3600, 2), output_gb=round(du, 2), smoke=SMOKE),
          open(f"{OUT}/session_info_{int(T0)}.json", "w"), indent=2)
small = f"{OUT}_results"
shutil.rmtree(small, ignore_errors=True)
shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("*.pth", "*.npy", "*.npz"))
shutil.make_archive(small, "zip", small)
shutil.move(f"{small}.zip", "/kaggle/working/sizeaware_smoke_results.zip" if SMOKE else "/kaggle/working/sizeaware_results.zip")
shutil.rmtree(small); shutil.rmtree(REPO, ignore_errors=True)
chk = json.load(open(f"{OUT}/stats/check.json"))
print(f"\nsession {(time.time() - T0) / 3600:.2f} h | {chk['new_models_ok']} of 396 new models trained and scored | {du:.1f} GB")
if SMOKE:
    ok = chk["new_models_ok"] == 12                              # trained, scored and valid, not only written
    print("SMOKE OK -> set SMOKE = False and Save & Run All" if ok else "SMOKE FAILED -> send the log in the thread")
else:
    print("DONE -> upload sizeaware_results.zip in the thread" if chk["complete_and_valid"]
          else "PAUSED -> upload sizeaware_results.zip, attach this notebook's own output, Save & Run All again")
