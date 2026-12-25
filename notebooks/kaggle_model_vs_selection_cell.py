# ============================================================================
#  Paper 2: model or selection? (4 models x 2 label sources x 3 budgets x 12 seeds), new split.  ONE Kaggle cell, resumable
#  Part 1 = seeds 10-19 (240 models), part 2 = seeds 20-21 (48 models) after the new-split run ends: protocol, amendment 1
#  Protocol (frozen before any run): docs/results/model_vs_selection_protocol.md   Run steps: experiments/kaggle_benchmark/TWO_PAPERS.md
#  Settings: Accelerator = GPU T4 x2, Internet = On.
#  Inputs: 1) Carinthia-S dataset (carinthia_s_full.pkl). No older notebook output is needed.
#          2) the output of part 1 (folder mvs_out with 240 finished models); not needed for the smoke test
#  Output: /kaggle/working/mvs_out (keep for resume) + /kaggle/working/mvs_results.zip (send this)
# ============================================================================
import csv, glob, hashlib, json, os, shutil, subprocess, sys, threading, time
T0 = time.time()

CODE_COMMIT  = "cf5de4100c228fc7885fd9a2a8244068415f55e2"   # pinned: every session must use exactly this code
LABELS_COMMIT = "8983b318a513d65c092690c6cd3655c42569765e"  # labelsets.csv with seeds 10-21 (amendment 2)
N_GPUS       = 2                 # each GPU works through its own seeds
TRAIN_STOP_H = 11.3              # no training starts that would end after this (session hours); Kaggle kills at 12 h
SMOKE        = False             # True = short test (seeds 10-11, budget 24, 2 epochs); its numbers mean nothing. False = real run

SEEDS      = list(range(10, 22))
SPLIT_MD5  = "e495ef87716dc10bd45514a62381a887"     # frozen split file
REPO, CACHE = "/kaggle/working/repo", "/tmp/cache"
OUT = "/kaggle/working/mvs_smoke" if SMOKE else "/kaggle/working/mvs_out"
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


# 1) GPU + segmentation_models_pytorch (torch, torchvision and numpy stay as Kaggle ships them)
import torch, numpy, torchvision
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then restart the session"
n_vis = torch.cuda.device_count()
if N_GPUS > n_vis:
    print(f"only {n_vis} GPU visible -> N_GPUS = {n_vis}")
    N_GPUS = n_vis
print("GPU:", torch.cuda.get_device_name(0), "x", n_vis, "| torch", torch.__version__, "| N_GPUS used", N_GPUS)
from importlib.metadata import version      # what pip itself sees (torch.__version__ can carry an extra +cu label)
open("/tmp/pin.txt", "w").write("".join(f"{p}=={version(p)}\n" for p in ("torch", "torchvision", "numpy")))
sh_ok([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "segmentation-models-pytorch==0.5.0"])

# 2) code + frozen files
shutil.rmtree(REPO, ignore_errors=True)
sh_ok(["git", "init", "-q", REPO])
sh_ok(["git", "-C", REPO, "fetch", "-q", "--depth", "1",
       "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", CODE_COMMIT])
sh_ok(["git", "-C", REPO, "checkout", "-q", "FETCH_HEAD"])
B, SPLIT = f"{REPO}/experiments/kaggle_benchmark", f"{REPO}/docs/results/newsplit/split_g1.csv"
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
assert commit == CODE_COMMIT, f"wrong code commit {commit}"
for rd in {os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{TAG}/per_image", recursive=True)}:     # attached sessions
    cp = f"{rd}/code_commit.txt"
    prev = open(cp).read().strip() if os.path.exists(cp) else "unknown"
    assert prev == CODE_COMMIT, f"{rd} was made with other code ({prev}): stop and tell Claude in the thread"
assert md5(SPLIT) == SPLIT_MD5, "split_g1.csv is not the frozen file: stop and tell Claude in the thread"
sys.path[:0] = [B, f"{REPO}/src", f"{REPO}/baselines"]
import model_vs_selection as mv
LABELSETS = "/tmp/labelsets.csv"
if LABELS_COMMIT != CODE_COMMIT:
    sh_ok(["git", "-C", REPO, "fetch", "-q", "--depth", "1",
           "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", LABELS_COMMIT])
open(LABELSETS, "wb").write(subprocess.check_output(
    ["git", "-C", REPO, "show", f"{LABELS_COMMIT}:docs/results/model_vs_selection/labelsets.csv"]))
labels, frozen = mv.load_labelsets(LABELSETS), mv.load_labelsets(mv.LABELS)
assert all(labels.get(k) == v for k, v in frozen.items()), "a frozen label set (seeds 10-19) changed: stop and tell Claude in the thread"
READY = [k for k in SEEDS if all((s, k) in labels for s in mv.SOURCES)]      # amendment 1: seeds 10-19 may be trained before 20-21 exist
assert set(range(10, 20)) <= set(READY), "label sets of seeds 10-19 are incomplete: stop and tell Claude in the thread"
print("code commit", commit, "| frozen split OK | label sets ready for seeds", READY)

# 3) environment vs V1 (a newer Kaggle image is a disclosed deviation, not a stop)
import sklearn, scipy
v1 = json.load(open(f"{REPO}/docs/results/kaggle_benchmark_v1/env_versions.json"))
now = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
           sklearn=sklearn.__version__, scipy=scipy.__version__, python=sys.version.split()[0])
diff = {k: (v1.get(k), v) for k, v in now.items() if v1.get(k) != v}
print("env differs from V1:" if diff else "env identical to V1 for", diff or list(now))

from importlib.metadata import distributions
packages = {str(d.metadata["Name"]).lower(): d.version for d in distributions()}      # full list, saved with every session
for prev in sorted(glob.glob(f"/kaggle/input/**/{TAG}/session_info_*.json", recursive=True)):
    old = json.load(open(prev)).get("packages", {})
    print("packages that differ from", os.path.basename(prev) + ":", {k: (old.get(k), packages.get(k)) for k in
          ("torch", "torchvision", "numpy", "segmentation-models-pytorch", "timm", "scipy") if old and old.get(k) != packages.get(k)} or "none")
now["segmentation_models_pytorch"] = __import__("segmentation_models_pytorch").__version__
assert now["segmentation_models_pytorch"] == "0.5.0", "wrong segmentation_models_pytorch version: restart the session"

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

# 5) resume from a previous version of THIS notebook: finished models only. The three files of a model always come from the same
#    folder and must pass the checks of model_vs_selection_stats.py (checksums, test ids, label ids, model settings); a model that
#    fails is trained again (scores play no part)
TEST_IDS, EPOCHS = sorted(int(r["id"]) for r in rows if r["split"] == "test"), 2 if SMOKE else 24


def files_of(root, name):
    return [f"{root}/per_image/{name}.csv", f"{root}/preds/{name}.npz", f"{root}/per_image/{name}.json"]      # json last


def intact(root, name):
    c, z, j = files_of(root, name)
    try:
        J = json.load(open(j))
        with numpy.load(z) as Z:
            ok = (mv.pack_md5(Z["packed"]) == J["pred_md5"] and Z["ids"].tolist() == TEST_IDS
                  and tuple(Z["shape"]) == (len(TEST_IDS), *Y.shape[1:]))
        cell = next(k for k in mv.CELLS if mv.key(k, J["source"], J["seed"], J["budget"]) == name)      # settings must fit the file name
        ok = ok and (J["arch"], J["dice_weight"], J["epochs"]) == (*mv.CELLS[cell], EPOCHS)
        ids = mv.label_ids(labels, J["source"], J["seed"], J["budget"])
        return ok and md5(c) == J["csv_md5"] and [J["train_ids"], J["val_ids"]] == [list(v) for v in ids]
    except Exception as e:                     # missing or damaged file
        print(f"   {name} in {root}: {type(e).__name__}: {e}")
        return False


for sub in ("per_image", "preds"):
    os.makedirs(f"{OUT}/{sub}", exist_ok=True)
rejected = set()
for j in sorted(glob.glob(f"/kaggle/input/**/{TAG}/per_image/*.json", recursive=True)):
    root, name = os.path.dirname(os.path.dirname(j)), os.path.basename(j)[:-5]
    if os.path.exists(f"{OUT}/per_image/{name}.json"):
        continue
    if intact(root, name):
        for src, dst in zip(files_of(root, name), files_of(OUT, name)):
            shutil.copy(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
        rejected.discard(name)
    else:
        rejected.add(name)
if rejected:
    print(f"!! {len(rejected)} carried-over models are damaged or used other label ids or settings; they will be trained again: {sorted(rejected)}")
open(f"{OUT}/code_commit.txt", "w").write(CODE_COMMIT)          # written before training, checked on resume
n_models = lambda: len(glob.glob(f"{OUT}/per_image/*.json"))
print("finished models carried over:", n_models())
part1 = [mv.key(c, s, k, b) for k in range(10, 20) for b in mv.BUDGETS for s in mv.SOURCES for c in mv.CELLS]        # 240 names
lost = [m for m in part1 if not os.path.exists(f"{OUT}/per_image/{m}.json")]
assert SMOKE or not lost, (f"{len(lost)} of the {len(part1)} part 1 models are missing (first: {lost[:3]}): '+ Add Input' -> Notebooks -> Your Work -> "
                           "the notebook with the output of part 1, then run again. Nothing was trained")

# 6) ImageNet weights: downloaded once here (sha256 checked by torchvision), so both workers find them on disk
from torchvision.models import ResNet18_Weights
ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)

# 7) training + scoring, each GPU its own seeds
seeds = SEEDS[:2] if SMOKE else READY
extra = ["--budgets", "24", "--epochs", "2", "--lr_decay", "1"] if SMOKE else []
codes = parallel([(f"[g{g}] ", [sys.executable, f"{B}/model_vs_selection.py", "--data", pk[0], "--cache_dir", CACHE, "--out_root", OUT,
                   "--labelsets", LABELSETS, "--seeds", ",".join(map(str, seeds[g::N_GPUS])), "--deadline", str(T0 + TRAIN_STOP_H * 3600), *extra],
                  {"CUDA_VISIBLE_DEVICES": str(g)}) for g in range(N_GPUS) if seeds[g::N_GPUS]])
if any(codes):
    raise RuntimeError(f"a worker failed (exit codes {codes}); see the log above")

# 8) pre-registered analysis: prints NO comparison before all 288 models are complete and valid.
#    Smoke test, or seeds 20-21 still missing: the same validity check on the models of these seeds only, never an analysis
subset = [] if seeds == SEEDS else ["--seeds", ",".join(map(str, seeds)), *(["--budgets", "24", "--epochs", "2"] if SMOKE else [])]
sh_ok([sys.executable, f"{B}/model_vs_selection_stats.py", "--out_root", OUT, "--labelsets", LABELSETS, *subset])

# numerical check, report only: a NaN/inf loss would otherwise look like an "all background" model. Nothing is dropped or retrained
bad_loss = {}
for p in sorted(glob.glob(f"{OUT}/per_image/*.json")):
    curve = numpy.array(json.load(open(p))["loss_curve"], float)              # epochs x (train, val)
    if not numpy.isfinite(curve).all():
        bad_loss[os.path.basename(p)[:-5]] = "final model" if not numpy.isfinite(curve[-1]).all() else "earlier epoch only"
print(f"!! NaN/inf loss in {len(bad_loss)} models, tell Claude in the thread: {bad_loss}" if bad_loss
      else f"loss finite in every epoch of all {n_models()} models")

# 9) session info + small zip (without the prediction files) -> download and send
du = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk("/kaggle/working") for f in fs) / 1e9
json.dump(dict(commit=commit, split_md5=SPLIT_MD5, labelsets_md5=md5(LABELSETS), labels_commit=LABELS_COMMIT, seeds=seeds, env_now=now,
               env_diff_vs_v1={k: list(v) for k, v in diff.items()}, n_gpus=N_GPUS, models=n_models(),
               packages=packages, nonfinite_loss=bad_loss, rejected_on_resume=sorted(rejected),
               hours=round((time.time() - T0) / 3600, 2), output_gb=round(du, 2), smoke=SMOKE),
          open(f"{OUT}/session_info_{int(T0)}.json", "w"), indent=2)
small = f"{OUT}_results"
shutil.rmtree(small, ignore_errors=True)
shutil.copytree(OUT, small, ignore=shutil.ignore_patterns("*.npz", "*.tmp"))
shutil.make_archive(small, "zip", small)
shutil.move(f"{small}.zip", "/kaggle/working/mvs_smoke_results.zip" if SMOKE else "/kaggle/working/mvs_results.zip")
shutil.rmtree(small)
chk = json.load(open(f"{OUT}/stats/check.json"))
times = [json.load(open(p))["train_seconds"] for p in glob.glob(f"{OUT}/per_image/*.json")]
print(f"\nsession {(time.time() - T0) / 3600:.2f} h | {n_models()} models | mean training {sum(times) / max(len(times), 1):.0f} s | {du:.1f} GB")
shutil.rmtree(REPO, ignore_errors=True)
if SMOKE:
    print("SMOKE OK -> send the log in the thread" if chk["subset_valid"] and chk["models_ok"] == 16 else "SMOKE FAILED -> send the log in the thread")
elif chk["complete_and_valid"]:
    print("DONE -> send mvs_results.zip")
elif chk["subset_valid"]:
    print(f"PART 1 DONE ({chk['models_ok']} models, seeds {seeds}) -> send mvs_results.zip and do NOT run again; "
          "the notebook with seeds 20-21 comes in the thread. Keep this notebook's output")
else:
    print("PAUSED -> send mvs_results.zip, attach this notebook's own output, Save & Run All again")
