# ============================================================================
#  Per-class analysis, data part (ONE Kaggle cell, Accelerator = None, Internet = On)
#  1) verify   : is pkl index i really the i-th filename in ascending order? (pixel-level, against the original files)
#  2) features : t-SNE, silhouette and kNN class agreement of SMILE's ResNet18 features
#  Inputs ('+ Add Input'):
#    - your private Carinthia-S dataset (carinthia_s_full.pkl)
#    - the V1 benchmark notebook output (has bench_out/features/resnet18_imagenet.npy)
#    - optional: a dataset with the original images/ and masks/ folders. If absent, they are downloaded from Zenodo.
#  Output: /kaggle/working/class_check_results.zip -> download it and upload it in the thread.
# ============================================================================
import glob, json, os, shutil, subprocess, sys, urllib.request, zipfile
REPO, OUT, ORIG = "/kaggle/working/repo", "/kaggle/working/class_check", "/tmp/orig"
S = f"{REPO}/experiments/kaggle_benchmark/class_analysis.py"
for branch in ("main", "claude/project-thread-dx2jin"):          # the branch is only needed until its PR is merged
    shutil.rmtree(REPO, ignore_errors=True)
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", branch,
                        "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])
    if r.returncode == 0 and os.path.exists(S):
        break
assert os.path.exists(S), "class_analysis.py not found on main or on the PR branch"
pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
ft = glob.glob("/kaggle/input/**/bench_out/features/resnet18_imagenet.npy", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Your Datasets -> your Carinthia dataset"
assert ft, "V1 features not found: '+ Add Input' -> Notebooks -> Your Work -> the V1 benchmark notebook"

# ---- original files: an attached copy, else Zenodo record 16895427 (Carinthia-S, CC-BY)
FIRST = "0869d6657d134ecf89bb7b41cd6d75f6"                       # any filename from the label CSV
hit = glob.glob(f"/kaggle/input/**/images/{FIRST}.jpg", recursive=True)
if hit:
    orig = os.path.dirname(os.path.dirname(hit[0]))
else:
    orig = ORIG
    os.makedirs(ORIG, exist_ok=True)
    with urllib.request.urlopen("https://zenodo.org/api/records/16895427", timeout=60) as r:
        files = json.load(r)["files"]
    print("Zenodo files:", [(f["key"], f"{f['size'] / 1e6:.0f} MB") for f in files])
    for f in files:
        if f["key"].lower().endswith(".zip"):
            p = os.path.join("/tmp", os.path.basename(f["key"]))
            urllib.request.urlretrieve(f["links"]["self"], p)
            with zipfile.ZipFile(p) as z:
                z.extractall(ORIG)
            os.remove(p)
    assert glob.glob(f"{ORIG}/**/images/{FIRST}.jpg", recursive=True), "images/ folder not found in the Zenodo files"

subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, '{REPO}/src'); import smile_core; "
                f"print(smile_core.build_cache({pk[0]!r}, '/tmp/cache'))"], check=True)
subprocess.run([sys.executable, S, "verify", "--orig", orig, "--cache_dir", "/tmp/cache", "--out_dir", OUT], check=True)
subprocess.run([sys.executable, S, "features", "--features", ft[0], "--out_dir", OUT], check=True)
shutil.make_archive("/kaggle/working/class_check_results", "zip", OUT)
shutil.rmtree(REPO, ignore_errors=True)
print("DONE -> /kaggle/working/class_check_results.zip")
