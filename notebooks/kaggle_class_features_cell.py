# ============================================================================
#  Per-class analysis Q5: t-SNE, silhouette and kNN class agreement of SMILE's ResNet18 features
#  ONE Kaggle cell, Accelerator = None, Internet = On (for git clone). Estimated a few minutes on CPU (not measured there).
#  Input ('+ Add Input'): the V1 benchmark notebook output (has bench_out/features/resnet18_imagenet.npy)
#  Output: /kaggle/working/class_features_results.zip -> download it and upload it in the thread.
# ============================================================================
import glob, os, shutil, subprocess, sys
REPO, OUT = "/kaggle/working/repo", "/kaggle/working/class_features"
S = f"{REPO}/experiments/kaggle_benchmark/class_analysis.py"
for branch in ("main", "claude/project-thread-dx2jin"):          # the branch is only needed until its PR is merged
    shutil.rmtree(REPO, ignore_errors=True)
    r = subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", branch,
                        "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])
    if r.returncode == 0 and os.path.exists(S):
        break
assert os.path.exists(S), "class_analysis.py not found on main or on the PR branch"
ft = glob.glob("/kaggle/input/**/bench_out/features/resnet18_imagenet.npy", recursive=True)
assert ft, "V1 features not found: '+ Add Input' -> Notebooks -> Your Work -> the V1 benchmark notebook"
subprocess.run([sys.executable, S, "features", "--features", ft[0], "--out_dir", OUT], check=True)
shutil.make_archive("/kaggle/working/class_features_results", "zip", OUT)
shutil.rmtree(REPO, ignore_errors=True)
print("DONE -> /kaggle/working/class_features_results.zip")
