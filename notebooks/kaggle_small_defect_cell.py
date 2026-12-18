# ============================================================================
#  Small-defect check (<= 300 px vs > 300 px), all 10 seeds, ign|50 -- ONE Kaggle cell, resumable, CPU or GPU
#  Protocol (fixed before running): docs/results/small_defect_protocol.md
#  Settings: Internet = On. Accelerator: None (CPU, no GPU quota) OR GPU T4 x2 (faster, exact check)
#  Inputs (all three required):
#    1. your Carinthia-S dataset (carinthia_s_full.pkl)
#    2. the OUTPUT of the V1 benchmark notebook (notebook1842433cbf)      -> bench_out/runs/*/unet_round*.pth (seeds 0-4)
#    3. the OUTPUT of the 10-seed notebook (kaggle_ten_seed, Version 1)    -> bench10_out/runs/*/unet_round*.pth (seeds 5-9)
#  (only from session 2 on) 4. the OUTPUT of the previous version of THIS notebook (resume)
#  Output: /kaggle/working/small_defect_results.zip -> download and upload in the thread
#  Time (estimate): CPU ~3.5-6 h for 220 checkpoints (measured 0.106 s/image for the AtomAI U-Net on 4 CPU threads,
#  not on Kaggle); GPU T4 well under 1.5 h.
# ============================================================================
import glob, os, shutil, subprocess, sys, time
T0 = time.time()
BRANCH = "main"                            # use the PR branch name here if the PR is not merged yet
REPO, OUT = "/kaggle/working/repo", "/kaggle/working/small_defect"

def sh(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed ({p.returncode}): {' '.join(args)}")

import torch, numpy, torchvision
GPU = torch.cuda.is_available()
print("device:", torch.cuda.get_device_name(0) if GPU else f"CPU ({os.cpu_count()} cores)", "| torch", torch.__version__)
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai"])
open("/tmp/pin.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}\n")
sh([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])
import atomai  # noqa: F401

shutil.rmtree(REPO, ignore_errors=True)
sh(["git", "clone", "-q", "-b", BRANCH, "--depth", "1",
    "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])

pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "dataset not attached: + Add Input -> Your Datasets"
has_ck = lambda r: bool(glob.glob(f"{r}/*_rs*/unet_round*.pth"))
v1 = [r for r in glob.glob("/kaggle/input/**/bench_out/runs", recursive=True) if has_ck(r)]
v10 = [r for r in glob.glob("/kaggle/input/**/bench10_out/runs", recursive=True) if has_ck(r)]
assert v1, "V1 benchmark notebook output (bench_out/runs with .pth) not attached: + Add Input -> Notebooks -> Your Work"
assert v10, "10-seed notebook output (bench10_out/runs with .pth) not attached: + Add Input -> Notebooks -> Your Work"
print("data:", pk[0], "\nV1 runs:", v1[0], "\n10-seed runs:", v10[0])

# resume: per-model CSVs from a previous version of this notebook
for f in glob.glob("/kaggle/input/**/small_defect/per_image/*.csv", recursive=True):
    os.makedirs(f"{OUT}/per_image", exist_ok=True)
    if not os.path.exists(f"{OUT}/per_image/{os.path.basename(f)}"):
        shutil.copy(f, f"{OUT}/per_image/")

R = f"{REPO}/docs/results"
args = [sys.executable, f"{REPO}/experiments/kaggle_benchmark/small_defect_eval.py", "--runs", v1[0], v10[0],
        "--data", pk[0], "--cache_dir", "/tmp/cache", "--mask_stats", f"{R}/empty_mask_check/mask_stats.csv",
        "--edge_long", f"{R}/edge_eval/edge_eval_long.csv", f"{R}/ten_seed/edge_eval/edge_eval_long.csv",
        "--out_dir", OUT, "--stop_at", str(T0 + 11.4 * 3600)]
args += [] if GPU else ["--cpu", "--threads", str(os.cpu_count()), "--check_tol", "5e-3"]
sh(args)

shutil.make_archive("/kaggle/working/small_defect_results", "zip", OUT)
shutil.rmtree(REPO, ignore_errors=True)
done = os.path.exists(f"{OUT}/small_defect_summary.md")
print(f"\n{(time.time() - T0) / 3600:.2f} h |", "DONE -> download /kaggle/working/small_defect_results.zip" if done
      else "PAUSED -> Save & Run All again with this notebook's output attached")
