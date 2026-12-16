# ============================================================================
#  Edge-border fix: re-score the saved Version 1 checkpoints with columns 254-255 ignored (ONE Kaggle cell, no retraining)
#  Settings: Accelerator = GPU T4 x2, Internet = On.
#  Inputs: (1) your Carinthia-S dataset, (2) the OUTPUT of Version 1 of the benchmark notebook
#          (+ Add Input -> Notebooks -> Your Work -> the benchmark notebook). It must contain bench_out/runs/*/unet_round*.pth
#  Output: /kaggle/working/edge_eval_results.zip  -> download and upload it in the thread.
#  Expected time: roughly 20-40 min on a T4 for 110 checkpoints (estimate: 2 forward passes per checkpoint). Resumable.
# ============================================================================
import glob, os, shutil, subprocess, sys

def sh(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed ({p.returncode})")

import torch, numpy, torchvision
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2"
sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai"])
open("/tmp/pin.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}\n")
sh([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])

REPO = "/kaggle/working/repo"
shutil.rmtree(REPO, ignore_errors=True)
sh(["git", "clone", "-q", "--depth", "1", "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])

pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
runs = [r for r in glob.glob("/kaggle/input/**/bench_out/runs", recursive=True)
        if glob.glob(f"{r}/*_rs*/unet_round*.pth")]
assert pk, "dataset not attached: + Add Input -> Your Datasets"
assert runs, "Version 1 output (with checkpoints) not attached: + Add Input -> Notebooks -> Your Work -> benchmark notebook"
print("data:", pk[0], "\nruns:", runs[0])

OUT = "/kaggle/working/edge_eval"
sh([sys.executable, f"{REPO}/experiments/kaggle_benchmark/edge_eval.py", "--runs", runs[0], "--data", pk[0],
    "--cache_dir", "/tmp/cache", "--out_dir", OUT])
shutil.make_archive("/kaggle/working/edge_eval_results", "zip", OUT)
shutil.rmtree(REPO, ignore_errors=True)
print("\nDONE -> download /kaggle/working/edge_eval_results.zip")
