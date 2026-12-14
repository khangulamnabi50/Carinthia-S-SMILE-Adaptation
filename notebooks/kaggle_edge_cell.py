# ============================================================================
#  Edge check: is the last image column (x = 255) a data / annotation artefact?  (ONE Kaggle cell, CPU is enough)
#  Settings: Accelerator = None (CPU) is fine, Internet = On.
#  Inputs: (1) your Carinthia-S dataset, (2) OPTIONAL: the OUTPUT of Version 1 of the benchmark notebook
#          (+ Add Input -> Notebooks -> Your Work -> the benchmark notebook) for the SMILE-vs-Random labelled-set table.
#  Output: /kaggle/working/edge_results.zip  -> download and upload it in the thread.
#  Expected time: a few minutes (estimate).
# ============================================================================
import glob, os, shutil, subprocess, sys

def sh(args):
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"})
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"failed ({p.returncode})")

REPO = "/kaggle/working/repo"
shutil.rmtree(REPO, ignore_errors=True)
sh(["git", "clone", "-q", "--depth", "1", "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])

pk = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)
assert pk, "dataset not attached: + Add Input -> Your Datasets"
runs = [r for r in glob.glob("/kaggle/input/**/bench_out/runs", recursive=True) if glob.glob(f"{r}/*_rs*/state.json")]
print("data:", pk[0], "\nruns:", runs[0] if runs else "(not attached: labelled-set table skipped)")

OUT = "/kaggle/working/edge"
cmd = [sys.executable, f"{REPO}/experiments/kaggle_benchmark/edge_check.py", "--data", pk[0],
       "--cache_dir", "/tmp/cache", "--out_dir", OUT]
if runs:
    cmd += ["--runs", runs[0]]
sh(cmd)
shutil.make_archive("/kaggle/working/edge_results", "zip", OUT)
shutil.rmtree(REPO, ignore_errors=True)
print("\nDONE -> download /kaggle/working/edge_results.zip")
