# ============================================================================
#  Failure-case figure for the full-supervision U-Net (ONE Kaggle cell, GPU or CPU)
#  Inputs: (1) your Carinthia-S dataset, (2) OUTPUT of the full-supervision notebook (+ Add Input -> Notebooks
#          -> Your Work). It must contain fullsup_out/runs/fullsup_<arm>_rs<seed>/unet_round00.pth + per_image_primary.csv
#  Output: /kaggle/working/failure_cases_<arm>.png (+ .csv with the numbers shown)
#  Scoring = primary variant ign|50: prediction + GT cropped to cols 0..253, then min-area A = 50 on the prediction.
# ============================================================================
import glob, os, shutil, subprocess, sys
import numpy as np, pandas as pd

ARM, SEED_SHOWN, K = "v1proto", 0, 5         # arm to audit, which seed's prediction to draw, how many images
EXCLUDE_EMPTY_GT = True                       # empty-GT images have F1 = 1 after the border fix; nothing to show
REPO = "/kaggle/working/repo"

def sh(a):
    subprocess.run(a, check=True)

if not os.path.exists(REPO):
    sh(["git", "clone", "-q", "--depth", "1", "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", REPO])
try:
    import atomai  # noqa: F401
except ImportError:                           # same install as the training cell (keeps Kaggle's torch)
    import torch, torchvision
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai"])
    open("/tmp/pin.txt", "w").write(f"torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={np.__version__}\n")
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])
for p in ("src", "baselines", "experiments/kaggle_benchmark"):
    sys.path.insert(0, f"{REPO}/{p}")
import json, torch, matplotlib.pyplot as plt
from dataclasses import fields
import al_pipeline as alp, smile_core as sc
from edge_eval import crop, KEEP_W
from postproc_eval import remove_small

PKL = glob.glob("/kaggle/input/**/carinthia_s_full.pkl", recursive=True)[0]
RUNS = [r for r in glob.glob("/kaggle/input/**/fullsup_out/runs", recursive=True)
        if glob.glob(f"{r}/fullsup_{ARM}_rs*/unet_round00.pth")][0]
meta = sc.build_cache(PKL, "/tmp/cache")      # same uint8 cache + keys ("images"/"masks") as training
X, Y = np.load(meta["img_path"], mmap_mode="r"), np.load(meta["msk_path"], mmap_mode="r")

# 1) rank test images by F1 averaged over the seeds of this arm (ids in the CSV are ABSOLUTE indices 0..4590)
per = pd.concat([pd.read_csv(f).assign(seed=f.split("_rs")[1].split("/")[0])
                 for f in sorted(glob.glob(f"{RUNS}/fullsup_{ARM}_rs*/per_image_primary.csv"))])
agg = per.groupby("id").agg(f1=("defect_f1", "mean"), f1_sd=("defect_f1", "std"), gt_px=("gt_px", "first"),
                            fp=("fp", "mean"), fn=("fn", "mean"), n_seeds=("seed", "nunique")).reset_index()
if EXCLUDE_EMPTY_GT:
    agg = agg[agg.gt_px > 0]
worst = agg.sort_values("f1").head(K).reset_index(drop=True)
print(worst.round(3).to_string())

if ARM == "clean":
    raise SystemExit("clean arm needs the mirrored input (edge_eval.clean_input) before predict; not done here")

# 2) prediction of one seed's checkpoint, scored exactly like ign|50
rd = f"{RUNS}/fullsup_{ARM}_rs{SEED_SHOWN}"
cfg_d = json.load(open(f"{rd}/config.json")); names = {f.name for f in fields(alp.Config)}
cfg = alp.Config(**{k: (tuple(v) if k == "lr_decay_epochs" else v) for k, v in cfg_d.items() if k in names})
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = alp.build_unet(cfg); model.load_state_dict(torch.load(f"{rd}/unet_round00.pth", map_location="cpu"))
model.eval().to(dev)
ids = worst.id.to_numpy()
with torch.no_grad():
    x = torch.from_numpy(np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids]))[:, None].to(dev)
    xp, (h, w) = alp.pad16(x)
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):   # same as training eval
        logits = model(xp)
    pred = (torch.sigmoid(logits.float())[:, 0, :h, :w] > 0.5).cpu().numpy()

# 3) figure: image | GT | error map (TP green, FP red, FN blue); grey band = ignored cols 254-255
fig, ax = plt.subplots(K, 3, figsize=(10, 3.3 * K), dpi=150, squeeze=False)
rows = []
for r, i in enumerate(ids):
    img = np.asarray(X[i], np.float32) / 255.0                # uint8 cache -> [0, 1]; fixed vmin/vmax below
    g = crop(np.asarray(Y[i]) > 0); p = remove_small(crop(pred[r]), 50)
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    f1 = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    ref = per[(per.id == i) & (per.seed == str(SEED_SHOWN))]
    # Training scored on a T4 with fp16 autocast; CPU (fp32) or another GPU flips a few border-line pixels.
    # Small gaps are numerics and are printed; a large gap means a wrong checkpoint/arm and stops the cell.
    assert len(ref) == 1, f"id {i}: no row for seed {SEED_SHOWN} in per_image_primary.csv"
    gap = abs(ref.defect_f1.iloc[0] - f1)
    if gap > 1e-6:
        print(f"id {i}: redrawn F1 {f1:.4f} vs CSV {ref.defect_f1.iloc[0]:.4f} (diff {gap:.4f}, {dev.type} numerics)")
    assert gap < 0.05, f"id {i}: F1 differs by {gap:.3f} from the CSV -> wrong checkpoint/arm?"
    rows.append(dict(id=int(i), gt_px_ign=int(g.sum()), seed_shown=SEED_SHOWN, tp=tp, fp=fp, fn=fn, f1_seed_shown=round(f1, 4),
                     f1_mean_seeds=round(worst.f1[r], 4), f1_sd_seeds=round(worst.f1_sd[r], 4)))
    err = np.stack([img[:, :KEEP_W]] * 3, -1) * 0.6
    err[p & g] = (0.1, 0.8, 0.1); err[p & ~g] = (0.9, 0.1, 0.1); err[~p & g] = (0.2, 0.4, 1.0)
    ax[r, 0].imshow(img, cmap="gray", vmin=0, vmax=1); ax[r, 0].axvspan(253.5, 255.5, color="0.5", alpha=0.6)
    ax[r, 0].set_title(f"id {i}", fontsize=8)
    ax[r, 1].imshow(g, cmap="gray", vmin=0, vmax=1); ax[r, 1].set_title(f"GT, cols 0-253: {int(g.sum())} px", fontsize=8)
    ax[r, 2].imshow(err); ax[r, 2].set_title(
        f"{ARM} rs{SEED_SHOWN}: F1 {f1:.2f} (TP {tp}, FP {fp}, FN {fn})\n"
        f"mean over {int(worst.n_seeds[r])} seeds: F1 {worst.f1[r]:.2f} ± {worst.f1_sd[r]:.2f}", fontsize=8)
    for a in ax[r]:
        a.axis("off")
fig.suptitle("Lowest per-image F1, full supervision (ign|50). Green TP, red FP, blue FN; grey = ignored border",
             fontsize=9, y=1.0)
plt.tight_layout(rect=(0, 0, 1, 0.985))            # keep the suptitle clear of the first row's titles
out = f"/kaggle/working/failure_cases_{ARM}"
plt.savefig(out + ".png", dpi=300, bbox_inches="tight"); pd.DataFrame(rows).to_csv(out + ".csv", index=False)
shutil.rmtree(REPO, ignore_errors=True)
print(pd.DataFrame(rows).to_string()); print("saved", out + ".png")
