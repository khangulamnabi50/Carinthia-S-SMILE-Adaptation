# ============================================================================
#  Paper 1, Figure 4: predictions of the FINISHED models with 24 labels (iterative SMILE-style and Random, seeds 10-21)
#  NO TRAINING. The saved weights of the new-split run are loaded and applied to the 1,000 test images.
#  ONE Kaggle cell, about 10 minutes (estimate). Settings: Accelerator = GPU T4 x2, Internet = On.
#  Inputs: 1) the Carinthia-S dataset (carinthia_s_full.pkl)
#          2) the output of the finished new-split notebook (folder newsplit_out with the unet_round05.pth files)
#             the session-2 output has all 24 models; the session-1 output has 20 (seeds 10-19), which is also accepted
#  Output: /kaggle/working/fig4_predictions.zip (send this) + fig4_preview.png
#  Checks: every weight file must have the md5 of the finished run; the scores computed again here must equal the published ones
# ============================================================================
import csv, glob, hashlib, json, os, shutil, subprocess, sys, time
T0 = time.time()

CODE_COMMIT = "e404d74c59b6108848bf6a0c55ad2db047107fb0"    # pinned: the code that made the other columns of Figure 4
SPLIT_MD5   = "e495ef87716dc10bd45514a62381a887"            # frozen split file
INPUT, WORK = "/kaggle/input", "/kaggle/working"
REPO, CACHE, OUT = "/tmp/repo", "/tmp/cache", "/tmp/fig4_predictions"

# model, md5 of its weights (stats/ckpt_manifest.json of the finished run), md5 of its published per-image score file
MODELS = [line.split() for line in """
smile_rs10 705f44e5387165b4a804a811d4fec5cd 3a3bc6a869817d77f152ab4685c5b131
smile_rs11 b57a2366800041e21556689513380c00 0b8d779533446897bfb7bc4d4db7dad1
smile_rs12 47b09d6c2666c31621299d7502f336d3 eb2bb50c4dc067483c3656edac689d8a
smile_rs13 d955b42f605f9d92f0a4a433d8f01059 1b56e775377d73f2009eb5f3ec3402ec
smile_rs14 032746f16060b4e733d73fb9cfafdf73 1d06e1c2dc39cec976228a187d77afd2
smile_rs15 9a8302c7354f2fdd0a54433cb1e966e0 b10bf219955cb0bb0d70a9ae00b962db
smile_rs16 a936624d4082b22777eee1aa97701bc6 f9ba919933cf0304730f61f20b7758ef
smile_rs17 2964e92126a3b205bb9012796ae72ab9 c86c7475b9d3ce53361b3c3a9560eba7
smile_rs18 6340a9afbcbe8d471fd6fecd72fddac2 d39bcfb1b2a3e3e8106f075d899d2208
smile_rs19 954d11034bc0bdceec3a6fe058b50371 486770b8ea405f2980ec7bacd8cd96f1
smile_rs20 8c3361b6895b4bea7ebc0e156c8b8ace 667ff22e2867619a62d3c364005c9d59
smile_rs21 1216f58f66e0ef115fcb30d344ff1449 9d1d1bba94158b4bf244d6ba4ec75c35
random_rs10 4380661a3a84009252157e3df1678394 afbe40c22bf8edba6709cbf1408791c4
random_rs11 76aa9dc8498775db7a6237517bf3242a a2aaf6c1a2778f95da15b55cf4392d62
random_rs12 44e38cf5689b060849d73f97a3593624 2a8aa7060d45342fe194e4459fe505e2
random_rs13 f0a7ed34cabac2d3b134fb5a0e610600 ca832a7ea191ba47a0a4c635dc1bebd7
random_rs14 0e4f08506a65e1aeec4f3f838349c0c5 ea29de6637df316d26152082f7d510ec
random_rs15 a7543164a5d1814c3c967d0b0aff7a5d feed35884438af7f5619067c249b2188
random_rs16 8a816b02658807ae18065c7bc1e58b28 958a4337b58dfdbb269c66d4ea60a6cc
random_rs17 dc56c69698ff2573b4456301772137ac 270594238ca2a8ca215dc05597320219
random_rs18 c4ca66668d7060b73fb1ab1baab5c4b1 486d9aba6afefa0106ae3306786be506
random_rs19 6770f876de171c5a5c9aacceb9023a8c 79b8c03fa71ae88c67f3f29bb4e49c0b
random_rs20 b4174c6346c865a8df80fa4ab21c2bee 9248925b562969c40b4801de44782727
random_rs21 beaf99f371df20e19aa86d8cf038a313 51d2296920862ec1f16561b64cf445cb
""".strip().splitlines()]
MODELS.sort(key=lambda m: (int(m[0][-2:]), m[0]))            # seed 10 (the one in Figure 4) first
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()


def sh_ok(args):
    if subprocess.run(args).returncode:
        raise RuntimeError(f"failed: {' '.join(args)}")


# 1) find the weights by their md5, so folder names and extra inputs do not matter
files = sorted(glob.glob(f"{INPUT}/**/unet_round05.pth", recursive=True))
where = {md5(p): p for p in files}
found = [m for m in MODELS if m[1] in where]
missing = [m[0] for m in MODELS if m[1] not in where]
print(f"{len(files)} files unet_round05.pth attached, {len(found)} of the {len(MODELS)} models found | missing: {missing or 'none'}")
assert {"smile_rs10", "random_rs10"} <= {m[0] for m in found}, (
    "the weights of seed 10 are not attached: '+ Add Input' -> Notebooks -> Your Work -> the finished new-split notebook "
    "(its output must contain newsplit_out/runs/smile_rs10/unet_round05.pth)")
pk = glob.glob(f"{INPUT}/**/carinthia_s_full.pkl", recursive=True)
assert pk, "carinthia_s_full.pkl not found: '+ Add Input' -> Datasets -> your Carinthia dataset"

# 2) GPU + the model library (torch, torchvision and numpy stay as Kaggle ships them)
import torch, numpy as np, torchvision
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then restart the session"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
from importlib.metadata import version
open("/tmp/pin.txt", "w").write("".join(f"{p}=={version(p)}\n" for p in ("torch", "torchvision", "numpy", "scipy", "scikit-learn")))
sh_ok([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "atomai==0.8.1"])      # the version of the finished runs
sh_ok([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/pin.txt", "mendeleev", "gpytorch", "progressbar2"])

# 3) code + frozen split
shutil.rmtree(REPO, ignore_errors=True)
sh_ok(["git", "init", "-q", REPO])
sh_ok(["git", "-C", REPO, "fetch", "-q", "--depth", "1",
       "https://github.com/khangulamnabi50/carinthia-s-smile-adaptation.git", CODE_COMMIT])
sh_ok(["git", "-C", REPO, "checkout", "-q", "FETCH_HEAD"])
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
assert commit == CODE_COMMIT, f"wrong code commit {commit}"
B, SPLIT = f"{REPO}/experiments/kaggle_benchmark", f"{REPO}/docs/results/newsplit/split_g1.csv"
assert md5(SPLIT) == SPLIT_MD5, "split_g1.csv is not the frozen file: stop and tell Claude in the thread"
sys.path[:0] = [B, f"{REPO}/src", f"{REPO}/baselines"]
import al_pipeline as alp, model_vs_selection as mv, smile_core
from edge_eval import predict
from postproc_eval import remove_small

# 4) data: the masks must match the split file, the images must be those of the finished runs
meta = smile_core.build_cache(pk[0], CACHE)
X, Y = (np.load(meta[k], mmap_mode="r") for k in ("img_path", "msk_path"))
rows = list(csv.DictReader(open(SPLIT, newline="")))
bad = [r["id"] for r, m in zip(rows, Y) if (int((m > 0).sum()), int((m[:, :254] > 0).sum())) != (int(r["gt_px"]), int(r["gt_px_crop"]))]
assert len(rows) == len(Y) and not bad, f"{len(bad)} masks differ from the split file (first ids {bad[:5]}): stop, tell Claude"
sh_ok([sys.executable, f"{B}/oneshot6x4.py", "images", "--data", CACHE])
test = np.array(sorted(int(r["id"]) for r in rows if r["split"] == "test"), np.int64)
gt = [np.asarray(Y[i])[:, :mv.KEEP_W] > 0 for i in test]
print(f"data OK: {len(test)} test images")

# 5) predict, score again, save. Same functions, batch size and thresholds as in the finished run
shutil.rmtree(OUT, ignore_errors=True)
for d in ("preds", "per_image"):
    os.makedirs(f"{OUT}/{d}")
same = {}
for n, (name, weights_md5, score_md5) in enumerate(found, 1):
    model = alp.build_unet(alp.Config(arch="atomai"))
    model.load_state_dict(torch.load(where[weights_md5], map_location="cpu"))
    pred = np.asarray(predict(alp, model, X, test, torch.device("cuda"), True)).astype(bool)
    scores = mv.score_rows(name, 24, test, pred, gt, remove_small)
    with open(f"{OUT}/per_image/{name}_r05.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0])); w.writeheader(); w.writerows(scores)
    np.savez_compressed(f"{OUT}/preds/{name}.npz", packed=np.packbits(pred.reshape(len(test), -1), axis=1), shape=pred.shape,
                        ids=test, gt=np.packbits(np.stack(gt)))
    same[name] = md5(f"{OUT}/per_image/{name}_r05.csv") == score_md5
    print(f"[{n}/{len(found)}] {name}: {'scores identical to the published ones' if same[name] else '!! scores DIFFER from the published ones'}"
          f" | {(time.time() - T0) / 60:.1f} min", flush=True)
    del model
    alp.free()

# 6) zip
json.dump(dict(commit=commit, models=[m[0] for m in found], missing=missing, scores_identical=same, gpu=torch.cuda.get_device_name(0),
               env={p: version(p) for p in ("torch", "torchvision", "numpy", "scipy", "atomai")}, minutes=round((time.time() - T0) / 60, 1)),
          open(f"{OUT}/session_info.json", "w"), indent=2)
shutil.make_archive(f"{WORK}/fig4_predictions", "zip", OUT)

# 7) quick look only (seed 10, the eight images of Figure 4, whole image). The paper figure is drawn from the zip
import matplotlib.pyplot as plt
SHOW, P = [1514, 2858, 1740, 3354, 3162, 4206, 2553, 3578], {}
for name in ("random_rs10", "smile_rs10"):
    with np.load(f"{OUT}/preds/{name}.npz") as Z:
        P[name] = np.unpackbits(Z["packed"], axis=1).reshape(tuple(Z["shape"])).astype(bool)
fig, ax = plt.subplots(4, len(SHOW), figsize=(2 * len(SHOW), 8.4), squeeze=False)
for c, i in enumerate(SHOW):
    k = int(np.searchsorted(test, i)); img = np.asarray(X[i])[:, :mv.KEEP_W]; g = gt[k]
    ax[0, c].imshow(img, cmap="gray", vmin=40, vmax=170); ax[0, c].set_title(f"id {i}, {g.sum()} px", fontsize=9)
    ax[1, c].imshow(g, cmap="gray")
    for r, name in ((2, "random_rs10"), (3, "smile_rs10")):
        p = remove_small(P[name][k][:, :mv.KEEP_W], 50)
        im = np.repeat(np.clip((img[..., None].astype(float) - 40) / 130, 0, 1), 3, 2)
        for m, col in ((g & p, (0, .72, .58)), (g & ~p, (.95, .45, .19)), (~g & p, (.93, .25, .64))):
            im[m] = .4 * im[m] + .6 * np.array(col)
        ax[r, c].imshow(im); ax[r, c].set_xlabel(f"F1 {2 * (g & p).sum() / max(g.sum() + p.sum(), 1):.2f}", fontsize=9)
for r, t in enumerate(("Image", "True mask", "Random", "Iterative SMILE-style")):
    ax[r, 0].set_ylabel(t, fontsize=10)
for a in ax.flat:
    a.set(xticks=[], yticks=[])
fig.suptitle("Seed 10, 24 labels. Green = correct, orange = missed, pink = false defect", fontsize=11)
fig.tight_layout(); fig.savefig(f"{WORK}/fig4_preview.png", dpi=110); plt.show()

mb = os.path.getsize(f"{WORK}/fig4_predictions.zip") / 1e6
print(f"\n{len(found)} models | {sum(same.values())} identical to the published scores | {(time.time() - T0) / 60:.1f} min | zip {mb:.0f} MB")
if not all(same.values()):
    print("CHECK NEEDED -> send fig4_predictions.zip and the log; Claude compares the models that differ")
else:
    print("DONE -> send fig4_predictions.zip" + (f" (models not attached: {missing})" if missing else ""))
