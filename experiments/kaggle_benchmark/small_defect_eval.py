"""
small_defect_eval.py -- per-image ign|50 scores of every saved checkpoint, split by defect size (small <= 300 px vs
large > 300 px), for all 10 seeds. Protocol (fixed before this was run): docs/results/small_defect_protocol.md.

Scoring is identical to edge_eval.py: prediction and GT cropped to columns 0..253, then predicted components < A px
removed (A = 50 primary, A = 0 also stored). One forward pass per checkpoint, so it also runs on CPU.

Usage (Kaggle):
  python small_defect_eval.py --runs <V1 output>/bench_out/runs <10-seed output>/bench10_out/runs \
      --data .../carinthia_s_full.pkl --mask_stats docs/results/empty_mask_check/mask_stats.csv \
      --edge_long docs/results/edge_eval/edge_eval_long.csv docs/results/ten_seed/edge_eval/edge_eval_long.csv \
      --out_dir /kaggle/working/small_defect
Resumable: one CSV per model in out_dir/per_image/. --stop_at (unix time) stops before the next model.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from dataclasses import fields

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
THRESH = 300                      # fixed in small_defect_protocol.md
KEEP_W = 254                      # columns 0..253 scored (edge_eval.IGNORE_COLS = 254, 255)
BUDGETS = [4, 8, 12, 16, 20, 24, 30, 40, 50, 75, 100]
N_BOOT, BOOT_SEED = 10_000, 12345


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else 1.0       # both empty -> 1, as seg_metrics._f1


def score_image(pred, gt):
    tp = int(np.logical_and(pred, gt).sum()); fp = int(pred.sum()) - tp; fn = int(gt.sum()) - tp
    return tp, fp, fn


def group(gt_px):
    return "empty" if gt_px == 0 else ("small" if gt_px <= THRESH else "large")


# ---------------------------------------------------------------------------- per-model scoring
def run_models(args):
    sys.path[:0] = [os.path.join(REPO, "src"), os.path.join(REPO, "baselines"), HERE]
    import torch
    import al_pipeline as alp
    import smile_core as sc
    from postproc_eval import remove_small
    from edge_eval import predict

    if args.threads:
        torch.set_num_threads(args.threads)
    if os.path.isdir(args.data):
        meta = dict(img_path=os.path.join(args.data, "images_u8.npy"), msk_path=os.path.join(args.data, "masks_u8.npy"))
    else:
        meta = sc.build_cache(args.data, args.cache_dir)
    X = np.load(meta["img_path"], mmap_mode="r"); Y = np.load(meta["msk_path"], mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    runs = {}
    for root in args.runs:
        for rd in sorted(glob.glob(os.path.join(root, "*_rs*"))):
            if glob.glob(os.path.join(rd, "unet_round*.pth")):
                runs.setdefault(os.path.basename(rd), rd)
    assert runs, f"no checkpoints under {args.runs}"
    out = os.path.join(args.out_dir, "per_image"); os.makedirs(out, exist_ok=True)
    test = np.asarray(json.load(open(os.path.join(next(iter(runs.values())), "state.json")))["test_ids"], np.int64)
    gt = [np.asarray(Y[i])[:, :KEEP_W] > 0 for i in test]
    cfg_fields = {f.name for f in fields(alp.Config)}
    cks = [(n, rd, ck) for n, rd in sorted(runs.items()) for ck in sorted(glob.glob(os.path.join(rd, "unet_round*.pth")))]
    print(f"{len(runs)} runs, {len(cks)} checkpoints | device {device} | threads {torch.get_num_threads()}", flush=True)
    t0 = time.time()
    for n, (name, rd, ck) in enumerate(cks, 1):
        r = int(re.search(r"round(\d+)", ck).group(1))
        p = os.path.join(out, f"{name}_r{r:02d}.csv")
        if os.path.exists(p):
            continue
        if args.stop_at and time.time() > args.stop_at:
            print(f"[time] stop_at reached after {n - 1}/{len(cks)} -> stopping; re-run to continue", flush=True)
            return False
        st = json.load(open(os.path.join(rd, "state.json")))
        assert np.array_equal(np.asarray(st["test_ids"]), test), f"{name}: different test split"
        cfg_d = json.load(open(os.path.join(rd, "config.json")))
        cfg = alp.Config(**{k: (tuple(v) if k == "lr_decay_epochs" else v) for k, v in cfg_d.items() if k in cfg_fields})
        model = alp.build_unet(cfg)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        budget = {h["round"]: h["n_labeled"] for h in json.load(open(os.path.join(rd, "history.json")))}[r]
        raw = predict(alp, model, X, test, device, cfg.amp)
        rows = []
        for k, i in enumerate(test):
            row = dict(run=name, budget=budget, id=int(i), gt_px=int(gt[k].sum()))
            for a in (0, 50):
                pr = remove_small(raw[k][:, :KEEP_W], a)
                tp, fp, fn = score_image(pr, gt[k])
                row.update({f"pred_px_a{a}": int(pr.sum()), f"tp_a{a}": tp, f"f1_a{a}": f1(tp, fp, fn)})
            rows.append(row)
        with open(p + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        os.replace(p + ".tmp", p)
        el = time.time() - t0
        print(f"[{n}/{len(cks)}] {name} n={budget}: F1 ign|50 {np.mean([x['f1_a50'] for x in rows]):.4f} | "
              f"{el / 60:.1f} min", flush=True)
        del model
        alp.free()
    return True


# ---------------------------------------------------------------------------- summary + tests
def wilcoxon(d, alternative):
    from scipy.stats import wilcoxon as w
    d = np.asarray(d, float)
    a = np.sort(np.abs(d))
    exact = len(a) and a[0] > 1e-12 and not np.any(np.diff(a) <= 1e-12)
    return float(w(d, alternative=alternative, method="exact" if exact else "approx").pvalue), bool(exact)


def boot_ci(d):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def res_dev(args):
    import torch
    return "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"


def summarize(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, "per_image", "*.csv")))
    ms = {int(r["id"]): int(r["gt_px"]) for r in csv.DictReader(open(args.mask_stats))}
    edge = {}
    for p in args.edge_long:
        for r in csv.DictReader(open(p)):
            if r["variant"] == "ign" and r["area"] == "50" and r["subset"] == "all":
                edge[(r["run"], int(r["budget"]))] = float(r["defect_f1_mean"])
    rows, check = [], []
    for p in files:
        P = list(csv.DictReader(open(p)))
        name, b = P[0]["run"], int(P[0]["budget"])
        strat, seed = name.rsplit("_rs", 1)
        g = {grp: [x for x in P if group(int(x["gt_px"])) == grp] for grp in ("small", "large", "empty")}
        mean = lambda xs, a: float(np.mean([float(x[f"f1_a{a}"]) for x in xs]))
        all50 = mean(P, 50)
        if (name, b) in edge:
            check.append(abs(all50 - edge[(name, b)]))
        rd = next((os.path.join(root, name) for root in args.runs if os.path.isdir(os.path.join(root, name))), None)
        lab_small = lab_empty = None
        if rd and os.path.exists(os.path.join(rd, "state.json")):
            st, hist = json.load(open(os.path.join(rd, "state.json"))), json.load(open(os.path.join(rd, "history.json")))
            h = next(h for h in hist if h["n_labeled"] == b)
            px = np.array([ms[i] for i in st["train_ids"][:h["n_train"]] + st["val_ids"][:h["n_val"]]])
            lab_small, lab_empty = int(((px > 0) & (px <= THRESH)).sum()), int((px == 0).sum())
        rows.append(dict(strategy=strat, seed=int(seed), budget=b, n_small=len(g["small"]), n_large=len(g["large"]),
                         n_empty=len(g["empty"]), f1_all_a50=all50, f1_small_a50=mean(g["small"], 50),
                         f1_large_a50=mean(g["large"], 50), f1_small_a0=mean(g["small"], 0), f1_large_a0=mean(g["large"], 0),
                         small_zero_pred_a50=sum(int(x["pred_px_a50"]) == 0 for x in g["small"]),
                         labelled_small=lab_small, labelled_empty=lab_empty))
    rows.sort(key=lambda r: (r["strategy"], r["seed"], r["budget"]))
    with open(os.path.join(args.out_dir, "small_defect_long.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    idx = {(r["strategy"], r["seed"], r["budget"]): r for r in rows}
    complete = lambda s, k: all((s, k, b) in idx for b in BUDGETS)
    seeds = [k for k in range(10) if complete("smile", k) and complete("random", k)]
    cm = lambda s, k, col: float(np.mean([idx[(s, k, b)][col] for b in BUDGETS]))
    delta = {col: {k: cm("smile", k, col) - cm("random", k, col) for k in seeds}
             for col in ("f1_small_a50", "f1_large_a50", "f1_small_a0", "f1_large_a0", "f1_all_a50")}
    max_check = max(check) if check else None
    res = dict(threshold=THRESH, seeds=seeds, n_models=len(rows), check_vs_edge_eval_max_abs_diff=max_check,
               n_checked=len(check), delta=delta)
    ok = max_check is not None and max_check < args.check_tol and len(check) == len(rows)
    res["check_ok"] = ok
    conf = [k for k in range(5) if k in seeds]
    L = ["# Small-defect check, all seeds (ign|50; protocol: docs/results/small_defect_protocol.md)", "",
         f"Models scored: {len(rows)}. Seeds with both strategies complete: {seeds}.",
         f"Check vs committed edge_eval ign|50 (all 500 imgs): max |diff| = {max_check} over {len(check)} models "
         f"(tolerance {args.check_tol:g}; device {res_dev(args)}) "
         + ("-> OK" if ok else "-> **CHECK FAILED / MISSING: results invalid**"),
         f"Test images: small (1-{THRESH} px, cropped GT) {rows[0]['n_small']}, large {rows[0]['n_large']}, empty {rows[0]['n_empty']}.", ""]
    if len(conf) == 5:
        d = [delta["f1_small_a50"][k] for k in conf]
        p, ex = wilcoxon(d, "less")
        dl = [delta["f1_large_a50"][k] for k in conf]
        pl, exl = wilcoxon(dl, "two-sided")
        res["C1"] = dict(delta=d, p_one_sided=p, exact=ex, confirmed=bool(p < 0.05 and ok))
        res["C2"] = dict(delta=dl, p_two_sided=pl, exact=exl)
        L += ["## C1 (confirmation, seeds 0-4): small-image F1 curve mean, SMILE − Random", "",
              f"Δ per seed: {', '.join(f'{x:+.4f}' for x in d)} | SMILE lower in {sum(x < 0 for x in d)}/5 | "
              f"exact one-sided Wilcoxon p = {p:.4f} -> **{'CONFIRMED' if res['C1']['confirmed'] else 'NOT confirmed'}**", "",
              f"C2 (descriptive): large-image Δ per seed {', '.join(f'{x:+.4f}' for x in dl)}, two-sided p = {pl:.4f}", ""]
    else:
        L += [f"**C1 not evaluated: seeds 0-4 incomplete ({conf}).**", ""]
    L += ["## All seeds (descriptive; seeds 5-9 generated the hypothesis)", "",
          "| quantity (curve mean over 11 budgets) | seeds | mean Δ ± SD | SMILE higher | 95 % bootstrap CI | Wilcoxon 2-sided p |",
          "|---|---|---|---|---|---|"]
    for col, lab in (("f1_small_a50", "small F1, ign|50"), ("f1_large_a50", "large F1, ign|50"), ("f1_all_a50", "all 500 F1, ign|50"),
                     ("f1_small_a0", "small F1, ign|0"), ("f1_large_a0", "large F1, ign|0")):
        for nm, ss in (("0-9", seeds), ("0-4", [k for k in seeds if k < 5]), ("5-9", [k for k in seeds if k >= 5])):
            if len(ss) < 3:
                continue
            d = np.array([delta[col][k] for k in ss])
            p, ex = wilcoxon(d, "two-sided")
            lo, hi = boot_ci(d)
            L.append(f"| {lab} | {nm} | {d.mean():+.4f} ± {d.std(ddof=1):.4f} | {(d > 0).sum()}/{len(d)} | [{lo:+.4f}, {hi:+.4f}] | "
                     f"{p:.4f}{'' if ex else ' (approx)'} |")
    L += ["", "## Per seed and budget: small-image F1 (ign|50) / small test images with 0 predicted px / labelled small imgs", "",
          "| run | " + " | ".join(str(b) for b in BUDGETS) + " |", "|---|" + "---|" * len(BUDGETS)]
    for s in ("smile", "random"):
        for k in range(10):
            if not complete(s, k):
                continue
            L.append(f"| {s}_rs{k} | " + " | ".join(
                f"{idx[(s, k, b)]['f1_small_a50']:.2f} / {idx[(s, k, b)]['small_zero_pred_a50']} / {idx[(s, k, b)]['labelled_small']}"
                for b in BUDGETS) + " |")
    L += ["", "In-distribution test set only. The 300 px threshold was chosen on seeds 5-9 (raw scoring) and frozen before this run."]
    open(os.path.join(args.out_dir, "small_defect_summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(args.out_dir, "small_defect_stats.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one or more bench output runs/ folders with checkpoints")
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache_dir", default="/tmp/cache")
    ap.add_argument("--mask_stats", required=True)
    ap.add_argument("--edge_long", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stop_at", type=float, default=0.0)
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is present")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--summary_only", action="store_true")
    ap.add_argument("--check_tol", type=float, default=1e-9,
                    help="max |all-image F1 - committed edge_eval ign|50|. 1e-9 on GPU (same fp16 autocast as edge_eval); "
                         "CPU runs fp32, so a few borderline pixels can flip: the cell uses 5e-3 there and reports the diff")
    args = ap.parse_args()
    done = True if args.summary_only else run_models(args)
    if done:
        summarize(args)
    else:
        print("not all models scored -> summary skipped (re-run to finish)")


if __name__ == "__main__":
    main()
