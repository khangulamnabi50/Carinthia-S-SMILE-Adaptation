"""
model_breakdown.py -- empty vs non-empty GT breakdown for SAVED AL runs (no retraining).

For every run dir (e.g. .../study_v1/random500/smile_rs0) and every saved round checkpoint
unet_roundXX.pth it:
  1. rebuilds the U-Net from the run's config.json (al_pipeline.build_unet),
  2. predicts the 500 test images exactly like al_pipeline.evaluate() (pad16, autocast fp16 on CUDA if
     cfg.amp, sigmoid > 0.5, crop back),
  3. computes the same metrics with seg_metrics.py, split into all / non-empty GT / empty GT,
  4. CROSS-CHECKS the 'all' row against the evaluate() numbers stored in history.json for that round
     (prints max abs diff; small diffs can come from GPU/AMP nondeterminism, large ones mean a mismatch).

Outputs (per --out_dir): model_breakdown.json, model_breakdown.csv (one row per run x round x subset),
and per-image CSVs if --per_image.

Usage (Colab/Kaggle with GPU or CPU; CPU works, ~500 imgs x 4 rounds x runs):
  python model_breakdown.py --code_dir /content --cache_dir /content/cache \
      --runs "/content/drive/MyDrive/al_smile_runs/study_v1/random500/*" \
      --out_dir /content/drive/MyDrive/al_smile_runs/baselines/model_breakdown_v1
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_metrics import breakdown, score_masks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_dir", default="/content", help="folder containing al_pipeline.py + smile_core.py")
    ap.add_argument("--cache_dir", default="/content/cache")
    ap.add_argument("--runs", required=True, help="glob of run dirs (each has config.json, state.json, unet_roundXX.pth)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--per_image", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, args.code_dir)
    import torch
    import al_pipeline as alp
    from smile_core import PoolState

    os.makedirs(args.out_dir, exist_ok=True)
    meta = json.load(open(os.path.join(args.cache_dir, "meta.json")))
    X = np.load(meta["img_path"], mmap_mode="r"); Y = np.load(meta["msk_path"], mmap_mode="r")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_fields = {f.name for f in fields(alp.Config)}

    json_p, csv_p = os.path.join(args.out_dir, "model_breakdown.json"), os.path.join(args.out_dir, "model_breakdown.csv")
    all_out = json.load(open(json_p)) if os.path.exists(json_p) else {}          # resume
    csv_rows = list(csv.DictReader(open(csv_p))) if os.path.exists(csv_p) and all_out else []
    test_ref, t_start = None, time.time()

    def save():
        tmp = json_p + ".tmp"; json.dump(all_out, open(tmp, "w"), indent=2); os.replace(tmp, json_p)
        if csv_rows:
            keys = list(dict.fromkeys(k for r in csv_rows for k in r))
            with open(csv_p + ".tmp", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(csv_rows)
            os.replace(csv_p + ".tmp", csv_p)
    run_dirs = sorted(d for d in glob.glob(args.runs) if os.path.isdir(d) and glob.glob(os.path.join(d, "unet_round*.pth")))
    n_ck = sum(len(glob.glob(os.path.join(d, "unet_round*.pth"))) for d in run_dirs)
    print(f"{len(run_dirs)} run dirs, {n_ck} checkpoints; device={device} "
          f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else '(CPU: expect ~1-3 min per checkpoint)'}", flush=True)
    done = 0
    for rd in run_dirs:
        cfg_d = json.load(open(os.path.join(rd, "config.json")))
        cfg_d = {k: (tuple(v) if k == "lr_decay_epochs" else v) for k, v in cfg_d.items() if k in cfg_fields}
        cfg = alp.Config(**cfg_d)
        state = PoolState.load(os.path.join(rd, "state.json"))
        test = state.test_ids
        if test_ref is None:
            test_ref = test
        assert np.array_equal(test, test_ref), f"{rd}: different test split!"
        hist = {h["round"]: h for h in json.load(open(os.path.join(rd, "history.json")))} \
            if os.path.exists(os.path.join(rd, "history.json")) else {}
        name = os.path.relpath(rd, os.path.dirname(os.path.dirname(rd)))
        all_out.setdefault(name, {})
        for ck in sorted(glob.glob(os.path.join(rd, "unet_round*.pth"))):
            r = int(re.search(r"round(\d+)", ck).group(1))
            done += 1
            if f"round{r:02d}" in all_out[name]:
                print(f"[{done}/{n_ck}] {name} r{r}: already done, skip", flush=True)
                continue
            t_ck = time.time()
            model = alp.build_unet(cfg)
            model.load_state_dict(torch.load(ck, map_location="cpu"))
            model.eval().to(device)
            preds = []
            with torch.no_grad():
                for s in range(0, len(test), 16):
                    ids = test[s:s + 16]
                    x = torch.from_numpy(np.stack([np.asarray(X[i], np.float32) / 255.0 for i in ids]))[:, None].to(device)
                    xp, (h, w) = alp.pad16(x)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
                        logits = model(xp)
                    preds.append((torch.sigmoid(logits.float())[:, 0, :h, :w] > 0.5).cpu().numpy())
            preds = np.concatenate(preds)
            rows = score_masks(preds, (np.asarray(Y[i]) > 0 for i in test), test)
            bd = breakdown(rows)
            n_lab = hist.get(r, {}).get("n_labeled")
            ref = hist.get(r, {}).get("test")
            check = None
            if ref:
                keys = ["defect_f1_mean", "macro_f1_mean", "precision", "recall", "iou"]
                check = max(abs(bd["all"][k] - ref[k]) for k in keys)
            all_out[name][f"round{r:02d}"] = dict(n_labeled=n_lab, breakdown=bd, max_abs_diff_vs_history=check)
            print(f"[{done}/{n_ck}] {time.time() - t_ck:.0f}s (total {time.time() - t_start:.0f}s) {name} r{r} n_lab={n_lab}  all F1 {bd['all']['defect_f1_mean']:.4f} | non-empty "
                  f"{bd['non_empty_gt']['defect_f1_mean']:.4f} | empty {bd['empty_gt'].get('defect_f1_mean')} "
                  f"(FP-rate {bd['empty_gt'].get('empty_gt_any_fp_rate')})  check-vs-history={check}", flush=True)
            for sub, d in bd.items():
                csv_rows.append(dict(run=name, round=r, n_labeled=n_lab, subset=sub, **d))
            if args.per_image:
                with open(os.path.join(args.out_dir, f"{name.replace('/', '__')}_r{r:02d}_per_image.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)
            del model
            alp.free()
            save()                                   # after every checkpoint -> interrupt-safe

    save()
    print(f"saved -> {args.out_dir}")


if __name__ == "__main__":
    main()
