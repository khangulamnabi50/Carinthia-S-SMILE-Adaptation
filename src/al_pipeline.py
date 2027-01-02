"""
al_pipeline.py -- SMILE active-learning loop for binary defect segmentation
(adaptation of Navaratna et al., "Efficient Semi-Automated Material Microstructure
Analysis Using Deep Learning", Stage 1) for a 12 GB-RAM / T4 Colab runtime.

Phase 1  bootstrap : random-init U-Net -> bottleneck features (hook) -> select -> reveal masks
Phase 2  training  : base-image-level train/val split, patches cut lazily AFTER the split
Phase 3  AL loop   : trained U-Net -> features of REMAINING pool -> select -> reveal -> retrain

Memory model: images/masks live in uint8 .npy memmaps on local disk; Datasets cut patches
straight from the memmap, so RAM use is O(batch), independent of #labeled images.

Lines tagged  # VERIFY  touch the AtomAI API, which I could not execute while writing this.
"""
from __future__ import annotations

import copy
import gc
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset

from smile_core import PoolState, build_cache, make_splits, select_batch


# =============================================================================
# Config
# =============================================================================
@dataclass
class Config:
    # --- paths
    pkl_path: str = "/content/drive/MyDrive/carinthia_s_full.pkl"
    cache_dir: str = "/content/cache"                      # LOCAL disk (fast), not Drive
    run_dir: str = "/content/drive/MyDrive/al_smile_runs/smile_seed42"
    img_key: str = "images"
    mask_key: str = "masks"
    # --- splits  (4591 total - 500 test = 4091 unlabeled pool)
    n_test: int = 500
    seed: int = 42
    # --- active learning budget
    strategy: str = "smile"            # smile | kcenter | random
    init_batch: int = 40               # Phase-1 bootstrap size
    round_batch: int = 20              # images added per AL round
    n_rounds: int = 6                  # AL rounds AFTER bootstrap (paper: 6)
    val_frac: float = 0.2              # base-image-level val share of every batch
    # --- SMILE
    smile_n_clusters: Optional[int] = None   # None -> silhouette-selected (paper)
    smile_max_clusters: int = 10
    tsne_perplexity: float = 30.0
    pca_dim: int = 50
    # --- model
    arch: str = "auto"                 # auto | atomai | builtin | resnet18unet_random | resnet18unet_imagenet
    nb_filters: int = 32
    # --- patches
    patch_size: int = 128              # images are 256x256: a 256 crop would be the whole image (fg_prob moot)
    patches_per_image: int = 200
    fg_prob: float = 0.5               # P(crop is centred on a defect). 0.0 = paper-style uniform crops
    # --- training
    batch_size: int = 32
    lr: float = 1e-3
    lr_decay_epochs: tuple = (10, 20)  # lr x0.1 at each of these epochs (authors: 1e-3 -> 1e-4 -> 1e-5); () = constant lr
    max_epochs: int = 30
    patience: int = 5
    max_samples_per_epoch: int = 8192  # caps an "epoch" so early stopping stays responsive
    max_val_samples: int = 2048
    use_best_checkpoint: bool = True   # False = keep final-epoch weights (no checkpoint "luck" from a tiny val set)
    run_seed: int = 0                  # varies training + selection randomness, NOT the test split (0 = old behaviour)
    dice_weight: float = 0.0           # 0.0 = pure BCE (paper); try 0.5 if the model collapses to empty masks
    amp: bool = True
    num_workers: int = 2
    # --- inference / features
    infer_batch: int = 16
    feature_pool: str = "avg"          # avg | avg_max
    verify_alignment: bool = True


# =============================================================================
# Utilities
# =============================================================================
def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_mem(tag: str) -> None:
    rss = psutil.Process().memory_info().rss / 2**30
    gpu = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    print(f"   [mem] {tag:<28} RAM(rss)={rss:5.2f} GB   GPU(peak)={gpu:4.2f} GB")


def seed_everything(s: int) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def pad16(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, (h, w)


# =============================================================================
# Model: AtomAI U-Net (architecture) wrapped to emit logits; built-in fallback
# =============================================================================
def _block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SimpleUNet(nn.Module):
    """3-level U-Net with skip connections (fallback if AtomAI is unavailable)."""

    def __init__(self, nb_filters: int = 32, nb_classes: int = 1):
        super().__init__()
        f = nb_filters
        self.enc1, self.enc2, self.enc3 = _block(1, f), _block(f, 2 * f), _block(2 * f, 4 * f)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _block(4 * f, 8 * f)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * f, 4 * f, 2, stride=2), _block(8 * f, 4 * f)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * f, 2 * f, 2, stride=2), _block(4 * f, 2 * f)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * f, f, 2, stride=2), _block(2 * f, f)
        self.head = nn.Conv2d(f, nb_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


class SegNet(nn.Module):
    """Uniform interface: forward(x:(B,1,H,W)) -> LOGITS (B,1,H,W), whatever the inner net does."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.prob_head = False          # set True if the inner net already applies a sigmoid

    def forward(self, x):
        y = self.net(x)
        if y.ndim == 3:
            y = y.unsqueeze(1)
        if self.prob_head:
            y = torch.logit(y.float().clamp(1e-6, 1 - 1e-6))
        return y


_ARCH_ANNOUNCED = False


def build_unet(cfg: Config) -> SegNet:
    global _ARCH_ANNOUNCED
    if cfg.arch.startswith("resnet18unet"):                  # Paper 2 (resnet_unet.py): outputs logits by construction
        import resnet_unet
        return SegNet(resnet_unet.build(cfg.arch))
    net, used = None, "builtin"
    if cfg.arch in ("auto", "atomai"):
        try:
            import atomai as aoi                                              # VERIFY
            seg = aoi.models.Segmentor(model="Unet", nb_classes=1,           # VERIFY kwargs
                                       nb_filters=cfg.nb_filters)
            net, used = seg.net.cpu(), "atomai"                               # VERIFY .net attr
        except Exception as e:                                               # noqa: BLE001
            if cfg.arch == "atomai":
                raise
            if not _ARCH_ANNOUNCED:
                print(f"[model] AtomAI unavailable/incompatible ({type(e).__name__}: {e}) -> built-in U-Net")
    if net is None:
        net = SimpleUNet(cfg.nb_filters, 1)
    model = SegNet(net)
    with torch.no_grad():                                   # does the inner net output probabilities?
        model.eval()
        y = net(torch.randn(2, 1, 64, 64) * 3.0)
        model.prob_head = bool(y.min() >= 0 and y.max() <= 1)
    model.train()
    if not _ARCH_ANNOUNCED:
        n_par = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[model] arch={used}  params={n_par:.2f}M  sigmoid_inside={model.prob_head}")
        _ARCH_ANNOUNCED = True
    return model


@torch.no_grad()
def locate_bottleneck(model: nn.Module, hw: int = 128) -> str:
    """Name of the module producing the lowest-resolution 4-D feature map (= U-Net bottleneck).
    Architecture-agnostic: trace one dummy forward and take the LAST such module executed."""
    model = model.cpu().eval()
    recs, hooks = [], []
    for name, m in model.named_modules():
        if name:
            hooks.append(m.register_forward_hook(
                lambda mod, inp, out, n=name: recs.append((n, out.shape[-1] * out.shape[-2], out.shape[1]))
                if torch.is_tensor(out) and out.ndim == 4 else None))
    try:
        model(torch.zeros(1, 1, hw, hw))
    finally:
        for h in hooks:
            h.remove()
    area = min(r[1] for r in recs)
    name, _, ch = [r for r in recs if r[1] == area][-1]
    print(f"[hook] bottleneck = '{name}'  ({ch} channels @ {int(area ** 0.5)}x{int(area ** 0.5)} for a {hw}px input)")
    return name


# =============================================================================
# Datasets (lazy, memmap-backed)
# =============================================================================
class _MM:
    """Opens the memmaps lazily, so each DataLoader worker owns its own handle."""

    def __init__(self, img_path: str, msk_path: Optional[str]):
        self.img_path, self.msk_path, self._x, self._y = img_path, msk_path, None, None

    def open(self):
        if self._x is None:
            self._x = np.load(self.img_path, mmap_mode="r")
            if self.msk_path:
                self._y = np.load(self.msk_path, mmap_mode="r")
        return self._x, self._y


class ImageDataset(Dataset):
    """Full images, order-preserving (used for feature extraction and evaluation)."""

    def __init__(self, img_path, ids, msk_path=None):
        self.mm, self.ids = _MM(img_path, msk_path), np.asarray(ids, dtype=np.int64)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        X, Y = self.mm.open()
        j = int(self.ids[i])
        x = torch.from_numpy(np.array(X[j], dtype=np.float32) / 255.0).unsqueeze(0)
        if Y is None:
            return x
        return x, torch.from_numpy(np.array(Y[j], dtype=np.float32)).unsqueeze(0)


class PatchDataset(Dataset):
    """patches_per_image random crops per BASE image. Constructed only from ids that are
    already inside one split, so a patch can never straddle train/val (no leakage)."""

    def __init__(self, img_path, msk_path, base_ids, patches_per_image, patch_size,
                 train: bool, fg_prob: float, seed: int):
        self.mm, self.ids = _MM(img_path, msk_path), np.asarray(base_ids, dtype=np.int64)
        self.ppi, self.ps, self.train, self.fg_prob, self.seed = patches_per_image, patch_size, train, fg_prob, seed

    def __len__(self):
        return len(self.ids) * self.ppi

    def __getitem__(self, i):
        X, Y = self.mm.open()
        b = int(self.ids[i // self.ppi])
        # train: fresh crops every epoch (torch reseeds workers per epoch); val: fixed crops
        rng = (np.random.default_rng([torch.initial_seed() % (2 ** 32), i]) if self.train
               else np.random.default_rng([self.seed, i]))
        img, msk = X[b], Y[b]
        H, W = img.shape
        ps = min(self.ps, H, W)
        y0 = x0 = None
        if self.fg_prob > 0 and rng.random() < self.fg_prob:
            fg = np.flatnonzero(msk)
            if fg.size:
                cy, cx = divmod(int(fg[rng.integers(fg.size)]), W)
                y0 = int(np.clip(cy - rng.integers(0, ps), 0, H - ps))
                x0 = int(np.clip(cx - rng.integers(0, ps), 0, W - ps))
        if y0 is None:
            y0, x0 = int(rng.integers(0, H - ps + 1)), int(rng.integers(0, W - ps + 1))
        x = np.array(img[y0:y0 + ps, x0:x0 + ps], dtype=np.float32) / 255.0
        y = np.array(msk[y0:y0 + ps, x0:x0 + ps], dtype=np.float32)
        if self.train:
            k = int(rng.integers(4))
            x, y = np.rot90(x, k), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            x = np.clip(x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0.0, 1.0)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))[None])


# =============================================================================
# Feature extraction (PyTorch forward hook on the U-Net bottleneck)
# =============================================================================
@torch.no_grad()
def extract_features(model: nn.Module, bn_name: str, img_path: str, ids, device: torch.device,
                     batch_size: int = 16, pool: str = "avg", num_workers: int = 2) -> np.ndarray:
    """Returns (len(ids), C) float32; row i <-> ids[i] (order-preserving, shuffle=False)."""
    ids = np.asarray(ids, dtype=np.int64)
    model.eval().to(device)
    held = {}

    def hook(_m, _inp, out):                        # pool inside the hook -> no stale/in-place tensors
        f = out.detach().float()
        v = f.mean((2, 3))
        held["v"] = v if pool == "avg" else torch.cat([v, f.amax((2, 3))], 1)

    handle = dict(model.named_modules())[bn_name].register_forward_hook(hook)
    dl = DataLoader(ImageDataset(img_path, ids), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=device.type == "cuda")
    out, ptr = None, 0
    try:
        for x in dl:
            xp, _ = pad16(x.to(device, non_blocking=True))
            model(xp)                               # fp32 on purpose: features must be batch-independent
            v = held["v"].cpu().numpy()
            if out is None:
                out = np.empty((len(ids), v.shape[1]), dtype=np.float32)
            out[ptr:ptr + len(v)] = v
            ptr += len(v)
    finally:
        handle.remove()
        del dl
    assert ptr == len(ids), f"extracted {ptr} rows for {len(ids)} ids"
    free()
    return out


def verify_alignment(model, bn_name, img_path, ids, feats, device, pool, n=3, seed=0) -> None:
    """Re-extract a few rows ONE image at a time and compare -> proves row i <-> ids[i]."""
    pos = np.random.default_rng(seed).choice(len(ids), size=min(n, len(ids)), replace=False)
    ref = extract_features(model, bn_name, img_path, ids[pos], device, batch_size=1, pool=pool, num_workers=0)
    if not np.allclose(ref, feats[pos], rtol=1e-2, atol=1e-3):
        raise RuntimeError("Feature rows are NOT aligned with the id list (or extraction is batch-dependent).")


# =============================================================================
# Training
# =============================================================================
def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def seg_loss(logits: torch.Tensor, y: torch.Tensor, dice_w: float) -> torch.Tensor:
    logits = logits.float()
    loss = F.binary_cross_entropy_with_logits(logits, y)
    if dice_w > 0:
        p = torch.sigmoid(logits)
        inter = (p * y).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        loss = loss + dice_w * dice.mean()
    return loss


def train_unet(cfg: Config, state: PoolState, round_idx: int, img_path: str, msk_path: str,
               device: torch.device, best_out: Optional[dict] = None,
               extra_val: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[SegNet, dict]:
    """Fresh U-Net trained on state.train_ids, early-stopped on state.val_ids.
    best_out: if a dict is given, best_out["state"] gets the weights (CPU) of the epoch with the lowest validation loss
    (improvement of more than 1e-4 needed).
    extra_val: (x, y) patches of a second validation set, only together with best_out. Its loss is computed after every epoch and
    best_out gets "extra_curve", "extra_epoch" and "extra_state" (same rule). No random number is drawn for it.
    Neither option changes the training or the returned model."""
    seed_everything(cfg.seed + round_idx + 10007 * cfg.run_seed)
    model = build_unet(cfg).to(device)
    amp = cfg.amp and device.type == "cuda"
    pin = device.type == "cuda"

    ds_tr = PatchDataset(img_path, msk_path, state.train_ids, cfg.patches_per_image, cfg.patch_size,
                         True, cfg.fg_prob, cfg.seed)
    ds_va = PatchDataset(img_path, msk_path, state.val_ids, cfg.patches_per_image, cfg.patch_size,
                         False, cfg.fg_prob, cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed + round_idx + 10007 * cfg.run_seed)
    sampler = RandomSampler(ds_tr, replacement=False, num_samples=min(len(ds_tr), cfg.max_samples_per_epoch),
                            generator=g)
    va_idx = np.linspace(0, len(ds_va) - 1, min(len(ds_va), cfg.max_val_samples)).astype(int)  # spread over all val images
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, sampler=sampler, num_workers=cfg.num_workers,
                       pin_memory=pin, drop_last=True)
    dl_va = DataLoader(Subset(ds_va, va_idx.tolist()), batch_size=cfg.batch_size, shuffle=False,
                       num_workers=cfg.num_workers, pin_memory=pin)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = _make_scaler(amp)
    best, best_ep, best_state, bad, hist, t0 = float("inf"), 0, None, 0, [], time.time()
    extra = dict(extra_curve=[], extra_epoch=0, extra_state=None)
    extra_best = float("inf")
    for ep in range(cfg.max_epochs):
        n_decay = sum(ep >= m for m in cfg.lr_decay_epochs)          # step-decay schedule (as in the authors' notebook)
        for grp in opt.param_groups:
            grp["lr"] = cfg.lr * (0.1 ** n_decay)
        if ep in cfg.lr_decay_epochs:
            bad = 0                                                  # fresh patience after each lr drop
        model.train()
        tl, nb = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = seg_loss(model(x), y, cfg.dice_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item(); nb += 1
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    vl += seg_loss(model(x), y, cfg.dice_weight).item() * len(x)
                vn += len(x)
        vl /= max(vn, 1)
        hist.append((tl / max(nb, 1), vl))
        print(f"      ep {ep + 1:02d}  train {tl / max(nb, 1):.4f}  val {vl:.4f}  ({time.time() - t0:.0f}s)")
        if extra_val is not None:
            s = 0.0
            with torch.no_grad():
                for i in range(0, len(extra_val[0]), cfg.batch_size):
                    x, y = (v[i:i + cfg.batch_size].to(device) for v in extra_val)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        s += seg_loss(model(x), y, cfg.dice_weight).item() * len(x)
            extra["extra_curve"].append(s / len(extra_val[0]))
            if extra["extra_curve"][-1] < extra_best - 1e-4:
                extra_best, extra["extra_epoch"] = extra["extra_curve"][-1], ep + 1
                extra["extra_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if vl < best - 1e-4:
            best, best_ep, bad = vl, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_out is not None:
        best_out["state"] = best_state
        if extra_val is not None:
            best_out.update(extra)
    if cfg.use_best_checkpoint:
        model.load_state_dict(best_state)
    print(f"      -> stopped after {len(hist)} epochs; best val {best:.4f} @ epoch {best_ep}; "
          f"using {'best' if cfg.use_best_checkpoint else 'final'}-epoch weights")
    del dl_tr, dl_va, ds_tr, ds_va, opt, scaler, sampler
    free()
    return model, dict(epochs=len(hist), best_val_loss=best, best_epoch=best_ep, train_seconds=round(time.time() - t0, 1),
                       loss_curve=hist)


# =============================================================================
# Evaluation on the fixed, never-labeled test set
# =============================================================================
def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return torch.where(d > 0, 2 * tp / d.clamp(min=1), torch.ones_like(d))   # both empty -> perfect


@torch.no_grad()
def evaluate(model: nn.Module, img_path: str, msk_path: str, ids, device: torch.device,
             batch_size: int = 16, thr: float = 0.5, amp: bool = True, num_workers: int = 2) -> dict:
    model.eval().to(device)
    dl = DataLoader(ImageDataset(img_path, ids, msk_path), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=device.type == "cuda")
    macro, fdef, TP, FP, FN = [], [], 0.0, 0.0, 0.0
    for x, y in dl:
        x, y = x.to(device), (y.to(device) > 0.5)[:, 0]
        xp, (h, w) = pad16(x)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(xp)
        pred = torch.sigmoid(logits.float())[:, 0, :h, :w] > thr
        tp = (pred & y).sum((1, 2)).double()
        fp = (pred & ~y).sum((1, 2)).double()
        fn = (~pred & y).sum((1, 2)).double()
        tn = h * w - tp - fp - fn
        f1d, f1b = _f1(tp, fp, fn), _f1(tn, fn, fp)        # defect-class F1, background-class F1
        macro.append(((f1d + f1b) / 2).cpu()); fdef.append(f1d.cpu())
        TP += tp.sum().item(); FP += fp.sum().item(); FN += fn.sum().item()
    macro, fdef = torch.cat(macro).numpy(), torch.cat(fdef).numpy()
    del dl
    free()
    return dict(macro_f1_mean=float(macro.mean()), macro_f1_std=float(macro.std()),
                defect_f1_mean=float(fdef.mean()),
                precision=TP / max(TP + FP, 1.0), recall=TP / max(TP + FN, 1.0),
                iou=TP / max(TP + FP + FN, 1.0), n_test=int(len(macro)))


# =============================================================================
# Phase 1 / Phase 3 : select + reveal   (the ONLY place local rows -> absolute ids)
# =============================================================================
def select_and_reveal(model, bn_name, state: PoolState, cfg: Config, batch: int, round_idx: int,
                      img_path: str, device: torch.device) -> np.ndarray:
    ids = state.unlabeled.copy()                       # snapshot: feature row i <-> ids[i]
    feats = None
    if cfg.strategy != "random":
        feats = extract_features(model, bn_name, img_path, ids, device, cfg.infer_batch,
                                 cfg.feature_pool, cfg.num_workers)
        log_mem("after feature extraction")
        if cfg.verify_alignment:
            verify_alignment(model, bn_name, img_path, ids, feats, device, cfg.feature_pool)
    centres = None
    if cfg.strategy == "kcenter" and state.n_labeled:  # k-center needs the labelled images as its first centres
        lab = np.asarray(state.train_ids + state.val_ids, dtype=np.int64)
        centres = extract_features(model, bn_name, img_path, lab, device, cfg.infer_batch, cfg.feature_pool, cfg.num_workers)
    t0 = time.time()
    local, info = select_batch(cfg.strategy, feats, batch, seed=cfg.seed * 1000 + round_idx + 100003 * cfg.run_seed,
                               n_items=len(ids), n_clusters=cfg.smile_n_clusters,
                               max_clusters=cfg.smile_max_clusters, perplexity=cfg.tsne_perplexity,
                               pca_dim=cfg.pca_dim) if cfg.strategy == "smile" else \
        select_batch(cfg.strategy, feats, batch, seed=cfg.seed * 1000 + round_idx + 100003 * cfg.run_seed, n_items=len(ids),
                     labeled_features=centres)
    new_abs = ids[local]                                # <<< local -> absolute, exactly once
    assert len(new_abs) == len(np.unique(new_abs)) == min(batch, len(ids))
    assert np.isin(new_abs, state.unlabeled).all()
    print(f"   [{cfg.strategy}] selected {len(new_abs)} of {len(ids)} unlabeled in {time.time() - t0:.0f}s"
          + (f"  (k={info['n_clusters']}, quota={info['quota'].tolist()})" if "n_clusters" in info else ""))

    os.makedirs(cfg.run_dir, exist_ok=True)           # artefacts for thesis figures (cf. paper Fig. 3b)
    np.savez_compressed(os.path.join(cfg.run_dir, f"selection_round{round_idx:02d}.npz"),
                        unlabeled_ids=ids, selected_abs=new_abs, selected_local=local,
                        embedding=info.get("embedding", np.empty((0, 2))), labels=info.get("labels", np.empty(0)))
    del feats
    free()
    # "annotation": masks are only ever read for ids that live in train_ids/val_ids
    state.reveal(new_abs, cfg.val_frac, np.random.default_rng(cfg.seed + 7919 * (round_idx + 1) + 100003 * cfg.run_seed))
    return new_abs


# =============================================================================
# Orchestration (resumable)
# =============================================================================
def run(cfg: Config) -> List[dict]:
    assert cfg.init_batch >= 5, "need >=5 bootstrap images for a train/val split"
    os.makedirs(cfg.run_dir, exist_ok=True)
    json.dump(asdict(cfg), open(os.path.join(cfg.run_dir, "config.json"), "w"), indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"device={device}  strategy={cfg.strategy}")

    meta = build_cache(cfg.pkl_path, cfg.cache_dir, cfg.img_key, cfg.mask_key)
    img_path, msk_path = meta["img_path"], meta["msk_path"]
    print(f"cache: {meta['n']} images of {meta['h']}x{meta['w']}, est. defect-pixel fraction {meta['fg_fraction_est']:.4%}")
    log_mem("after cache")

    state_p = os.path.join(cfg.run_dir, "state.json")
    if os.path.exists(state_p):
        state = PoolState.load(state_p)
        print(f"RESUMING: {len(state.history)} rounds done, {state.n_labeled} labeled, {len(state.unlabeled)} unlabeled")
    else:
        pool, test = make_splits(meta["n"], cfg.n_test, cfg.seed)   # same seed => same test set for every strategy
        state = PoolState(pool, test)
        print(f"pool={len(pool)}  test={len(test)}")

    bn_name = locate_bottleneck(build_unet(cfg), 128)

    for r in range(len(state.history), cfg.n_rounds + 1):
        print(f"\n=== Round {r}/{cfg.n_rounds}  ({'bootstrap' if r == 0 else 'AL'}) ===")
        if state.n_labeled == 0:                                    # ---- Phase 1: bootstrap
            seed_everything(cfg.seed + 10007 * cfg.run_seed)
            m0 = build_unet(cfg)
            select_and_reveal(m0, bn_name, state, cfg, cfg.init_batch, 0, img_path, device)
            del m0
            free()
        print(f"   labeled={state.n_labeled} (train {len(state.train_ids)} / val {len(state.val_ids)})  "
              f"unlabeled={len(state.unlabeled)}")

        model, tinfo = train_unet(cfg, state, r, img_path, msk_path, device)     # ---- Phase 2
        log_mem("after training")
        ev = evaluate(model, img_path, msk_path, state.test_ids, device, cfg.infer_batch, amp=cfg.amp,
                      num_workers=cfg.num_workers)
        print(f"   TEST  macroF1 {ev['macro_f1_mean']:.4f} ± {ev['macro_f1_std']:.4f} | defect-F1 {ev['defect_f1_mean']:.4f} "
              f"| P {ev['precision']:.3f} R {ev['recall']:.3f} IoU {ev['iou']:.3f}")
        state.history.append(dict(round=r, strategy=cfg.strategy, n_labeled=state.n_labeled,
                                  n_train=len(state.train_ids), n_val=len(state.val_ids), **tinfo, test=ev))
        torch.save(model.state_dict(), os.path.join(cfg.run_dir, f"unet_round{r:02d}.pth"))

        if r < cfg.n_rounds:                                        # ---- Phase 3: next batch
            select_and_reveal(model, bn_name, state, cfg, cfg.round_batch, r + 1, img_path, device)
        del model
        free()
        state.check()
        state.save(state_p)                                         # resume point
        json.dump(state.history, open(os.path.join(cfg.run_dir, "history.json"), "w"), indent=1)

    print("\nround | n_lab | macroF1 (mean±std) | defect-F1 | IoU")
    for h in state.history:
        t = h["test"]
        print(f"{h['round']:>5} | {h['n_labeled']:>5} | {t['macro_f1_mean']:.4f} ± {t['macro_f1_std']:.4f}  | {t['defect_f1_mean']:.4f}   | {t['iou']:.3f}")
    return state.history


def smoke_config(**kw) -> Config:
    """Tiny end-to-end check: bootstrap(10) -> train -> eval -> select(5) -> retrain -> eval."""
    base = dict(init_batch=10, round_batch=5, n_rounds=1, max_epochs=2,
                run_dir="/content/drive/MyDrive/al_smile_runs/smoke")
    base.update(kw)
    return Config(**base)


if __name__ == "__main__":
    run(Config())
