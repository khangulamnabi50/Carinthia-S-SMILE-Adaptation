# Known Issues, Limitations & Deviations Log

**Last Updated:** December 13, 2026  
**Scope:** Applies to `study_v1/random500` (Report 1 frozen benchmark), `correction_effort_cell.py` post-hoc analysis, and `study_v2_bestckpt/random500` (36/36 rounds complete).

---

## 1. Methodological Deviations from Navaratna et al.

| Aspect | Reference Paper / Authors' Repo | This Implementation (`Stage B`) | Impact / Reason |
| :--- | :--- | :--- | :--- |
| **Active-learning loop** | Not included in public repository | Built automated `PoolState` loop (`al_pipeline.py`) | Required for reproducible multi-round runs |
| **SMILE feature extractor** | Not specified in paper main text or official repo (repo SMILE demo uses synthetic `make_blobs` features; ResNet18 appears only in the Stage 2 classifier). See `docs/navaratna_replication_map.md` | AtomAI U-Net bottleneck (`net.bn`, `256-d`) | Round 0 bootstrap uses an **untrained** U-Net |
| **SMILE clustering** | Fixed `k`; small clusters can be skipped | Silhouette-selected `k`; exact batch budget preserved | Prevents budget shortfall; introduces `k` variance (`2–10`) |
| **Budget schedule** | 6 rounds × 4 images (`24` of `67` ≈ `36%`) | `20 + 3×10` (`50` of `4,091` ≈ `1.2%`) | Labelled fraction is not directly comparable |
| **Patching & resolution** | `500 × 256 px` patches from `1536 × 2048` | `200 × 128 px` patches from `256 × 256` | Adapted to Carinthia-S & Colab T4 memory limits |
| **Validation split** | Patch-level split in authors' notebook | Image-level split (`80/20`) before cropping | Fixes train/val patch leakage |
| **Test set & baselines** | `30` test images (paper), manual + 10-model ensemble | `500` fixed test images, Random & K-Center baselines | Larger fixed test set; ensemble prohibitive on free T4 |
| **Training epochs** | Up to `5,000` epochs (`patience=100`) | `24` epochs, LR decay at `(8, 16)`, `patience=99` | Necessary for free T4 compute (~25–30 min/run) |

---

## 2. Open Experimental & Statistical Limitations

1. **Three-Seed Variance (No Statistical Significance Claim):**
   - Only 3 random seeds (`0, 1, 2`) were evaluated in `study_v1` and `study_v2_bestckpt`. Random sampling's seed SD (`0.0190–0.0281` in `v1`) is comparable to the observed gap between SMILE and Random at 40 (`+0.0044`) and 50 (`+0.0183`) labels.
   - SMILE's very small SD at 50 labels (`0.0015` in `v1`) is computed from 3 points and is itself noisy; it is not claimed as proof of superior stability.
2. **Untrained Bootstrap Features (Round 0):**
   - Before Round 0 training, SMILE and K-Center extract `net.bn` features from a randomly initialised U-Net. All SMILE seeds defaulted to `k=2` at bootstrap. Pretrained/SSL bootstrap ablation is planned for Report 2.
3. **Instability of Silhouette-Chosen `k` in SMILE:**
   - Across rounds and seeds, silhouette-selected `k` ranged from `2` to `10` (e.g., `study_v1`: `rs0 [2,5,10,6]`, `rs1 [2,4,3,3]`, `rs2 [2,8,9,4]`; `study_v2`: `rs1 [2,4,4,8]`, `rs2 [2,9,10,3]`). When `k=10` for a 10-image batch, each cluster receives a quota of 1.
4. **Best-Validation Checkpoint Instability on Tiny Splits (`study_v2_bestckpt`, 36/36 Complete):**
   - `study_v1` used `use_best_checkpoint=False` (final epoch 24 weights).
   - Completing all 36 rounds of `study_v2_bestckpt` gave lower curve means than `study_v1` for all three strategies (Random `-0.0086` F1, SMILE `-0.0119` F1, K-Center `-0.0374` F1; 3 seeds, `4–10` validation images). This does not show that the weights are the cause; see point 9.
   - Premature checkpointing (`ep ≤ 8`, prior to LR decay) occurred in `15/36` rounds (`41.7%`), hitting SMILE hardest (`8/12` rounds, median `ep 7.0`; 50-label F1 dropped from `0.9440` to `0.9058`), whereas Random remained most resilient (`4/12` rounds `≤ ep 8`, median `ep 11.0`; 50-label F1 `0.9269`).
   - In `kcenter_rs2` Round 2 (`val = 8` images), restoring `best val 0.0929 @ ep 8` caused a severe false-positive collapse (`Precision 0.268`, `Recall 0.954`, `Defect-F1 0.5027`, `IoU 0.265`), though Round 3 recovered (`0.8635` F1, `0.877` IoU @ `ep 9`).
5. **Class Imbalance & Empty Masks:**
   - Full count (Dec 13 2026, `baselines/otsu_baseline.py`): defect pixels are `2.59%` of all pixels and `226 / 4,591` images (`4.92%`) have empty masks (pool `202 / 4,091`, test `24 / 500`). This supersedes the Report 1 estimates (`~2.50%` sampled, `~6.7%` sampled audit). Consequently, Macro-F1 (`0.9713`) is inflated by background pixels; Defect-F1 and IoU must remain the primary metrics.
   - Under `evaluate()`, each empty-GT test image scores F1 = 1 or 0, so the 24 empty test images alone can move `defect_f1_mean` by up to `0.048`. The U-Net empty/non-empty breakdown (`baselines/model_breakdown.py`) is pending. See `docs/results/otsu_baseline.md`.
6. **Dataset Similarity & Single-Dataset Scope:**
   - MD5 pixel hashing confirmed `0` exact duplicates across all `4,591` images. However, `90%` of test images share a pool neighbour with mask IoU `> 0.3` (median `0.65`) and high pixel correlation (`0.93–0.96` in inspected pairs) due to uniform wafer backgrounds and defect-centred crops. Current test scores reflect **in-distribution** performance only; external validation and group-aware splitting are required for generalisation claims.
7. **Post-Hoc Annotation Effort Is a Proxy Only:**
   - `correction_effort_cell.py` measures missed + spurious 8-connected components relative to GT instances—not actual human wall-clock time. It cannot be directly equated to Navaratna et al.'s `~65%` time reduction.
8. **K-Center in Report 1 Was a Restarted Variant (found Dec 26 2026, fixed Dec 27 2026):**
   - `run_kcenter_greedy` started every round from a random image and ignored the images labelled before. Sener & Savarese (2018, Algorithm 1) start from the labelled images. All K-Center numbers of `study_v1` and `study_v2_bestckpt` belong to the restarted variant; they are not results of standard K-Center. The corrected baseline is part of `docs/results/ckpt_kcenter_protocol.md`; results: `docs/results/ckpt_kcenter_results.md`.
9. **Limits of the `study_v1` / `study_v2_bestckpt` Comparison:**
   - Only the 20-label round and Random compare the same label sets. In later rounds SMILE and K-Center chose images with features of the U-Net, which itself used other weights, so their label sets changed too. The table does not show that best-validation weights degrade every strategy, or degrade them unequally. With 20 labels, best minus last is `-0.017` (Random), `-0.009` (SMILE) and `+0.008` (K-Center), 3 seeds.
10. **Authors' Demo Non-Determinism (Stage A):**
   - During Stage A reproduction, the authors' demo notebook returned `6` indices in one Colab session and `9` in another with identical scikit-learn/SciPy versions (patch-level NumPy difference); exact root cause remains unresolved.

---

## 3. Environment & Engineering Notes

- **Package Version Logging:** Exact Python / PyTorch / AtomAI / CUDA versions were not automatically dumped to JSON in every early Colab session; add an automatic `env_versions.json` snapshot in Report 2 runs.
- **PyTorch Deprecation Warning:** Running AtomAI U-Net on Python 3.13 / recent PyTorch emits a benign `FutureWarning` for `torch.jit.script`; does not affect model outputs or metrics.
- **Colab Runtime Resets & GPU Quotas:** `/content/cache` and `/content/*.py` are ephemeral; always verify `torch.cuda.is_available()` before training, copy `smile_core.py` and `al_pipeline.py` from `/content/drive/MyDrive/al_code/`, and rebuild `/content/cache/meta.json` from `carinthia_s_full.pkl` after reconnects.
