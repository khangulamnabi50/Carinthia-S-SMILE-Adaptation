# Carinthia-S SMILE — Semiconductor SEM Defect Segmentation Adaptation

Adaptation of the **SMILE** (*Sampling using Maximin-Latin hypercube sampling from Embeddings*) semi-automated material microstructure analysis framework (Navaratna et al.) to semiconductor Scanning Electron Microscope (SEM) wafer defect segmentation using the **Carinthia-S** dataset and an **AtomAI U-Net** active-learning pipeline.

- **Author:** Gulam Nabi Khan (`26/REC/004`)
- **Programme:** M.Tech by Research (VLSI), Department of Electronics and Communication Engineering, Delhi Technological University (DTU)
- **Supervisor:** Dr. Anurag Chauhan
- **Milestone:** M.Tech Research Report 1 & Endterm Presentation (Submitted & Presented: December 9, 2026 | Turnitin Similarity: 10%, 0 integrity flags)

---

## Project Overview

This repository covers **Stage 1** (pixel-level binary defect segmentation with iterative sample selection) across two clearly separated experimental stages:

1. **Stage A — Additive-Manufacturing Coreset Reproduction:** Reproduced the SMILE coreset-generation workflow on the 24-image additive-manufacturing example (`ResNet18 24×512` → `t-SNE 24×2` → `K-Means` 3 clusters × 3 samples = 9 exported image–mask pairs; reload & binary mask integrity checks passed).
2. **Stage B — Carinthia-S Semiconductor SEM Active Learning (`study_v1/random500` & `study_v2_bestckpt/random500`):** Automated, memory-safe, resumable active-learning pipeline comparing **SMILE**, **Random Sampling**, and **K-Center Greedy** at labelled budgets of **20, 30, 40, and 50 images** across **3 random seeds (`rs0`, `rs1`, `rs2`)** on a fixed 500-image test set, plus a complete 36-round checkpointing ablation study (`final-epoch` vs. `best-validation`).

*(Stage 2 multi-class defect patch classification and live CVAT human-in-the-loop annotation are scoped as future work for Report 2.)*

---

## Experimental Setup (`study_v1/random500`)

| Parameter | Configuration |
| :--- | :--- |
| **Dataset** | Carinthia-S SEM (`4,591` image–mask pairs, `256 × 256`, `0` exact MD5 duplicates, `~2.50%` defect pixels) |
| **Data Split** | `4,091` unlabelled pool + `500` fixed test images (seed `42`, strict zero overlap) |
| **Model** | AtomAI U-Net (`2.37M` parameters), `128 × 128` lazy-cropped patches |
| **Feature Hook** | Bottleneck layer `net.bn` (`256 × 16 × 16` for `128 px` input, spatially pooled) |
| **Train/Val Split** | Base-image level (`16/4`, `24/6`, `32/8`, `40/10`) before patch extraction (no patch leakage) |
| **Training Schedule** | `max_epochs=24`, `lr_decay_epochs=(8, 16)`, `patience=99`, `use_best_checkpoint=False` (`study_v1`) vs. `True` (`study_v2_bestckpt`) |
| **Budgets** | Bootstrap `20` → `+10`/round × 3 rounds → `20, 30, 40, 50` labels (`1.2%` of pool) |
| **Hardware** | Google Colab NVIDIA Tesla T4 GPU (RAM `≤ 3.3 GB`, VRAM `≤ 1.6 GB`) |

---

## Frozen Results Summary (`study_v1/random500`, 3-Seed Mean ± SD)

Evaluated on the identical **500 fixed test images** across seeds `0, 1, 2` (`use_best_checkpoint=False`, final-epoch weights):

| Strategy | Budget | Defect F1 (Mean ± SD) | IoU (Mean ± SD) | Macro-F1 Mean |
| :--- | :---: | :---: | :---: | :---: |
| **SMILE** | 20 | `0.8967 ± 0.0096` | `0.8745 ± 0.0316` | `0.9474` |
| **Random** | 20 | **`0.9092 ± 0.0281`** | **`0.8909 ± 0.0151`** | **`0.9537`** |
| **K-Center** | 20 | `0.8553 ± 0.0201` | `0.8645 ± 0.0211` | `0.9266` |
| **SMILE** | 30 | `0.8964 ± 0.0027` | `0.8810 ± 0.0234` | `0.9473` |
| **Random** | 30 | **`0.9052 ± 0.0256`** | **`0.8853 ± 0.0177`** | **`0.9516`** |
| **K-Center** | 30 | `0.8740 ± 0.0149` | `0.8714 ± 0.0118` | `0.9360` |
| **SMILE** | 40 | **`0.9280 ± 0.0252`** | **`0.9014 ± 0.0045`** | **`0.9632`** |
| **Random** | 40 | `0.9236 ± 0.0246` | `0.8999 ± 0.0128` | `0.9610` |
| **K-Center** | 40 | `0.9138 ± 0.0102` | `0.8789 ± 0.0107` | `0.9560` |
| **SMILE** | 50 | **`0.9440 ± 0.0015`** | **`0.9059 ± 0.0020`** | **`0.9713`** |
| **Random** | 50 | `0.9257 ± 0.0190` | `0.8999 ± 0.0119` | `0.9621` |
| **K-Center** | 50 | `0.9033 ± 0.0365` | `0.8845 ± 0.0137` | `0.9508` |

- **Curve-wide Defect-F1 mean:** SMILE `0.9163` vs. Random `0.9159` (`+0.0003`, virtually tied) vs. K-Center `0.8866` (`-0.0293`).
- **Key Takeaway:** Random leads at `20` and `30` labels; SMILE achieves the highest observed means at `40` and `50` labels; K-Center trails across all budgets. Given 3 seeds and Random's SD (`0.019–0.028`), these findings represent a strong pilot trend, **not** formal statistical significance.

---

## Post-Hoc Model-Assisted Annotation Effort (`correction_effort_cell.py`)

Using saved checkpoints (`unet_round00.pth`–`unet_round02.pth`) and round selections (`selection_round01.npz`–`selection_round03.npz`) across all 9 runs (`270` predicted masks total; CPU-only, no retraining), we measured an **edit-count proxy** comparing predicted masks against ground truth via 8-connected components (`ratio < 1.0` means fewer edits than drawing from scratch):

| Strategy | Model Round (`r`) | Images (`r+1`) | GT Instances | Missed | Spurious | Instance Edits vs. Scratch | Pixel Edits vs. Scratch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K-Center** | 0 | 30 | 74 | 30 | 62 | `1.243` | `0.577` |
| **K-Center** | 1 | 30 | 37 | 2 | 4 | `0.162` | `0.140` |
| **K-Center** | 2 | 30 | 70 | 25 | 7 | `0.457` | `0.216` |
| **Random** | 0 | 30 | 25 | 0 | 6 | `0.240` | `0.100` |
| **Random** | 1 | 30 | 28 | 0 | 3 | `0.107` | `0.144` |
| **Random** | 2 | 30 | 30 | 0 | 2 | `0.067` | `0.073` |
| **SMILE** | 0 | 30 | 27 | 1 | 13 | `0.519` | `0.155` |
| **SMILE** | 1 | 30 | 26 | 0 | 7 | `0.269` | `0.269` |
| **SMILE** | 2 | 30 | 61 | 9 | 17 | `0.426` | `0.147` |

- **Pooled across 90 images/strategy:** Random `0.133` (`0.92` GT/img, `0.12` edits/img), SMILE `0.412` (`1.27` GT/img, `0.52` edits/img), K-Center `0.718` (`2.01` GT/img, `1.44` edits/img).
- **Note:** This is strictly an **annotation-effort proxy**, not wall-clock human annotation time.

---

## Complete Ablation Study: Best-Validation Checkpoint (`study_v2_bestckpt/random500`, 36/36 Rounds Complete)

Evaluating `use_best_checkpoint=True` (`patience=99`, identical 24-epoch schedule) across all **3 strategies × 3 seeds (`rs0`, `rs1`, `rs2`)** gives lower curve means than `study_v1` for all three strategies (3 seeds, validation splits of `4–10` images). This does **not** isolate the checkpoint rule as the cause; see the correction below the table:

| Strategy | Budget | `study_v2` F1 (Mean ± SD) | `study_v1` F1 | F1 Delta (`v2−v1`) | `study_v2` IoU (Mean ± SD) | `study_v1` IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMILE** | 20 | `0.8873 ± 0.0072` | `0.8967` | `-0.0094` | `0.8250 ± 0.0731` | `0.8745` |
| **SMILE** | 30 | **`0.9228 ± 0.0206`** | `0.8964` | `+0.0264` | `0.8680 ± 0.0305` | `0.8810` |
| **SMILE** | 40 | `0.9015 ± 0.0371` | `0.9280` | `-0.0265` | `0.8707 ± 0.0334` | `0.9014` |
| **SMILE** | 50 | `0.9058 ± 0.0105` | `0.9440` | `-0.0382` | `0.8817 ± 0.0365` | `0.9059` |
| **Random** | 20 | **`0.8924 ± 0.0030`** | `0.9092` | `-0.0168` | **`0.8867 ± 0.0101`** | `0.8909` |
| **Random** | 30 | `0.8878 ± 0.0059` | `0.9052` | `-0.0174` | **`0.8863 ± 0.0134`** | `0.8853` |
| **Random** | 40 | **`0.9224 ± 0.0231`** | `0.9236` | `-0.0012` | **`0.9030 ± 0.0072`** | `0.8999` |
| **Random** | 50 | **`0.9269 ± 0.0194`** | `0.9257` | `+0.0012` | **`0.8940 ± 0.0243`** | `0.8999` |
| **K-Center** | 20 | `0.8631 ± 0.0203` | `0.8553` | `+0.0078` | `0.8580 ± 0.0294` | `0.8645` |
| **K-Center** | 30 | `0.9063 ± 0.0205` | `0.8740` | `+0.0323` | `0.8647 ± 0.0215` | `0.8714` |
| **K-Center** | 40 | `0.7431 ± 0.2085` | `0.9138` | `-0.1707` | `0.6623 ± 0.3446` | `0.8789` |
| **K-Center** | 50 | `0.8841 ± 0.0199` | `0.9033` | `-0.0192` | `0.8810 ± 0.0125` | `0.8845` |

> **Correction (Dec 27 2026):** this table does not isolate the checkpoint rule. After 20 labels, SMILE and K-Center also chose other images in `study_v2`. The K-Center
> rows of both studies come from a restarted variant, not from standard K-Center. See `KNOWN_ISSUES.md`, points 8 and 9 of section 2, and
> `docs/results/ckpt_kcenter_protocol.md`. **New run (Dec 29 2026, 108 models, 12 seeds):** a change of SMILE-style minus Random with the choice of weights was not
> shown. Without the 50 px filter the mean small-defect difference changes its sign (`-0.0137` to `+0.0002`, both intervals include 0).
> For small-defect F1 the pattern "best-validation weights are worse for every strategy" is not there; for pooled IoU the means of all three methods are lower
> with best-validation weights, by at most `0.009` (no test). See `docs/results/ckpt_kcenter_results.md`.

### Curve-Wide Ablation Verdict (`study_v2_bestckpt` vs. `study_v1`)

| Strategy | `study_v2` Curve F1 | `study_v1` Curve F1 | F1 Delta | `study_v2` Curve IoU | `study_v1` Curve IoU | Best Ep `≤ 8` (of 12) | Median Best Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | **`0.9074`** | `0.9159` | `-0.0086` | **`0.8925`** | `0.8940` | `4/12` | `11.0` |
| **SMILE** | `0.9043` | **`0.9163`** | `-0.0119` | `0.8613` | `0.8907` | `8/12` | `7.0` |
| **K-Center** | `0.8492` | `0.8866` | `-0.0374` | `0.8165` | `0.8748` | `3/12` | `9.0` |

- **Premature checkpointing (`15/36` rounds = `41.7%` at `ep ≤ 8`):** Early epochs were chosen more often for SMILE (`8/12` rounds `≤ ep 8`, including all 3 seeds at 50 labels: `ep 2, 7, 7`) than for Random (`4/12` rounds `≤ ep 8`, median `ep 11.0`), and the 50-label leader changed from SMILE (`0.9440` in `v1`) to Random (`0.9269` vs. `0.9058` in `v2`). The SMILE label sets also differ between the two studies, so the cause is open.
- **Catastrophic collapse risk:** In `kcenter_rs2` Round 2 (`val = 8` images), restoring `best val 0.0929 @ ep 8` caused a severe false-positive collapse (`Precision 0.268`, `Recall 0.954`, `Defect-F1 0.5027`, `IoU 0.265`), though Round 3 recovered to `0.8635` F1 (`0.877` IoU).

---

## Repository Structure & Documentation

- `README.md` — Project overview, frozen `study_v1` results, post-hoc effort analysis, and complete 36-round `study_v2_bestckpt` ablation summary.
- `HANDOFF_Carinthia_SMILE_Results.md` — Complete technical handoff, full per-seed tables (`rs0`, `rs1`, `rs2`), Drive paths, and Report 2 roadmap.
- `KNOWN_ISSUES.md` — Transparent log of claim boundaries, deviations from Navaratna et al., data audit caveats, and open issues.
- `smile_core.py`, `al_pipeline.py`, `correction_effort_cell.py`, `Carenthina.ipynb` — Core implementation and post-hoc evaluation scripts.
- `src/smile_core.py`, `src/al_pipeline.py` — the Phase-1 pipeline code (copied unchanged from the project files).
- `baselines/` — Phase 2 Step 1: Otsu baseline and empty / non-empty GT breakdown (`docs/results/otsu_baseline.md`).
- `experiments/kaggle_benchmark/class_analysis.py` — class labels linked to the results: selection, F1 and defect size per class (`docs/results/class_analysis.md`).
- `experiments/kaggle_benchmark/` + `notebooks/kaggle_smile_benchmark.ipynb` — Phase 2 Step 2: resumable SMILE vs Random benchmark on a Kaggle T4 (ResNet18 features, budgets 4 to 100, 5 seeds).

## Claim Boundaries (Aligned with Report 1, Table B.1)

- **Supported:** Stage A coreset export & integrity checks; reproducible Stage B Carinthia-S pipeline; the restarted K-Center variant had lower means than Random at all four budgets (3 seeds; not standard K-Center, see `KNOWN_ISSUES.md`); SMILE highest observed means at 40 & 50 labels under final-epoch training (`study_v1`); simulated model-assisted edits `< 1.0` in 8/9 cases; early best-validation epochs (`ep ≤ 8`) observed in `15/36` rounds of `study_v2_bestckpt`.
- **Not Claimed:** Universal superiority of SMILE over Random; statistical significance from 3 seeds; direct equivalence with the paper's 65% wall-clock time saving; external/out-of-distribution generalisation; completed live CVAT human-in-the-loop workflow.
