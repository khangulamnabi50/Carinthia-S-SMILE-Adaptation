# Technical Handoff — Carinthia-S SMILE Active Learning (`v1-report1-frozen` + Complete `study_v2_bestckpt`)

**Last Updated:** December 13, 2026  
**Researcher:** Gulam Nabi Khan (`26/REC/004`), M.Tech by Research (VLSI), Dept. of ECE, DTU  
**Supervisor:** Dr. Anurag Chauhan  
**Milestone Status:** Report 1 & Endterm Presentation submitted and presented on **December 9, 2026** (Turnitin similarity: **10%**, 0 integrity flags, Submission ID `trn:oid:::27535:161514185`). `study_v1` frozen as Report 1 baseline; **`study_v2_bestckpt` is now 100% COMPLETE (36/36 rounds across `rs0`, `rs1`, `rs2`)**.

---

## 1. Current Project Status

| Component | Status | Storage / Artifact Location |
| :--- | :--- | :--- |
| **Stage A (24-image AM coreset reproduction)** | Complete | Reported in Report 1 (Ch. 4.2, 5.6); 9 indices exported & verified |
| **Stage B Core Pipeline (`smile_core.py`, `al_pipeline.py`)** | Complete | Google Drive `/content/drive/MyDrive/al_code/` & GitHub |
| **Main Benchmark (`study_v1/random500`, 3 strategies × 3 seeds)** | **Frozen (Final)** | `/content/drive/MyDrive/al_smile_runs/study_v1/random500/` |
| **Post-Hoc Correction Effort (`correction_effort_cell.py`, 270 imgs)** | **Complete** | `.../study_v1/random500/correction_effort_{per_image,summary}.csv` |
| **Best-Checkpoint Ablation (`study_v2_bestckpt/random500`)** | **100% Complete (36/36)** | `/content/drive/MyDrive/al_smile_runs/study_v2_bestckpt/random500/` |
| **Report 1 & Endterm Presentation** | Submitted (Dec 9, 2026) | Submitted to DTU ECE Dept. + Turnitin summary (`10%`) |

---

## 2. Verified Main Benchmark (`study_v1/random500`)

**Fixed Protocol:** `Carinthia-S` (`4,591` images, `256×256`), `4,091` pool / `500` fixed test (`seed=42`), AtomAI U-Net (`2.37M` params, `net.bn` bottleneck `256×16×16`), `128×128` patches, `init_batch=20`, `round_batch=10`, `n_rounds=3` (`20→30→40→50`), `max_epochs=24`, `lr_decay_epochs=(8, 16)`, `patience=99`, `use_best_checkpoint=False`, seeds `0, 1, 2`.

### Table A: Three-Seed Mean ± SD (`study_v1/random500`)

| Strategy | 20 Labels (F1 / IoU / Macro-F1) | 30 Labels (F1 / IoU / Macro-F1) | 40 Labels (F1 / IoU / Macro-F1) | 50 Labels (F1 / IoU / Macro-F1) | Curve Mean (F1 / IoU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SMILE** | `0.8967±0.0096` / `0.8745±0.0316` / `0.9474` | `0.8964±0.0027` / `0.8810±0.0234` / `0.9473` | **`0.9280±0.0252`** / **`0.9014±0.0045`** / **`0.9632`** | **`0.9440±0.0015`** / **`0.9059±0.0020`** / **`0.9713`** | `0.9163` / `0.8907` |
| **Random** | **`0.9092±0.0281`** / **`0.8909±0.0151`** / **`0.9537`** | **`0.9052±0.0256`** / **`0.8853±0.0177`** / **`0.9516`** | `0.9236±0.0246` / `0.8999±0.0128` / `0.9610` | `0.9257±0.0190` / `0.8999±0.0119` / `0.9621` | `0.9159` / `0.8940` |
| **K-Center** | `0.8553±0.0201` / `0.8645±0.0211` / `0.9266` | `0.8740±0.0149` / `0.8714±0.0118` / `0.9360` | `0.9138±0.0102` / `0.8789±0.0107` / `0.9560` | `0.9033±0.0365` / `0.8845±0.0137` / `0.9508` | `0.8866` / `0.8748` |

- **Curve-mean deltas vs. Random:** SMILE `+0.0003` F1 (`-0.0033` IoU); K-Center `-0.0293` F1 (`-0.0192` IoU).
- **Mean T4 runtime per 4-round run:** Random `~25.0 min`, K-Center `~26.6 min`, SMILE `~29.4 min` (`+~40s`/selection for t-SNE).

---

## 3. Post-Hoc Model-Assisted Annotation Effort (CPU Addendum)

Executed `correction_effort_cell.py` on all 9 saved runs (`unet_round00.pth`–`02.pth` predicting on `selection_round01.npz`–`03.npz`; `30` images/row, `270` predictions total). Outputs saved to `/content/drive/MyDrive/al_smile_runs/study_v1/random500/`.

| Strategy | Round (`r`) | Images | GT Instances | Missed | Spurious | Instance Edits / Scratch | Pixel Edits / Scratch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **kcenter** | 0 | 30 | 74 | 30 | 62 | `1.243` | `0.577` |
| **kcenter** | 1 | 30 | 37 | 2 | 4 | `0.162` | `0.140` |
| **kcenter** | 2 | 30 | 70 | 25 | 7 | `0.457` | `0.216` |
| **random** | 0 | 30 | 25 | 0 | 6 | `0.240` | `0.100` |
| **random** | 1 | 30 | 28 | 0 | 3 | `0.107` | `0.144` |
| **random** | 2 | 30 | 30 | 0 | 2 | `0.067` | `0.073` |
| **smile** | 0 | 30 | 27 | 1 | 13 | `0.519` | `0.155` |
| **smile** | 1 | 30 | 26 | 0 | 7 | `0.269` | `0.269` |
| **smile** | 2 | 30 | 61 | 9 | 17 | `0.426` | `0.147` |

- **Pooled (90 images/strategy):**
  - Random: `83` GT, `11` edits → ratio `0.133` (`0.92` GT/img, `0.12` edits/img)
  - SMILE: `114` GT, `47` edits → ratio `0.412` (`1.27` GT/img, `0.52` edits/img)
  - K-Center: `181` GT, `130` edits → ratio `0.718` (`2.01` GT/img, `1.44` edits/img)

---

## 4. Complete Best-Checkpoint Ablation: `study_v2_bestckpt/random500` (36/36 Rounds Complete)

Verified in `al_pipeline.py` (`L387–429`, `L544–556`) that `use_best_checkpoint=True` restores lowest-`val_loss` weights and BatchNorm buffers prior to test evaluation, checkpoint export, and `net.bn` extraction.

### 4.1 Three-Seed Mean ± SD (`study_v2_bestckpt/random500`)

| Strategy | 20 Labels (F1 / IoU / Macro-F1) | 30 Labels (F1 / IoU / Macro-F1) | 40 Labels (F1 / IoU / Macro-F1) | 50 Labels (F1 / IoU / Macro-F1) | Curve Mean (F1 / IoU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SMILE** | `0.8873±0.0072` / `0.8250±0.0731` / `0.9423` | **`0.9228±0.0206`** / `0.8680±0.0305` / **`0.9603`** | `0.9015±0.0371` / `0.8707±0.0334` / `0.9498` | `0.9058±0.0105` / `0.8817±0.0365` / `0.9520` | `0.9043` / `0.8613` |
| **Random** | **`0.8924±0.0030`** / **`0.8867±0.0101`** / **`0.9453`** | `0.8878±0.0059` / **`0.8863±0.0134`** / `0.9429` | **`0.9224±0.0231`** / **`0.9030±0.0072`** / **`0.9604`** | **`0.9269±0.0194`** / **`0.8940±0.0243`** / **`0.9625`** | **`0.9074`** / **`0.8925`** |
| **K-Center** | `0.8631±0.0203` / `0.8580±0.0294` / `0.9305` | `0.9063±0.0205` / `0.8647±0.0215` / `0.9521` | `0.7431±0.2085` / `0.6623±0.3446` / `0.8644` | `0.8841±0.0199` / `0.8810±0.0125` / `0.9412` | `0.8492` / `0.8165` |

- **Deltas (`study_v2 − study_v1`) on Curve Mean:** Random `-0.0086` F1 (`-0.0015` IoU); SMILE `-0.0119` F1 (`-0.0294` IoU); K-Center `-0.0374` F1 (`-0.0583` IoU).
- **Best-Epoch Distribution:** `15/36` rounds (`41.7%`) picked `best_val` at `ep ≤ 8` (SMILE `8/12`, median `7.0`; Random `4/12`, median `11.0`; K-Center `3/12`, median `9.0` — all 3 `ep 8` hits in K-Center occurred at Round 2).

### 4.2 Seed 0 (`rs0` — Complete)

| Strategy | Round | `n_lab` | Best Val Loss (Epoch) | Test Macro-F1 (mean ± std) | Test Defect-F1 | Precision | Recall | Test IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMILE** | 0 | 20 | `0.1027 @ ep 3` | `0.9406 ± 0.0632` | `0.8849` | `0.963` | `0.777` | `0.754` |
| **SMILE** | 1 | 30 | `0.1434 @ ep 8` | `0.9648 ± 0.0589` | `0.9320` | `0.963` | `0.875` | `0.847` |
| **SMILE** | 2 | 40 | `0.0776 @ ep 4` | `0.9390 ± 0.1025` | `0.8804` | `0.934` | `0.902` | `0.848` |
| **SMILE** | 3 | 50 | `0.1164 @ ep 2` | `0.9576 ± 0.0444` | `0.9177` | `0.922` | `0.904` | `0.840` |
| **K-Center** | 0 | 20 | `0.1018 @ ep 12` | `0.9331 ± 0.1140` | `0.8686` | `0.889` | `0.940` | `0.841` |
| **K-Center** | 1 | 30 | `0.1531 @ ep 9` | `0.9412 ± 0.0868` | `0.8848` | `0.902` | `0.928` | `0.843` |
| **K-Center** | 2 | 40 | `0.0612 @ ep 8` | `0.9244 ± 0.1090` | `0.8512` | `0.888` | `0.943` | `0.843` |
| **K-Center** | 3 | 50 | `0.0585 @ ep 13` | `0.9507 ± 0.0676` | `0.9033` | `0.954` | `0.910` | `0.871` |
| **Random** | 0 | 20 | `0.0231 @ ep 6` | `0.9449 ± 0.1055` | `0.8914` | `0.953` | `0.933` | `0.892` |
| **Random** | 1 | 30 | `0.0187 @ ep 12` | `0.9425 ± 0.1119` | `0.8868` | `0.944` | `0.942` | `0.892` |
| **Random** | 2 | 40 | `0.0149 @ ep 8` | `0.9478 ± 0.1076` | `0.8972` | `0.947` | `0.949` | `0.901` |
| **Random** | 3 | 50 | `0.0151 @ ep 13` | `0.9705 ± 0.0474` | `0.9426` | `0.951` | `0.945` | `0.901` |

### 4.3 Seed 1 (`rs1` — Complete)

| Strategy | Round | `n_lab` | Best Val Loss (Epoch) | Test Macro-F1 (mean ± std) | Test Defect-F1 | Precision | Recall | Test IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMILE** | 0 | 20 | `0.0124 @ ep 15` | `0.9469 ± 0.1003` | `0.8953` | `0.943` | `0.952` | `0.900` |
| **SMILE** | 1 | 30 | `0.0119 @ ep 19` | `0.9678 ± 0.0451` | `0.9372` | `0.957` | `0.940` | `0.903` |
| **SMILE** | 2 | 40 | `0.0230 @ ep 12` | `0.9715 ± 0.0387` | `0.9443` | `0.955` | `0.950` | `0.909` |
| **SMILE** | 3 | 50 | `0.0295 @ ep 7` | `0.9483 ± 0.1055` | `0.8979` | `0.947` | `0.956` | `0.908` |
| **K-Center** | 0 | 20 | `0.0795 @ ep 10` | `0.9393 ± 0.1059` | `0.8801` | `0.946` | `0.940` | `0.892` |
| **K-Center** | 1 | 30 | `0.0780 @ ep 9` | `0.9620 ± 0.0399` | `0.9257` | `0.932` | `0.948` | `0.886` |
| **K-Center** | 2 | 40 | `0.0778 @ ep 8` | `0.9368 ± 0.1002` | `0.8754` | `0.949` | `0.923` | `0.879` |
| **K-Center** | 3 | 50 | `0.0934 @ ep 9` | `0.9420 ± 0.1035` | `0.8856` | `0.948` | `0.942` | `0.895` |
| **Random** | 0 | 20 | `0.0138 @ ep 8` | `0.9470 ± 0.1057` | `0.8958` | `0.937` | `0.950` | `0.893` |
| **Random** | 1 | 30 | `0.0069 @ ep 9` | `0.9403 ± 0.1176` | `0.8824` | `0.933` | `0.957` | `0.896` |
| **Random** | 2 | 40 | `0.0064 @ ep 21` | `0.9707 ± 0.0472` | `0.9427` | `0.956` | `0.951` | `0.911` |
| **Random** | 3 | 50 | `0.0073 @ ep 13` | `0.9519 ± 0.1033` | `0.9052` | `0.959` | `0.950` | `0.914` |

### 4.4 Seed 2 (`rs2` — Complete)

| Strategy | Round | `n_lab` | Best Val Loss (Epoch) | Test Macro-F1 (mean ± std) | Test Defect-F1 | Precision | Recall | Test IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SMILE** | 0 | 20 | `0.0174 @ ep 6` | `0.9394 ± 0.1099` | `0.8816` | `0.934` | `0.871` | `0.821` |
| **SMILE** | 1 | 30 | `0.0137 @ ep 9` | `0.9484 ± 0.1042` | `0.8992` | `0.961` | `0.884` | `0.854` |
| **SMILE** | 2 | 40 | `0.0299 @ ep 2` | `0.9388 ± 0.1051` | `0.8797` | `0.978` | `0.872` | `0.855` |
| **SMILE** | 3 | 50 | `0.0110 @ ep 7` | `0.9501 ± 0.1050` | `0.9018` | `0.974` | `0.919` | `0.897` |
| **K-Center** | 0 | 20 | `0.0670 @ ep 16` | `0.9191 ± 0.1239` | `0.8406` | `0.895` | `0.933` | `0.841` |
| **K-Center** | 1 | 30 | `0.1167 @ ep 13` | `0.9532 ± 0.0494` | `0.9085` | `0.915` | `0.941` | `0.865` |
| **K-Center** | 2 | 40 | `0.0929 @ ep 8` | `0.7319 ± 0.1824` | `0.5027` | `0.268` | `0.954` | `0.265` |
| **K-Center** | 3 | 50 | `0.0742 @ ep 9` | `0.9308 ± 0.1098` | `0.8635` | `0.912` | `0.958` | `0.877` |
| **Random** | 0 | 20 | `0.0093 @ ep 23` | `0.9440 ± 0.1016` | `0.8901` | `0.930` | `0.937` | `0.875` |
| **Random** | 1 | 30 | `0.0083 @ ep 8` | `0.9459 ± 0.1039` | `0.8941` | `0.904` | `0.960` | `0.871` |
| **Random** | 2 | 40 | `0.0114 @ ep 10` | `0.9628 ± 0.0645` | `0.9272` | `0.946` | `0.946` | `0.897` |
| **Random** | 3 | 50 | `0.0097 @ ep 16` | `0.9652 ± 0.0583` | `0.9328` | `0.896` | `0.964` | `0.867` |

---

## 5. Report 2 Priority Roadmap (Next Semester)

1. **Immediate Closure:** Push final docs + tag `v1.0-report1-frozen`, run CPU Otsu baseline (both polarities) and empty vs. non-empty mask breakdown.
2. **Cold-Start & Low-Budget Research Upgrade:** Pretrained/SSL features on the `4,091` unlabelled Carinthia-S images + **TypiClust** (Hacohen et al., ICML 2022) and **BADGE** (Ash et al., ICLR 2020) across **≥ 5 seeds** and higher budgets (`20 → 100+`, batch sizes `5 / 10 / 20`).
3. **Architecture & Full-Supervised Upper Bound:** Train a 1-run Full-Supervised Oracle (`4,091` images) + compare pretrained encoder U-Net/U-Net++ (`smp`) vs. AtomAI U-Net.
4. **Live Human-in-the-Loop (`CVAT` + `Micro-SAM`):** Measure real wall-clock human annotation time and compare U-Net pre-masking vs. Micro-SAM (Archit et al., *Nature Methods* 2025).
5. **Software/ML Engineering Refactor:** Modular `src/` package, YAML configs, MLflow/W&B tracking, `pytest` + GitHub Actions CI, and a Streamlit/Gradio SEM defect demo.
