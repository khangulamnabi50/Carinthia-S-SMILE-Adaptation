# Navaratna et al. → Carinthia-S: Faithful Replication Map

**Date:** 13 Dec 2026
**Sources checked (sirf yahi, kuch bhi guess nahi):**

- **[P]** Paper: Navaratna et al., *Efficient Semi-Automated Material Microstructure Analysis Using Deep Learning: A Case Study in Additive Manufacturing*, arXiv:2603.13831v1 (14 Mar 2026). Page numbers = PDF page footer.
- **[R]** Official repo: `MI-LAB-IITM/Semi_Automated_AM_Defect_Analysis_Framework`, commit `3e4b0f6` (18 Mar 2026). Poori git history (Feb 21 → Mar 18 2026) bhi check ki.
- **[C]** Carinthia-S paper: Krishnamoorthy et al., *Sci. Rep.* 16:17881 (2026) — sirf dataset description ke liye.
- **[A]** Anurag ka Phase 1 code: `smile_core.py`, `al_pipeline.py` + is repo ke `README.md`, `KNOWN_ISSUES.md`, `HANDOFF_Carinthia_SMILE_Results.md`.

**Tags:** ✅ = source me likha hai · ⚠️ INFERRED = source se andaza, likha nahi hai · ❌ = source me nahi mila

---

## 0. Short answer (TL;DR)

1. **Stage 1 (defect detection / SMILE AL): haan, ~80% same execution follow ho sakta hai**, lekin kuch deviations *forced* hain (image size, GT masks pehle se hain, feature extractor paper me likha hi nahi). Inko paper me justify karna padega.
2. **Stage 2 (classification + process map): as-is NAHI ho sakta.** Carinthia-S me etched/polished image pairs aur laser power / scan speed jaise process parameters exist hi nahi karte.
3. **Sabse important correction:** humari pehli belief galat thi. **Official repo me SMILE ke liye ResNet18 features NAHI hain.** ResNet18 (ImageNet) sirf Stage 2 classifier me hai (`Defect Classification/Classification_training.ipynb`). SMILE demo notebook dummy `make_blobs` data (10-d) pe chalta hai. Paper main text bhi feature extractor ka naam nahi leta (sirf "feature embeddings", p.3 & p.5). Isliye `KNOWN_ISSUES.md` ki ek row is PR me theek ki hai.
4. Paper ka **Supporting Information (SI)** (hyperparameters, loss curves) PDF me nahi hai aur arXiv abs page pe alag file nahi dikhi. Feature extractor + SI ke liye corresponding author (Rohit Batra, email paper p.1 pe) ko mail karna best authentic route hai.

---

## 1. Navaratna ne exactly kya kiya (step-by-step)

| # | Step | Paper me kya likha hai [P] | Repo me kya hai [R] |
|---|------|-----------------------------|---------------------|
| 1 | Dataset (Stage 1) | 67 polished optical images (Inconel 625, Al7075, HK30) training ke liye + 30 alag polished images independent test set. Magnification 5×/10×/50×, image sizes vary karte hain. ✅ Sec 2.1, p.3 | `SMILE_dataset.pkl` = sirf **24** SMILE-selected images + masks (LFS file). Notebook output me ek image ka shape `(1536, 2048)`. ✅ `Defect Detection/Segmentation_training.ipynb` cells 4–7. Baaki 43 pool images aur 30 test images repo me **nahi** hain. ❌ |
| 2 | Task | Binary semantic segmentation: saare defects = 1 foreground class. ✅ Sec 2.2, p.3–4 | `Segmentor(model='Unet', nb_classes=1)` ✅ notebook cell 24 |
| 3 | SMILE features | "feature embeddings" — **kaunsa network/feature, yeh likha nahi**. ❌ p.3, p.5 | **Kahin nahi.** SMILE demo `make_blobs(n_samples=5000, centers=6, n_features=10)` use karta hai. ✅ `Coreset Algorithm (SMILE)/SMILE_notebook.ipynb` cell 1. Git history ke saare versions me bhi yahi. ❌ ResNet18 sirf Stage 2 me (`Classification_training.ipynb`, `make_resnet18`). |
| 4 | SMILE embedding | Poore unlabeled set ko t-SNE se 2D me project kiya. ✅ p.5 | Demo: `TSNE(n_components=2, perplexity=30, random_state=42)` ✅ SMILE_notebook cell 2 |
| 5 | SMILE clustering | K-means; number of clusters **silhouette score** se. ✅ p.5 | `SMILE(n_clusters=6, k=4)` default — **fixed** clusters, silhouette code nahi hai. ✅ `SMILE.py`. Demo: `n_clusters=6, k=10`. |
| 6 | Cluster ranking | Har cluster ka spread = ‖(σx, σy)‖₂; clusters descending spread me rank. ✅ p.5 | Readme me formula hai ✅ `Coreset Algorithm (SMILE)/readme.md`. `SMILE.py` me ranking **implement nahi** (docstring me literally "xxxxx"). ❌ |
| 7 | Within-cluster selection | LHS with maximin criterion. ✅ p.5 | Strict LHS: cluster ko normalize karke k×k grid, har row/column me ek bin (saare k! permutations try), maximin tuple se best; fail ho to relaxed: har non-empty bin ka pehla point, C(candidates, k) me maximin. Cluster me < k points ho to **skip**. ✅ `SMILE.py` |
| 8 | Rounds × batch | **6 rounds, har round 4 images** → total 24 images. ✅ p.5, p.8 ("24 images (across six active learning rounds)") | `SMILE(n_clusters=6, k=4)` = 6×4 = 24. ⚠️ INFERRED: round *r* = spread-rank *r* wala cluster ke 4 images. Yeh repo/paper me explicitly nahi likha. |
| 9 | SMILE kab chalta hai | "complete set of unlabeled images was first projected" ✅ p.5 | ⚠️ INFERRED: ek hi baar (static coreset) chalta hai, har round model se naye features nahi nikalte. Paper me per-round re-embedding ka zikr nahi hai. |
| 10 | Initial labels | Pehla chhota subset manually annotate kiya, phir model predictions → CVAT me correct → training set me add → retrain, convergence tak. ✅ p.4 | Deployment readme me same 5-step loop. ✅ `Deployment (Docker, CVAT, Nuclio)/readme.md`. **AL loop ka code nahi hai.** ❌ |
| 11 | Per-round split | Har round me **1 image randomly test ke liye alag**, baaki se patches. ✅ p.5 | `train_test_split(..., test_size=0.01, random_state=120)` → 23 train, 1 test ✅ notebook cells 9–12 |
| 12 | Patches | 256×256 patches, **500 patches per training image**, AtomAI se. ✅ p.5 | `extract_patches_(..., patch_size=256, num_patches=500, random_state=42)` → 23×500 = 11,500 patches ✅ cells 15–18 |
| 13 | Train/val split | Patches ka 80/20 train/val split. ✅ p.5 | `train_test_split(images_all, labels_all, test_size=0.2, random_state=42)` **patch-level** (same image ke patches dono taraf ja sakte hain) ✅ cell 21 |
| 14 | Augmentation | "random rotations and spatial transformations" ✅ p.5 | AtomAI `datatransform`: gauss noise [20,100], poisson [30,40], salt&pepper [1,10], contrast [5,14], blur [1,40], zoom 1.1, rotation=True, seed 42. ✅ cell 20. (Paper sirf rotation/spatial bolta hai; repo me noise/blur/contrast bhi hai.) |
| 15 | U-Net | AtomAI U-Net (Ziatdinov et al. ref [50]). ✅ p.5 | AtomAI default `Unet`: printed model me first conv `Conv2d(1, 16, ...)`, LeakyReLU + BatchNorm. ✅ cell 25 |
| 16 | Loss | Binary cross-entropy. ✅ p.5 | AtomAI Segmentor nb_classes=1 (loss arg explicitly nahi diya). ⚠️ INFERRED: AtomAI default = BCE for 1 class. |
| 17 | Training schedule | Early stopping use kiya; detailed hyperparameters **SI me** (SI hamare paas nahi). ✅ p.5 | `training_cycles=5000, batch_size=16, ES=True, patience=100, tolerance=1e-4, full_epoch=True, auto_thresh=True, swa=False`, `lr_scheduler = [1e-3]*20 + [1e-4]*20 + [1e-5]*20`. ✅ cells 26–27. Logged run: **early stop @ epoch 197, best weights epoch 96 restore**. ✅ cell 27 output. ⚠️ INFERRED: epoch 60 ke baad AtomAI last LR (1e-5) hold karta hai — notebook comment "1e-5 for the rest" yahi kehta hai. |
| 18 | Ensemble (baseline) | Uncertainty baseline: **10 U-Net ensemble**, pixel-level uncertainty → image-level average; highest uncertainty images select. ✅ p.5 | **Nahi hai.** ❌ |
| 19 | Manual (baseline) | Visual inspection se defect size/shape/contrast ke groups, groups se subsets. ✅ p.5 | Nahi hai (human process). ❌ |
| 20 | Otsu (baseline) | Classical Otsu thresholding evaluate kiya: macro F1 **0.83** vs SMILE final round **0.94**. ✅ Sec 3.1, p.6–7; Fig. 2a dashed line | Nahi hai. ❌ |
| 21 | Random baseline | **Paper me Random selection baseline nahi hai.** ❌ | Nahi hai. ❌ |
| 22 | Test set | Fixed 30 unetched polished images, saari strategies ke liye same. ✅ p.5 | Test images repo me nahi. ❌ |
| 23 | Metrics | Precision, recall, **macro F1** (defect + background ka average). Error bars = ±1σ over **30 test images** (seeds nahi). ✅ p.5, p.6 Fig. 2 caption | Notebook `calculate_metrics`: sklearn **binary** F1 (sirf defect class), precision, recall, IoU, Dice, `zero_division=1`, threshold 0.5. ✅ cells 38–44. ⚠️ Paper "macro F1" bolta hai, repo code binary F1 compute karta hai — inconsistency. |
| 24 | Seeds | Multiple seeds ka zikr nahi. ⚠️ INFERRED: har strategy ka ek hi run. | — |
| 25 | Headline numbers | Abstract: macro F1 0.74 → **0.93** (p.1). Sec 3.1: SMILE final **0.94** (p.6). ⚠️ Paper ke andar 0.93 vs 0.94 mismatch hai — dono jagah quote karte waqt page number do. | Repo notebook ek single test image pe: F1 0.8917, IoU 0.8046 (cell 44) — yeh paper ka 30-image result nahi hai. |
| 26 | Coverage analysis | Selected 24 images vs full data embedding distribution ka **Wasserstein distance**: Manual 0.96, Ensemble 0.84, SMILE 0.82. Isomap (Fig. 3a) + t-SNE (Fig. 3b). ✅ p.7–8 | Nahi hai. ❌ |
| 27 | Interpretability | Grad-CAM, final SMILE model ki pre-final conv layer. ✅ p.8, Fig. 3c | Nahi hai. ❌ |
| 28 | HITL tool | CVAT + Nuclio serverless + Docker; model predictions CVAT me, expert missing defects add / false detections remove karta hai. ✅ p.5–6 | Poora deployment: `docker-compose.yml`, `Dockerfile`, `Nuclio/function.yaml`, `model_handler.py` (threshold 0.5, contours → CVAT masks). ✅ Readme khud bolta hai yeh **OPTIONAL** hai, results iske bina reproduce ho sakte hain. |
| 29 | Time saving | **3 student annotators × 5 representative images**, full manual vs model-assisted (final SMILE model) in CVAT. Manual 140/105/93 min, model 56/35/28 min; mean 112.67 vs 39.67 → ~65%. ✅ Sec 3.1 p.8, Table 1 | Nahi hai. Demo video link readme me. |
| 30 | Stage 2 | Polished + **etched** pairs (same FOV), masks transfer, OpenCV contours, 128×128 patches (bade defects: bbox + 10 px pad → resize), 233 patches from 16 Inconel 625 images, 23 test; ResNet-type CNN ImageNet-pretrained + focal loss; Porosity vs LoF; accuracy 0.87, macro F1 0.86; CoCrMo pe direct transfer; process maps (laser power, scan speed). ✅ Sec 2.3 p.6, Sec 3.2 p.8–10 | `make_resnet18` (ImageNet weights, conv1 ko 1-channel me average), Adam lr 1e-4, batch 32, 50 epochs, FocalLoss(gamma=1), stratified 80/20 split. ✅ `Classification_training.ipynb` |

---

## 2. Repo vs sirf-paper (kya code me hai, kya nahi)

**Repo me hai (aur use kar sakte ho):**
- `SMILE.py` — clustering + strict/relaxed LHS-maximin (fixed n_clusters; silhouette aur spread ranking code me nahi).
- Segmentation notebook — **sirf final model** ki training, 24 SMILE images pe (koi AL loop nahi). Sab exact hyperparameters yahin se milte hain (row 12–17).
- CVAT + Nuclio deployment files.
- Stage 2 classifier notebook + `class_model.pth`, `seg_model.pth` (LFS).

**Sirf paper me (code nahi):**
- SMILE ka feature extractor (paper me bhi naam nahi ❌).
- Silhouette-based k, spread ranking ka code, round-wise schedule.
- Active learning loop (6 × 4), har round ki training.
- 10-U-Net ensemble baseline, Manual baseline, Otsu baseline.
- 30-image test evaluation, macro F1 curves (Fig. 2a).
- Wasserstein, Isomap, Grad-CAM.
- Annotation time study.
- SI hyperparameters/loss curves.

Toh humari belief "repo me sirf 24-image coreset demo hai" **aadhi sahi** thi: 24-image dataset + final-model training notebook + Stage 2 + CVAT hai; AL loop/baselines/test eval nahi hain.

---

## 3. Har step: Phase 1 match / deviate / not possible

**Legend:** 🟢 Match · 🟡 Deviation (justify karna hoga) · 🔴 Carinthia-S pe as-is possible nahi

| # | Step | Navaratna [P/R] | Phase 1 [A] | Status / note |
|---|------|------------------|-------------|---------------|
| 1 | Data | 67 pool + 30 test, optical, 1536×2048 (varied) | 4,091 pool + 500 test, SEM, 256×256, seed 42 | 🔴/🟡 Material change hi research hai. Image size forced hai. 500 test > 30 = better, justify easy. |
| 2 | Task | binary seg | binary seg | 🟢 |
| 3 | SMILE features | **unspecified** | AtomAI U-Net `net.bn` (256-d), round 0 pe **untrained** U-Net | 🟡 Paper unspecified hai, toh koi bhi choice "deviation" nahi balki "disclosed choice" hai. Lekin random-init features defensible nahi. |
| 4 | Embedding | t-SNE 2D | StandardScaler → PCA 50 → t-SNE (perp 30, init pca) | 🟡 minor (PCA pre-step) |
| 5 | Clusters | silhouette [P] / fixed 6 [R] | silhouette, k ∈ [2,10] | 🟢 paper ke saath match; repo se alag |
| 6 | Ranking | spread desc | spread desc + round-robin quota | 🟡 quota allocation apna design hai |
| 7 | LHS-maximin | grid-permutation strict LHS + relaxed fallback; first point per bin [R] | 200 random LHS designs, max min-distance, Hungarian snap to real points | 🟡 algorithm alag hai — official `SMILE.py` directly use karna better |
| 8 | Static vs per-round | ⚠️ static (inferred) | per-round re-embedding with current model | 🟡 |
| 9 | Budget | 6 rounds × 4 = 24 | 20 + 3×10 = 50 | 🟡 |
| 10 | Labels in AL | Model prediction → human CVAT correction | GT mask simply "reveal" | 🔴 GT pehle se hai, toh loop **simulated** hai. Selection/learning-curve ke liye valid; time saving claim ke liye nahi. |
| 11 | 1 image held out per round | haan | nahi (image-level 80/20 val) | 🟡 |
| 12 | Patches | 500 × 256 px | 200 × 128 px, `fg_prob=0.5` (defect-centred crops) | 🟡 256 px image pe 256 patch = poori image. `fg_prob=0.5` paper me nahi hai (paper-style = 0.0). |
| 13 | Val split | patch-level 80/20 | image-level 80/20 | 🟡 Phase 1 ka zyada sahi hai (no leakage), lekin faithful nahi. |
| 14 | Augmentation | AtomAI datatransform (noise, blur, contrast, zoom, rotation) | rot90, flip, brightness/contrast jitter | 🟡 |
| 15 | U-Net | AtomAI Unet default (16 first-layer filters) | AtomAI Unet `nb_filters=32` (2.37M params) | 🟡 filters double |
| 16 | Loss | BCE | BCE (`dice_weight=0`) | 🟢 |
| 17 | Schedule | ≤5000 epochs, patience 100, LR 1e-3→1e-4→1e-5 every 20 ep, batch 16, best-ckpt restore | 24 epochs, LR decay (8,16), patience 99, batch 32, final-epoch (v1) / best-ckpt (v2), `max_samples_per_epoch=8192` | 🟡 compute ki wajah se. v2 ne dikhaya best-ckpt chhote val pe unstable hai. |
| 18 | Ensemble baseline | 10 U-Nets | nahi | 🟡 missing — paper ka main baseline |
| 19 | Manual baseline | visual grouping | nahi | 🟡 missing |
| 20 | Otsu | haan | PR #1 me code, real-data numbers pending | 🟢 (pending run) |
| 21 | Random / K-Center | nahi | haan | ➕ Extra (accha hai, standard AL baseline) |
| 22 | Metric | macro F1 ± σ over test images, P, R | macro F1 mean±std, defect F1, P/R/IoU micro-pooled | 🟢 macro match. Defect F1 extra (2.5% defect pixels me macro F1 inflated). |
| 23 | Seeds | 1 run (inferred) | 3 seeds | ➕ better than paper |
| 24 | Wasserstein / Isomap / Grad-CAM | haan | nahi (embeddings `selection_roundXX.npz` me save hain) | 🟡 easy to add |
| 25 | Time saving | 3 annotators × 5 images, wall-clock | connected-component edit proxy | 🔴 proxy ≠ time. Live study possible hai lekin humans + local Docker chahiye. |
| 26 | Stage 2 | etched context + process params | nahi | 🔴 Carinthia-S me etched pairs/process params nahi. [C] ke hisaab se dataset me CSV labels 1–6 hain (class 6 = majority, non-defective). Ek adapted defect-type classifier ban sakta hai, but "as-is" nahi. |

---

## 4. Recommended "faithful replication" protocol (conference paper)

Idea: **Protocol F (faithful)** = jitna possible paper/repo jaisa, primary result. **Phase 1 setup** = extension/ablation ke roop me rakho.

**F1. SMILE — official code use karo**
- `SMILE.py` official repo se **unchanged** import karo (MIT license, cite karo). Apna re-implementation sirf ablation.
- Features: paper unspecified hai → **frozen ImageNet ResNet18, global-avg-pool 512-d**, poore 4,091 pool pe **ek baar**. Justification: (a) paper feature extractor specify nahi karta, (b) same paper Stage 2 me ImageNet ResNet18 use karta hai, (c) round 0 pe random U-Net features ka problem hat jaata hai. Clearly likho "our choice, not specified by the authors". (Author se confirm ho jaye to wahi use karo.)
- t-SNE 2D (perplexity 30, sklearn default jaisa demo me).
- k: silhouette se choose (paper). Repo default 6 ko ablation me rakho.
- Schedule: 6 rounds × 4 images. Clusters spread-desc order me; ⚠️ round *r* = rank-*r* cluster se 4 images (inferred — paper me likho "our reading of the method").
- Note: agar silhouette 6 se kam clusters de, ya cluster < 4 points ka ho (repo skip karta hai), to fallback rule pehle se likh do.

**F2. U-Net training — repo notebook ke exact settings**
- `aoi.models.Segmentor(model='Unet', nb_classes=1)` default filters.
- `datatransform` same params (row 14).
- `batch_size=16, ES=True, patience=100, tolerance=1e-4, full_epoch=True, auto_thresh=True`, LR `[1e-3]*20+[1e-4]*20+[1e-5]*20`.
- Har round: 1 image held out, patch-level 80/20 split. Note: 4 images/round pe image-level val split practically possible hi nahi (1 test + 3 train), isliye yahan repo wala split hi follow karo aur leakage ko limitation me likho.
- **Forced deviation — patch size:** 256×256 images pe 256 patch = poori image. Option: 128×128 × 500 patches/image, uniform crops (`fg_prob=0`). Justify: same relative-crop idea (paper ka 256 patch 1536×2048 image ka chhota hissa tha).
- **Compute risk:** paper run 197 epochs tak gaya (row 17). T4 pe ek round ka time pehle measure karo; agar budget se bahar ho to epoch cap lagao aur deviation likho. Main koi time estimate nahi de raha kyunki measure nahi kiya.

**F3. Baselines (paper ke)**
- Otsu: PR #1 wala code (dono polarity) — 500 test pe macro F1 ± σ.
- Ensemble: 10 U-Nets, pixel uncertainty → image mean → top-4. Sabse costly part. Agar 10 possible na ho to fewer models aur explicit justification.
- Manual: Carinthia-S me human visual grouping ki jagah **CSV class labels (1–6) se stratified pick** ek "domain-knowledge proxy" ho sakta hai. Yeh deviation hai — paper me clearly likho. (Labels ka per-image mapping pehle verify karo.)
- Extra (paper me nahi, lekin reviewers maangte hain): Random, K-Center. Phase 1 se already hai.

**F4. Evaluation**
- Fixed 500 test images (paper ke 30 se zyada — justify easy).
- Primary: macro F1 mean ± σ over test images (paper jaisa). Saath me defect-F1 aur IoU (imbalance ki wajah se). Empty-mask images alag report karo (PR #1 breakdown).
- ≥3 seeds (paper se zyada); seeds ko significance claim na banao.
- Wasserstein distance (24 selected vs full pool embedding), Isomap + t-SNE plots, Grad-CAM.

**F5. HITL / time saving**
- Loop simulated hai (GT reveal) — paper me saaf likho.
- Time claim chahiye to: repo ka CVAT + Nuclio deploy (local Docker), 3 annotators × 5 test images, manual vs model-assisted, Table 1 jaisa. Warna edit-proxy ko sirf "proxy" bolo, 65% se compare mat karo.

**F6. Stage 2**
- Conference paper me **out of scope** rakho (ya "adapted Stage 2" future work). "Only replace material" Stage 2 pe lagu nahi ho sakta kyunki input modality (etched images) aur output target (process params) dataset me nahi.

### Deviations jo paper me justify karne hi padenge
1. Material / imaging modality (optical AM → SEM wafer) — yahi contribution hai.
2. Image size 256×256 → patch size 128.
3. SMILE feature extractor choice (paper unspecified).
4. Simulated annotation (GT pre-exists).
5. Test set 500 vs 30.
6. Manual baseline proxy (agar kiya).
7. Ensemble size (agar 10 se kam).
8. Training epochs cap (agar lagaya).
9. Stage 2 omitted.

---

## 5. Professor ke liye ek line

"Stage 1 ka execution paper + official repo ke settings ke saath follow kar rahe hain, sirf material (Carinthia-S SEM) badla hai; 4 forced deviations hain (image size, unspecified feature extractor, simulated annotation, larger test set) jo justify kiye hain. Stage 2 dataset me etched images/process parameters na hone se as-is possible nahi."

## 6. Open questions (author se poochho)

1. SMILE ke features kis model/layer se the? Har round re-embed kiya ya ek baar?
2. Round *r* me kaunse cluster se images li gayi (spread order = round order)?
3. SI file kahan milegi (hyperparameters, loss curves)?
4. Reported metric macro F1 tha ya binary F1 (repo code binary compute karta hai)? 0.93 (abstract) vs 0.94 (Sec 3.1) kaunsa final hai?
5. Ensemble ke 10 U-Nets same data pe alag seeds the ya bootstrap?
