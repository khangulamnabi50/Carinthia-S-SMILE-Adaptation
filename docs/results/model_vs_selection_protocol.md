# Paper 2: does the model or the choice of images matter more for small defects? (frozen before any run)

Written Dec 23 2026, before any model of this study was trained. Changes go in section 8 with date and what had been seen.

Code: `src/resnet_unet.py`, `experiments/kaggle_benchmark/` (`make_labelsets.py`, `model_vs_selection.py`, `model_vs_selection_stats.py`), tests in `tests/`.
Notebook: `notebooks/kaggle_model_vs_selection.ipynb`. Run steps: `experiments/kaggle_benchmark/TWO_PAPERS.md`.

**What is known at freeze time.** As in `sizeaware_protocol.md`: the new-split run is incomplete and no comparison on this split has been seen.

## 1. Question

Active-learning papers often change the model and the selection rule together. MALF, for example, differs from its random baseline in both
([doi 10.1016/j.aei.2024.103080](https://doi.org/10.1016/j.aei.2024.103080)). Here both are varied separately on the same label sets:

1. Do ImageNet weights plus a Dice term raise small-defect F1?
2. Does the small-defect deficit of SMILE's label sets shrink with that better model?

## 2. Design: 2 × 2 × 2, fully crossed

| Factor | Levels |
| :--- | :--- |
| Encoder start | random / ImageNet (torchvision ResNet18 `IMAGENET1K_V1`) |
| Loss | BCE / BCE + Dice (weight 1, per patch) |
| Label set | Random / SMILE of the new-split run |

* **One architecture for all cells:** U-Net with ResNet18 encoder (`segmentation_models_pytorch` 0.5.0, 14.3 M parameters). Comparing the old AtomAI U-Net
  with a pretrained ResNet would mix architecture and pretraining. For one seed, both starts share the decoder's initial weights.
* **Fixed label sets.** `docs/results/model_vs_selection/labelsets.csv`, written by `make_labelsets.py` from the ids stored by the new-split run. It holds
  seeds 10-19 at freeze time; **seeds 20-21 are appended from the same script when that run ends, before any model of this study is trained.** The notebook
  refuses the real run until all 12 seeds are present.
* Budgets **24, 50, 100**; seeds **10-21**. 4 models × 2 label sources × 3 budgets × 12 seeds = **288 models**.
* Everything else is unchanged from `al_pipeline.train_unet`: 128 px patches, 24 epochs, Adam 1e-3 with ×0.1 at epochs 8 and 16, final weights.
  Nothing is tuned per cell, so the numbers are not the best each model could reach.

## 3. Data and scoring

Split `split_g1.csv`: 1,000 test images (80 small, 871 large, 49 empty). Scoring `ign|50` as before. Weights are not stored (about 57 MB each); the
raw test predictions are, so every score can be recomputed.

## 4. Quantities

Small-defect F1 = mean per-image F1 over the 80 small test images, averaged over the three budgets. *Baseline* = random start + BCE. *Better model* =
ImageNet + BCE + Dice. *Deficit* = Random − SMILE label sets.

## 5. Tests (unit = seed, n = 12, paired)

| | Hypothesis | Test |
| :--- | :--- | :--- |
| **M1 (primary)** | better model > baseline, mean over both label sources | exact one-sided Wilcoxon, Holm over M1 and M2 |
| **M2 (primary)** | deficit is smaller with the better model than with the baseline | as M1 |
| Secondary | main effect of start; main effect of loss; start × loss | exact two-sided, Holm over three |

**Descriptive:** the selection effect (deficit averaged over the four models) next to the model effect, and their difference, with intervals. "The model matters
more" may be written only if the 95 % paired-t interval of *model effect − selection effect* lies above 0, and must be marked as descriptive.
Large-defect F1, empty images, pooled IoU, per-budget values. Sensitivity: no 50 px filter; without grey-mask images.

**Rules against bias.** Fixed sample size, no early stop. Nothing is compared until all 288 models are complete and valid. No model is dropped for a poor score.

**Power.** No earlier run used these models, so the spread is unknown. Exact one-sided Wilcoxon, n = 12, normal differences: at SD 0.05 a true effect of 0.04 is found
with probability 0.81 (at 0.05) or 0.67 (at 0.025, the first Holm step). M2 is a difference of differences and noisier; at SD 0.13 even a shrink of 0.12
is found with 0.81 at 0.025. A missing M2 result is weak evidence.

## 6. Reading the outcome

| M1 | M2 | Message |
| :--- | :--- | :--- |
| yes | yes | The better model helps small defects and makes the result depend less on how images were chosen. |
| yes | no | The better model helps; that it shrinks the deficit is not shown. |
| no | yes | Unusual; report the cells, no headline. |
| no | no | Neither shown under this training recipe. Report intervals. |

If the baseline model shows no deficit at all, M2 has nothing to shrink; say so and report M1.

## 7. Limits, relation to Paper 1, closest work

* One dataset, one encoder size, one recipe. Masks were made with SAM2 and checked by experts, so SAM-based models are left out on purpose.
* **Different question from Paper 1** (`sizeaware_protocol.md`: how to choose images). The SMILE and Random label sets are shared; each paper must cite the
  other and state this. No result is reported as new twice.
* That pretrained encoders save labels is **not** new: Tegetmeyer-Kleine et al. ([arXiv 2608.27162](https://arxiv.org/abs/2608.27162)) show it for SEM cracks. The Dice loss is
  from V-Net ([arXiv 1606.04797](https://arxiv.org/abs/1606.04797)), Dice + cross-entropy is nnU-Net's default ([arXiv 1809.10486](https://arxiv.org/abs/1809.10486)).
  Our claim is limited to the crossed comparison with label selection, measured on small defects.

## 8. Amendment log

| Date | Change | Results seen? |
| :--- | :--- | :--- |
| 2026-12-23 | Protocol frozen | none: no model of this study trained; no comparison on this split seen |
| 2026-12-23 | **Amendment 1, order of runs only** (approved by Anurag). The 240 models of seeds 10-19 may be trained before the label sets of seeds 20-21 are appended (replaces that condition in section 2). Part 2 (seeds 20-21, 48 models) runs with the same code commit once the new-split run has ended. Reason: GPU time is available now. The label sets of seeds 20-21 come from the frozen new-split code, which never sees a model of this study. Seeds, models, recipe, scoring, tests and the rule "nothing is compared until all 288 models are complete and valid" are unchanged. The notebook stops if a label set of seeds 10-19 ever differs from the frozen file. | none: no model of this study trained; no comparison on this split seen |
| 2026-12-25 | **Amendment 2, part 2 and what is now known** (part 2 asked for by Anurag; details below the table). The label sets of seeds 20-21 are appended with `make_labelsets.py`; the 20 sets of seeds 10-19 are unchanged. The notebook reads them from a new `LABELS_COMMIT`, stops if the 240 models of part 1 are not attached, and is otherwise unchanged. Code commit, seeds, models, recipe, scoring and tests are unchanged. | 240 models of part 1 trained and checked for validity only, no comparison made; the new-split SMILE and Random results of the older AtomAI U-Net **have been seen** |

**Amendment 2, details**

1. **New-split results.** They were analysed on Dec 24, after this protocol was frozen and after part 1 was trained. With the AtomAI U-Net, SMILE's small-defect
   deficit was not confirmed (SMILE − Random −0.017 ± 0.050, 9/12 seeds lower, one-sided p = 0.102). If the baseline of this study shows no deficit
   either, M2 has nothing to shrink (section 6). Hypotheses, order and thresholds are kept.
2. **Accounts.** All 288 models run on the Kaggle account of Anurag's brother, who runs them himself. Of the new-split runs that supplied the label sets, seeds
   10-19 ran on Anurag's account and seeds 20-21 on his brother's.
3. **Labels and training images.** Part of the labelled images is a validation split that never updates the weights: 24 labels = 18 training + 6 validation images,
   50 = 39 + 11, 100 = 77 + 23. All cells have the same counts. The paper must report both numbers.
4. **Shared weights.** The features SMILE used and the ImageNet start of the encoder are the same ResNet18 weights. This could favour or hurt SMILE label
   sets with the ImageNet start, so M2 cannot separate the two.
5. **Known wrong masks.** The 12 images listed in the new-split analysis (test: 371, 454, 3006, 3264, all large) stay in, as in the parent runs.
