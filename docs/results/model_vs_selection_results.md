# Model or selection: results

Runs Dec 23-25 2026, commit `cf5de41`, label sets from commit `8983b31`, Kaggle T4 x2, two parts. Protocol, frozen before the run: `model_vs_selection_protocol.md`. All tables:
`model_vs_selection/model_vs_selection_summary.md`, all numbers: `model_vs_selection/stats.json` (both written by the frozen `model_vs_selection_stats.py`).
`smile` means the label sets of our **iterative SMILE-style selection**, not of the authors' implementation (`newsplit_results.md`, section 5).

## 1. Validity

288 of 288 models are valid: 4 models × 2 label sources × 3 budgets (24, 50, 100) × 12 seeds (10-21). No loss was NaN. M1 and M2 were computed again by a second script; both agree to
four decimals. The new-split results of the older AtomAI U-Net were known before part 2 (seeds 20-21) was trained (protocol, amendment 2).

## 2. Pre-registered result (small-defect F1, mean over 24, 50 and 100 labels, 12 paired seeds)

"Pre-registered" means committed to this repository before training, not publicly registered.

| | Contrast | Mean ± SD [95 % paired-t CI] | Seeds above 0 | Holm p | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M1** | ImageNet + BCE + Dice − random start + BCE | +0.0391 ± 0.0359 [+0.0163, +0.0619] | 10/12 | .0049 (one-sided) | **confirmed** |
| **M2** | the deficit (Random − SMILE-style) is smaller with the better model | +0.0239 ± 0.0611 [−0.0149, +0.0627] | 8/12 | .1167 (one-sided) | not shown |
| Secondary | ImageNet start, main effect | +0.0080 ± 0.0257 [−0.0083, +0.0243] | 8/12 | .3394 (two-sided) | not shown |
| Secondary | Dice term, main effect | +0.0311 ± 0.0160 [+0.0210, +0.0413] | 11/12 | .0029 (two-sided) | higher |
| Secondary | start × loss | −0.0376 ± 0.0400 [−0.0630, −0.0122] | 3/12 | .0420 (two-sided) | shown, close to .05 |

**Reading (protocol, section 6: M1 yes, M2 no).** The better model helps small defects; that it shrinks the deficit is not shown. "Better model" is the protocol's name for one recipe: ImageNet + BCE + Dice
improved small-defect F1 over random start + BCE. A main effect of the ImageNet start was not shown.

* **M2 had little to shrink.** With the baseline model the deficit itself is +0.0352 [−0.0044, +0.0747].
* **Descriptive only:** model effect − selection effect is +0.0213 [+0.0085, +0.0342]. The protocol then allows "the model matters more", marked as descriptive. It holds for these
  models and label sets only, does not show that model choice matters more than image selection in general, compares with a deficit that was not confirmed, and must not be a title or main claim.

## 3. Where the gain comes from

| Model | Small F1, Random labels | Small F1, SMILE-style labels |
| :--- | ---: | ---: |
| random start, BCE (baseline) | 0.8106 | 0.7755 |
| random start, BCE + Dice | **0.8445** | **0.8415** |
| ImageNet, BCE | 0.8307 | 0.8090 |
| ImageNet, BCE + Dice ("better model") | 0.8378 | 0.8265 |

Exploratory, not in the protocol, no correction (numbers: `posthoc_checks.md`):

* Dice adds +0.0499 [+0.0287, +0.0712] from a random start and +0.0123 [+0.0035, +0.0211] with the ImageNet start. Quote both numbers.
* ImageNet + Dice is not better than random start + Dice on small defects: −0.0108 [−0.0224, +0.0008]. **Do not credit ImageNet for the small-defect gain.**
* On large defects ImageNet + Dice is higher than random start + Dice: +0.0057 [+0.0042, +0.0071], 12/12 seeds.

## 4. Sensitivity

| | M1 | M2 |
| :--- | :--- | :--- |
| without the 50 px filter | +0.0323 [+0.0143, +0.0504], p = .0007 | +0.0059 [−0.0280, +0.0399], p = .2593 |
| without grey-mask images | +0.0400 [+0.0197, +0.0603], p = .0012 | +0.0204 [−0.0137, +0.0544], p = .1167 |
| leaving out one seed (exploratory) | p at most .0049 | p from .034 (without seed 17) to .207 |

p-values are one-sided and uncorrected. Exploratory: without the 50 px filter the baseline deficit falls from +0.0352 to +0.0147 [−0.0188, +0.0482]. The last row and this
value are in `posthoc_checks.md`.

## 5. Limits

* **M1 compares two whole recipes.** It changes the encoder start and the loss together, so it does not separate them. The secondary tests do: Dice is shown, the ImageNet start is not.
* **M2 is inconclusive, not negative.** It is a difference of differences with 12 seeds, and the protocol calls a missing result weak evidence. It does not show that the recipe cannot shrink the deficit.
* **Seeds are the unit.** The intervals show variation between seeds on one fixed test set, not the choice of the 80 small test images.
* **Three label budgets only** (24, 50, 100). The results must not be extended to much smaller or larger budgets.
* **Shared weights.** The SMILE-style features and the ImageNet start of the encoder are the same ResNet18 weights. This may help or hurt these label sets, and M2 cannot separate it.
* **Two failed models.** ImageNet + Dice on SMILE-style labels (seeds 11 and 18, 50 labels) marks false defects on 21 and 28 of the 49 empty images. They stay in and explain the empty-image F1 of 0.9722 in that cell.
* **Validation labels.** 24 labels are 18 training + 6 validation images, 50 are 39 + 11, 100 are 77 + 23. The validation loss is only logged.
* **Steps per epoch grow with the labels** (112, 243, 256 at 24, 50, 100), so trends over budgets mix labels and training length.
* **One untuned recipe.** Nothing was tuned per cell; the numbers are not the best each model could reach.
* **Shared test images.** The same 80 small test images serve H1 (`newsplit_results.md`) and the size-aware study. A Holm correction over the five primary tests, computed post hoc as a sensitivity
  check (`posthoc_checks.md`), gives M1 p = .012 and M2 p = .227.
* The network (ResNet18 U-Net) differs from the AtomAI U-Net of the other studies, so scores must not be compared across them.
* One dataset, in-distribution, 12 seeds. The masks were made with SAM2 and checked by experts.
