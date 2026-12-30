# Model or selection: results

Runs Dec 23-25 2026, commit `cf5de41`, label sets from commit `8983b31`, Kaggle T4 x2, two parts. Protocol, frozen before the run: `model_vs_selection_protocol.md`. All tables:
`model_vs_selection/model_vs_selection_summary.md`, all numbers: `model_vs_selection/stats.json` (both written by the frozen `model_vs_selection_stats.py`).
`smile` means the label sets of our **iterative SMILE-style selection**, not of the authors' implementation (`newsplit_results.md`, section 5).

## 1. Validity

288 of 288 models are valid: 4 models × 2 label sources × 3 budgets (24, 50, 100) × 12 seeds (10-21). No loss was NaN. M1 and M2 were computed again by a second script; both agree to
four decimals. The new-split results of the older AtomAI U-Net were known before part 2 (seeds 20-21) was trained (protocol, amendment 2).
Part 1 (240 models) was checked for validity only; nothing was compared until all 288 models were complete. All models ran on one Kaggle account, not the one of new-split seeds 10-19 (amendment 2).
The training logs show single-model test scores.

## 2. Pre-registered result (small-defect F1, mean over 24, 50 and 100 labels, 12 paired seeds)

"Pre-registered" means committed to this repository before training, not publicly registered.

| | Contrast | Mean ± SD [95 % paired-t CI] | Bootstrap 95 % CI | Seeds above 0 | Holm p | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M1** | ImageNet + BCE + Dice − random start + BCE | +0.0391 ± 0.0359 [+0.0163, +0.0619] | [+0.0198, +0.0586] | 10/12 | .0049 (one-sided; raw .0024) | **confirmed** |
| **M2** | the deficit (Random − SMILE-style) is smaller with the better model | +0.0239 ± 0.0611 [−0.0149, +0.0627] | [−0.0111, +0.0557] | 8/12 | .1167 (one-sided; raw .1167) | not shown |
| Secondary | ImageNet start, main effect | +0.0080 ± 0.0257 [−0.0083, +0.0243] | [−0.0057, +0.0218] | 8/12 | .3394 (two-sided) | not shown |
| Secondary | Dice term, main effect | +0.0311 ± 0.0160 [+0.0210, +0.0413] | [+0.0222, +0.0396] | 11/12 | .0029 (two-sided) | higher |
| Secondary | start × loss | −0.0376 ± 0.0400 [−0.0630, −0.0122] | [−0.0590, −0.0161] | 3/12 | .0420 (two-sided) | shown, close to .05 |

Holm over M1 and M2, and over the three secondary tests. Descriptive, no test:

| | Mean ± SD [95 % paired-t CI] | Bootstrap 95 % CI | Seeds above 0 |
| :--- | :--- | :--- | :--- |
| selection effect: Random − SMILE-style, mean over the four models | +0.0178 ± 0.0292 [−0.0008, +0.0363] | [+0.0019, +0.0331] | 8/12 |
| model effect (M1) − selection effect | +0.0213 ± 0.0203 [+0.0085, +0.0342] | [+0.0104, +0.0323] | 9/12 |
| Random − SMILE-style with random start + BCE (baseline deficit) | +0.0352 ± 0.0622 [−0.0044, +0.0747] | [+0.0014, +0.0684] | 9/12 |
| Random − SMILE-style with ImageNet + BCE + Dice | +0.0113 ± 0.0321 [−0.0092, +0.0317] | [−0.0068, +0.0280] | 8/12 |

**Reading (protocol, section 6: M1 yes, M2 no).** The better model helps small defects; that it shrinks the deficit is not shown. "Better model" is the protocol's name for one recipe: ImageNet + BCE + Dice
improved small-defect F1 over random start + BCE. A main effect of the ImageNet start was not shown, and the recipe is not the best cell: random start + BCE + Dice
has the highest mean on both label sets (section 3).

* **M2 is uncertain because the baseline deficit is uncertain.** The deficit could be near zero or as large as +0.0747 (for it, the paired-t interval includes 0 and the bootstrap interval does not).
  M2 itself is imprecise. This result does not separate "little deficit to shrink" from "too little precision to see it shrink".
* **M2 is not the start × loss test.** M2 asks if the recipe shrinks the Random − SMILE-style deficit. Start × loss asks if the Dice gain depends on the encoder start. One is not shown, the other is; do not mix them.
* **"The model matters more", descriptive only.** The protocol allows the phrase because the paired-t interval of model effect − selection effect lies above 0. It holds for small-defect F1, this
  untuned recipe and these label sets only. The selection effect is an average over four models; with the baseline model alone the deficit (+0.0352) is close to the model effect (+0.0391).
  It does not show that model choice matters more than image selection in general, and it must not be a title or main claim.

## 3. Where the gain comes from

| Model | Small F1, Random labels | Small F1, SMILE-style labels |
| :--- | ---: | ---: |
| random start, BCE (baseline) | 0.8106 | 0.7755 |
| random start, BCE + Dice | **0.8445** | **0.8415** |
| ImageNet, BCE | 0.8307 | 0.8090 |
| ImageNet, BCE + Dice ("better model") | 0.8378 | 0.8265 |

Exploratory, not in the protocol, no correction (numbers: `posthoc_checks.md`):

* Dice term: +0.0499 [+0.0287, +0.0712] from a random start, +0.0123 [+0.0035, +0.0211] with the ImageNet start. Quote both numbers, because start and loss interact.
* ImageNet start with BCE only: +0.0268 [−0.0000, +0.0536], 9/12 seeds; the lower end is just below 0.
* ImageNet start with BCE + Dice: −0.0108 [−0.0224, +0.0008], 5/12 seeds. ImageNet + BCE + Dice did not score higher than random start + BCE + Dice. **So do not credit ImageNet with a gain on top of
  Dice, and do not write that ImageNet has no effect.** An independent ImageNet benefit on small defects cannot be concluded from these data. Without seeds 11 and 18 (two models with many false defects, section 5) the difference is −0.0133 [−0.0270, +0.0005], so they do not explain it.
* Large defects, ImageNet start: +0.0082 [+0.0058, +0.0107] with BCE only and +0.0057 [+0.0042, +0.0071] with BCE + Dice, 12/12 seeds each.

## 4. Sensitivity

| | Mean ± SD [95 % paired-t CI] | Bootstrap 95 % CI | Seeds above 0 | p |
| :--- | :--- | :--- | :--- | ---: |
| M1, without the 50 px filter | +0.0323 ± 0.0284 [+0.0143, +0.0504] | [+0.0176, +0.0481] | 11/12 | .0007 |
| M2, without the 50 px filter | +0.0059 ± 0.0534 [−0.0280, +0.0399] | [−0.0232, +0.0349] | 8/12 | .2593 |
| M1, without grey-mask images | +0.0400 ± 0.0320 [+0.0197, +0.0603] | [+0.0228, +0.0576] | 10/12 | .0012 |
| M2, without grey-mask images | +0.0204 ± 0.0536 [−0.0137, +0.0544] | [−0.0098, +0.0486] | 8/12 | .1167 |

p-values are one-sided and uncorrected. Exploratory (`posthoc_checks.md`): leaving out one seed gives p at most .0049 for M1, and from .034 (without seed 17) to .207 for M2.
Without the 50 px filter the estimate of the baseline deficit is +0.0147 [−0.0188, +0.0482] instead of +0.0352 [−0.0044, +0.0747].

## 5. Limits

* **M1 compares two whole recipes.** It changes the encoder start and the loss together, so it does not separate them. The secondary tests do: the Dice main effect is shown, the ImageNet main effect is not.
* **M2 is inconclusive, not negative.** It is a difference of differences with 12 seeds, and the protocol calls a missing result weak evidence. It does not show that the recipe cannot shrink the deficit.
* **Seeds are the unit.** The intervals show variation between seeds on one fixed test set, not the choice of the 80 small test images
  or of the split. All seeds share one split and the fixed label sets.
* **Not independent of the other studies.** Split, seeds and label sets come from the new-split run, and the size-aware study uses the same split. The limits of that split hold here too: 85 % of the test images
  have a look-alike in the pool, and repeats that are rotated, rescaled or taken with very different contrast are not detected. A paper must cite the other studies and not present shared results as new.
* **Fixed label sets.** They were chosen from frozen ImageNet ResNet18 features without feedback from any model here. M2 therefore does not test model-feedback active learning.
* **Known wrong masks stay in.** 4 test images (371, 454, 3006, 3264, all large) enter large-defect F1, all-image F1 and pooled IoU, but not small-defect F1, so not the scoring of M1 and M2. 8 pool images
  (`newsplit_results.md`, section 4) were labelled only 3 times in the 24 label sets of 100 images, all in Random sets (two training images, seeds 14 and 21, and one validation image, seed 14) and never in a SMILE-style set (`posthoc_checks.md`);
  their effect on the scores was not measured.
* **Three label budgets only** (24, 50, 100). The results must not be extended to much smaller or larger budgets.
* **Shared weights.** The SMILE-style features and the ImageNet start of the encoder are the same ResNet18 weights. This may help or hurt these label sets, and M2 cannot separate it.
* **Two models with many false defects** (valid runs, finite loss). ImageNet + Dice on SMILE-style labels (seeds 11 and 18, 50 labels) marks false defects on 21 and 28 of the 49 empty images. They stay in and explain the empty-image F1 of 0.9722 in that cell.
  Without these two seeds M1 is +0.0355 [+0.0082, +0.0627] and M2 is +0.0152 [−0.0303, +0.0606] (exploratory, `posthoc_checks.md`), so neither reading changes.
* **Validation labels.** 24 labels are 18 training + 6 validation images, 50 are 39 + 11, 100 are 77 + 23. The validation loss is only logged;
  final-epoch weights are scored and there is no early stopping.
* **Steps per epoch grow with the labels** (112, 243, 256 at 24, 50, 100; batches of 32, at most 8,192 crops per epoch in `bench.py`), so trends over budgets mix labels and training length.
* **One untuned recipe.** One encoder size (ResNet18, 14.3 M parameters), 24 epochs, Adam 1e-3 × 0.1 at epochs 8 and 16 for pretrained and random weights alike, Dice weight 1 per patch. Nothing was tuned per cell;
  the numbers are not the best each model could reach.
* **Carried-over scoring.** The 300 px limit and the 50 px filter come from the old split (`newsplit_results.md`, section 5). The checks without the filter and without grey-mask images cover M1 and M2, not the
  secondary tests; apart from the baseline deficit, the exploratory contrasts were not checked that way either.
* **Shared test images.** The same 80 small test images serve H1 (`newsplit_results.md`) and the size-aware study. A Holm correction over the five primary tests, computed post hoc as a sensitivity
  check (`posthoc_checks.md`), gives M1 p = .012 and M2 p = .227; the raw p of all five are in `newsplit_results.md`, section 5.
* The network (ResNet18 U-Net) differs from the AtomAI U-Net of the other studies, so scores must not be compared across them.
* One dataset, in-distribution, 12 seeds. The masks were made with SAM2 and checked by experts, so SAM-based models were left out on purpose; mask errors remain (wrong masks above, grey pixels in section 4).
