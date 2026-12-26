# Full supervision on the new split: protocol (frozen before any run)

Written Dec 26 2026, before any model of this run was trained. Changes go in section 7 with date and what had been seen.

Code: `experiments/kaggle_benchmark/fullsup_newsplit.py`, tests in `tests/`. Notebook: `notebooks/kaggle_fullsup_newsplit.ipynb`.

## 1. Question

How good do our two U-Nets get on the 1,000 new test images when all 3,591 pool images are labelled? The answer is the reference for
"x % of full supervision with 100 labels" in Paper 1 (AtomAI U-Net) and Paper 2 (ResNet18 U-Net). The earlier reference
(`fullsup.md`: F1 0.9516, IoU 0.9244) belongs to the old 500 test images and must not be mixed with new-split numbers.

**Known at freeze time.** All label-budget results on this split (new-split run, size-aware run, Paper 2) and the old full-supervision
run have been seen. This run is descriptive: no hypothesis, no significance test, no choice between models.

## 2. Models

| Arm | Model and loss | Patches per epoch | Seeds | Reference for |
| :--- | :--- | :--- | :--- | :--- |
| `atomai` (**main, Paper 1**) | AtomAI U-Net, BCE | 8,192 | 10, 11, 12 | new-split and size-aware runs |
| `atomai_long4x` | the same | 32,768 | 10, 11, 12 | how much the training length limits the main arm |
| `scratch_bce`, `scratch_dicebce`, `imagenet_bce`, `imagenet_dicebce` (**Paper 2**) | ResNet18 U-Net, the four models of Paper 2 | 8,192 | 10, 11, 12 | the same model in Paper 2 |
| `anchor` | AtomAI U-Net on the 100 labels of `random_rs10` | 8,192 | 10 | check that this session reproduces a finished model |

19 models in total. Both U-Nets are run because a percentage is only fair against the same model. All four Paper 2 models are run, so none is picked after
seeing its score.

* **Labels.** The whole pool is split 80/20 once per seed (the six full-supervision arms of a seed share that split, so the SD over seeds includes it; the anchor uses the 100 labels and the split of `random_rs10`), with the rule of the label-budget runs: 2,873 training and 718 validation images. Validation
  images never change the weights, as in all earlier runs.
* **Training.** Unchanged `al_pipeline.train_unet`: 128 px patches, 24 epochs, Adam 1e-3 with ×0.1 at epochs 8 and 16, final weights. The
  training seed is that of the 100-label model with the same run seed, so both start from the same weights.
* **Same number of steps.** 8,192 patches per epoch is what the models with 75 and 100 labels got. At these budgets only the number of different images
  changes. Models with fewer labels had fewer steps (243 of 256 per epoch at 50 labels, fewer below), so there the percentage mixes labels and training length.

## 3. Data and scoring

Split `split_g1.csv` (md5 `e495ef87716dc10bd45514a62381a887`): 1,000 test images (80 small, 871 large, 49 empty). Same scoring code as the earlier runs:
columns 254-255 removed, predicted components under 50 px removed (`ign|50`).

## 4. What is reported

For each arm, mean ± SD over 3 seeds and every single value for small-defect F1: **small F1, large F1, empty F1, all-image F1, pooled IoU**, and the number
of empty images with a false prediction. The same with no 50 px filter (`ign|0`), without the 4 test images with known wrong masks (371, 454,
3006, 3264), and small F1 alone without the small images whose masks have a grey-pixel problem.

For each label budget: mean over its 12 seeds divided by the full-supervision mean of the **same model**, in % (`ign|50` and `ign|0`). The label-budget
scores come from the results zips `newsplit_results_session2_final.zip`, `sizeaware_results_final.zip` and `mvs_results_final.zip`.

**Main numbers:** the five percentages of SMILE and Random at 100 labels against `atomai`.

## 5. How the numbers may be used

1. The reference is called "full supervision **with the same training length**", never "the ceiling". `atomai_long4x` is always given next to it.
   On the old split four times more steps raised it (F1 +0.007, IoU +0.014).
2. What full supervision itself misses on small defects cannot be gained by more labels of this pool with this recipe. It may come from the masks, the
   model or the training; this run cannot tell which.
3. If a label budget scores at or above the reference, it is reported as it is. It does not show that more labels hurt.
4. Differences between arms are described with all three seeds shown. No "better" or "significant" from 3 seeds.
5. The anchor is a report, not a stop: the number of test images with identical pixel counts and the five scores next to the finished run. A
   difference in small F1 above 0.01 is stated in the paper.

## 6. Rules and limits

* One session. The summary is written only when all 19 models are valid (label ids, settings, checksums, scores recomputed from the stored
  predictions, finite loss). No model is dropped or repeated because of its score. A broken session is run again completely.
* 3 seeds, one dataset, in-distribution. Test set shared with Papers 1 and 2 and no longer unseen. Masks are SAM2-made and expert-checked.
* "Full supervision" means the 3,591 pool images, of which 80 % train the weights.

## 7. Amendment log

| Date | Change | Results seen? |
| :--- | :--- | :--- |
| 2026-12-26 | Protocol frozen | no model of this run trained; all label-budget results on this split seen |
| 2026-12-26 | Before any run, after the code review: the validity check now recomputes every score from the stored predictions and checks the learning-rate steps; two sentences made clearer (split per seed, grey-pixel variant). Models, recipe, scoring and reading rules are unchanged | no model of this run trained |
| 2026-12-26 | After the smoke test, wording only: "×0.1 at epochs 8 and 16" counts from 0, so the rate drops after 8 and after 16 finished epochs (from the 9th and 17th epoch in the log), as in every earlier run | smoke test only (seed 10, 32 or 128 steps instead of 6,144 or 24,576; its scores mean nothing) |
