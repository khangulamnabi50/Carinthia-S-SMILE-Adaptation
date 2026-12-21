# Failure cases of the full-supervision U-Net (Dec 18 2026)

**Qualitative audit, not a new result.** It shows the 5 test images with the lowest per-image F1 for the `v1proto` full-supervision model (`fullsup.md`), scored with the primary variant: cols 254-255 ignored, min-area A = 50.

- Figure: `failure_cases/failure_cases_v1proto.png`. Numbers: `failure_cases/failure_cases_v1proto.csv`.
- Cell: `notebooks/kaggle_failure_cases_cell.py`. Anurag ran it on Kaggle CPU on Dec 18, with the full-supervision notebook output as input.
- Ranking: mean per-image F1 over seeds 0-2, taken from `per_image_primary.csv`. Empty-GT images are excluded; all 24 have F1 = 1 after the border fix.
- The drawn prediction is seed 0. Ids are absolute indices into the 4,591 images.
- Redraw caveat: the cell ran in fp32 on CPU, while training scored in fp16 on a T4. The redrawn seed-0 F1 can therefore differ from the CSV by about 1e-3 (id 1960: 0.5265 vs 0.5270). The cell prints such gaps and stops only above 0.05.

![failure cases](failure_cases/failure_cases_v1proto.png)

| id | GT px (cols 0-253) | seed 0: TP / FP / FN | F1 seed 0 | F1 mean ± SD (3 seeds) | what goes wrong |
|---|---|---|---|---|---|
| 2465 | 17 | 0 / 0 / 17 | 0.00 | 0.00 ± 0.00 | tiny, faint defect, missed by all seeds; smaller than A = 50 |
| 2109 | 1026 | 125 / 4 / 901 | 0.22 | 0.21 ± 0.01 | the model segments only the dark core; the GT includes a large halo around it |
| 1960 | 1042 | 497 / 349 / 545 | 0.53 | 0.51 ± 0.02 | blobs found but with offset boundaries (FP + FN at edges); the long thin scratch is missed |
| 1635 | 8124 | 2757 / 0 / 5367 | 0.51 | 0.54 ± 0.07 | the two particles are found; the GT outline around them is much larger |
| 4564 | 56 | 0 / 0 / 56 | 0.00 | 0.58 ± 0.51 | small defect just above A = 50; found by some seeds, not by seed 0 (seed-unstable) |

## What this shows

1. **Under-segmentation dominates.** On these 5 images, FN is 6,886 px and FP is 353 px (seed 0). 349 of those FP pixels come from one image (1960).
2. Two error types stand out:
   - **GT halo.** In 2109 and 1635, the annotation includes a region around the particle that the model does not mark. This looks like an annotation-convention question (outline vs. particle), not a detection failure. It is our inference from the figure; the dataset paper was not checked for it.
   - **Very small or thin defects.** 2465 (17 px) and 4564 (56 px) are near or below the A = 50 filter. 4564 is seed-unstable (SD 0.51). In 1960 the long thin scratch is missed.
3. **Effect of A = 50 on 2465.** A defect of 17 px cannot be recovered unless the predicted blob is at least 50 px. The CSV holds post-filter counts only, so it cannot tell whether a smaller blob was predicted and then removed. Added Dec 21: this image is labelled class 6 ("no defect"), so the 17 px may be an annotation leftover rather than a missed defect (`class_analysis.md`).

## Limits

These are 5 of 476 non-empty test images, from one arm, with one seed drawn. They illustrate the errors and do not measure them. Per-image F1 heavily penalises small or haloed objects, which is one reason it and pooled IoU rank the strategies differently (`edge_eval.md`).
