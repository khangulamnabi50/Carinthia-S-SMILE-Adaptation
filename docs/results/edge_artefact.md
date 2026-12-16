# Right-edge scan border: sources, analysis and the evaluation fix (Dec 16 2026)

Status: analysis and code done. The re-scoring of the saved Version 1 checkpoints (`experiments/kaggle_benchmark/edge_eval.py`, Kaggle cell `notebooks/kaggle_edge_eval_cell.py`) has **not been run yet**, so this file has no new F1/IoU numbers. The results section will be filled in from `edge_eval_results.zip`.

Labels used below: **[source]** = stated in a cited document, **[measured]** = our own numbers (`edge_check.py`, run by Anurag on Kaggle on Dec 16), **[inferred]** = our reasoning, not verified.

## 1. What the dataset authors say

- **[source]** The official description of the Carinthia dataset (Kofler et al. 2024, Zenodo, `carinthia_dataset.html`, section "Image features"; [doi:10.5281/zenodo.10715190](https://doi.org/10.5281/zenodo.10715190)): *"for defect classes '1' to '5', a black border with a width of three pixels can be observed on the right side of the images. For defect class '6', the black border has a width of two pixels."* Class 6 is the class in which *"no defects are observed"*; such images *"can occur in production if the SEM tool is not properly aligned, resulting in the tool generating images of the area adjacent to the defect instead of the defect itself"*. The same document also mentions squares in the image centre that *"can originate from framing effects induced by electrons during the alignment of the SEM tool"*.
- **[source]** Krishnamoorthy et al., *Scientific Reports* 16:17881 (2026), [doi:10.1038/s41598-026-46947-3](https://doi.org/10.1038/s41598-026-46947-3) (`CARTHINA RESEARCH PPR.pdf` in the project files) use the same 4,591 images. They name *"narrow black borders on one side of the image frame"* and *"occasional framing patterns from electron beam alignment"* as instrument artefacts that make *"data-driven models learn spurious patterns"*, and they crop *"a fixed-width border region ... from each image"* before training. Their task is unsupervised clustering, not segmentation, and they do not give the crop width.

So the column-255 strip is a **documented acquisition artefact**, not a defect and not an annotation error.

## 2. What our 256 px copy shows

**[measured]** `edge_check.py`, all 4,591 images (mean grey value, 0-255):

| line | all | masks with defects (n = 4,365) | empty masks (n = 226) |
|---|---|---|---|
| col 252 | 91.8 | 91.0 | 107.6 |
| col 253 | 91.4 | 90.6 | 107.8 |
| col 254 | 43.2 (SD 13.5) | 40.3 (SD 3.3) | 99.0 (SD 15.2) |
| col 255 | 5.7 (SD 0.8) | 5.7 | 5.7 |
| row 0 | 101.8 | 103.0 | 77.8 |
| col 0 | 103.9 | 104.5 | 91.5 |

Defect pixels in column 255: 52 of 4,591 masks (pool 49, test 3). No mask has a full-height line there.

**[inferred] Border width.** If the 256 px images were made by area-averaging downsampling, the dark share of column 254 gives the border width in our pixels: (90.6 − 40.3) / (90.6 − 5.7) = 0.59 for the defect images, so about 1.6 px, and (107.8 − 99.0) / (107.8 − 5.7) = 0.09 for the empty images, so about 1.1 px. The ratio is about 1.5, which matches the documented 3 px vs 2 px. This also explains why columns 254-255 together hold the whole border. We have not verified the original image width or the resizing method.

**[inferred] Why empty images look different at the edges.** The narrow border (col 254 bright) and the other edge statistics of the 226 empty-mask images (darker row 0 and col 0, brighter interior) fit the documented class 6: a different border width, and a field of view next to the defect after a misalignment. We have **not** verified that our 226 empty masks are exactly the class-6 images, because the class labels are not in our pickle. One more caveat: Krishnamoorthy et al. write that most images are class 6, but our data has only 226 empty masks and the defect images have a very uniform border (col 254 SD 3.3). This would not fit a class-6 majority. The class counts in the dataset description are only in a chart, which we could not read as numbers. So this point stays open.

**[inferred] Why the U-Net flags the strip on empty images.** Defects are dark (`otsu_baseline.md`). On empty images the border is a 1-px dark line next to a bright column, which looks more like a thin dark defect edge than the 2-px graded border of the defect images. This fits the measured result that ~97-98% of the post-A50 false-positive pixels on the 24 empty-GT test images lie in column 255 (`gate_eval.md`). It is a hypothesis, not a measured mechanism.

**[measured, earlier] Not a padding effect.** The false positives appear only at the right edge (`gate/heat_*.png`). `pad16` adds no padding at 256 px. Zero padding inside the convolutions would act on all four edges.

## 3. What the literature does with such regions

| Practice | Source | Relevance here |
|---|---|---|
| Pixels that are neither object nor background are labelled *void* and excluded from the IoU | PASCAL VOC: Everingham et al., IJCV 111 (2015), Sec. 2.4.4, [doi:10.1007/s11263-014-0733-5](https://doi.org/10.1007/s11263-014-0733-5); Cityscapes: Cordts et al., CVPR 2016, Sec. 3.1: *"pixels labeled as void do not contribute to the score"* ([arXiv:1604.01685](https://arxiv.org/abs/1604.01685)) | The border is not specimen, so it is a void region. Excluding it from **both** prediction and GT is the standard way to score. |
| Crop the fixed-width artefact border before modelling | Krishnamoorthy et al. 2026 (above), same dataset | Same artefact, same remedy, done before any result is seen. |
| CNNs can use image boundaries to encode absolute position, so location-specific behaviour near an edge is learnable | Kayhan & van Gemert, CVPR 2020 ([arXiv:2003.07064](https://arxiv.org/abs/2003.07064)); Islam et al., ICLR 2020 ([arXiv:2001.08248](https://arxiv.org/abs/2001.08248)); Alsallakh et al., ICLR 2021, "Mind the Pad" ([arXiv:2010.02178](https://arxiv.org/abs/2010.02178)) | Explains how a U-Net can learn a confident right-edge line. It also says that the border may affect predictions near it, not only on it. That is why the `clean` diagnostic is included. |
| Shortcut learning: features that correlate with the label in the dataset but are not the intended cue | Geirhos et al., Nature Machine Intelligence 2 (2020), [doi:10.1038/s42256-020-00257-z](https://doi.org/10.1038/s42256-020-00257-z) | The border width differs between defect and no-defect images [source], so it is a potential shortcut for "is there a defect in this image?". |
| Choose post-processing on non-test data | nnU-Net, Isensee et al., Nat Methods 2021 ([doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)), already used for A = 50 (`postproc_min_area.md`) | A stays frozen. Nothing in this fix is chosen on test. |

## 4. The fix and why it is justified

**Fixed before any result was seen** (also written in the `edge_eval.py` docstring):

1. **Ignored region: columns 254 and 255.** These are exactly the two columns whose grey level differs from the interior [measured], and together they hold the documented border [source + inferred width]. Column 253 already matches the interior (90.6 vs 91.0), so a wider crop is not needed.
2. **Scoring:** prediction and GT are both cropped to columns 0-253 (void handling as in VOC/Cityscapes). This removes 2 of 256 columns (0.78% of the pixels) for **both** strategies, identically.
3. **A = 50 px stays frozen** (from the seed-2026 pool dev set). It is applied after the crop, because in the cropped image the border does not exist.
4. **Primary row:** `ign`, A = 50. `ign` A = 0 and the old full-image rows (`full`, A = 0 and A = 50) are reported next to it.
5. Row 0 is **not** masked. It is not documented as an artefact, and it was not part of the a-priori decision. Its false positives are counted separately so that we can see whether it matters.

**Does training need it too?** Not for the comparison on the existing checkpoints. The reasons:

- The border is present in every training and test image [measured], so there is no train/test shift. The U-Net was trained with random 128 px patches, rot90 and flips, so it saw the border in every orientation. Its only measured harm is the false-positive line on the border itself.
- Eval-side exclusion matches the void convention, and it needs no new GPU runs.
- The one open risk is the shortcut/position effect: the model might also use the border **away from** the border. `edge_eval.py` tests this on the same checkpoints with variant `clean`: the input columns 254-255 are replaced by a mirror of columns 252-251, and the output is scored like `ign`. **Reading rule, fixed now:** if `clean` changes the curve-mean SMILE − Random Δ (per-image F1 and pooled IoU) by less than one seed-SD of the `ign` Δ, and changes the mean non-empty F1 of each strategy by less than 0.005, the border does not drive decisions elsewhere and the eval-side fix is enough. Otherwise the next training run should remove the border at the input. Caveat: the mirrored columns are themselves an input the model never saw, so a difference is a warning sign, not proof of a shortcut.
- For **any new training run** (journal, V2), we recommend removing the border at the input (crop, or mirror-fill + zero loss weight on columns 254-255) from the start, as Krishnamoorthy et al. do. This is decided now, not after seeing results.

## 5. How to report it honestly

- Call it a **preprocessing/evaluation correction for a documented acquisition artefact** (cite Kofler et al. 2024). It is not a model improvement, and it is not a win for either strategy.
- State that the region (columns 254-255) and A = 50 were fixed before the re-scoring, and that the test set was not used for any choice.
- Report the old full-image numbers next to the corrected ones, so that the change is visible.
- The same correction applies to both strategies. If the SMILE − Random gap changes, the reason is that SMILE models produced the border line more often (16/55 vs 5/55 models, `gate_eval.md`), not that SMILE selects better.
- Claim boundaries as before: 5 seeds, so no significance claims (the minimum two-sided Wilcoxon p with 5 pairs is 0.0625). In-distribution test set only. Metric definitions as in `evaluate()`: per-image F1 (both-empty = 1) and pooled IoU.
- Open points to name as limitations: empty masks = class 6 is not verified; the original image width and resizing method are not verified; row 0 and the framing squares are not corrected.

## 6. Results

Pending: run `notebooks/kaggle_edge_eval_cell.py` on Kaggle (GPU, inputs: the dataset + the Version 1 benchmark output) and upload `edge_eval_results.zip`. Checks to do on arrival: `full`, A = 0 must reproduce `history.json` (the script prints the max abs diff), and `full`, A = 50 must reproduce `postproc/postproc_long.csv`.
