
# Claude Code Experimental Results — Carinthia-S SMILE Adaptation

## 1. Overview

This document summarizes the preliminary experimental results generated using Claude Code for the adaptation of SMILE-based active learning to Carinthia-S SEM defect segmentation.

Three acquisition strategies were compared:

- SMILE
- K-Center
- Random Sampling

The objective was to evaluate segmentation performance under a limited labelled-data budget.

## 2. Dataset

- Total image-mask pairs: 4,591
- Image resolution: 256 × 256
- Test set: 500 images
- Task: Binary defect segmentation

## 3. Experimental Configuration

| Parameter | Configuration |
|---|---|
| Segmentation model | AtomAI U-Net |
| Patch size | 128 × 128 |
| Patches per image | 200 |
| Batch size | 32 |
| Optimizer | Adam |
| Loss function | Binary Cross Entropy |
| Mixed precision | FP16 |
| Maximum epochs | 24 |
| Initial labelled budget | 20 |
| Acquisition rounds | 20 → 30 → 40 → 50 |
| Random seeds planned | 0, 1, 2 |

## 4. Seed-0 Experimental Results

| Metric | SMILE | Random | K-Center |
|---|---:|---:|---:|
| Macro F1 | 0.9712 | 0.9683 | 0.9577 |
| Defect F1 | 0.9439 | 0.9383 | 0.9171 |
| IoU | 0.904 | 0.900 | 0.885 |
| Precision | 0.960 | 0.948 | 0.950 |
| Recall | 0.940 | Not available | Not available |

### Key observations

1. SMILE achieved the highest recorded Macro F1.
2. SMILE achieved the highest recorded Defect F1.
3. SMILE achieved the highest recorded IoU.
4. Random sampling performed relatively close to SMILE.
5. K-Center obtained lower scores on the three reported primary metrics.

## 5. Execution Status

The experiment log `results_all_runs.csv` contained 24 records.

However:
- Seed 0 has the recorded complete comparison.
- Seeds 1 and 2 were incomplete.
- Approximate training time was 1.5 hours per epoch.

Therefore, these results represent preliminary experimental observations and not a statistically validated multi-seed comparison.

## 6. Limitations

- Multi-seed evaluation remains incomplete.
- Training is computationally expensive.
- The similarity between images and masks requires further investigation.
- A group-aware train/test split should be evaluated to reduce potential data leakage.
- Repeated experiments with identical splits and configurations are required for reliable comparison.

## 7. Conclusion

The preliminary Seed-0 experiment indicates that SMILE achieved better segmentation metrics than Random and K-Center sampling under the reported experimental configuration.

Further experiments using multiple random seeds and leakage-aware data partitioning are necessary before drawing definitive conclusions about SMILE's effectiveness.

## 8. Reproducibility

The complete experimental source code, notebook, and supporting files should be maintained alongside this report.

The reported values are preliminary and should be verified against the original experiment logs before publication.
