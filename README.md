# Carinthia-S-SMILE-Adaptation
# Carinthia-S: SMILE Adaptation for Semiconductor Defect Analysis

## Overview

This repository explores the adaptation of the SMILE (Sampling via Maximin Latin Hypercube Sampling from Embeddings) algorithm for semiconductor microstructure and defect analysis using the Carinthia-S dataset.

The project builds upon the original SMILE methodology developed by the MI-LAB, IIT Madras, and investigates its applicability to semiconductor SEM images and defect segmentation.

**Research objective:** Investigate whether representative coreset selection can reduce annotation requirements while maintaining reliable semiconductor defect segmentation performance.

## Original Research

**Reference paper:**

Efficient Semi-Automated Material Microstructure Analysis Using Deep Learning: A Case Study in Additive Manufacturing.

Authors: Sanjeev S. Navaratna et al.

**Original GitHub repository:**

[https://github.com/MI-LAB-IITM/Semi_Automated_AM_Defect_Analysis_Framework](https://github.com/MI-LAB-IITM/Semi_Automated_AM_Defect_Analysis_Framework)


## Research Pipeline Files

The complete AI-SMILE pipeline and supporting files are available on Google Drive.

[Download AI-SMILE Pipeline]
https://drive.google.com/drive/folders/1Kv5D1srQ28a7ec_ZMy0JSrBybQfGm0it?usp=sharing

The original SMILE methodology combines:

1. Feature embedding using t-SNE.
2. K-Means clustering.
3. Cluster-spread analysis.
4. Latin Hypercube Sampling (LHS).
5. Maximin-based diversity selection.

The original implementation is retained as the methodological reference. This repository focuses on the semiconductor adaptation rather than reproducing the authors' complete codebase.

## Carinthia-S Adaptation

The research investigates transferring the original microstructure-analysis approach from additive manufacturing to semiconductor materials.

The adaptation focuses on:

- Semiconductor SEM image representation.
- Defect-related image and mask processing.
- Feature extraction using pretrained ResNet18.
- Two-dimensional t-SNE embedding.
- SMILE-based representative sample selection.
- Selected image-mask pair export.
- Integration with downstream defect segmentation.

## Proposed Workflow

```text
Carinthia-S SEM Dataset
          |
          v
Image and Mask Loading
          |
          v
Image Preprocessing
          |
          v
ResNet18 Feature Extraction
          |
          v
512-D Feature Representation
          |
          v
t-SNE Dimensionality Reduction
          |
          v
2-D Feature Embedding
          |
          v
SMILE Coreset Selection
          |
          v
Representative Image Selection
          |
          v
Image-Mask Pair Export
          |
          v
Defect Segmentation Evaluation
```

## Research Challenges

The following areas require careful investigation during adaptation:

1. **Domain shift:** Semiconductor SEM images may have different visual characteristics from additive-manufacturing microstructure images.
2. **Feature representation:** ImageNet-pretrained ResNet18 features may not optimally represent semiconductor-specific defects.
3. **Image preprocessing:** SEM image dimensions, intensity ranges and aspect ratios require consistent handling.
4. **Class imbalance:** Defect pixels may occupy a small fraction of the image.
5. **Mask consistency:** Image-mask alignment and annotation conventions must be verified.
6. **Embedding limitations:** Two-dimensional t-SNE can distort distances and global relationships.
7. **Coreset validation:** SMILE selection must be compared against random sampling and other appropriate baselines.

These are research questions to investigate, not claims that every issue has already been resolved.

## Experimental Validation

The intended evaluation includes:

- SMILE-based sample selection.
- Random sampling baseline.
- Appropriate alternative coreset baseline.
- Controlled segmentation training.
- Dice score.
- Intersection over Union (IoU).
- Precision and Recall.
- Reproducibility across multiple random seeds.

Performance improvements will only be claimed after controlled experiments.

## Repository Structure

```text
Carinthia-S-SMILE-Adaptation/
│
├── README.md
│
├── notebooks/
│   └── Carinthia_SMILE_Adaptation.ipynb
│
└── references/
    └── original_author_repository.txt
```

##
