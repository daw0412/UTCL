# UTCL-Surv

<div align="center">

<h2>UTCL-Surv: Uncertainty-Guided Time-Aware Contrastive Learning for Robust and Interpretable Cancer Prognosis Prediction</h2>

<p>
A deep survival learning framework integrating uncertainty estimation, time-aware contrastive learning, and Cox-based optimization for robust cancer prognosis prediction from multi-omics data.
</p>

</div>

---

## Overview

Cancer prognosis prediction using multi-omics data has become a critical task in precision oncology. However, existing deep survival models often suffer from three major limitations:

- Insufficient utilization of survival information during representation learning.
- Lack of uncertainty estimation for unreliable predictions.
- Limited biological interpretability of learned prognostic signatures.

To address these challenges, we propose **UTCL-Surv**, an uncertainty-guided time-aware contrastive learning framework for robust and interpretable cancer prognosis prediction.

The proposed framework jointly optimizes:

- Time-aware contrastive representation learning
- Uncertainty-aware evidential learning
- Cox proportional hazards survival prediction

to learn reliable latent representations while simultaneously improving predictive performance and biological interpretability.

---

## Framework Architecture

<div align="center">

<img src="figures/framework.png" width="100%">

</div>

**Figure 1. Overall architecture of the proposed UTCL-Surv framework for robust and interpretable cancer prognosis prediction from multi-omics data.**

The framework consists of four major stages:

### 1. Multi-Omics Feature Integration

UTCL-Surv integrates heterogeneous molecular profiles including:

- mRNA expression
- DNA methylation
- Copy number variation (CNV)

to comprehensively characterize tumor heterogeneity.

### 2. Time-Aware Contrastive Representation Learning

Unlike conventional contrastive learning methods that rely on class labels, UTCL-Surv constructs positive and negative sample pairs according to survival information.

Patients with similar survival outcomes are encouraged to have similar latent representations, while patients with significantly different survival outcomes are pushed apart in the embedding space.

### 3. Uncertainty-Guided Optimization

To improve robustness and prediction reliability, UTCL-Surv introduces evidential uncertainty estimation.

The uncertainty module:

- Quantifies prediction confidence
- Reduces the influence of noisy samples
- Enhances representation quality
- Improves model calibration

### 4. Survival Prediction and Biological Interpretation

The learned representations are fed into a Cox survival prediction head to estimate individualized risk scores.

Meanwhile, Integrated Gradients are employed to identify prognostic biomarkers and reveal biological mechanisms associated with cancer progression.

---

## Motivation

Deep survival models have achieved encouraging performance in cancer prognosis prediction. However, most existing approaches focus exclusively on predictive accuracy while ignoring prediction uncertainty and biological interpretability.

Cancer datasets frequently contain:

- High-dimensional molecular measurements
- Heavy censoring
- Small sample sizes
- Significant biological heterogeneity

These factors may lead to unstable predictions and poor generalization.

UTCL-Surv addresses these challenges by introducing uncertainty-aware representation learning into the survival prediction pipeline, enabling more robust prognostic modeling from complex multi-omics data.

---

## Key Features

### Survival-Aware Contrastive Learning

- Utilizes survival information instead of class labels.
- Learns biologically meaningful patient representations.
- Improves prognostic discrimination.

### Uncertainty Quantification

- Estimates predictive uncertainty during training.
- Assigns adaptive confidence weights.
- Reduces the impact of noisy samples.

### Cox-Based Survival Optimization

- Directly optimizes survival ranking.
- Enhances concordance between predicted risk and clinical outcomes.

### Explainable Biomarker Discovery

- Integrated Gradients analysis.
- Differential expression analysis.
- Pathway enrichment analysis.
- Prognostic biomarker identification.

---

## Biological Interpretation Pipeline

```

The interpretation module enables UTCL-Surv not only to predict patient outcomes but also to uncover biologically meaningful prognostic signatures.

---

## Experimental Evaluation

UTCL-Surv was evaluated on multiple TCGA cancer cohorts and compared against both traditional machine learning approaches and state-of-the-art deep survival models.


### Main Findings

- Consistently improved prognostic performance.
- Better risk stratification capability.
- Enhanced robustness across cancer types.
- More biologically relevant prognostic biomarkers.

---


---

## Installation

```bash
git clone https://github.com/yourname/UTCL-Surv.git

cd UTCL-Surv

pip install -r requirements.txt
```

---

## Training

```bash
python train.py
```

---

## Evaluation

```bash
python evaluate.py
```

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{UTCLSurv2026,
  title={UTCL-Surv: Uncertainty-Guided Time-Aware Contrastive Learning for Robust and Interpretable Cancer Prognosis Prediction},
  author={Author},
  journal={Journal},
  year={2026}
}
```


---

## Contact

For questions, collaborations, or technical discussions, please open an issue or contact the authors.

---
