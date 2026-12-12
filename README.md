# Hybrid Dual-TF-IDF + Frozen SBERT with Moderated SMOTE-Tomek for Imbalanced Software Requirements Classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SBERT](https://img.shields.io/badge/SBERT-all--mpnet--base--v2%20%7C%20MiniLM-0F766E)](https://www.sbert.net/)
[![Evaluations](https://img.shields.io/badge/Benchmark-550%20Evaluations%20%7C%205%20Datasets-2563EB)](results/)
[![Figures](https://img.shields.io/badge/Figures-600%20DPI%20Ready-059669)](figures/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25124174.svg)](https://doi.org/10.5281/zenodo.25124174)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

A **strictly leak-free, reproducible, multi-benchmark framework** for Functional (FR) and fine-grained Non-Functional Requirements (NFR) classification under severe class imbalance (up to **670:1** imbalance ratio). Without any transformer fine-tuning or test-fold contamination, this framework establishes clear, statistically validated state-of-the-art margins over prior TF-IDF and Hybrid TF-IDF + SBERT baselines across **5 public Software Requirements Engineering (RE) benchmarks** (`15,751` total requirements), **8 experimental tracks (`Raw` vs. `SMOTE-Tomek`)**, and **14 classical machine learning classifiers** (**550 total model evaluations**).

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Methodological Innovations vs. Prior Baselines](#2-methodological-innovations-vs-prior-baselines)
3. [Datasets & Class Imbalance Profiles](#3-datasets--class-imbalance-profiles)
4. [Master 5-Dataset Benchmark Summary](#4-master-5-dataset-benchmark-summary)
5. [Complete 14-Classifier × 8-Track Benchmark Tables (All 5 Datasets)](#5-complete-14-classifier--8-track-benchmark-tables-all-5-datasets)
6. [SMOTE-Tomek Mechanics & Classifier Sensitivity](#6-smote-tomek-mechanics--classifier-sensitivity)
7. [Component Ablation, Nested CV, Overfitting & Cost Audits](#7-component-ablation-nested-cv-overfitting--cost-audits)
8. [Two-Level Statistical Validation (Friedman–Nemenyi & Holm–McNemar)](#8-two-level-statistical-validation-friedmannnemenyi--holmmcnemar)
9. [Error Analysis, Long-Tail Minority F1 Gains & Interpretability](#9-error-analysis-long-tail-minority-f1-gains--interpretability)
10. [Quickstart, Repository Structure & Citation](#10-quickstart-repository-structure--citation)

---

## 1. Overview & Architecture

Natural-language software requirements mix **dense domain semantics** (*confidentiality, failover, regulatory compliance*) with **exact lexical and syntactic constraints** (*"within 2 seconds"*, *"only authorized users"*, *"comply with HIPAA"*). Prior hybrid methods either discard constraint-bearing English stop-words (*only, in under, will, must*), concatenate unnormalized sparse/dense vectors, or apply unmoderated SMOTE oversampling that floods decision boundaries and destabilizes ensemble classifiers.

<p align="center">
  <img src="figures/fig1_architecture_diagram.jpg" alt="Zero-Leakage Hybrid Dual-TF-IDF + Frozen SBERT + Moderated SMOTE-Tomek Pipeline" width="98%"/>
</p>

### How the Zero-Leakage Pipeline Works

For every stratified CV fold $(X_{\text{train}}, y_{\text{train}})$ vs. held-out $(X_{\text{val}}, y_{\text{val}})$:

1. **Dual Lexical-Morphological TF-IDF Block** *(fit exclusively on $X_{\text{train}}$)*:
   - **Word TF-IDF:** `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=2`, `max_features=3000`, **`stop_words=None`** — preserves constraint-critical RE tokens and bigrams (*"only"*, *"in under"*, *"comply with"*, *"shall display"*).
   - **Character TF-IDF:** `analyzer="char_wb"`, `ngram_range=(3, 5)`, `sublinear_tf=True`, `min_df=3`, `max_features=3000`, weighted by `0.7×` — captures morphological stems across domain terms (*encrypt/encryption/encrypted*, *avail/availability*).
   - Concatenated and row-normalized onto the unit $\ell_2$ sphere: $\mathbf{x}_{\text{tfidf}} = \ell_2([\mathbf{x}_{\text{word}} \parallel 0.7\,\mathbf{x}_{\text{char}}])$.
2. **Frozen Semantic SBERT Block**:
   - Encodes requirements once using frozen `all-MiniLM-L6-v2` (384-d) or `all-mpnet-base-v2` (768-d) without backpropagation or label exposure, then row-normalizes: $\mathbf{x}_{\text{sbert}} = \ell_2(\mathbf{e}_{\text{SBERT}})$.
3. **Balanced Joint $\ell_2$ Fusion**:
   - $\mathbf{x}_{\text{hybrid}} = \ell_2([\mathbf{x}_{\text{tfidf}} \parallel \mathbf{x}_{\text{sbert}}])$, guaranteeing equal modality energy regardless of vector dimensionality ($384\text{-d}$ vs $768\text{-d}$ vs $6000\text{-d}$).
4. **Moderated `SMOTE-Tomek` Resampling** *(training fold only)*:
   - On severely imbalanced multi-class datasets (`PROMISE_exp`, `DOSSPRE`, `FNFC`), synthetic oversampling is bounded (`cap_ratio=0.45` with floor `60`, or `0.15` with floor `80` on extreme `FNFC`, `k_neighbors <= 3`), followed by Tomek-link boundary cleaning.
   - On near-balanced binary datasets (`FR_NFR`, `Medical_Req`), where minority support exceeds `0.45 × majority`, the pipeline gracefully falls back to standard `SMOTETomek` parity.
5. **14 Classical ML Heads**:
   - Linear/margin (`LinearSVC`, `RidgeClassifier`, `LogisticRegression (C=1.0 & C=8.0)`, `SVM Linear`, `SVM RBF`), trees/ensembles (`Decision Tree`, `Random Forest`, `AdaBoost`), probabilistic (`GaussianNB`, leak-free `MinMaxScaler -> MultinomialNB`), and distance-based (`KNN k=3, 5, 7`).

---

## 2. Methodological Innovations vs. Prior Baselines

To isolate exact architectural gains from representation upgrades, we benchmark **four tracks** side-by-side under both **Raw (no resampling)** and **SMOTE-Tomek (S-T)** inside identical folds:

| Design Dimension | **B1: Baseline 1** *(Barak Or TF-IDF)* | **B2: Baseline 2** *(Ali et al. TF-IDF + MiniLM)* | **Proposed `Enh_MiniLM`** *(Same Encoder)* | **Proposed `Enh_MPNet`** *(Scaled Encoder)* |
|---|---|---|---|---|
| **Word TF-IDF** | Unigrams, default `TfidfVectorizer()` | Unigrams, `max=1000`, **`stop_words='english'`** | **Bigrams (1–2g)**, `sublinear_tf=True`, **`stop_words=None`**, `3000-d` | **Bigrams (1–2g)**, `sublinear_tf=True`, **`stop_words=None`**, `3000-d` |
| **Char Morphology** | None | None | **`char_wb` (3–5g, `0.7×`, `3000-d`)** | **`char_wb` (3–5g, `0.7×`, `3000-d`)** |
| **SBERT Backbone** | None | `all-MiniLM-L6-v2` (384-d) | `all-MiniLM-L6-v2` (384-d) | **`all-mpnet-base-v2` (768-d, frozen)** |
| **Normalization** | Sparse $\ell_2$ TF-IDF | Unnormalized `[X_tf \|\| X_sbert]` | **Block $\ell_2$ + Joint $\ell_2$ Fusion** | **Block $\ell_2$ + Joint $\ell_2$ Fusion** |
| **NB / Scaling Fix** | Native `MultinomialNB` | Raw negative SBERT inputs hurt `MNB` | **`MinMaxScaler -> MNB` inside fold** | **`MinMaxScaler -> MNB` inside fold** |
| **SMOTE-Tomek** | Full equalization | Full equalization | **Moderated cap** + binary fallback | **Moderated cap** + binary fallback |

> **Fairness Guarantee:** Comparing **`Enh_MiniLM` vs. `B2`** holds the SBERT model constant (`all-MiniLM-L6-v2`), proving pure feature-engineering & resampling gains (`+1.75 pp` on `PROMISE_exp`, `+0.85 pp` on `FNFC`, `+0.72 pp` on `FR_NFR`), while **`Enh_MPNet`** captures the additive benefit of stronger frozen contextual embeddings (`+4.33 pp` over `B2` on `PROMISE_exp`).

---

## 3. Datasets & Class Imbalance Profiles

All 5 public datasets are bundled cleanly in [`data/`](data/) and represent a **670× imbalance spectrum** spanning binary FR/NFR separation, multi-class compliance/safety, healthcare requirements, and extreme long-tail NFR classification:

| Dataset | Domain | Samples ($N$) | Classes ($C$) | Smallest Class ($n_{\min}$) | Largest Class ($n_{\max}$) | Imbalance Ratio (IR) | Stratified CV |
|---|---|---:|---:|---:|---:|---:|---|
| **`PROMISE_exp`** | Multi-domain Software SRS | 969 | 12 | 12 (`PO`) | 444 (`F`) | **37.0:1** | 10-fold |
| **`DOSSPRE`** | Security, Privacy & Operating Req. | 1,316 | 11 | 33 (`INT`) | 801 (`NSR`) | **24.3:1** | 10-fold |
| **`FR_NFR`** | Large-scale Binary FR vs. NFR | 6,086 | 2 | 2,122 (`NFR`) | 3,964 (`FR`) | **1.9:1** | 10-fold |
| **`FNFC`** | Large Multi-Class Functional/Non-Func | 7,060 | 14 | 9 (`SC`) | 6,030 (`F`) | **670.0:1** | 5-fold |
| **`Medical_Req`** | Healthcare / Medical Domain | 320 | 2 | 158 (`FR`) | 162 (`NFR`) | **1.02:1** | 10-fold |

<p align="center">
  <img src="figures/fig2_dataset_imbalance_profiles.png" alt="Class Distribution and Imbalance Spectrum Across All 5 Benchmark Datasets" width="96%"/>
</p>

> Why all 5 datasets matter together: `FNFC` (`IR = 670:1`, `SC = 9` samples) exposes severe naive oversampling collapse and tests recall on extreme tails (`MCC`), `PROMISE_exp` (`IR = 37:1`) and `DOSSPRE` (`IR = 24.3:1`) test fine-grained 11–12 class semantic separation, `FR_NFR` tests scale (`6,086` items), and `Medical_Req` (`N=320`, balanced `1.02:1`) verifies behavior at domain ceiling.

---

## 4. Master 5-Dataset Benchmark Summary

Across all 5 benchmarks, **`Enh_MPNet` achieves the #1 overall Accuracy and MCC on all 4 multi-class / large benchmarks** and matches the `99.38%` ceiling on `Medical_Req` alongside `Enh_MiniLM`:

| Dataset | `B1` Best *(TF-IDF)* | `B2` Best *(TF-IDF + MiniLM)* | `Enh_MiniLM` Best *(Ours)* | `Enh_MPNet` Best *(Ours)* | Gain vs `B1` | Gain vs `B2` | Best Proposed MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`PROMISE_exp`** | `77.82%` *(SVM Lin S-T)* | `80.81%` *(LR Tuned S-T)* | `82.56%` *(LinearSVC Mod S-T)* | **`85.14%`** *(LinearSVC Mod S-T)* | **`+7.32 pp`** | **`+4.33 pp`** | **`0.7997`** |
| **`DOSSPRE`** | `77.05%` *(LinearSVC Raw)* | `80.31%` *(SVM Lin Raw)* | `80.39%` *(LR Tuned Raw)* | **`81.83%`** *(LR Tuned Mod S-T)* | **`+4.79 pp`** | **`+1.52 pp`** | **`0.6920`** |
| **`FR_NFR`** | `88.40%` *(SVM RBF Raw)* | `89.34%` *(SVM RBF S-T)* | `89.68%` *(SVM RBF Raw)* | **`90.13%`** *(SVM RBF Mod S-T)* | **`+1.73 pp`** | **`+0.79 pp`** | **`0.7807`** |
| **`FNFC`** | `90.14%` *(LinearSVC Raw)* | `90.33%` *(SVM Lin Raw)* | `91.18%` *(Ridge Mod S-T)* | **`91.39%`** *(Ridge Mod S-T)* | **`+1.25 pp`** | **`+1.06 pp`** | **`0.6477`** |
| **`Medical_Req`** | **`99.38%`** *(DT Raw)* | `99.06%` *(RF S-T)* | **`99.38%`** *(LR C=1.0 Mod S-T / Raw)* | `99.06%` *(MNB Mod S-T)* | `0.00 pp` | `+0.32 pp` | **`0.9879`** |

<p align="center">
  <img src="figures/fig2_five_dataset_comparison.png" alt="5-Dataset Champion Accuracy and MCC Comparison" width="94%"/>
</p>

To inspect **both Raw and SMOTE-Tomek simultaneously** with dataset-tailored scales (preventing high-accuracy binary benchmarks from visually compressing multi-class deltas):

<p align="center">
  <img src="figures/fig3_five_dataset_accuracy_mcc.png" alt="Cross-Dataset Raw vs SMOTE-Tomek Accuracy and MCC" width="98%"/>
</p>

And the complete **550-evaluation classifier × track matrix** across all 5 datasets plus the **5-dataset Mean MCC grid**:

<p align="center">
  <img src="figures/fig4_classifier_heatmap_all_datasets.png" alt="Complete 14-Classifier x 8-Track Accuracy and Mean MCC Heatmap" width="98%"/>
</p>

---

## 5. Complete 14-Classifier × 8-Track Benchmark Tables (All 5 Datasets)

All values below report mean Stratified CV **Accuracy (%)** verbatim from [`results/full_suite_*.csv`](results/). `—` denotes `GaussianNB` omitted on sparse `B1` TF-IDF matrices (where `MultinomialNB` is native). Bold denotes the winning score in each column.

### 5.1 `PROMISE_exp` ($N=969$, $C=12$, 10-Fold Stratified CV)
Source: [`results/full_suite_PROMISE_exp.csv`](results/full_suite_PROMISE_exp.csv)

| Classifier | B1 Raw | B1 S-T | B2 Raw | B2 S-T | MiniLM Raw | MiniLM Mod S-T | MPNet Raw | MPNet Mod S-T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 56.67 | 63.89 | 47.88 | 48.20 | 49.84 | 53.04 | 52.22 | 50.88 |
| Random Forest | 65.12 | 71.52 | 60.37 | 74.30 | 63.16 | 70.69 | 65.22 | 71.21 |
| SVM Linear (C=1.0) | 73.17 | **77.82** | **80.39** | 79.97 | 78.84 | 81.63 | 81.32 | 83.48 |
| SVM RBF (C=1.0) | 60.17 | 63.57 | 72.13 | 75.54 | 73.06 | 76.16 | 75.43 | 78.22 |
| Naive Bayes (GaussianNB) | — | — | 62.95 | 62.95 | 70.48 | 71.10 | 70.48 | 70.89 |
| MultinomialNB (MNB / MinMax) | 47.68 | 72.34 | 56.86 | 75.23 | 68.94 | 73.38 | 68.63 | 73.58 |
| Logistic Regression (C=1.0) | 62.43 | 76.99 | 75.43 | 80.80 | 71.10 | 79.67 | 73.06 | 81.32 |
| Logistic Regression (Tuned) | 75.13 | 77.09 | 80.08 | **80.81** | 80.70 | 82.35 | 82.35 | 84.11 |
| KNN (k=3) | 70.38 | 60.27 | 72.86 | 67.49 | 76.16 | 72.03 | 77.71 | 71.62 |
| KNN (k=5) | 71.62 | 53.87 | 72.54 | 62.95 | 74.09 | 69.66 | 75.44 | 70.79 |
| KNN (k=7) | 70.17 | 50.36 | 72.34 | 60.06 | 72.85 | 67.08 | 74.92 | 69.66 |
| AdaBoost | 50.46 | 23.72 | 47.88 | 26.52 | 45.51 | 46.95 | 46.22 | 49.44 |
| LinearSVC (C=1.5 / 2.0) | **76.78** | 77.50 | **80.39** | 79.97 | **82.46** | **82.56** | **84.11** | **85.14** |
| RidgeClassifier (alpha=1.0) | 75.54 | 76.99 | 79.05 | 78.94 | 80.29 | 81.63 | 82.04 | 84.11 |

> **Key Insight:** On `PROMISE_exp`, `Enh_MPNet Mod S-T` with `LinearSVC (C=1.5)` reaches **`85.14% ± 1.86%`** (`84.22%` W-F1, `71.94%` M-F1, **`0.7997` MCC**), outperforming every `B1` (`77.82%`) and `B2` (`80.81%`) model decisively (`p_Holm5 = 1.86e-5`). Full SMOTE-Tomek `LinearSVC (C=1.0)` in our ablation study reaches **`85.45%`** (`0.8049` MCC, `72.79%` M-F1).

---

### 5.2 `DOSSPRE` ($N=1,316$, $C=11$, 10-Fold Stratified CV)
Source: [`results/full_suite_DOSSPRE.csv`](results/full_suite_DOSSPRE.csv)

| Classifier | B1 Raw | B1 S-T | B2 Raw | B2 S-T | MiniLM Raw | MiniLM Mod S-T | MPNet Raw | MPNet Mod S-T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 67.32 | 65.20 | 57.60 | 51.67 | 60.86 | 63.60 | 61.02 | 62.60 |
| Random Forest | 73.10 | 72.49 | 68.92 | 76.66 | 73.25 | 75.45 | 73.02 | 76.13 |
| SVM Linear (C=1.0) | 74.47 | 75.15 | **80.31** | 77.96 | 79.25 | 79.55 | 79.40 | 80.84 |
| SVM RBF (C=1.0) | 66.80 | 68.92 | 76.59 | 78.26 | 75.76 | 77.81 | 76.89 | 79.25 |
| Naive Bayes (GaussianNB) | — | — | 63.29 | 63.60 | 67.33 | 67.40 | 67.33 | 67.40 |
| MultinomialNB (MNB / MinMax) | 60.87 | 59.88 | 62.39 | 67.93 | 72.49 | 72.72 | 71.80 | 74.24 |
| Logistic Regression (C=1.0) | 65.35 | 75.07 | 78.11 | 77.58 | 73.55 | 79.32 | 74.69 | 79.93 |
| Logistic Regression (Tuned) | 75.14 | **76.06** | 80.24 | **78.72** | **80.39** | **80.01** | **81.07** | **81.83** |
| KNN (k=3) | 69.22 | 39.52 | 72.11 | 49.47 | 72.95 | 52.21 | 74.32 | 53.28 |
| KNN (k=5) | 70.44 | 35.11 | 74.31 | 43.47 | 74.61 | 49.62 | 74.69 | 50.31 |
| KNN (k=7) | 69.98 | 31.69 | 74.69 | 39.59 | 74.62 | 47.42 | 75.83 | 48.10 |
| AdaBoost | 62.39 | 55.39 | 62.54 | 53.72 | 62.31 | 65.27 | 62.01 | 65.66 |
| LinearSVC (C=1.5 / 2.0) | **77.05** | 73.86 | 79.25 | 76.44 | 80.16 | 79.63 | **81.07** | 80.85 |
| RidgeClassifier (alpha=1.0) | 75.45 | 72.34 | 79.32 | 74.09 | 79.55 | 79.86 | 79.55 | 81.07 |

> **Key Insight:** Unmoderated S-T *degrades* top models in `B1` (`77.05% → 76.06%`) and `B2` (`80.31% → 78.72%`) on `DOSSPRE`, whereas **moderated S-T** lifts `Enh_MPNet` from `81.07%` to **`81.83% ± 2.50%`** (**`0.6920` MCC**, Macro-F1 **`66.96%`** vs `64.07%` in `B2` Raw).

---

### 5.3 `FR_NFR` ($N=6,086$, $C=2$, 10-Fold Stratified CV)
Source: [`results/full_suite_FR_NFR.csv`](results/full_suite_FR_NFR.csv)

| Classifier | B1 Raw | B1 S-T | B2 Raw | B2 S-T | MiniLM Raw | MiniLM Mod S-T | MPNet Raw | MPNet Mod S-T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 79.02 | 77.24 | 73.87 | 75.19 | 76.68 | 75.72 | 75.80 | 75.25 |
| Random Forest | 85.28 | 86.56 | 83.91 | 85.05 | 86.39 | 87.50 | 85.80 | 87.32 |
| SVM Linear (C=1.0) | 87.02 | 87.12 | 86.77 | 86.64 | 89.17 | 88.56 | 89.48 | 89.25 |
| SVM RBF (C=1.0) | **88.40** | **88.33** | **88.91** | **89.34** | **89.68** | **89.50** | **90.08** | **90.13** |
| Naive Bayes (GaussianNB) | — | — | 70.28 | 72.59 | 75.90 | 78.29 | 75.78 | 78.08 |
| MultinomialNB (MNB / MinMax) | 85.29 | 87.56 | 85.98 | 85.75 | 83.65 | 83.90 | 83.86 | 84.06 |
| Logistic Regression (C=1.0) | 86.89 | 87.09 | 87.89 | 87.28 | 87.87 | 87.91 | 88.20 | 88.42 |
| Logistic Regression (Tuned) | 87.18 | 87.30 | 87.37 | 86.91 | 88.79 | 88.66 | 89.12 | 89.09 |
| KNN (k=3) | 85.72 | 74.86 | 87.07 | 81.65 | 88.19 | 81.01 | 89.01 | 81.38 |
| KNN (k=5) | 86.13 | 71.38 | 87.15 | 81.58 | 88.58 | 79.51 | 88.91 | 79.66 |
| KNN (k=7) | 85.94 | 68.02 | 86.67 | 80.60 | 88.14 | 77.69 | 88.40 | 77.70 |
| AdaBoost | 73.92 | 73.19 | 80.94 | 80.15 | 81.38 | 81.58 | 83.13 | 82.60 |
| LinearSVC (C=1.5 / 2.0) | 86.90 | 86.66 | 86.41 | 86.10 | 88.71 | 88.22 | 89.19 | 89.02 |
| RidgeClassifier (alpha=1.0) | 87.46 | 87.36 | 87.86 | 87.45 | 89.29 | 88.84 | 89.39 | 89.24 |

> **Key Insight:** On large-scale binary FR/NFR (`6,086` requirements), non-linear `SVM RBF` on fused hybrid embeddings crosses **`90.13% ± 0.95%`** (**`0.7807` MCC**, Macro-F1 **`89.00%`**), beating both `B1` (`p_Holm5 = 1.42e-7`) and `B2` (`p_Holm5 = 9.28e-5`).

---

### 5.4 `FNFC` ($N=7,060$, $C=14$, 5-Fold Stratified CV, IR = `670.0:1`)
Source: [`results/full_suite_FNFC.csv`](results/full_suite_FNFC.csv)

| Classifier | B1 Raw | B1 S-T | B2 Raw | B2 S-T | MiniLM Raw | MiniLM Mod S-T | MPNet Raw | MPNet Mod S-T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | 87.00 | 86.15 | 83.50 | 81.44 | 83.60 | 83.80 | 84.35 | 83.26 |
| Random Forest | 89.42 | 88.24 | 86.59 | 87.25 | 88.87 | 89.19 | 88.78 | 89.24 |
| SVM Linear (C=1.0) | 90.03 | 90.04 | **90.33** | 89.73 | 90.85 | 90.96 | **90.98** | 90.92 |
| SVM RBF (C=1.0) | 87.59 | 88.26 | 89.53 | **90.25** | 89.79 | 90.28 | 89.92 | 90.44 |
| Naive Bayes (GaussianNB) | — | — | 66.06 | 66.60 | 82.08 | 82.24 | 82.07 | 82.15 |
| MultinomialNB (MNB / MinMax) | 85.41 | 86.08 | 85.67 | 88.13 | 87.42 | 80.61 | 87.34 | 81.43 |
| Logistic Regression (C=1.0) | 87.15 | 89.09 | 89.87 | 90.24 | 89.02 | 90.59 | 89.28 | 90.76 |
| Logistic Regression (Tuned) | 89.50 | 90.01 | 90.28 | 90.21 | 90.50 | 90.96 | 90.57 | 91.03 |
| KNN (k=3) | 87.83 | 58.37 | 87.52 | 69.43 | 88.24 | 65.16 | 88.16 | 64.12 |
| KNN (k=5) | 88.41 | 53.87 | 88.39 | 66.86 | 89.07 | 63.36 | 88.64 | 62.21 |
| KNN (k=7) | 87.97 | 52.04 | 88.44 | 64.87 | 88.88 | 61.67 | 88.84 | 60.42 |
| AdaBoost | 86.12 | 86.01 | 86.05 | 85.67 | 86.18 | 86.19 | 86.20 | 86.19 |
| LinearSVC (C=1.5 / 2.0) | **90.14** | 89.96 | 90.06 | 89.53 | **90.96** | 90.92 | 90.81 | 90.79 |
| RidgeClassifier (alpha=1.0) | 89.69 | **90.06** | 90.01 | 90.00 | 90.28 | **91.18** | 90.45 | **91.39** |

> **Key Insight:** Because `FNFC` is 85.4% Functional (`6,030 / 7,060`) with `SC = 9` samples, accuracy alone masks minority recall. Applying `Mod S-T` to `Enh_MPNet RidgeClassifier` lifts **Accuracy from `90.45% → 91.39%` (`+0.94 pp`)** while boosting **MCC by `+0.0721` (`0.5756 → 0.6477`)** and **Macro-F1 by `+9.43 pp` (`37.71% → 47.14%`)**.

---

### 5.5 `Medical_Req` ($N=320$, $C=2$, 10-Fold Stratified CV, IR = `1.02:1`)
Source: [`results/full_suite_Medical_Req.csv`](results/full_suite_Medical_Req.csv)

| Classifier | B1 Raw | B1 S-T | B2 Raw | B2 S-T | MiniLM Raw | MiniLM Mod S-T | MPNet Raw | MPNet Mod S-T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | **99.38** | **99.06** | 97.50 | 98.12 | 97.50 | 98.12 | 98.12 | 97.81 |
| Random Forest | 98.75 | 98.75 | **98.75** | **99.06** | 98.44 | 98.44 | 98.44 | 98.75 |
| SVM Linear (C=1.0) | 98.75 | 98.75 | 98.12 | 98.44 | 98.75 | 98.75 | 98.12 | 98.12 |
| SVM RBF (C=1.0) | 98.75 | 98.75 | **98.75** | 98.75 | 99.06 | 98.75 | **99.06** | 98.75 |
| Naive Bayes (GaussianNB) | — | — | 87.81 | 87.81 | 98.12 | 98.12 | 98.12 | 98.12 |
| MultinomialNB (MNB / MinMax) | 98.12 | 98.12 | 98.12 | 98.44 | 98.75 | 98.75 | **99.06** | **99.06** |
| Logistic Regression (C=1.0) | 98.44 | 98.44 | **98.75** | 98.75 | **99.38** | **99.38** | 98.75 | 98.75 |
| Logistic Regression (Tuned) | 98.75 | 98.75 | **98.75** | 98.75 | 99.06 | 98.75 | 98.75 | 98.44 |
| KNN (k=3) | 95.31 | 95.62 | 97.50 | 97.19 | 98.12 | 97.81 | 98.44 | 98.44 |
| KNN (k=5) | 96.56 | 96.25 | 96.56 | 96.56 | 98.75 | 98.44 | 98.44 | 97.81 |
| KNN (k=7) | 96.56 | 96.56 | 97.50 | 97.50 | 97.81 | 97.81 | 98.75 | 97.81 |
| AdaBoost | 98.75 | 98.44 | **98.75** | 98.75 | 98.44 | 98.44 | **99.06** | 98.44 |
| LinearSVC (C=1.5 / 2.0) | 98.75 | 98.75 | **98.75** | 98.75 | 99.06 | 98.44 | 98.12 | 98.12 |
| RidgeClassifier (alpha=1.0) | 98.75 | 98.75 | **98.75** | 98.75 | 98.75 | 98.75 | 98.75 | 98.44 |

> **Key Insight:** On small near-balanced medical requirements (`320` items), all models saturate around `98.1–99.38%`, with `Enh_MiniLM Logistic Regression (C=1.0)` matching the `99.38%` (`0.9879 MCC`) ceiling in both Raw and S-T, and `Enh_* GaussianNB` lifting from `87.81%` (B2) to `98.12%` (`+10.31 pp`).

---

## 6. SMOTE-Tomek Mechanics & Classifier Sensitivity

Evaluating both `Raw` and `S-T` across all 14 algorithms explains *when* resampling helps vs. hurts:

<p align="center">
  <img src="figures/fig5_smote_tomek_ablation_delta.png" alt="SMOTE-Tomek Sensitivity and Ablation Across Classifiers and Tracks" width="98%"/>
</p>

1. **Margin, Linear & Tree Ensembles Gain MCC:** Averaged across all 5 datasets in `Enh_MPNet`, SMOTE-Tomek improves **MCC** on `Logistic Regression (C=1.0)` (`+0.072`), `Random Forest` (`+0.046`), `MultinomialNB` (`+0.044`), `RidgeClassifier` (`+0.028`), `SVM RBF` (`+0.024`), and `Logistic Regression (Tuned)` (`+0.017`).
2. **`Mod S-T` Eliminates `AdaBoost` Collapse:** Unmoderated oversampling in `B1`/`B2` floods majority regions and causes `AdaBoost` to collapse (`-6.98 pp` and `-6.27 pp` mean accuracy), whereas bounded `Enh_MiniLM Mod S-T` (`+0.92 pp`, `+0.053` MCC) and `Enh_MPNet Mod S-T` (`+1.14 pp`, `+0.054` MCC) remain stable and positive.
3. **Why Distance-Based `KNN` Degrades Under SMOTE-Tomek (`-11.8` to `-22.4 pp`):** Interpolating dense minority points creates synthetic clusters inside majority feature space, causing local $k$-nearest neighbors to over-predict minority labels during majority test queries. Pairwise margin models (`LinearSVC`, `Ridge`, `LogReg`) should always be paired with SMOTE-Tomek rather than unweighted `KNN`.

### 6.1 Same-Feature Isolation: `Raw` vs. Unmoderated `Full S-T (1:1)` vs. `Mod S-T` (All 14 Classifiers)
Source: [`results/mod_st_vs_full_st_comparison.csv`](results/mod_st_vs_full_st_comparison.csv) (`Enh_MPNet`, identical CV folds and features, varying only the resampling policy):

| Dataset (14 Classifiers) | Metric / Speed | `Raw` | `Full S-T (1:1)` | `Mod S-T` | `Mod S-T` Wins vs. `Full S-T` |
|---|---|---:|---:|---:|---|
| **`PROMISE_exp`** | Mean Accuracy | `72.16%` | `71.73%` | **`73.37%`** | **`8 / 14`** |
| **`PROMISE_exp`** | Mean MCC | `0.6087` | `0.6350` | **`0.6423`** | **`8 / 14`** |
| **`PROMISE_exp`** | Mean Macro-F1 | `48.26%` | **`57.10%`** | `55.94%` | `6 / 14` |
| **`PROMISE_exp`** | Fold Prep Time | `41.5s` | `32.5s` | **`5.1s`** | `~6.4× faster` |
| **`DOSSPRE`** | Mean Accuracy | **`73.78%`** | `66.13%` | `70.12%` | **`13 / 14`** (`+3.99 pp`) |
| **`DOSSPRE`** | Mean MCC | `0.5238` | `0.5283` | **`0.5436`** | **`11 / 14`** |
| **`DOSSPRE`** | Mean Macro-F1 | `48.08%` | **`53.43%`** | `53.15%` | `8 / 14` |
| **`DOSSPRE`** | Fold Prep Time | `1.2s` | `61.5s` | **`6.9s`** | `~8.9× faster` |

> **Takeaway:** Holding features fixed on `Enh_MPNet`, `Mod S-T` outperforms unmoderated `Full S-T (1:1)` on mean Accuracy (`8/14` on `PROMISE_exp`; `13/14` on `DOSSPRE`) and mean MCC (`8/14`; `11/14`), lifts top `LinearSVC (C=1.5)` on `PROMISE_exp` to **`85.24%` Acc / `71.95%` M-F1 / `0.8012` MCC**, and prevents `DOSSPRE` KNN (`47.50% → 53.20%`) and AdaBoost (`46.05% → 65.27%`) collapse at **`6.4×–8.9×`** lower resampling cost.

---

## 7. Component Ablation, Nested CV, Overfitting & Cost Audits

### 7.1 Step-by-Step Component Ablation (`PROMISE_exp`, 10-Fold Stratified CV)
Source: [`results/ablation_study.csv`](results/ablation_study.csv)

| Incremental Pipeline Step | Accuracy (%) | Weighted-F1 (%) | Macro-F1 (%) | Balanced Acc (%) | MCC |
|---|---:|---:|---:|---:|---:|
| 1. Baseline 2 Exact (`TF-IDF(1k, eng)` + `MiniLM` + `SVC`) | `80.39 ± 2.54` | 78.89 | 62.94 | 61.31 | `0.7327 ± 0.0369` |
| 2. + Domain TF-IDF (`stop_words=None`, 1–2g, sublinear) | `82.04 ± 2.91` | 80.42 | 65.71 | 64.47 | `0.7557 ± 0.0404` |
| 3. + Character n-grams (`char_wb` 3–5g, `0.7×`) | `82.45 ± 3.18` | 80.90 | 66.44 | 65.00 | `0.7614 ± 0.0446` |
| 4. + Joint $\ell_2$-Normalized Fusion (`LinearSVC C=1.0`) | `81.73 ± 2.16` | 80.09 | 63.95 | 62.82 | `0.7518 ± 0.0299` |
| 5. + Full `SMOTE-Tomek` (`k=3`, `MiniLM`, `LinearSVC C=1.5`) | `82.87 ± 2.12` | 82.06 | 67.71 | 68.00 | `0.7708 ± 0.0270` |
| 6. + `Mod S-T` + Weight(1.2:1) + `C=2.5` (`MiniLM`) | `83.08 ± 1.32` | 81.92 | 65.90 | 65.77 | `0.7718 ± 0.0182` |
| **7. + Upgraded SBERT (`all-mpnet-base-v2`) + `Full S-T` (`C=1.0`)** | **`85.45 ± 2.51`** | **`84.71`** | **`72.79`** | **`73.02`** | **`0.8049 ± 0.0343`** |
| **8. + Upgraded SBERT (`all-mpnet-base-v2`) + `Mod S-T` (`C=1.0`)** | `85.35 ± 2.30` | 84.48 | 72.21 | 71.69 | `0.8027 ± 0.0310` |

<p align="center">
  <img src="figures/fig6_incremental_ablation_waterfall.png" alt="Incremental Component Ablation Waterfall and Multi-Metric Trajectory" width="96%"/>
</p>

### 7.2 Anti-Overfitting Audits (`Nested 10×5 CV`, `10×10 Repeated CV`, `Train–Val Gap`) & Runtime Cost
Sources: [`nested_cv_results.csv`](results/nested_cv_results.csv), [`repeated_10x10_cv.csv`](results/repeated_10x10_cv.csv), [`overfitting_train_val_gap.csv`](results/overfitting_train_val_gap.csv), [`computational_cost.csv`](results/computational_cost.csv)

- **Strict 10×5 Nested CV** *(zero hyperparameter leakage)*:
  - `Enhanced MiniLM`: **`82.35 ± 1.86%`** Acc (`81.32%` W-F1, `65.88%` M-F1, **`0.7622 ± 0.0247`** MCC)
  - `Enhanced MPNet`: **`85.45 ± 2.19%`** Acc (`84.59%` W-F1, `72.84%` M-F1, **`0.8042 ± 0.0299`** MCC)
- **Unseen 10-Repeat × 10-Fold CV (`100` random splits, fixed hyperparameters)**:
  - `B1_LR_SMOTE`: `77.71 ± 3.70%` (`0.6994` MCC) → `B2_SVML_Base`: `80.20 ± 3.88%` (`0.7300` MCC) → `Enh_MiniLM`: **`82.94 ± 3.11%`** (`0.7705` MCC) → `Enh_MPNet`: **`84.57 ± 3.14%`** (**`0.7922`** MCC)
- **Train–Validation Overfitting Gap & Per-Fold Cost:**

| Model Track | Train Acc (%) | Val Acc (%) | Train–Val Gap (pp) | SBERT Size | Fold Train (s) | Fold Infer (s) / ms per req |
|---|---:|---:|---:|---:|---:|---|
| `B1`: TF-IDF + S-T (`LR`) | 99.57 | `76.99 ± 2.15` | `22.58` | — | — | — |
| `B2`: TF-IDF(1k) + MiniLM (`SVM Lin`) | 98.69 | `80.39 ± 2.54` | `18.31` | 86.6 MB | — | — |
| `Enh_MiniLM Mod S-T` (`LinearSVC`) | 99.77 | `83.08 ± 1.32` | `16.70` | 86.6 MB | **5.89 s** | **0.414 s** (~4.3 ms/req) |
| **`Enh_MPNet Mod S-T` (`LinearSVC`)** | 99.59 | **`85.35 ± 2.30`** | **`14.24`** *(-8.34 vs B1)* | 417.7 MB | **22.54 s** | **2.441 s** (~25.2 ms/req) |

<p align="center">
  <img src="figures/fig8_generalization_gap_and_cost.png" alt="Train-Validation Overfitting Gap and Computational Cost Breakdown" width="96%"/>
</p>

---

## 8. Two-Level Statistical Validation (Friedman–Nemenyi & Holm–McNemar)

<p align="center">
  <img src="figures/fig7_nemenyi_critical_difference.png" alt="Level 2 Friedman-Nemenyi CD Diagram and Level 1 Per-Dataset Significance" width="98%"/>
</p>

### 8.1 Level 2 — Global Friedman & Nemenyi Post-Hoc Ranking (65 Paired Blocks: 5 Datasets × 13 Shared Classifiers)
Source: [`results/all_datasets_level2_friedman_nemenyi.csv`](results/all_datasets_level2_friedman_nemenyi.csv) | **MCC Omnibus:** $\chi^2_F = 97.291$, **$p = 3.91 \times 10^{-18}$**, **$CD = 1.3023$** ($\alpha = 0.05$)

| Track | Mean MCC | Mean Rank *(MCC)* | Nemenyi $p$ vs `MPNet Mod S-T` | Holm–Wilcoxon $p$ | Mean Acc (%) | Mean Rank *(Acc)* |
|---|---:|---:|---:|---:|---:|---:|
| **`Enh_MPNet Mod S-T` (Ours)** | **`0.6703`** | **`3.0462`** *(Rank #1)* | — | — | 81.87 | 3.4462 |
| `Enh_MPNet Raw` (Ours) | 0.6649 | 3.3308 | 0.9979 | 0.2127 | **84.16** | **3.0692** |
| `Enh_MiniLM Mod S-T` (Ours) | 0.6620 | 3.6462 | 0.8593 | `2.67e-4` | 81.44 | 3.9000 |
| `Enh_MiniLM Raw` (Ours) | 0.6567 | 4.0308 | 0.2981 | `0.0301` | 83.67 | 3.7462 |
| `B2 S-T` *(Baseline 2)* | 0.6411 | 5.0538 | **`8.09e-5`** | **`2.91e-6`** | 79.87 | 5.3769 |
| `B2 Raw` *(Baseline 2)* | 0.6278 | 5.3462 | **`2.40e-6`** | **`7.72e-4`** | 82.74 | 4.9615 |
| `B1 Raw` *(Baseline 1)* | 0.5924 | 5.7077 | **`1.64e-8`** | **`1.72e-4`** | 81.38 | 5.4077 |
| `B1 S-T` *(Baseline 1)* | 0.6091 | 5.8385 | **`2.27e-9`** | **`3.11e-7`** | 77.42 | 6.0923 |

*(Accuracy across all 13 classifiers has $\chi^2_F = 95.093, p = 1.11 \times 10^{-17}$; `Enh_MPNet Raw` ranks #1 in raw Accuracy across all 13 classifiers due to `KNN`'s S-T drop, while `Enh_MPNet Mod S-T` ranks #1 in overall MCC.)*

### 8.2 Level 1 — Per-Dataset Out-of-Fold McNemar, Holm-5, Wilcoxon & Effect Size
Source: [`results/all_datasets_level1_significance.csv`](results/all_datasets_level1_significance.csv)

| Dataset | Comparison | Acc A vs B | $\Delta$Acc / $\Delta$MCC | McNemar W / L | $p_{\text{McNemar}}$ | $p_{\text{Holm5}}$ | $p_{\text{Wilcoxon}}$ | Cohen’s $d$ | Cliff’s $\delta$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PROMISE_exp`** | `Enh_MPNet` vs `B1` | 85.14 vs 77.82 | +7.32 / +0.1037 | 101 / 30 | **`3.50e-10`** | **`1.75e-9`** | `0.00195` | **2.692** | 1.00 |
| **`PROMISE_exp`** | `Enh_MPNet` vs `B2` | 85.14 vs 80.81 | +4.33 / +0.0567 | 62 / 20 | **`3.71e-6`** | **`1.86e-5`** | `0.00391` | **1.608** | 0.79 |
| **`PROMISE_exp`** | `Enh_MiniLM` vs `B2` | 82.56 vs 80.81 | +1.75 / +0.0223 | 39 / 22 | **`0.0396`** | 0.1189 | 0.0578 | 0.707 | 0.44 |
| **`DOSSPRE`** | `Enh_MPNet` vs `B1` | 81.83 vs 77.05 | +4.79 / +0.0974 | 102 / 39 | **`1.10e-7`** | **`2.21e-7`** | `0.00195` | **2.352** | 0.80 |
| **`DOSSPRE`** | `Enh_MPNet` vs `B2` | 81.83 vs 80.31 | +1.52 / +0.0315 | 59 / 39 | 0.0544 | 0.1088 | 0.0630 *(MCC `0.0195`)* | 0.750 | 0.34 |
| **`FR_NFR`** | `Enh_MPNet` vs `B1` | 90.13 vs 88.40 | +1.73 / +0.0400 | 233 / 128 | **`3.56e-8`** | **`1.42e-7`** | `0.00977` | **1.303** | 0.69 |
| **`FR_NFR`** | `Enh_MPNet` vs `B2` | 90.13 vs 88.96 | +1.17 / +0.0268 | 178 / 107 | **`3.09e-5`** | **`9.28e-5`** | `0.03711` | **0.819** | 0.42 |
| **`FR_NFR`** | `Enh_MiniLM` vs `B2` | 89.68 vs 88.96 | +0.72 / +0.0160 | 114 / 70 | **`0.00146`** | **`0.00583`** | `0.02088` | **0.957** | 0.25 |
| **`FNFC`** | `Enh_MPNet` vs `B1` | 91.39 vs 90.14 | +1.25 / +0.0792 | 177 / 89 | **`7.36e-8`** | **`2.21e-7`** | 0.0625 *($t$ `0.0130`)* | **1.906** | 1.00 |
| **`FNFC`** | `Enh_MPNet` vs `B2` | 91.39 vs 90.33 | +1.06 / +0.0550 | 169 / 94 | **`4.38e-6`** | **`1.86e-5`** | 0.0679 *($t$ `0.0346`)* | **1.408** | 0.96 |
| **`FNFC`** | `Enh_MiniLM` vs `B2` | 91.18 vs 90.33 | +0.85 / +0.0475 | 153 / 93 | **`1.58e-4`** | **`7.88e-4`** | 0.0625 *($t$ `0.0316`)* | **1.450** | 0.76 |
| **`Medical_Req`** | `Enh_MPNet` vs `B1`/`B2` | 99.06 vs 99.38 / 98.44 | -0.31 / +0.62 | 2/3 & 3/1 | 1.000 / 0.625 | 1.000 / 0.625 | 0.655 / 0.317 | ceiling parity | — |

---

## 9. Error Analysis, Long-Tail Minority F1 Gains & Interpretability

Sources: [`classwise_comparison.csv`](results/classwise_comparison.csv), [`confusion_matrix_mpnet.csv`](results/confusion_matrix_mpnet.csv), [`top_error_pairs.csv`](results/top_error_pairs.csv), [`top_features_per_class.csv`](results/top_features_per_class.csv)

### 9.1 Per-Class F1-Score Across All 12 `PROMISE_exp` Classes (Ordered by Support)

| Class | Support | `B1` (LR+S-T) | `B2` (SVM Lin) | `Enh_MiniLM` | **`Enh_MPNet`** | $\Delta$F1 (`MPNet − B2`) | Top Learned TF-IDF N-Grams |
|---|---:|---:|---:|---:|---:|---:|---|
| **`F`** *(Functional)* | 444 | 0.8758 | 0.8800 | 0.9069 | **0.9227** | `+0.0427` | `shall display (0.92)`, `have an (0.88)`, `authenticate (0.80)` |
| **`SE`** *(Security)* | 125 | 0.7923 | 0.8333 | 0.8571 | **0.8617** | `+0.0284` | **`only (1.30)`**, `data (0.87)`, `viruses (0.82)`, `access (0.74)` |
| **`US`** *(Usability)* | 85 | 0.6506 | 0.7117 | 0.7904 | **0.7975** | **`+0.0858`** | `shall provide (1.23)`, `friendly (1.21)`, `use standard (0.94)` |
| **`O`** *(Operational)* | 77 | 0.6065 | 0.6456 | 0.6792 | **0.7215** | **`+0.0759`** | `interface with (1.71)`, `operating system (1.33)`, `microsoft (1.25)` |
| **`PE`** *(Performance)* | 67 | 0.7742 | 0.8682 | 0.9120 | **0.9302** | `+0.0620` | `seconds (1.11)`, `shall let (1.03)`, `in under (0.84)` |
| **`LF`** *(Look & Feel)* | 49 | 0.5745 | **0.7312** | 0.6737 | 0.7143 | `-0.0169` | `simple (1.24)`, `to display (0.91)`, `shall comply (0.89)` |
| **`A`** *(Availability)* | 31 | 0.8065 | 0.8421 | 0.8182 | **0.8923** | `+0.0502` | `be available (0.89)`, `99 (0.83)`, `connected to (0.80)` |
| **`MN`** *(Maintainability)* | 24 | 0.4651 | 0.5128 | 0.5106 | **0.6087** | **`+0.0959`** | `new (1.22)`, `code (1.03)`, `must run (0.90)` |
| **`SC`** *(Scalability)* | 22 | 0.5854 | 0.5641 | 0.5714 | **0.6977** | **`+0.1336`** | `000 (0.90)`, `years (0.81)`, `to support (0.78)` |
| **`FT`** *(Fault Tolerance)* | 18 | 0.5161 | 0.5714 | 0.6429 | **0.7742** | **`+0.2028`** | `fault (1.33)`, `operational (0.79)`, `be robust (0.67)` |
| **`L`** *(Legal)* | 15 | 0.6400 | 0.6400 | **0.7407** | **0.7407** | **`+0.1007`** | `comply (1.20)`, `comply with (0.97)`, `will comply (0.89)` |
| **`PO`** *(Portability)* | 12 | 0.2105 | 0.1176 | 0.3810 | **0.4211** | **`+0.3035`** | `on windows (1.14)`, `be portable (1.03)`, `operating systems (0.80)` |

> **Why Stop-Word Retention Matters Empirically:** Notice that `B2`'s `stop_words='english'` deletes top class-discriminative cues including **`only`** (`#1` weight `1.30` for Security `SE`), **`with` / `will`** (`comply with`, `will comply` for Legal `L`), **`in` / `under`** (`in under` for Performance `PE`), and **`on`** (`on windows` for Portability `PO`). Preserving them lifts the long-tail NFR classes **`PO` (+0.3035), `FT` (+0.2028), `SC` (+0.1336), `L` (+0.1007), and `MN` (+0.0959)**.

<p align="center">
  <img src="figures/fig10_classwise_f1_promise.png" alt="Per-Class F1-Score and Minority-Class Gain on PROMISE_exp" width="94%"/>
</p>

<p align="center">
  <img src="figures/fig9_confusion_matrix_promise.png" alt="12-Class Out-of-Fold Confusion Matrix and Top Error Pairs" width="98%"/>
</p>

Residual errors cluster strictly in natural multi-intent semantic boundaries: `F ↔ SE` (`25` requirements), `US ↔ LF` (`12` UI/UX overlap items), `US → F` (`8`), `LF → F` (`7`), and `PO → O` (`6` operating-environment overlaps).

---

## 10. Quickstart, Repository Structure & Citation

### Repository Layout

```text
hybrid-tfidf-sbert-re/
├── data/               # 5 bundled public RE CSVs + schema reference (data/README.md)
├── src/hybrid_re/      # Modular leak-free Python library (datasets, features, models, stats)
├── scripts/            # Reproducible CLI runners for benchmarks, significance, summaries & 600 DPI plots
├── results/            # Verified CSV artifacts (all 550 runs, Level 1 & 2 significance, ablation & audits)
├── figures/            # All 11 publication-ready figures (600 DPI caption-free PNGs + architecture diagram)
├── tests/              # Pytest suite verifying datasets, inside-fold isolation, stats math & CSV integrity
├── REPRODUCIBILITY.md  # Full CLI commands, package pins, & experimental notes
├── CITATION.cff        # Machine-readable citation metadata
└── pyproject.toml      # PEP 621 package & pytest configuration
```

### Quickstart

```bash
git clone https://github.com/umertanveer25/hybrid-tfidf-sbert-re.git
cd hybrid-tfidf-sbert-re
pip install -r requirements-lock.txt
pip install -e .

# 1. Verify datasets, leak-free fold isolation, CLI scripts, statistical tests, and CSV completeness
pytest -v

# 2. Print & export paired Raw vs. SMOTE-Tomek summary tables across all 5 datasets
python scripts/export_summary_tables.py

# 3. Run global Friedman-Nemenyi validation offline from saved CSVs (or full Level 1 + 2 with --jobs 10)
python scripts/run_significance.py --level2-only

# 4. Re-run benchmark on any dataset (or `--dataset all`)
python scripts/run_full_benchmark.py --dataset PROMISE_exp --jobs 8

# 5. Re-run PROMISE_exp ablation, 10x5 nested CV, 10x10 repeated CV, overfitting & interpretability audits
python scripts/run_ablation_and_audits.py --only all
python scripts/run_overfitting_and_repeated_cv.py

# 6. Re-run direct Enh_MPNet Raw vs. Full SMOTE-Tomek (1:1) vs. Mod S-T isolation across 14 classifiers
python scripts/run_smote_tomek_comparison.py --jobs 8

# 7. Regenerate all 600 DPI caption-free publication figures
python scripts/generate_figures.py --only all
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for complete hardware/software details and full reproduction runtimes.

### Citation

If you build on this benchmark, codebase, or methodology, please cite using [`CITATION.cff`](CITATION.cff) or the archival Zenodo DOI ([`10.5281/zenodo.25124174`](https://doi.org/10.5281/zenodo.25124174)):

```bibtex
@software{tanveer2026hybrid_re,
  author       = {Tanveer, Umer},
  title        = {hybrid-tfidf-sbert-re: Leak-Free Dual-TF-IDF + Frozen SBERT with Moderated SMOTE-Tomek for Imbalanced Software Requirements Classification},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25124174},
  url          = {https://doi.org/10.5281/zenodo.25124174}
}
```

### License

Released under the [MIT License](LICENSE).
