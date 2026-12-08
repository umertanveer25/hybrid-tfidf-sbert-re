# Leak-Free Dual-TF-IDF + Frozen SBERT with Moderated SMOTE-Tomek for Imbalanced Software Requirements Classification

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)
[![550 Benchmark Runs](https://img.shields.io/badge/Evaluations-550%20Model%20Runs-0F766E.svg)](results/)
[![600 DPI Figures](https://img.shields.io/badge/Figures-600%20DPI%20Ready-2563EB.svg)](figures/)

Reproducible, strictly leak-free benchmark and multi-dataset evaluation comparing **Baseline 1 (TF-IDF + SMOTE-Tomek)**, **Baseline 2 (Unigram TF-IDF + `all-MiniLM-L6-v2`)**, and our **Proposed Dual Word+Char TF-IDF + Frozen SBERT (`all-MiniLM-L6-v2` / `all-mpnet-base-v2`) + Moderated SMOTE-Tomek** pipeline across **5 public Software Requirements Engineering (RE) benchmarks** and **14 classical ML classifiers**.

> Zero transformer fine-tuning, zero GPU requirement at inference (`~4.3–25.2 ms` per requirement), and zero cross-fold leakage.

---

<p align="center">
  <img src="figures/fig1_architecture_diagram.jpg" alt="Zero-Leakage Hybrid Dual-TF-IDF + Frozen SBERT + Moderated SMOTE-Tomek Architecture" width="96%"/>
</p>

---

## Key Contributions & Core Method Differences vs. Prior Baselines

| Component | Baseline 1 *(TF-IDF)* | Baseline 2 *(TF-IDF + MiniLM)* | **Proposed Hybrid Framework (Ours)** |
|---|---|---|---|
| **Lexical Representation** | Default unigram `TfidfVectorizer` | Stop-word-filtered unigrams (`max=1,000`, `stop_words='english'`) | **Domain-faithful Word (1–2g, `stop_words=None`, sublinear TF, 3k)** + **Morphological `char_wb` (3–5g, `0.7×`, 3k)** |
| **Feature Normalization** | Sparse unnormalized TF-IDF | Raw `[X_tfidf \|\| X_sbert]` stack *(fails unscaled `MNB`)* | **Independent block L2 + Joint L2 Fusion** (`L2([X_tfidf, X_sbert])`) + `MinMaxScaler` for `MNB` |
| **Frozen SBERT Encoder** | None | `all-MiniLM-L6-v2` (384-d) | Both **`all-MiniLM-L6-v2`** *(fairness)* & **`all-mpnet-base-v2`** (768-d, still frozen) |
| **Imbalance Resampling** | Unmoderated `SMOTETomek` | Unmoderated `SMOTETomek` | **Moderated `SMOTE-Tomek`** (`cap_ratio=0.15–0.45`, `k_safe ≤ 3`) with standard fallback on near-balanced binary data |
| **Classifiers & Validation** | 11 models, single dataset | 10 models, `PROMISE_exp` | **14 classifiers × 8 tracks × 5 datasets (550 runs)** + **10×5 Nested CV** + **Level 1 & 2 Statistical Validation** |

---

## Headline 5-Dataset Benchmark Results (`Raw` & `SMOTE-Tomek`, Stratified CV)

All 550 experimental configurations are verified in [`results/`](results/):

| Dataset | $N$ / $C$ / IR | B1 Best *(TF-IDF)* | B2 Best *(TF-IDF+MiniLM)* | Proposed `Enh_MiniLM` *(Ours)* | Proposed `Enh_MPNet` *(Ours)* | Top Proposed MCC |
|---|---:|---:|---:|---:|---:|---:|
| **`PROMISE_exp`** | 969 / 12 / 37.0:1 | `77.82%` *(SVM Lin S-T)* | `80.81%` *(LR Tuned S-T)* | `82.56%` *(LinearSVC S-T)* | **`85.14%`** *(LinearSVC S-T)* | **`0.7997`** |
| **`DOSSPRE`** | 1,316 / 11 / 24.3:1 | `77.05%` *(LinearSVC Raw)* | `80.31%` *(SVM Lin Raw)* | `80.39%` *(LR Tuned Raw)* | **`81.83%`** *(LR Tuned S-T)* | **`0.6920`** |
| **`FR_NFR`** | 6,086 / 2 / 1.9:1 | `88.40%` *(SVM RBF Raw)* | `89.34%` *(SVM RBF S-T)* | `89.68%` *(SVM RBF Raw)* | **`90.13%`** *(SVM RBF S-T)* | **`0.7807`** |
| **`FNFC`** | 7,060 / 14 / 670.0:1 | `90.14%` *(LinearSVC Raw)* | `90.33%` *(SVM Lin Raw)* | `91.18%` *(Ridge S-T)* | **`91.39%`** *(Ridge S-T)* | **`0.6477`** |
| **`Medical_Req`** | 320 / 2 / 1.0:1 | **`99.38%`** *(DT Raw)* | `99.06%` *(RF S-T)* | **`99.38%`** *(LR C=1.0)* | `99.06%` *(MNB/RBF/Ada)* | **`0.9879`** |

*(Additional `PROMISE_exp` 10×5 Nested CV: `Enh_MPNet = 85.45 ± 2.19%`, `0.8042 MCC`; `FullSMOTE` peak `= 85.45%`, `0.8049 MCC`; Overfitting train–validation gap drops from `22.58 pp` in B1 and `18.31 pp` in B2 down to **`14.24 pp`**.)*

<p align="center">
  <img src="figures/fig2_five_dataset_comparison.png" alt="Cross-Dataset Champion Accuracy and MCC Across 5 Benchmarks" width="94%"/>
</p>

---

## Two-Level Statistical Validation

### Level 2 — Global Friedman & Nemenyi Critical Difference (65 Blocks: 5 Datasets × 13 Shared Classifiers)
From [`results/all_datasets_level2_friedman_nemenyi.csv`](results/all_datasets_level2_friedman_nemenyi.csv):
- **Global Friedman Test (MCC):** $\chi^2_F = 97.291$, **$p = 3.91 \times 10^{-18}$** (`CD = 1.3023` at $\alpha = 0.05$)
- **Track Rankings (MCC, lower rank = better):**
  1. **`Enh_MPNet S-T`:** Rank **`3.046`** *(Mean MCC `0.6703`)*
  2. `Enh_MPNet Raw`: Rank `3.331` *(Mean MCC `0.6649`)*
  3. `Enh_MiniLM S-T`: Rank `3.646` *(Holm–Wilcoxon $p = 2.67 \times 10^{-4}$ vs rank 1)*
  4. `Enh_MiniLM Raw`: Rank `4.031`
  5. `B2 S-T`: Rank `5.054` *(Nemenyi $p = 8.09 \times 10^{-5}$, Holm–Wilcoxon $p = 2.91 \times 10^{-6}$)*
  6. `B2 Raw`: Rank `5.346` *(Nemenyi $p = 2.40 \times 10^{-6}$, Holm–Wilcoxon $p = 7.72 \times 10^{-4}$)*
  7. `B1 Raw`: Rank `5.708` *(Nemenyi $p = 1.64 \times 10^{-8}$)*
  8. `B1 S-T`: Rank `5.839` *(Nemenyi $p = 2.27 \times 10^{-9}$)*

### Level 1 — Per-Dataset Out-of-Fold McNemar (Holm-5 Adjusted) & Cohen's $d$
From [`results/all_datasets_level1_significance.csv`](results/all_datasets_level1_significance.csv):

| Dataset | `Enh_MPNet` vs `B1` ($\Delta\text{Acc}$ / $p_{\text{Holm5}}$ / $d$) | `Enh_MPNet` vs `B2` ($\Delta\text{Acc}$ / $p_{\text{Holm5}}$ / $d$) | `Enh_MiniLM` vs `B2` ($\Delta\text{Acc}$ / $p_{\text{McNemar}}$ / $d$) |
|---|---|---|---|
| **`PROMISE_exp`** | `+7.32 pp` / **`1.75e-9`** / `2.692` | `+4.33 pp` / **`1.86e-5`** / `1.608` | `+1.75 pp` / **`0.0396`** / `0.707` |
| **`DOSSPRE`** | `+4.79 pp` / **`2.21e-7`** / `2.352` | `+1.52 pp` / `0.1088` *(MCC Wilc **`0.0195`**)* / `0.750` | `+0.08 pp` / `1.000` / `0.059` |
| **`FR_NFR`** | `+1.73 pp` / **`1.42e-7`** / `1.303` | `+1.17 pp` / **`9.28e-5`** / `0.819` | `+0.72 pp` / **`0.0015`** / `0.957` |
| **`FNFC`** | `+1.25 pp` / **`2.21e-7`** / `1.906` | `+1.06 pp` / **`1.86e-5`** / `1.408` | `+0.85 pp` / **`1.58e-4`** / `1.450` |
| **`Medical_Req`** | `-0.31 pp` / `1.000` *(ceiling)* / `-0.136` | `+0.62 pp` / `0.625` *(ceiling)* / `0.316` | `+0.94 pp` / `0.250` / `0.621` |

---

## Repository Structure

```text
hybrid-tfidf-sbert-re/
├── data/               # All 5 public RE benchmark CSVs + schema documentation
├── src/hybrid_re/      # Modular, leak-free Python library (features, models, datasets, stats)
├── scripts/            # Reproducible CLI entry points for benchmarks, significance, & 600 DPI plots
├── results/            # Verified benchmark CSVs (5 full_suite CSVs + significance + audits)
├── figures/            # 600 DPI caption-free publication PNGs + architecture diagram
├── tests/              # Pytest suite verifying dataset shapes, leak-free folds, stats, & CSVs
├── REPRODUCIBILITY.md  # Full reproduction & runtime guide
├── CITATION.cff        # Machine-readable citation metadata
└── pyproject.toml      # Package and pytest configuration
```

---

## Quickstart

```bash
git clone https://github.com/umertanveer25/hybrid-tfidf-sbert-re.git
cd hybrid-tfidf-sbert-re
pip install -r requirements.txt
pip install -e .

# 1. Run test suite (dataset schemas, fold isolation, Holm/McNemar math, CSV checks)
pytest -v

# 2. Export paired Raw vs. SMOTE-Tomek benchmark tables
python scripts/export_summary_tables.py

# 3. Re-run benchmark on any dataset (or `--dataset all`)
python scripts/run_full_benchmark.py --dataset PROMISE_exp --jobs 8

# 4. Regenerate all 600 DPI publication figures
python scripts/generate_figures.py --only all
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for complete experiment commands and methodological details.

---

## Citation

If you find this benchmark or codebase useful, please cite using [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
