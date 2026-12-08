# Reproducibility Guide

Every table, statistical test, and 600 DPI figure reported in the repository can be verified or regenerated end-to-end using the commands below.

## 1. Environment Setup

Tested environment:
- **Python:** 3.12 (requires Python `>=3.10`)
- **Verified Packages:** `numpy==1.26.4`, `pandas==2.2.3`, `scipy==1.13.1`, `scikit-learn==1.6.1`, `imbalanced-learn==0.14.0`, `sentence-transformers==3.3.1`, `matplotlib==3.10.1`, `joblib==1.4.2`

```bash
# Exact tested dependency versions (recommended for exact artifact reproduction)
pip install -r requirements-lock.txt
pip install -e .

# Or flexible minimum bounds
pip install -r requirements.txt
pip install -e .
```

## 2. Instant Offline Verification (< 15 seconds)

```bash
# Run unit, data-leakage, statistical, and CSV integrity tests
pytest -v

# Re-compute Level 2 Friedman + Nemenyi omnibus statistics from saved CSVs
python scripts/run_significance.py --level2-only

# Re-export paired Raw vs. SMOTE-Tomek summary tables & champion summary CSV
python scripts/export_summary_tables.py

# Regenerate all 10 600-DPI caption-free figures from saved CSVs
python scripts/generate_figures.py --only all
```

## 3. Full End-to-End Benchmark Re-Execution (550 Evaluations)

All random splits (`StratifiedKFold(shuffle=True, random_state=42)`) and estimators use fixed seeds (`RANDOM_STATE=42`). Parallelize CV folds cleanly across CPU cores with `--jobs`:

```bash
# Run individual benchmark datasets
python scripts/run_full_benchmark.py --dataset PROMISE_exp --jobs 8
python scripts/run_full_benchmark.py --dataset DOSSPRE --jobs 8
python scripts/run_full_benchmark.py --dataset Medical_Req --jobs 8
python scripts/run_full_benchmark.py --dataset FR_NFR --jobs 8
python scripts/run_full_benchmark.py --dataset FNFC --jobs 5

# Or run all 5 datasets sequentially
python scripts/run_full_benchmark.py --dataset all --jobs 8
```

## 4. Full Level 1 + Level 2 Statistical Validation

Re-evaluates per-dataset out-of-fold predictions for champion tracks to compute exact binomial McNemar tests, Holm–Bonferroni adjustments, paired $t$-tests, Wilcoxon signed-rank tests, Cohen's $d$, and Cliff's $\delta$:

```bash
python scripts/run_significance.py --jobs 10
```

## 5. Deep Audits (`PROMISE_exp` Ablation, Nested CV, 10×10 Repeated CV, Cost, Error & Per-Class F1)

Every audit CSV in `results/` is reproducible via two standalone scripts:

```bash
# Component ablation, 10x5 nested CV, cost profiling, 12x12 confusion matrix, error pairs, top features, & classwise F1
python scripts/run_ablation_and_audits.py --only all

# Or individual stages: --only ablation | nested | cost | error | classwise
python scripts/run_ablation_and_audits.py --only ablation

# Train-validation overfitting gap + 10-repeat x 10-fold unseen CV (100 folds)
python scripts/run_overfitting_and_repeated_cv.py
```

## Methodological & Reproducibility Notes

1. **Zero Data Leakage:** `TfidfVectorizer` (Word 1–2g + `char_wb` 3–5g), row-wise $\ell_2$ normalization, `SMOTE-Tomek`, and `MinMaxScaler` (for `MultinomialNB`) are instantiated and fit **exclusively inside each training fold** (`src/hybrid_re/features.py`).
2. **Naive Bayes Handling:** Sparse `B1` uses `MultinomialNB` directly (13 classifiers). Dense hybrid tracks (`B2`, `Enh_MiniLM`, `Enh_MPNet`) include both `GaussianNB` and non-negative scaled `MinMaxScaler -> MultinomialNB` (14 classifiers).
3. **Large-$N$ Linear SVM Solver:** For $N > 2000$ (`FR_NFR`, `FNFC`), `SVM Linear (C=1.0)` uniformly dispatches to `LinearSVC(C=1.0)` across all 4 tracks for tractability.
4. **SMOTE-Tomek Balancing:** On heavily imbalanced multi-class datasets (`PROMISE_exp`, `DOSSPRE`, `FNFC`), `Enh_*` uses bounded moderated targets (`cap_ratio=0.45`, or `0.15` on extreme 670:1 `FNFC`) with safe `k_neighbors <= 3`. On near-balanced binary datasets (`FR_NFR`, `Medical_Req`) where `min_class >= cap_ratio * max_class`, `Enh_*` cleanly falls back to standard `SMOTETomek` (matching `B1`/`B2`).
