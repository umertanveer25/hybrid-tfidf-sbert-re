# Benchmark Datasets (`data/`)

All 5 public Software Requirements Engineering (RE) benchmark CSVs are bundled here with unified cleaning (`dropna()`, `.str.strip()`, non-empty text check):

| Dataset Key | File | Samples ($N$) | Classes ($C$) | Min / Max Class | Imbalance Ratio (IR) | CV Folds | Text / Label Columns | Encoding |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`PROMISE_exp`** | `requirements_promise.csv` | 969 | 12 | 12 / 444 | 37.0:1 | 10-fold | `Requirement` / `Label` | UTF-8 |
| **`DOSSPRE`** | `DOSSPRE_multi_class.csv` | 1,316 | 11 | 33 / 801 | 24.3:1 | 10-fold | `Requirement` / `Class` | Latin-1 |
| **`FR_NFR`** | `FR_NFR_Dataset.csv` | 6,086 | 2 | 2,122 / 3,964 | 1.9:1 | 10-fold | `Requirement Text` / `Type` | UTF-8 |
| **`FNFC`** | `FNFC.csv` | 7,060 | 14 | 9 / 6,030 | 670.0:1 | 5-fold | `text` / `class` | Latin-1 |
| **`Medical_Req`** | `medical_req_dataset.csv` | 320 | 2 | 158 / 162 | 1.0:1 | 10-fold | `Requirement Text` / `Label` | UTF-8 |

> Note: `FNFC` uses Stratified 5-Fold CV (`min class support = 9`) because at least 5 folds are needed to maintain >=1 validation sample and >=7 training samples for minority SMOTE interpolation (`k_neighbors <= 3`).
