"""Portable dataset registry and frozen SBERT loader for all 5 RE benchmarks."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
FIG_DIR = PROJECT_DIR / "figures"
RANDOM_STATE = 42

DATASET_SPECS: dict[str, tuple[Path, str, str, str, int]] = {
    "PROMISE_exp": (DATA_DIR / "requirements_promise.csv", "Requirement", "Label", "utf-8", 10),
    "DOSSPRE": (DATA_DIR / "DOSSPRE_multi_class.csv", "Requirement", "Class", "latin1", 10),
    "FR_NFR": (DATA_DIR / "FR_NFR_Dataset.csv", "Requirement Text", "Type", "utf-8", 10),
    "FNFC": (DATA_DIR / "FNFC.csv", "text", "class", "latin1", 5),
    "Medical_Req": (DATA_DIR / "medical_req_dataset.csv", "Requirement Text", "Label", "utf-8", 10),
}


def load_dataset(name: str) -> dict[str, object]:
    """Load, clean, and label-encode one of the 5 benchmark RE datasets."""
    if name not in DATASET_SPECS:
        raise KeyError(f"Unknown dataset {name!r}. Valid choices: {list(DATASET_SPECS.keys())}")
    path, text_col, label_col, enc, n_splits = DATASET_SPECS[name]
    df = pd.read_csv(path, encoding=enc)[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip()
    df = df[df[text_col].str.len() > 0].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col].to_numpy())
    return {
        "name": name,
        "texts": df[text_col].to_numpy(),
        "y": y,
        "classes": list(le.classes_),
        "n_samples": len(df),
        "n_classes": len(le.classes_),
        "n_splits": n_splits,
    }


def load_sbert(model_name: str, local_files_only: bool | None = None) -> SentenceTransformer:
    """Load frozen SBERT backbone cleanly (prefers local HF cache, falls back to hub download)."""
    if local_files_only is True:
        return SentenceTransformer(model_name, local_files_only=True)
    if local_files_only is False:
        return SentenceTransformer(model_name, local_files_only=False)
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, local_files_only=False)
