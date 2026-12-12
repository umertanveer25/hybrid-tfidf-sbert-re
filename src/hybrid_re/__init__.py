"""Leak-free Hybrid Dual-TF-IDF + Frozen SBERT + Moderated SMOTE-Tomek for Requirements Classification."""

from .datasets import DATA_DIR, DATASET_SPECS, FIG_DIR, PROJECT_DIR, RANDOM_STATE, RESULTS_DIR, load_dataset, load_sbert
from .features import ModSMOTETomek, make_moderated_strategy, prepare_fold
from .models import ALG_ORDER, ALG_SHORT, evaluate_fold, get_models, normalize_alg_name
from .stats import cliffs_delta, compute_level2_omnibus, holm_bonferroni, mcnemar_test, paired_cohens_d

__version__ = "1.0.0"

__all__ = [
    "PROJECT_DIR",
    "DATA_DIR",
    "RESULTS_DIR",
    "FIG_DIR",
    "RANDOM_STATE",
    "DATASET_SPECS",
    "load_dataset",
    "load_sbert",
    "ModSMOTETomek",
    "make_moderated_strategy",
    "prepare_fold",
    "ALG_ORDER",
    "ALG_SHORT",
    "get_models",
    "normalize_alg_name",
    "evaluate_fold",
    "holm_bonferroni",
    "cliffs_delta",
    "paired_cohens_d",
    "mcnemar_test",
    "compute_level2_omnibus",
]
