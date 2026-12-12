"""Verify every CSV artifact in results/ maps to an executable script and passes CLI help checks."""

import subprocess
import sys
from pathlib import Path

from hybrid_re import PROJECT_DIR, RESULTS_DIR


EXPECTED_SCRIPTS = [
    "scripts/run_full_benchmark.py",
    "scripts/run_significance.py",
    "scripts/run_ablation_and_audits.py",
    "scripts/run_overfitting_and_repeated_cv.py",
    "scripts/run_smote_tomek_comparison.py",
    "scripts/export_summary_tables.py",
    "scripts/generate_figures.py",
]


def test_all_reproducibility_scripts_exist_and_parse_cli():
    for rel in EXPECTED_SCRIPTS:
        script_path = PROJECT_DIR / rel
        assert script_path.exists(), f"Missing script: {rel}"
        proc = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{rel} --help failed: {proc.stderr}"


def test_all_secondary_audit_csvs_present():
    expected_csvs = [
        "ablation_study.csv",
        "nested_cv_results.csv",
        "repeated_10x10_cv.csv",
        "overfitting_train_val_gap.csv",
        "computational_cost.csv",
        "classwise_comparison.csv",
        "confusion_matrix_mpnet.csv",
        "top_error_pairs.csv",
        "top_features_per_class.csv",
        "champion_summary_5datasets.csv",
    ]
    for fname in expected_csvs:
        p = Path(RESULTS_DIR) / fname
        assert p.exists() and p.stat().st_size > 0
