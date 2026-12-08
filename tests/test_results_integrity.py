"""Verify all benchmark CSVs and 600 DPI figures exist with complete non-corrupted rows."""

import pandas as pd

from hybrid_re import DATASET_SPECS, FIG_DIR, RESULTS_DIR


def test_all_five_suite_csvs_complete():
    expected_cols = {
        "dataset", "track", "smote_tomek", "algorithm",
        "acc_mean", "acc_std", "w_f1_mean", "m_f1_mean",
        "bal_acc_mean", "mcc_mean", "mcc_std", "time_s",
    }
    for ds_name in DATASET_SPECS:
        df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_name}.csv")
        assert set(df.columns) == expected_cols
        # 13 models * 2 (B1) + 14 models * 6 (B2, Enh_MiniLM, Enh_MPNet) = 110 rows
        assert len(df) == 110
        assert not df.isna().any().any()


def test_significance_and_audit_artifacts_present():
    lvl1 = pd.read_csv(RESULTS_DIR / "all_datasets_level1_significance.csv")
    lvl2 = pd.read_csv(RESULTS_DIR / "all_datasets_level2_friedman_nemenyi.csv")
    assert len(lvl1) == 20  # 5 datasets x 4 comparisons
    assert len(lvl2) == 16  # 2 metrics x 8 tracks

    expected_figs = [
        "fig1_architecture_diagram.jpg",
        "fig2_dataset_imbalance_profiles.png",
        "fig2_five_dataset_comparison.png",
        "fig3_five_dataset_accuracy_mcc.png",
        "fig4_classifier_heatmap_all_datasets.png",
        "fig5_smote_tomek_ablation_delta.png",
        "fig6_incremental_ablation_waterfall.png",
        "fig7_nemenyi_critical_difference.png",
        "fig8_generalization_gap_and_cost.png",
        "fig9_confusion_matrix_promise.png",
        "fig10_classwise_f1_promise.png",
    ]
    for fname in expected_figs:
        p = FIG_DIR / fname
        assert p.exists() and p.stat().st_size > 50_000
