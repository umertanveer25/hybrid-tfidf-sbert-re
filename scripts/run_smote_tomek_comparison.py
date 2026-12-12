"""Direct same-feature isolation: Raw vs. Unmoderated Full SMOTE-Tomek vs. Mod S-T across all 14 classifiers.

Runs Enh_MPNet with identical CV folds, identical Dual-TF-IDF + L2 features, and identical classifier configs,
varying only the resampling strategy on PROMISE_exp and DOSSPRE (the imbalanced multi-class datasets where
Full 1:1 SMOTE-Tomek differs from Mod S-T).

Generates:
    results/mod_st_vs_full_st_comparison.csv

Usage:
    python scripts/run_smote_tomek_comparison.py --jobs 8
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from hybrid_re import (
    RANDOM_STATE,
    RESULTS_DIR,
    evaluate_fold,
    get_models,
    load_dataset,
    load_sbert,
    prepare_fold,
)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    sbert_mpnet = load_sbert("all-mpnet-base-v2")
    datasets = ["PROMISE_exp", "DOSSPRE"]
    modes = [
        ("Raw", False, False),
        ("Full S-T (1:1)", True, True),
        ("Mod S-T", True, False),
    ]

    rows: list[dict[str, object]] = []
    for ds_name in datasets:
        ds = load_dataset(ds_name)
        texts, y, n_splits, n_samples = ds["texts"], ds["y"], ds["n_splits"], ds["n_samples"]
        emb_mpnet = sbert_mpnet.encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(texts, y))

        for mode_label, use_st, full_override in modes:
            t_prep = time.perf_counter()
            folds = Parallel(n_jobs=args.jobs, max_nbytes=None)(
                delayed(prepare_fold)(
                    i,
                    tr,
                    va,
                    ds_name,
                    "Enh_MPNet",
                    texts,
                    y,
                    None,
                    emb_mpnet,
                    use_st,
                    full_override,
                )
                for i, (tr, va) in enumerate(splits)
            )
            prep_s = time.perf_counter() - t_prep
            print(f"\n=== {ds_name} | Enh_MPNet | {mode_label} (prepared in {prep_s:.1f}s) ===")
            for alg_name, clf_tpl in get_models("Enh_MPNet", n_samples):
                t0 = time.perf_counter()
                fold_res = Parallel(n_jobs=args.jobs, max_nbytes=None)(
                    delayed(evaluate_fold)(clf_tpl, X_tr, y_tr, X_va, y_va)
                    for X_tr, y_tr, X_va, y_va in folds
                )
                arr = np.array(fold_res)
                row = {
                    "dataset": ds_name,
                    "track": "Enh_MPNet",
                    "resampler": mode_label,
                    "algorithm": alg_name,
                    "acc_mean": round(float(arr[:, 0].mean()), 2),
                    "acc_std": round(float(arr[:, 0].std()), 2),
                    "w_f1_mean": round(float(arr[:, 1].mean()), 2),
                    "m_f1_mean": round(float(arr[:, 2].mean()), 2),
                    "bal_acc_mean": round(float(arr[:, 3].mean()), 2),
                    "mcc_mean": round(float(arr[:, 4].mean()), 4),
                    "mcc_std": round(float(arr[:, 4].std()), 4),
                    "time_s": round(time.perf_counter() - t0, 2),
                }
                rows.append(row)
                print(
                    f"  {alg_name:<28} | Acc={row['acc_mean']:5.2f} | "
                    f"M-F1={row['m_f1_mean']:5.2f} | MCC={row['mcc_mean']:.4f} | {row['time_s']:4.2f}s"
                )

    out_csv = RESULTS_DIR / "mod_st_vs_full_st_comparison.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv} ({len(df)} rows)")

    # Print concise summary across all 14 classifiers
    piv = df.pivot(index=["dataset", "algorithm"], columns="resampler", values=["acc_mean", "m_f1_mean", "mcc_mean"])
    for ds_name in datasets:
        sub = piv.loc[ds_name]
        print(f"\n--- Summary ({ds_name}, 14 classifiers) ---")
        for col_metric in ["acc_mean", "m_f1_mean", "mcc_mean"]:
            means = sub[col_metric].mean()
            wins_acc = int((sub[col_metric]["Mod S-T"] > sub[col_metric]["Full S-T (1:1)"]).sum())
            ties_acc = int((sub[col_metric]["Mod S-T"] == sub[col_metric]["Full S-T (1:1)"]).sum())
            print(
                f"  {col_metric:<9}: Raw={means['Raw']:.4f} | Full S-T={means['Full S-T (1:1)']:.4f} | "
                f"Mod S-T={means['Mod S-T']:.4f} | Mod wins/ties vs Full: {wins_acc}/{ties_acc} of 14"
            )


if __name__ == "__main__":
    main()
