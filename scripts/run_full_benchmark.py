"""Run the full 14-classifier x 8-track leak-free benchmark across one or all 5 RE datasets.

Usage:
    python scripts/run_full_benchmark.py --dataset all --jobs 8
    python scripts/run_full_benchmark.py --dataset PROMISE_exp --jobs 8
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
    DATASET_SPECS,
    RANDOM_STATE,
    RESULTS_DIR,
    evaluate_fold,
    get_models,
    load_dataset,
    load_sbert,
    prepare_fold,
)


def run_dataset(name: str, jobs: int, emb_mini_model=None, emb_mpnet_model=None, patch_enh_st: bool = False) -> None:
    ds = load_dataset(name)
    texts, y, n_splits, n_samples = ds["texts"], ds["y"], ds["n_splits"], ds["n_samples"]
    print(f"\n=== {name} (N={n_samples}, C={ds['n_classes']}, {n_splits}-fold, jobs={jobs}) ===")

    sbert_mini = emb_mini_model or load_sbert("all-MiniLM-L6-v2")
    sbert_mpnet = emb_mpnet_model or load_sbert("all-mpnet-base-v2")
    emb_mini = sbert_mini.encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)
    emb_mpnet = sbert_mpnet.encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(texts, y))

    out_csv = RESULTS_DIR / f"full_suite_{name}.csv"
    pairs = (
        [("Enh_MiniLM", True), ("Enh_MPNet", True)]
        if patch_enh_st
        else [(t, s) for t in ["B1", "B2", "Enh_MiniLM", "Enh_MPNet"] for s in [False, True]]
    )

    rows = []
    for track, use_st in pairs:
        st_label = ("Mod S-T" if track.startswith("Enh_") else "S-T") if use_st else "Raw (No ST)"
        t_prep = time.perf_counter()
        folds = Parallel(n_jobs=jobs, max_nbytes=None)(
            delayed(prepare_fold)(i, tr, va, name, track, texts, y, emb_mini, emb_mpnet, use_st)
            for i, (tr, va) in enumerate(splits)
        )
        print(f"\n--- {name} | {track} | {st_label} (prepared in {time.perf_counter() - t_prep:.1f}s) ---")
        for alg_name, clf_tpl in get_models(track, n_samples):
            t0 = time.perf_counter()
            fold_res = Parallel(n_jobs=jobs, max_nbytes=None)(
                delayed(evaluate_fold)(clf_tpl, X_tr, y_tr, X_va, y_va)
                for X_tr, y_tr, X_va, y_va in folds
            )
            arr = np.array(fold_res)
            row = {
                "dataset": name,
                "track": track,
                "smote_tomek": use_st,
                "algorithm": alg_name,
                "acc_mean": round(float(arr[:, 0].mean()), 2),
                "acc_std": round(float(arr[:, 0].std()), 2),
                "w_f1_mean": round(float(arr[:, 1].mean()), 2),
                "m_f1_mean": round(float(arr[:, 2].mean()), 2),
                "bal_acc_mean": round(float(arr[:, 3].mean()), 2),
                "mcc_mean": round(float(arr[:, 4].mean()), 4),
                "mcc_std": round(float(arr[:, 4].std()), 4),
                "time_s": round(time.perf_counter() - t0, 1),
            }
            rows.append(row)
            print(
                f"  {alg_name:<28} | Acc={row['acc_mean']:5.2f}±{row['acc_std']:4.2f} | "
                f"W-F1={row['w_f1_mean']:5.2f} | M-F1={row['m_f1_mean']:5.2f} | "
                f"MCC={row['mcc_mean']:.4f} | {row['time_s']:5.1f}s"
            )

    new_df = pd.DataFrame(rows)
    if patch_enh_st and out_csv.exists():
        old_df = pd.read_csv(out_csv)
        mask = ~((old_df["track"].isin(["Enh_MiniLM", "Enh_MPNet"])) & (old_df["smote_tomek"] == True))
        merged = pd.concat([old_df[mask], new_df], ignore_index=True)
        order = {(t, s): idx for idx, (t, s) in enumerate([(t, s) for t in ["B1", "B2", "Enh_MiniLM", "Enh_MPNet"] for s in [False, True]])}
        merged["_k"] = merged.apply(lambda r: order[(r["track"], bool(r["smote_tomek"]))], axis=1)
        merged.sort_values("_k", kind="stable").drop(columns=["_k"]).to_csv(out_csv, index=False)
    else:
        new_df.to_csv(out_csv, index=False)
    print(f"\nSaved {name} -> {out_csv}")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["all", *DATASET_SPECS.keys()])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--patch-enh-st", action="store_true")
    args = parser.parse_args()

    sbert_mini = load_sbert("all-MiniLM-L6-v2")
    sbert_mpnet = load_sbert("all-mpnet-base-v2")
    targets = list(DATASET_SPECS.keys()) if args.dataset == "all" else [args.dataset]
    for ds_name in targets:
        run_dataset(ds_name, args.jobs, sbert_mini, sbert_mpnet, patch_enh_st=args.patch_enh_st)


if __name__ == "__main__":
    main()
