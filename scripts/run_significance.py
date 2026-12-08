"""Run Level 1 (Per-Dataset McNemar + Wilcoxon + Holm) & Level 2 (Friedman + Nemenyi CD) validation.

Usage:
    python scripts/run_significance.py --level2-only
    python scripts/run_significance.py --jobs 10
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
from scipy.stats import ttest_rel, wilcoxon
from sklearn.base import clone
from sklearn.metrics import accuracy_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from hybrid_re import (
    DATASET_SPECS,
    RANDOM_STATE,
    RESULTS_DIR,
    cliffs_delta,
    compute_level2_omnibus,
    get_models,
    holm_bonferroni,
    load_dataset,
    load_sbert,
    mcnemar_test,
    paired_cohens_d,
    prepare_fold,
)


def _eval_fold_with_preds(fold_idx: int, va_idx: np.ndarray, clf_tpl, X_tr, y_tr, X_va, y_va):
    clf = clone(clf_tpl)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_va)
    return (fold_idx, va_idx, y_pred, accuracy_score(y_va, y_pred) * 100.0, matthews_corrcoef(y_va, y_pred))


def pick_best_config(df: pd.DataFrame, track: str) -> tuple[str, bool, str]:
    sub = df[df["track"] == track]
    best = sub.sort_values(["acc_mean", "mcc_mean"], ascending=[False, False]).iloc[0]
    return str(best["track"]), bool(best["smote_tomek"]), str(best["algorithm"])


def eval_champion_oof(ds_name, texts, y, splits, n_samples, emb_mini, emb_mpnet, track, use_st, alg_name, jobs):
    folds = Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(prepare_fold)(i, tr, va, ds_name, track, texts, y, emb_mini, emb_mpnet, use_st)
        for i, (tr, va) in enumerate(splits)
    )
    clf_tpl = dict(get_models(track, n_samples))[alg_name]
    res = Parallel(n_jobs=jobs, max_nbytes=None)(
        delayed(_eval_fold_with_preds)(i, splits[i][1], clf_tpl, X_tr, y_tr, X_va, y_va)
        for i, (X_tr, y_tr, X_va, y_va) in enumerate(folds)
    )
    res.sort(key=lambda t: t[0])
    oof_pred = np.empty_like(y)
    fold_accs = np.empty(len(splits), dtype=float)
    fold_mccs = np.empty(len(splits), dtype=float)
    for idx, va_idx, y_pred, acc, mcc in res:
        oof_pred[va_idx] = y_pred
        fold_accs[idx] = acc
        fold_mccs[idx] = mcc
    del folds
    st_lbl = "Mod S-T" if track.startswith("Enh_") else "S-T"
    return {
        "label": f"{track} {st_lbl if use_st else 'Raw'} | {alg_name}",
        "fold_accs": fold_accs,
        "fold_mccs": fold_mccs,
        "oof_pred": oof_pred,
        "acc_mean": round(float(fold_accs.mean()), 2),
        "mcc_mean": round(float(fold_mccs.mean()), 4),
    }


def run_level1(jobs: int) -> pd.DataFrame:
    sbert_mini = load_sbert("all-MiniLM-L6-v2")
    sbert_mpnet = load_sbert("all-mpnet-base-v2")
    rows = []

    for ds_name in DATASET_SPECS:
        t0 = time.perf_counter()
        ds = load_dataset(ds_name)
        texts, y, n_splits, n_samples = ds["texts"], ds["y"], ds["n_splits"], ds["n_samples"]
        emb_mini = sbert_mini.encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)
        emb_mpnet = sbert_mpnet.encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE).split(texts, y))

        suite_df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_name}.csv")
        cfg_b1 = pick_best_config(suite_df, "B1")
        cfg_b2 = pick_best_config(suite_df, "B2")
        cfg_ml = pick_best_config(suite_df, "Enh_MiniLM")
        cfg_mp = pick_best_config(suite_df, "Enh_MPNet")
        cfg_mp_counter = (cfg_mp[0], not cfg_mp[1], cfg_mp[2])

        needed = []
        for c in [cfg_b1, cfg_b2, cfg_ml, cfg_mp, cfg_mp_counter]:
            if c not in needed:
                needed.append(c)

        evals = {
            c: eval_champion_oof(ds_name, texts, y, splits, n_samples, emb_mini, emb_mpnet, *c, jobs)
            for c in needed
        }
        mp_st_cfg = (cfg_mp[0], True, cfg_mp[2])
        mp_raw_cfg = (cfg_mp[0], False, cfg_mp[2])

        for comp_name, cfg_a, cfg_b in [
            ("Enh_MPNet Best vs B1 Best", cfg_mp, cfg_b1),
            ("Enh_MPNet Best vs B2 Best", cfg_mp, cfg_b2),
            ("Enh_MiniLM Best vs B2 Best", cfg_ml, cfg_b2),
            ("Enh_MPNet Winner: Mod S-T vs Raw", mp_st_cfg, mp_raw_cfg),
        ]:
            a, b = evals[cfg_a], evals[cfg_b]
            mc = mcnemar_test(y, a["oof_pred"], b["oof_pred"])
            acc_d = a["fold_accs"] - b["fold_accs"]
            mcc_d = a["fold_mccs"] - b["fold_mccs"]
            rows.append(
                {
                    "dataset": ds_name,
                    "n_samples": n_samples,
                    "n_folds": n_splits,
                    "comparison": comp_name,
                    "model_a": a["label"],
                    "model_b": b["label"],
                    "acc_a": a["acc_mean"],
                    "acc_b": b["acc_mean"],
                    "acc_diff_pp": round(float(acc_d.mean()), 2),
                    "mcc_a": a["mcc_mean"],
                    "mcc_b": b["mcc_mean"],
                    "mcc_diff": round(float(mcc_d.mean()), 4),
                    "cohens_d_acc": round(paired_cohens_d(a["fold_accs"], b["fold_accs"]), 3),
                    "cliffs_delta_acc": round(cliffs_delta(a["fold_accs"], b["fold_accs"]), 3),
                    "mcnemar_wins": mc["n10_wins"],
                    "mcnemar_losses": mc["n01_losses"],
                    "mcnemar_chi2": mc["chi2"],
                    "p_mcnemar_exact": mc["p_mcnemar_exact"],
                    "p_mcnemar_chi2": mc["p_mcnemar_chi2"],
                    "p_acc_ttest": 1.0 if np.all(acc_d == 0) else float(ttest_rel(a["fold_accs"], b["fold_accs"]).pvalue),
                    "p_mcc_ttest": 1.0 if np.all(mcc_d == 0) else float(ttest_rel(a["fold_mccs"], b["fold_mccs"]).pvalue),
                    "p_acc_wilcoxon": 1.0 if np.all(acc_d == 0) else float(wilcoxon(a["fold_accs"], b["fold_accs"]).pvalue),
                    "p_mcc_wilcoxon": 1.0 if np.all(mcc_d == 0) else float(wilcoxon(a["fold_mccs"], b["fold_mccs"]).pvalue),
                }
            )
        print(f"Completed Level 1 significance for {ds_name} in {time.perf_counter() - t0:.1f}s")

    df_out = pd.DataFrame(rows)
    for col in ["p_mcnemar_exact", "p_acc_ttest", "p_acc_wilcoxon"]:
        df_out[f"{col}_holm5"] = 1.0
        for _, grp in df_out.groupby("comparison"):
            df_out.loc[grp.index, f"{col}_holm5"] = holm_bonferroni(grp[col].tolist())

    df_out.to_csv(RESULTS_DIR / "all_datasets_level1_significance.csv", index=False)
    return df_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--level2-only", action="store_true")
    args = parser.parse_args()

    global_df, per_ds_df = compute_level2_omnibus(RESULTS_DIR)
    global_df.to_csv(RESULTS_DIR / "all_datasets_level2_friedman_nemenyi.csv", index=False)
    per_ds_df.to_csv(RESULTS_DIR / "all_datasets_level2_per_dataset_omnibus.csv", index=False)
    print(global_df[global_df["metric"] == "MCC"].to_string(index=False))

    if not args.level2_only:
        lvl1 = run_level1(args.jobs)
        print(lvl1[["dataset", "comparison", "acc_a", "acc_b", "p_mcnemar_exact_holm5", "cohens_d_acc"]].to_string(index=False))


if __name__ == "__main__":
    main()
