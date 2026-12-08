"""Two-level statistical significance framework (Level 1 McNemar/Holm + Level 2 Friedman/Nemenyi)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import (
    binomtest,
    chi2,
    friedmanchisquare,
    rankdata,
    studentized_range,
    wilcoxon,
)

from .datasets import DATASET_SPECS, RESULTS_DIR
from .models import normalize_alg_name

TRACK_ORDER = [
    ("B1", False, "B1 Raw"),
    ("B1", True, "B1 S-T"),
    ("B2", False, "B2 Raw"),
    ("B2", True, "B2 S-T"),
    ("Enh_MiniLM", False, "Enh_MiniLM Raw"),
    ("Enh_MiniLM", True, "Enh_MiniLM Mod S-T"),
    ("Enh_MPNet", False, "Enh_MPNet Raw"),
    ("Enh_MPNet", True, "Enh_MPNet Mod S-T"),
]


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return step-down Holm-Bonferroni adjusted p-values in original input order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, scaled)
        adj[idx] = running_max
    return adj.tolist()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute non-parametric Cliff's delta effect size in [-1, 1]."""
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def paired_cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute paired-sample Cohen's d effect size."""
    d = x - y
    sd = float(np.std(d, ddof=1))
    return 0.0 if sd == 0.0 else float(np.mean(d) / sd)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float | int]:
    """Compute exact binomial and continuity-corrected chi-square McNemar test."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n10 = int(np.sum(correct_a & (~correct_b)))
    n01 = int(np.sum((~correct_a) & correct_b))
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10_wins": 0, "n01_losses": 0, "chi2": 0.0, "p_mcnemar_exact": 1.0, "p_mcnemar_chi2": 1.0}
    p_exact = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    chi2_val = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) >= 1 else 0.0
    p_chi2 = float(chi2.sf(chi2_val, df=1))
    return {
        "n10_wins": n10,
        "n01_losses": n01,
        "chi2": round(chi2_val, 3),
        "p_mcnemar_exact": p_exact,
        "p_mcnemar_chi2": p_chi2,
    }


def compute_level2_omnibus(results_dir=RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run global and per-dataset Friedman + Nemenyi + Holm-Wilcoxon tests from full_suite CSVs."""
    dfs = []
    for ds_name in DATASET_SPECS:
        df = pd.read_csv(results_dir / f"full_suite_{ds_name}.csv")
        df["alg_norm"] = df["algorithm"].map(normalize_alg_name)
        df["track_label"] = df.apply(
            lambda r: f"{r['track']} {('Mod S-T' if r['track'].startswith('Enh_') else 'S-T') if bool(r['smote_tomek']) else 'Raw'}",
            axis=1,
        )
        dfs.append(df)
    full_df = pd.concat(dfs, ignore_index=True)

    track_cols = [label for _, _, label in TRACK_ORDER]
    shared_algs = sorted(
        set(full_df.loc[full_df["track"] == "B1", "alg_norm"].unique())
        & set(full_df.loc[full_df["track"] == "Enh_MPNet", "alg_norm"].unique())
    )

    global_rows = []
    for metric, metric_label in [("acc_mean", "Accuracy (%)"), ("mcc_mean", "MCC")]:
        piv = (
            full_df[full_df["alg_norm"].isin(shared_algs)]
            .pivot(index=["dataset", "alg_norm"], columns="track_label", values=metric)[track_cols]
            .dropna()
        )
        n_blocks, k_tracks = piv.shape
        stat, p_fried = friedmanchisquare(*[piv[c].to_numpy() for c in track_cols])
        ranks = np.apply_along_axis(lambda r: rankdata(-r), 1, piv.to_numpy())
        mean_ranks = ranks.mean(axis=0)
        se = np.sqrt(k_tracks * (k_tracks + 1) / (6.0 * n_blocks))
        cd_05 = float((studentized_range.ppf(0.95, k_tracks, np.inf) / np.sqrt(2.0)) * se)

        ref_idx = track_cols.index("Enh_MPNet Mod S-T")
        ref_vals = piv["Enh_MPNet Mod S-T"].to_numpy()
        p_wil_raw, p_nem_raw = [], []
        for idx, col in enumerate(track_cols):
            if idx == ref_idx:
                p_wil_raw.append(1.0)
                p_nem_raw.append(1.0)
            else:
                q_ij = abs(mean_ranks[idx] - mean_ranks[ref_idx]) / se * np.sqrt(2.0)
                p_nem_raw.append(float(1.0 - studentized_range.cdf(q_ij, k_tracks, np.inf)))
                diff = ref_vals - piv[col].to_numpy()
                p_wil_raw.append(1.0 if np.all(diff == 0) else float(wilcoxon(ref_vals, piv[col].to_numpy()).pvalue))

        non_ref = [i for i in range(k_tracks) if i != ref_idx]
        holm_wil = holm_bonferroni([p_wil_raw[i] for i in non_ref])
        holm_map = {non_ref[pos]: holm_wil[pos] for pos in range(len(non_ref))}

        for idx, col in enumerate(track_cols):
            global_rows.append(
                {
                    "metric": metric_label,
                    "n_blocks": n_blocks,
                    "friedman_chi2": round(float(stat), 3),
                    "friedman_p": float(p_fried),
                    "nemenyi_cd_05": round(cd_05, 4),
                    "track": col,
                    "mean_score": round(float(piv[col].mean()), 4),
                    "mean_rank": round(float(mean_ranks[idx]), 4),
                    "rank_diff_vs_mpnet_st": round(float(mean_ranks[idx] - mean_ranks[ref_idx]), 4),
                    "p_nemenyi_vs_mpnet_st": float(p_nem_raw[idx]),
                    "p_wilcoxon_vs_mpnet_st": float(p_wil_raw[idx]),
                    "p_wilcoxon_holm_vs_mpnet_st": 1.0 if idx == ref_idx else float(holm_map[idx]),
                }
            )

    per_ds_rows = []
    for ds_name in DATASET_SPECS:
        sub = full_df[(full_df["dataset"] == ds_name) & (full_df["alg_norm"].isin(shared_algs))]
        piv_acc = sub.pivot(index="alg_norm", columns="track_label", values="acc_mean")[track_cols].dropna()
        stat, p_fried = friedmanchisquare(*[piv_acc[c].to_numpy() for c in track_cols])
        ranks = np.apply_along_axis(lambda r: rankdata(-r), 1, piv_acc.to_numpy()).mean(axis=0)
        mp_st = piv_acc["Enh_MPNet Mod S-T"].to_numpy()
        comps = [
            ("B1 S-T", piv_acc["B1 S-T"].to_numpy()),
            ("B2 S-T", piv_acc["B2 S-T"].to_numpy()),
            ("Enh_MiniLM Mod S-T", piv_acc["Enh_MiniLM Mod S-T"].to_numpy()),
            ("Enh_MPNet Raw", piv_acc["Enh_MPNet Raw"].to_numpy()),
        ]
        p_vals = [1.0 if np.all(mp_st - arr == 0) else float(wilcoxon(mp_st, arr).pvalue) for _, arr in comps]
        p_holm = holm_bonferroni(p_vals)
        per_ds_rows.append(
            {
                "dataset": ds_name,
                "n_algs": len(piv_acc),
                "friedman_chi2": round(float(stat), 3),
                "friedman_p": float(p_fried),
                "rank_B1_ST": round(float(ranks[track_cols.index("B1 S-T")]), 3),
                "rank_B2_ST": round(float(ranks[track_cols.index("B2 S-T")]), 3),
                "rank_Enh_MiniLM_ModST": round(float(ranks[track_cols.index("Enh_MiniLM Mod S-T")]), 3),
                "rank_Enh_MPNet_ModST": round(float(ranks[track_cols.index("Enh_MPNet Mod S-T")]), 3),
                "p_wil_vs_B1_ST": p_vals[0],
                "p_holm_vs_B1_ST": p_holm[0],
                "p_wil_vs_B2_ST": p_vals[1],
                "p_holm_vs_B2_ST": p_holm[1],
                "p_wil_vs_MiniLM_ST": p_vals[2],
                "p_holm_vs_MiniLM_ST": p_holm[2],
                "p_wil_vs_MPNet_Raw": p_vals[3],
                "p_holm_vs_MPNet_Raw": p_holm[3],
            }
        )

    return pd.DataFrame(global_rows), pd.DataFrame(per_ds_rows)
