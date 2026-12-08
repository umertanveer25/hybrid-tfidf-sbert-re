"""Publication-grade 600-DPI Matplotlib figure generator from verified CSVs (caption-free for manuscripts)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hybrid_re import ALG_ORDER, ALG_SHORT, DATASET_SPECS, FIG_DIR, RESULTS_DIR, normalize_alg_name

ULTRA_DPI = 600


def save_ultra_sharp(fig: plt.Figure, out_path: Path) -> Path:
    """Save figure at 600 DPI with crisp tight bounding box and pure white background."""
    fig.savefig(out_path, dpi=ULTRA_DPI, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"Saved (600 DPI) -> {out_path}")
    return out_path

DATASETS = [
    ("PROMISE_exp", "PROMISE_exp\n(N=969, C=12)"),
    ("DOSSPRE", "DOSSPRE\n(N=1,316, C=11)"),
    ("FR_NFR", "FR_NFR\n(N=6,086, C=2)"),
    ("FNFC", "FNFC\n(N=7,060, C=14)"),
    ("Medical_Req", "Medical_Req\n(N=320, C=2)"),
]

TRACKS = [
    ("B1", "Baseline 1: Barak Or (TF-IDF)", "#94a3b8"),
    ("B2", "Baseline 2: Ali et al. (TF-IDF + MiniLM)", "#60a5fa"),
    ("Enh_MiniLM", "Proposed: Dual TF-IDF + MiniLM (Ours)", "#f59e0b"),
    ("Enh_MPNet", "Proposed: Dual TF-IDF + MPNet (Ours)", "#0f766e"),
]


def load_champions() -> pd.DataFrame:
    rows = []
    for ds_key, _ in DATASETS:
        df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_key}.csv")
        for trk_key, _, _ in TRACKS:
            sub = df[df["track"] == trk_key]
            best_acc = sub.sort_values(["acc_mean", "mcc_mean"], ascending=[False, False]).iloc[0]
            best_mcc = sub.sort_values(["mcc_mean", "acc_mean"], ascending=[False, False]).iloc[0]
            rows.append(
                {
                    "dataset": ds_key,
                    "track": trk_key,
                    "acc_mean": float(best_acc["acc_mean"]),
                    "acc_std": float(best_acc["acc_std"]),
                    "acc_mode": ("Mod\nS-T" if trk_key.startswith("Enh_") else "S-T") if bool(best_acc["smote_tomek"]) else "Raw",
                    "acc_alg": str(best_acc["algorithm"]),
                    "mcc_mean": float(best_mcc["mcc_mean"]),
                    "mcc_std": float(best_mcc["mcc_std"]),
                    "mcc_mode": ("Mod\nS-T" if trk_key.startswith("Enh_") else "S-T") if bool(best_mcc["smote_tomek"]) else "Raw",
                    "mcc_alg": str(best_mcc["algorithm"]),
                }
            )
    return pd.DataFrame(rows)


def plot_fig2_all_in_one() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_champions()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 9.2), sharex=True)
    fig.patch.set_facecolor("white")

    x = np.arange(len(DATASETS))
    width = 0.195
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    # Pre-compute per-dataset winners for bolding
    acc_max_per_ds = df.groupby("dataset")["acc_mean"].max().to_dict()
    mcc_max_per_ds = df.groupby("dataset")["mcc_mean"].max().to_dict()

    for idx, (trk_key, trk_label, color) in enumerate(TRACKS):
        sub = df[df["track"] == trk_key].set_index("dataset")
        accs = [sub.loc[ds_k, "acc_mean"] for ds_k, _ in DATASETS]
        acc_stds = [sub.loc[ds_k, "acc_std"] for ds_k, _ in DATASETS]
        acc_modes = [sub.loc[ds_k, "acc_mode"] for ds_k, _ in DATASETS]

        mccs = [sub.loc[ds_k, "mcc_mean"] for ds_k, _ in DATASETS]
        mcc_stds = [sub.loc[ds_k, "mcc_std"] for ds_k, _ in DATASETS]
        mcc_modes = [sub.loc[ds_k, "mcc_mode"] for ds_k, _ in DATASETS]

        edge_lw = 1.1 if trk_key == "Enh_MPNet" else 0.5
        edge_col = "#064e3b" if trk_key == "Enh_MPNet" else "#334155"

        bars1 = ax1.bar(
            x + offsets[idx],
            accs,
            width=width,
            label=trk_label,
            color=color,
            edgecolor=edge_col,
            linewidth=edge_lw,
            zorder=3,
        )
        ax1.errorbar(
            x + offsets[idx],
            accs,
            yerr=acc_stds,
            fmt="none",
            ecolor="#1e293b",
            elinewidth=0.9,
            capsize=2.2,
            alpha=0.65,
            zorder=4,
        )

        for b_i, (bar, val, sd, mode, (ds_k, _)) in enumerate(zip(bars1, accs, acc_stds, acc_modes, DATASETS)):
            is_best = abs(val - acc_max_per_ds[ds_k]) < 1e-6
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.55,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if is_best else "normal",
                color="#0f172a" if is_best else "#334155",
            )
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                70.85,
                mode,
                ha="center",
                va="bottom",
                fontsize=6.6,
                linespacing=0.92,
                color="white",
                fontweight="bold",
                zorder=5,
            )

        bars2 = ax2.bar(
            x + offsets[idx],
            mccs,
            width=width,
            color=color,
            edgecolor=edge_col,
            linewidth=edge_lw,
            zorder=3,
        )
        ax2.errorbar(
            x + offsets[idx],
            mccs,
            yerr=mcc_stds,
            fmt="none",
            ecolor="#1e293b",
            elinewidth=0.9,
            capsize=2.2,
            alpha=0.65,
            zorder=4,
        )

        for bar, val, sd, mode, (ds_k, _) in zip(bars2, mccs, mcc_stds, mcc_modes, DATASETS):
            is_best = abs(val - mcc_max_per_ds[ds_k]) < 1e-6
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + sd + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if is_best else "normal",
                color="#0f172a" if is_best else "#334155",
            )
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                0.415,
                mode,
                ha="center",
                va="bottom",
                fontsize=6.6,
                linespacing=0.92,
                color="white",
                fontweight="bold",
                zorder=5,
            )

    ax1.set_ylim(70, 105.5)
    ax1.set_ylabel("Best Classification Accuracy (%)")
    ax1.set_title("(a) Best 10-Fold / 5-Fold Stratified CV Accuracy (%) Across All 5 Datasets", loc="left", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    ax2.set_ylim(0.40, 1.09)
    ax2.set_ylabel("Best Matthews Correlation Coefficient (MCC)")
    ax2.set_title("(b) Best Matthews Correlation Coefficient (MCC) Across All 5 Datasets", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in DATASETS], fontsize=9.8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.5,
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    return save_ultra_sharp(fig, FIG_DIR / "fig2_five_dataset_comparison.png")


def load_all8_tracks() -> pd.DataFrame:
    """Return best Accuracy (%) and best MCC for every (dataset, track, Raw vs S-T)."""
    rows = []
    for ds_key, _ in DATASETS:
        df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_key}.csv")
        for trk_key, _, _ in TRACKS:
            for st_flag in [False, True]:
                sub = df[(df["track"] == trk_key) & (df["smote_tomek"] == st_flag)]
                best_acc = sub.sort_values(["acc_mean", "mcc_mean"], ascending=[False, False]).iloc[0]
                best_mcc = sub.sort_values(["mcc_mean", "acc_mean"], ascending=[False, False]).iloc[0]
                rows.append(
                    {
                        "dataset": ds_key,
                        "track": trk_key,
                        "smote_tomek": st_flag,
                        "acc_mean": float(best_acc["acc_mean"]),
                        "mcc_mean": float(best_mcc["mcc_mean"]),
                    }
                )
    return pd.DataFrame(rows)


def plot_fig3_five_dataset_accuracy_mcc() -> Path:
    """Plot 2x5 faceted paired Raw vs. S-T comparison across all 5 datasets (Acc & MCC)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_all8_tracks()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 5, figsize=(19.5, 8.6), sharex=True)
    fig.patch.set_facecolor("white")

    track_short = ["B1", "B2", "MiniLM\n(Ours)", "MPNet\n(Ours)"]
    raw_colors = ["#cbd5e1", "#bfdbfe", "#fde68a", "#99f6e4"]
    st_colors = ["#64748b", "#2563eb", "#d97706", "#0f766e"]

    acc_ylims = {
        "PROMISE_exp": (72.0, 88.5),
        "DOSSPRE": (72.0, 84.5),
        "FR_NFR": (86.0, 91.5),
        "FNFC": (88.5, 92.5),
        "Medical_Req": (97.5, 100.3),
    }
    mcc_ylims = {
        "PROMISE_exp": (0.62, 0.84),
        "DOSSPRE": (0.52, 0.73),
        "FR_NFR": (0.70, 0.81),
        "FNFC": (0.50, 0.69),
        "Medical_Req": (0.95, 1.005),
    }

    x = np.arange(len(TRACKS))
    w = 0.37

    for col_i, (ds_key, ds_label) in enumerate(DATASETS):
        sub = df[df["dataset"] == ds_key]
        raw_accs = [float(sub[(sub["track"] == t) & (~sub["smote_tomek"])]["acc_mean"].iloc[0]) for t, _, _ in TRACKS]
        st_accs = [float(sub[(sub["track"] == t) & (sub["smote_tomek"])]["acc_mean"].iloc[0]) for t, _, _ in TRACKS]
        raw_mccs = [float(sub[(sub["track"] == t) & (~sub["smote_tomek"])]["mcc_mean"].iloc[0]) for t, _, _ in TRACKS]
        st_mccs = [float(sub[(sub["track"] == t) & (sub["smote_tomek"])]["mcc_mean"].iloc[0]) for t, _, _ in TRACKS]

        max_acc = max(raw_accs + st_accs)
        max_mcc = max(raw_mccs + st_mccs)

        ax_acc = axes[0, col_i]
        ax_mcc = axes[1, col_i]

        b_r1 = ax_acc.bar(x - w / 2, raw_accs, width=w, color=raw_colors, edgecolor="#475569", linewidth=0.7, hatch="///", zorder=3)
        b_s1 = ax_acc.bar(x + w / 2, st_accs, width=w, color=st_colors, edgecolor="#0f172a", linewidth=0.9, zorder=3)

        ylo, yhi = acc_ylims[ds_key]
        ax_acc.set_ylim(ylo, yhi)
        ax_acc.set_title(ds_label.replace("\n", " "), pad=8)
        ax_acc.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        if col_i == 0:
            ax_acc.set_ylabel("Best Accuracy (%)", fontweight="bold")

        pad_acc = (yhi - ylo) * 0.025
        for bars, vals in [(b_r1, raw_accs), (b_s1, st_accs)]:
            for bar, v in zip(bars, vals):
                is_win = abs(v - max_acc) < 1e-6
                ax_acc.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + pad_acc,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.6,
                    fontweight="bold" if is_win else "normal",
                    color="#0f172a" if is_win else "#334155",
                )

        b_r2 = ax_mcc.bar(x - w / 2, raw_mccs, width=w, color=raw_colors, edgecolor="#475569", linewidth=0.7, hatch="///", zorder=3)
        b_s2 = ax_mcc.bar(x + w / 2, st_mccs, width=w, color=st_colors, edgecolor="#0f172a", linewidth=0.9, zorder=3)

        mlo, mhi = mcc_ylims[ds_key]
        ax_mcc.set_ylim(mlo, mhi)
        ax_mcc.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        if col_i == 0:
            ax_mcc.set_ylabel("Best MCC", fontweight="bold")

        pad_mcc = (mhi - mlo) * 0.025
        for bars, vals in [(b_r2, raw_mccs), (b_s2, st_mccs)]:
            for bar, v in zip(bars, vals):
                is_win = abs(v - max_mcc) < 1e-6
                ax_mcc.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + pad_mcc,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.6,
                    fontweight="bold" if is_win else "normal",
                    color="#0f172a" if is_win else "#334155",
                )

        ax_mcc.set_xticks(x)
        ax_mcc.set_xticklabels(track_short, fontsize=8.6, fontweight="bold")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#e2e8f0", edgecolor="#475569", hatch="///", label="Raw Baseline (No Resampling)"),
        Patch(facecolor="#475569", edgecolor="#0f172a", label="Resampled (S-T for B1/B2 · Mod S-T for Ours)"),
        Patch(facecolor="#64748b", edgecolor="#0f172a", label="Baseline 1 (Barak Or)"),
        Patch(facecolor="#2563eb", edgecolor="#0f172a", label="Baseline 2 (Ali et al.)"),
        Patch(facecolor="#d97706", edgecolor="#0f172a", label="Proposed: Enh_MiniLM (Ours)"),
        Patch(facecolor="#0f766e", edgecolor="#0f172a", label="Proposed: Enh_MPNet (Ours)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    return save_ultra_sharp(fig, FIG_DIR / "fig3_five_dataset_accuracy_mcc.png")


TRACK_COLS_8 = [
    ("B1", False, "B1\nRaw"),
    ("B1", True, "B1\nS-T"),
    ("B2", False, "B2\nRaw"),
    ("B2", True, "B2\nS-T"),
    ("Enh_MiniLM", False, "MiniLM\nRaw"),
    ("Enh_MiniLM", True, "MiniLM\nMod S-T"),
    ("Enh_MPNet", False, "MPNet\nRaw"),
    ("Enh_MPNet", True, "MPNet\nMod S-T"),
]


def plot_fig4_classifier_heatmap_all_datasets() -> Path:
    """Plot 2x3 14-Classifier x 8-Track accuracy heatmaps (5 datasets) + 5-dataset mean MCC."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(21.5, 11.8))
    fig.patch.set_facecolor("white")
    axes_flat = axes.ravel()

    col_labels = [lbl for _, _, lbl in TRACK_COLS_8]
    col_keys = [lbl.replace("\n", " ") for lbl in col_labels]

    all_mcc_mats = []
    for ds_idx, (ds_key, ds_label) in enumerate(DATASETS):
        df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_key}.csv")
        df["alg_norm"] = df["algorithm"].map(normalize_alg_name)
        df["col_key"] = df.apply(
            lambda r: f"{'MiniLM' if r['track']=='Enh_MiniLM' else ('MPNet' if r['track']=='Enh_MPNet' else r['track'])} {('Mod S-T' if r['track'].startswith('Enh_') else 'S-T') if bool(r['smote_tomek']) else 'Raw'}",
            axis=1,
        )
        piv_acc = df.pivot(index="alg_norm", columns="col_key", values="acc_mean").reindex(index=ALG_ORDER, columns=col_keys)
        piv_mcc = df.pivot(index="alg_norm", columns="col_key", values="mcc_mean").reindex(index=ALG_ORDER, columns=col_keys)
        all_mcc_mats.append(piv_mcc.to_numpy(dtype=float))

        mat = piv_acc.to_numpy(dtype=float)
        ax = axes_flat[ds_idx]
        valid = mat[~np.isnan(mat)]
        vmin = float(np.percentile(valid, 20))
        vmax = float(np.nanmax(valid))

        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#e2e8f0")
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)

        best_r, best_c = np.unravel_index(np.nanargmax(mat), mat.shape)
        ax.set_title(ds_label.replace("\n", " ") + " — Accuracy (%)", pad=8)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, fontsize=8.0, fontweight="bold")
        ax.set_yticks(np.arange(len(ALG_SHORT)))
        if ds_idx % 3 == 0:
            ax.set_yticklabels(ALG_SHORT, fontsize=8.5, fontweight="bold")
        else:
            ax.set_yticklabels([])

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if np.isnan(val):
                    ax.text(c, r, "—", ha="center", va="center", fontsize=7.5, color="#64748b")
                else:
                    norm_v = (val - vmin) / max(vmax - vmin, 1e-6)
                    txt_col = "white" if norm_v > 0.62 else "#0f172a"
                    is_win = abs(val - vmax) < 1e-6
                    ax.text(
                        c,
                        r,
                        f"{val:.1f}" if ds_key != "Medical_Req" else f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.1 if ds_key == "Medical_Req" else 7.4,
                        fontweight="bold" if is_win else "normal",
                        color=txt_col,
                    )
                    if is_win:
                        rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#f59e0b", linewidth=2.0)
                        ax.add_patch(rect)

        # Vertical separators between the 4 tracks
        for sep in [1.5, 3.5, 5.5]:
            ax.axvline(sep, color="white", linewidth=1.6)

        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
        cbar.ax.tick_params(labelsize=7.5)

    # Panel 6: Mean MCC across all 5 datasets
    ax6 = axes_flat[5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_mcc = np.nanmean(np.stack(all_mcc_mats, axis=0), axis=0)
    # Keep GaussianNB cell NaN on B1 (even if nanmean over 4 tracks works, B1 has NaN in all 5)
    vmin6 = float(np.nanpercentile(mean_mcc, 15))
    vmax6 = float(np.nanmax(mean_mcc))
    cmap6 = plt.cm.YlGn.copy()
    cmap6.set_bad(color="#e2e8f0")
    im6 = ax6.imshow(mean_mcc, cmap=cmap6, aspect="auto", vmin=vmin6, vmax=vmax6)
    ax6.set_title("5-Dataset Mean MCC Across Tracks", pad=8)
    ax6.set_xticks(np.arange(len(col_labels)))
    ax6.set_xticklabels(col_labels, fontsize=8.0, fontweight="bold")
    ax6.set_yticks(np.arange(len(ALG_SHORT)))
    ax6.set_yticklabels([])
    for r in range(mean_mcc.shape[0]):
        for c in range(mean_mcc.shape[1]):
            val = mean_mcc[r, c]
            if np.isnan(val):
                ax6.text(c, r, "—", ha="center", va="center", fontsize=7.5, color="#64748b")
            else:
                norm_v = (val - vmin6) / max(vmax6 - vmin6, 1e-6)
                txt_col = "white" if norm_v > 0.62 else "#0f172a"
                is_win = abs(val - vmax6) < 1e-6
                ax6.text(
                    c,
                    r,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight="bold" if is_win else "normal",
                    color=txt_col,
                )
                if is_win:
                    rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#f59e0b", linewidth=2.0)
                    ax6.add_patch(rect)
    for sep in [1.5, 3.5, 5.5]:
        ax6.axvline(sep, color="white", linewidth=1.6)
    cbar6 = fig.colorbar(im6, ax=ax6, fraction=0.032, pad=0.02)
    cbar6.ax.tick_params(labelsize=7.5)

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig4_classifier_heatmap_all_datasets.png")


def plot_fig5_smote_tomek_ablation_delta() -> Path:
    """Plot Raw vs. SMOTE-Tomek deltas (Delta Acc & Delta MCC) across 14 classifiers & 5 datasets."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    trk_names = ["B1", "B2", "Enh_MiniLM", "Enh_MPNet"]
    trk_short = ["B1", "B2", "MiniLM\n(Ours)", "MPNet\n(Ours)"]

    acc_deltas = []
    mcc_deltas = []
    champ_rows = []
    for ds_key, _ in DATASETS:
        df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_key}.csv")
        df["alg_norm"] = df["algorithm"].map(normalize_alg_name)
        piv_acc = df.pivot(index="alg_norm", columns=["track", "smote_tomek"], values="acc_mean").reindex(ALG_ORDER)
        piv_mcc = df.pivot(index="alg_norm", columns=["track", "smote_tomek"], values="mcc_mean").reindex(ALG_ORDER)

        d_acc = np.full((len(ALG_ORDER), 4), np.nan)
        d_mcc = np.full((len(ALG_ORDER), 4), np.nan)
        for j, trk in enumerate(trk_names):
            d_acc[:, j] = piv_acc[(trk, True)].to_numpy() - piv_acc[(trk, False)].to_numpy()
            d_mcc[:, j] = piv_mcc[(trk, True)].to_numpy() - piv_mcc[(trk, False)].to_numpy()
        acc_deltas.append(d_acc)
        mcc_deltas.append(d_mcc)

        # Winning Enh_MPNet algorithm on this dataset
        sub_mp = df[df["track"] == "Enh_MPNet"]
        best_mp = sub_mp.sort_values(["acc_mean", "mcc_mean"], ascending=[False, False]).iloc[0]
        win_alg = str(best_mp["alg_norm"])
        r_idx = ALG_ORDER.index(win_alg)
        champ_rows.append(
            {
                "dataset": ds_key,
                "win_alg": win_alg.replace("Logistic Regression (Tuned)", "LR (Tuned)").replace("LinearSVC (Tuned)", "LinearSVC").replace("RidgeClassifier (alpha=1.0)", "Ridge").replace("SVM RBF (C=1.0)", "SVM RBF"),
                "d_acc": float(d_acc[r_idx, 3]),
                "d_mcc": float(d_mcc[r_idx, 3]),
            }
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_d_acc = np.nanmean(np.stack(acc_deltas, axis=0), axis=0)
        mean_d_mcc = np.nanmean(np.stack(mcc_deltas, axis=0), axis=0)
    # Keep B1 GaussianNB cell as NaN cleanly
    mean_d_acc[ALG_ORDER.index("Naive Bayes (GaussianNB)"), 0] = np.nan
    mean_d_mcc[ALG_ORDER.index("Naive Bayes (GaussianNB)"), 0] = np.nan

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20.0, 7.8), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    fig.patch.set_facecolor("white")

    # Panel (a): Mean Delta Accuracy across 5 datasets
    cmap_div = plt.cm.RdYlGn.copy()
    cmap_div.set_bad(color="#e2e8f0")
    im1 = ax1.imshow(mean_d_acc, cmap=cmap_div, aspect="auto", vmin=-15.0, vmax=15.0)
    ax1.set_title("(a) Mean ΔAccuracy (pp): Resampled − Raw\n(S-T for B1/B2 · Mod S-T for Ours)", pad=10)
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(trk_short, fontsize=8.8, fontweight="bold")
    ax1.set_yticks(np.arange(len(ALG_SHORT)))
    ax1.set_yticklabels(ALG_SHORT, fontsize=8.8, fontweight="bold")
    for r in range(mean_d_acc.shape[0]):
        for c in range(mean_d_acc.shape[1]):
            v = mean_d_acc[r, c]
            if np.isnan(v):
                ax1.text(c, r, "—", ha="center", va="center", fontsize=8.0, color="#64748b")
            else:
                txt_col = "white" if abs(v) > 10.0 else "#0f172a"
                ax1.text(c, r, f"{v:+.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold" if v > 0.5 or v < -5 else "normal", color=txt_col)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.03)
    cb1.set_label("ΔAcc (pp)", fontsize=8.5)

    # Panel (b): Mean Delta MCC across 5 datasets
    im2 = ax2.imshow(mean_d_mcc, cmap=cmap_div, aspect="auto", vmin=-0.12, vmax=0.12)
    ax2.set_title("(b) Mean ΔMCC: Resampled − Raw\n(S-T for B1/B2 · Mod S-T for Ours)", pad=10)
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(trk_short, fontsize=8.8, fontweight="bold")
    ax2.set_yticks(np.arange(len(ALG_SHORT)))
    ax2.set_yticklabels([])
    for r in range(mean_d_mcc.shape[0]):
        for c in range(mean_d_mcc.shape[1]):
            v = mean_d_mcc[r, c]
            if np.isnan(v):
                ax2.text(c, r, "—", ha="center", va="center", fontsize=8.0, color="#64748b")
            else:
                txt_col = "white" if abs(v) > 0.085 else "#0f172a"
                ax2.text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold" if v > 0.01 else "normal", color=txt_col)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.03)
    cb2.set_label("ΔMCC", fontsize=8.5)

    # Panel (c): Champion Enh_MPNet S-T vs Raw Impact Per Dataset
    cdf = pd.DataFrame(champ_rows)
    y_pos = np.arange(len(cdf))
    h = 0.34
    b1 = ax3.barh(y_pos - h / 2, cdf["d_acc"], height=h, color="#0f766e", edgecolor="#064e3b", label="ΔAccuracy (pp)", zorder=3)
    b2 = ax3.barh(y_pos + h / 2, cdf["d_mcc"] * 100.0, height=h, color="#f59e0b", edgecolor="#92400e", label="ΔMCC × 100", zorder=3)
    ax3.axvline(0.0, color="#334155", linewidth=1.1, zorder=4)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([f"{r['dataset']}\n({r['win_alg']})" for _, r in cdf.iterrows()], fontsize=9.0, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(-3.2, 9.6)
    ax3.set_xlabel("Improvement with Mod S-T (Mod S-T minus Raw)", fontsize=9.5)
    ax3.set_title("(c) Champion Enh_MPNet Gain From Mod S-T\n(Per-Dataset Winner Ablation)", pad=10)
    ax3.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax3.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8)

    for bar, v in zip(b1, cdf["d_acc"]):
        off = 0.14 if v >= 0 else -0.14
        ax3.text(v + off, bar.get_y() + bar.get_height() / 2, f"{v:+.2f} pp", va="center", ha="left" if v >= 0 else "right", fontsize=8.4, fontweight="bold", color="#0f766e")
    for bar, v in zip(b2, cdf["d_mcc"]):
        vx = v * 100.0
        off = 0.14 if vx >= 0 else -0.14
        ax3.text(vx + off, bar.get_y() + bar.get_height() / 2, f"{v:+.4f} MCC", va="center", ha="left" if vx >= 0 else "right", fontsize=8.4, fontweight="bold", color="#b45309")

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig5_smote_tomek_ablation_delta.png")


def plot_fig6_incremental_ablation_waterfall() -> Path:
    """Plot 2-panel component ablation waterfall + multi-metric progression from ablation_study.csv."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ab = pd.read_csv(RESULTS_DIR / "ablation_study.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    step_labels = [
        "S1: B2 Exact\n(TF-IDF1k+MiniLM)",
        "S2: +Domain TF-IDF\n(1-2g, sublinear)",
        "S3: +Char n-grams\n(char_wb 3-5)",
        "S4: +L2 Fusion\n(LinearSVC C=1)",
        "S5: +SMOTE-Tomek\n(Full, MiniLM)",
        "S6: +ModSMOTE\n(Wt 1.2:1, MiniLM)",
        "S7: +MPNet (768d)\n+FullSMOTE",
        "S8: +MPNet (768d)\n+ModSMOTE",
    ]

    accs = ab["acc_mean"].to_numpy(dtype=float)
    acc_stds = ab["acc_std"].to_numpy(dtype=float)
    x = np.arange(len(ab))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.5, 7.2))
    fig.patch.set_facecolor("white")

    # Panel (a): True Incremental Waterfall + Cumulative Accuracy markers
    bottoms = np.zeros(len(ab))
    heights = np.zeros(len(ab))
    colors = []
    deltas = []

    bottoms[0] = 75.0
    heights[0] = accs[0] - 75.0
    colors.append("#64748b")
    deltas.append(None)

    for i in range(1, len(ab)):
        d = accs[i] - accs[i - 1]
        deltas.append(d)
        if d >= 0:
            bottoms[i] = accs[i - 1]
            heights[i] = d
            colors.append("#0f766e" if i >= 6 else "#10b981")
        else:
            bottoms[i] = accs[i]
            heights[i] = abs(d)
            colors.append("#e11d48")

    # Plot subtle full-height ghost columns to show cumulative level + crisp waterfall step bars
    ax1.bar(x, accs - 75.0, bottom=75.0, width=0.58, color="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8, zorder=1)
    bars = ax1.bar(x, heights, bottom=bottoms, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.8, zorder=3)

    # Dashed step connectors
    for i in range(len(ab) - 1):
        ax1.plot([x[i] + 0.29, x[i + 1] - 0.29], [accs[i], accs[i]], color="#475569", linestyle="--", linewidth=0.9, zorder=2)

    for i, (val, sd, d) in enumerate(zip(accs, acc_stds, deltas)):
        ax1.text(
            x[i],
            val + 0.32,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if i in (0, 6, 7) else "semibold",
            color="#0f172a",
        )
        if d is not None:
            top_y = max(accs[i], accs[i - 1])
            bot_y = min(accs[i], accs[i - 1])
            lbl_col = "#065f46" if d >= 0 else "#9f1239"
            if abs(d) >= 0.9:
                ax1.text(x[i], (top_y + bot_y) / 2.0, f"{d:+.2f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white", zorder=4)
            else:
                ax1.text(x[i], bot_y - 0.25, f"{d:+.2f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color=lbl_col, zorder=4)

    ax1.set_ylim(75.0, 87.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(step_labels, rotation=24, ha="right", fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("10-Fold Stratified CV Accuracy (%)", fontweight="bold")
    ax1.set_title("(a) Incremental Accuracy Waterfall on PROMISE_exp (80.39% → 85.45%)", loc="left", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    from matplotlib.patches import Patch

    wf_legend = [
        Patch(facecolor="#64748b", edgecolor="#0f172a", label="Baseline 2 Starting Point"),
        Patch(facecolor="#10b981", edgecolor="#0f172a", label="Feature / Resampling Gain"),
        Patch(facecolor="#0f766e", edgecolor="#0f172a", label="MPNet Backbone Gain (+2.37 pp)"),
        Patch(facecolor="#e11d48", edgecolor="#0f172a", label="Intermediate Dip (Before S-T)"),
    ]
    ax1.legend(handles=wf_legend, loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.3)

    # Panel (b): Multi-Metric Trajectory Across Steps
    wf1 = ab["w_f1_mean"].to_numpy(dtype=float)
    mf1 = ab["m_f1_mean"].to_numpy(dtype=float)
    bacc = ab["bal_acc_mean"].to_numpy(dtype=float)
    mcc100 = ab["mcc_mean"].to_numpy(dtype=float) * 100.0

    ax2.plot(x, wf1, marker="o", linewidth=2.2, markersize=6.5, color="#2563eb", label="Weighted F1 (%)")
    ax2.plot(x, mcc100, marker="s", linewidth=2.2, markersize=6.0, color="#0f766e", label="MCC × 100")
    ax2.plot(x, mf1, marker="^", linewidth=2.2, markersize=6.8, color="#d97706", label="Macro-F1 (%)")
    ax2.plot(x, bacc, marker="D", linewidth=2.0, markersize=5.8, linestyle="--", color="#7c3aed", label="Balanced Acc (%)")

    # Annotate start (S1) and peak (S7) cleanly
    for series, lbl_col, dy0 in [
        (wf1, "#1d4ed8", 1.1),
        (mcc100, "#0f766e", -1.5),
        (mf1, "#b45309", 1.2),
        (bacc, "#6d28d9", -1.5),
    ]:
        ax2.text(0, series[0] + dy0, f"{series[0]:.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=lbl_col)
        ax2.text(6, series[6] + (1.1 if series is wf1 or series is bacc else -1.4), f"{series[6]:.2f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color=lbl_col)
        ax2.text(7, series[7] + (1.1 if series is wf1 or series is bacc else -1.4), f"{series[7]:.2f}", ha="center", va="center", fontsize=8.2, color=lbl_col)

    ax2.set_ylim(58.0, 88.5)
    ax2.set_xlim(-0.4, 7.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(step_labels, rotation=24, ha="right", fontsize=8.4, fontweight="bold")
    ax2.set_ylabel("Score (%) / MCC × 100", fontweight="bold")
    ax2.set_title("(b) Imbalance-Aware Metric Trajectory (+9.85 pp Macro-F1, +11.71 pp Bal. Acc)", loc="left", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8)

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig6_incremental_ablation_waterfall.png")


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    if p < 0.001:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def plot_fig7_nemenyi_critical_difference() -> Path:
    """Plot 2-panel Level 2 Friedman-Nemenyi CD diagram (MCC) + Level 1 per-dataset significance."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    lvl2 = pd.read_csv(RESULTS_DIR / "all_datasets_level2_friedman_nemenyi.csv")
    lvl1 = pd.read_csv(RESULTS_DIR / "all_datasets_level1_significance.csv")

    mcc_df = lvl2[lvl2["metric"] == "MCC"].sort_values("mean_rank").reset_index(drop=True)
    cd = float(mcc_df["nemenyi_cd_05"].iloc[0])
    chi2_val = float(mcc_df["friedman_chi2"].iloc[0])
    p_fried = float(mcc_df["friedman_p"].iloc[0])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.4,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.2, 7.6), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel (a): Demsar-style Friedman-Nemenyi Critical Difference Diagram
    ranks = mcc_df["mean_rank"].to_numpy(dtype=float)
    tracks = mcc_df["track"].tolist()
    scores = mcc_df["mean_score"].to_numpy(dtype=float)
    k = len(tracks)

    # Top rank axis from 1.0 (left = best) to 7.0 (right)
    ax1.set_xlim(0.7, 7.3)
    ax1.set_ylim(-0.02, 1.15)
    axis_y = 0.88
    ax1.plot([1.0, 7.0], [axis_y, axis_y], color="#0f172a", linewidth=1.6, zorder=3)
    for rtick in range(1, 8):
        ax1.plot([rtick, rtick], [axis_y, axis_y + 0.03], color="#0f172a", linewidth=1.3, zorder=3)
        ax1.text(rtick, axis_y + 0.055, str(rtick), ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax1.text(4.0, axis_y + 0.13, "← Best Rank (1)       Mean Friedman Rank (65 Dataset × Classifier Blocks, MCC)       Worst (7) →", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#334155")

    # CD bar at top-left
    cd_y = 1.09
    ax1.plot([1.0, 1.0 + cd], [cd_y, cd_y], color="#b91c1c", linewidth=2.4)
    ax1.plot([1.0, 1.0], [cd_y - 0.02, cd_y + 0.02], color="#b91c1c", linewidth=2.0)
    ax1.plot([1.0 + cd, 1.0 + cd], [cd_y - 0.02, cd_y + 0.02], color="#b91c1c", linewidth=2.0)
    ax1.text(1.0 + cd / 2.0, cd_y + 0.025, f"CD = {cd:.4f} (α = 0.05)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#b91c1c")

    # Split top 4 (proposed, left-routed) and bottom 4 (baselines, right-routed) cleanly
    track_palette = {
        "Enh_MPNet Mod S-T": "#0f766e",
        "Enh_MPNet Raw": "#0d9488",
        "Enh_MiniLM Mod S-T": "#d97706",
        "Enh_MiniLM Raw": "#f59e0b",
        "B2 S-T": "#2563eb",
        "B2 Raw": "#60a5fa",
        "B1 Raw": "#64748b",
        "B1 S-T": "#475569",
    }

    left_indices = [0, 1, 2, 3]
    right_indices = [7, 6, 5, 4]  # from outermost down to innermost so elbow lines never cross

    y_levels_left = [0.62, 0.45, 0.28, 0.11]
    for row_pos, idx in enumerate(left_indices):
        rk = ranks[idx]
        trk = tracks[idx]
        sc = scores[idx]
        col = track_palette[trk]
        yl = y_levels_left[row_pos]
        ax1.plot([rk, rk, 2.35], [axis_y, yl, yl], color=col, linewidth=1.6, zorder=2)
        ax1.scatter([rk], [axis_y], color=col, s=42, zorder=5)
        ax1.text(
            2.30,
            yl,
            f"{trk}  (Rank={rk:.2f}, MCC={sc:.3f})",
            ha="right",
            va="center",
            fontsize=8.6,
            fontweight="bold" if idx == 0 else "semibold",
            color=col,
        )

    y_levels_right = [0.62, 0.45, 0.28, 0.11]
    for row_pos, idx in enumerate(right_indices):
        rk = ranks[idx]
        trk = tracks[idx]
        sc = scores[idx]
        col = track_palette[trk]
        yl = y_levels_right[row_pos]
        ax1.plot([rk, rk, 5.95], [axis_y, yl, yl], color=col, linewidth=1.6, zorder=2)
        ax1.scatter([rk], [axis_y], color=col, s=42, zorder=5)
        ax1.text(
            6.00,
            yl,
            f"{trk}  (Rank={rk:.2f}, MCC={sc:.3f})",
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="semibold",
            color=col,
        )

    # Compute exact maximal non-significant Nemenyi cliques (max_rk - min_rk <= cd)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd + 1e-9:
            j += 1
        if j > i:
            # Keep only maximal cliques not strictly inside previous clique
            if not any(c_i <= i and j <= c_j for c_i, c_j in cliques):
                cliques.append((i, j))

    clique_y_start = 0.77
    for c_idx, (ci, cj) in enumerate(cliques):
        yc = clique_y_start - c_idx * 0.045
        ax1.plot([ranks[ci] - 0.04, ranks[cj] + 0.04], [yc, yc], color="#0f172a", linewidth=3.4, solid_capstyle="round", zorder=4)

    ax1.text(
        5.55,
        cd_y + 0.025,
        f"Friedman χ² = {chi2_val:.2f} (p = {p_fried:.2e})",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#334155",
    )
    ax1.axis("off")
    ax1.set_title("(a) Level 2 Omnibus: Friedman–Nemenyi Critical Difference Diagram (MCC)", loc="left", pad=12)

    # Panel (b): Level 1 Per-Dataset Effect Size (Cohen's d) + Exact McNemar Holm-5 p
    ds_keys = [k_ds for k_ds, _ in DATASETS]
    comp_specs = [
        ("Enh_MPNet Best vs B1 Best", "Enh_MPNet vs. B1 (Barak Or)", "#64748b"),
        ("Enh_MPNet Best vs B2 Best", "Enh_MPNet vs. B2 (Ali et al.)", "#0f766e"),
        ("Enh_MiniLM Best vs B2 Best", "Enh_MiniLM vs. B2 (Same Encoder)", "#d97706"),
    ]
    y_ds = np.arange(len(ds_keys))
    bh = 0.25
    offsets = [-bh, 0.0, bh]

    for c_i, (comp_key, comp_lbl, col) in enumerate(comp_specs):
        sub = lvl1[lvl1["comparison"] == comp_key].set_index("dataset").reindex(ds_keys)
        d_vals = sub["cohens_d_acc"].to_numpy(dtype=float)
        p_holm = sub["p_mcnemar_exact_holm5"].to_numpy(dtype=float)
        wins = sub["mcnemar_wins"].to_numpy(dtype=int)
        losses = sub["mcnemar_losses"].to_numpy(dtype=int)

        bars = ax2.barh(y_ds + offsets[c_i], d_vals, height=bh, color=col, edgecolor="#0f172a", linewidth=0.7, label=comp_lbl, zorder=3)
        for bar, d_v, ph, w_n, l_n in zip(bars, d_vals, p_holm, wins, losses):
            sig = "***" if ph < 0.001 else ("**" if ph < 0.01 else ("*" if ph < 0.05 else "ns"))
            lbl = f"d={d_v:+.2f} | W/L {w_n}/{l_n} ({_fmt_p(ph)}, {sig})"
            xpos = max(d_v, 0.0) + 0.06
            ax2.text(xpos, bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha="left", fontsize=7.6, fontweight="bold" if ph < 0.05 else "normal", color="#0f172a")

    ax2.axvline(0.0, color="#0f172a", linewidth=1.0, zorder=4)
    ax2.axvline(0.8, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    ax2.set_yticks(y_ds)
    ax2.set_yticklabels([lbl.replace("\n", "\n") for _, lbl in DATASETS], fontsize=9.0, fontweight="bold")
    ax2.set_ylim(len(ds_keys) - 0.35, -0.78)
    ax2.text(0.84, -0.56, "Large Effect (d = 0.80)", fontsize=8.0, color="#b91c1c", fontweight="bold", va="center", ha="left")
    ax2.set_xlim(-0.45, 4.35)
    ax2.set_xlabel("Paired Cohen's d Effect Size (CV Fold Accuracy)", fontweight="bold")
    ax2.set_title("(b) Level 1 Per-Dataset Significance (McNemar Holm-5 + Cohen's d)", loc="left", pad=12)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4)

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig7_nemenyi_critical_difference.png")


def plot_fig8_generalization_gap_and_cost() -> Path:
    """Plot 2-panel Train-Val Generalization Gap Reduction & Computational Cost Breakdown."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    gap_df = pd.read_csv(RESULTS_DIR / "overfitting_train_val_gap.csv")
    cost_df = pd.read_csv(RESULTS_DIR / "computational_cost.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.5, 7.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel (a): Dumbbell Train-Val Overfitting Gap Plot
    short_models = [
        "B1: TF-IDF + S-T (LR)",
        "B2: TF-IDF1k + MiniLM (SVM-Lin)",
        "Enh MiniLM NoSMOTE (LinearSVC)",
        "Enh MiniLM ModSMOTE (LinearSVC)",
        "Enh MPNet NoSMOTE (LinearSVC)",
        "Enh MPNet ModSMOTE (LinearSVC)",
    ]
    y = np.arange(len(gap_df))
    val_acc = gap_df["val_acc_mean"].to_numpy(dtype=float)
    val_std = gap_df["val_acc_std"].to_numpy(dtype=float)
    tr_acc = gap_df["train_acc"].to_numpy(dtype=float)
    gaps = gap_df["train_val_gap_pp"].to_numpy(dtype=float)
    mccs = gap_df["val_mcc_mean"].to_numpy(dtype=float)

    for i in range(len(gap_df)):
        line_col = "#0f766e" if i >= 4 else ("#d97706" if i >= 2 else "#64748b")
        ax1.plot([val_acc[i], tr_acc[i]], [y[i], y[i]], color=line_col, linewidth=3.2, alpha=0.65, zorder=2)
        mid = (val_acc[i] + tr_acc[i]) / 2.0
        ax1.text(
            mid,
            y[i] - 0.16,
            f"Gap = {gaps[i]:.2f} pp  (MCC={mccs[i]:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold" if i == 5 else "semibold",
            color="#064e3b" if i == 5 else "#334155",
        )

    ax1.errorbar(
        val_acc,
        y,
        xerr=val_std,
        fmt="o",
        color="#0f766e",
        ecolor="#475569",
        elinewidth=1.1,
        capsize=3,
        markersize=8.5,
        markeredgecolor="#0f172a",
        label="Validation Accuracy (% ± SD)",
        zorder=4,
    )
    ax1.scatter(
        tr_acc,
        y,
        marker="D",
        s=64,
        color="#1e293b",
        label="Training Accuracy (%)",
        zorder=5,
    )

    for i in range(len(gap_df)):
        ax1.text(
            val_acc[i] - val_std[i] - 0.45,
            y[i],
            f"{val_acc[i]:.2f}%",
            ha="right",
            va="center",
            fontsize=8.6,
            fontweight="bold" if i == 5 else "semibold",
            color="#0f766e" if i >= 4 else "#0f172a",
        )
        ax1.text(
            tr_acc[i] + 0.45,
            y[i],
            f"{tr_acc[i]:.2f}%",
            ha="left",
            va="center",
            fontsize=8.4,
            color="#1e293b",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(short_models, fontsize=9.0, fontweight="bold")
    ax1.set_ylim(len(gap_df) - 0.15, -0.55)
    ax1.set_xlim(69.0, 105.0)
    ax1.set_xlabel("Accuracy (%) on PROMISE_exp (10-Fold Stratified CV)", fontweight="bold")
    ax1.set_title("(a) Train–Validation Overfitting Gap Shrinks by 8.34 pp (22.58 → 14.24 pp)", loc="left", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower center", ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel (b): Stage-by-Stage Runtime Breakdown (Train vs Infer) for MiniLM vs MPNet
    backbones = cost_df["backbone"].tolist()
    sizes = cost_df["sbert_param_mb"].tolist()
    labels_b = [
        f"all-MiniLM-L6-v2\nTrain ({sizes[0]:.1f} MB)",
        f"all-mpnet-base-v2\nTrain ({sizes[1]:.1f} MB)",
        "all-MiniLM-L6-v2\nInfer (Fold)",
        "all-mpnet-base-v2\nInfer (Fold)",
    ]

    tfidf_vals = [
        float(cost_df.loc[0, "tfidf_train_s"]),
        float(cost_df.loc[1, "tfidf_train_s"]),
        float(cost_df.loc[0, "tfidf_infer_s"]),
        float(cost_df.loc[1, "tfidf_infer_s"]),
    ]
    sbert_vals = [
        float(cost_df.loc[0, "sbert_train_s"]),
        float(cost_df.loc[1, "sbert_train_s"]),
        float(cost_df.loc[0, "sbert_infer_s"]),
        float(cost_df.loc[1, "sbert_infer_s"]),
    ]
    smote_vals = [
        float(cost_df.loc[0, "modsmote_s"]),
        float(cost_df.loc[1, "modsmote_s"]),
        0.0,
        0.0,
    ]
    clf_vals = [
        float(cost_df.loc[0, "linearsvc_train_s"]),
        float(cost_df.loc[1, "linearsvc_train_s"]),
        float(cost_df.loc[0, "linearsvc_infer_s"]),
        float(cost_df.loc[1, "linearsvc_infer_s"]),
    ]
    totals = [
        float(cost_df.loc[0, "total_train_s"]),
        float(cost_df.loc[1, "total_train_s"]),
        float(cost_df.loc[0, "total_infer_s"]),
        float(cost_df.loc[1, "total_infer_s"]),
    ]

    yb = np.array([0.0, 1.0, 2.3, 3.3])
    left = np.zeros(4)
    stages = [
        ("Dual TF-IDF", np.array(tfidf_vals), "#64748b"),
        ("Frozen SBERT Encoding", np.array(sbert_vals), "#0f766e"),
        ("ModSMOTE-Tomek", np.array(smote_vals), "#f59e0b"),
        ("LinearSVC Fit / Predict", np.array(clf_vals), "#2563eb"),
    ]
    for st_name, st_arr, st_col in stages:
        ax2.barh(yb, st_arr, left=left, height=0.56, color=st_col, edgecolor="#0f172a", linewidth=0.7, label=st_name, zorder=3)
        left += st_arr

    notes = [
        f"Total = {totals[0]:.2f} s  (LinearSVC = {clf_vals[0]:.2f} s)",
        f"Total = {totals[1]:.2f} s  (LinearSVC = {clf_vals[1]:.2f} s)",
        f"Total = {totals[2]:.3f} s  (~{totals[2]/97*1000:.1f} ms/req)",
        f"Total = {totals[3]:.3f} s  (~{totals[3]/97*1000:.1f} ms/req)",
    ]
    for yi, tot, note in zip(yb, totals, notes):
        ax2.text(tot + 0.45, yi, note, ha="left", va="center", fontsize=8.6, fontweight="bold", color="#0f172a")

    ax2.axhline(1.65, color="#cbd5e1", linestyle="--", linewidth=1.1)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontsize=9.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 34.5)
    ax2.set_xlabel("Per-Fold Wall-Clock Time (Seconds, PROMISE_exp)", fontweight="bold")
    ax2.set_title("(b) End-to-End Training & Inference Cost Trade-Off (Zero Fine-Tuning)", loc="left", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6)

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig8_generalization_gap_and_cost.png")


def plot_fig1_architecture_pipeline() -> Path:
    """Plot clean programmatic architecture & zero-leakage experimental pipeline diagram."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18.5, 8.2))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f8fafc", ec="#334155", tc="#0f172a", lw=1.6, title_fs=10.2, body_fs=8.6):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h / 2 - 1.3, body, ha="center", va="center", fontsize=body_fs, color="#1e293b", linespacing=1.35, zorder=4)

    def arrow(x1, y1, x2, y2, col="#334155", lw=1.8, ls="-"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=7,head_width=4.5", color=col, linewidth=lw, linestyle=ls, zorder=2)
        ax.add_patch(a)

    # Title
    ax.text(50, 48.2, "Zero-Leakage Hybrid Dual-TF-IDF + Frozen SBERT + Moderated SMOTE-Tomek Architecture", ha="center", va="top", fontsize=14.0, fontweight="bold", color="#0f172a")
    ax.text(50, 45.6, "All vectorizers, L2 scalers, and SMOTE-Tomek resamplers are fit strictly inside each Stratified CV training fold — zero test-fold leakage", ha="center", va="top", fontsize=9.8, style="italic", color="#475569")

    # Stage 1: Benchmarks & Split
    box(
        2, 19, 17, 22,
        "1. 5 RE Benchmarks",
        "• PROMISE_exp (969, C=12)\n• DOSSPRE (1,316, C=11)\n• FR_NFR (6,086, C=2)\n• FNFC (7,060, C=14)\n• Medical_Req (320, C=2)\n\nStratified K-Fold Split\n(k = 10; k = 5 on FNFC)",
        fc="#f1f5f9", ec="#475569", tc="#0f172a",
    )

    # Leak-free boundary container
    fold_zone = FancyBboxPatch((22.5, 4.5), 55.5, 38.0, boxstyle="round,pad=0.6,rounding_size=1.5", facecolor="#f0fdfa", edgecolor="#0f766e", linewidth=1.8, linestyle="--", zorder=1)
    ax.add_patch(fold_zone)
    ax.text(50.25, 41.8, "STRICTLY INSIDE-FOLD TRAINING PIPELINE (Fitted on X_train Only; Held-out X_test Untouched During Fit & Resampling)", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#065f46", zorder=2)

    # Dual Feature Branches
    box(
        24.5, 25.5, 22.5, 13,
        "2a. Dual Lexical-Morphological TF-IDF",
        "• Word TF-IDF: 1–2 grams, sublinear TF,\n  stop-words retained (max 3,000 dims)\n• Char TF-IDF: char_wb 3–5 grams,\n  0.7× weighted (max 3,000 dims)\n• L2 Normalization → X_tfidf",
        fc="#fffbeb", ec="#d97706", tc="#92400e",
    )
    box(
        24.5, 7.5, 22.5, 14,
        "2b. Frozen Semantic SBERT Encoder",
        "• Baseline 2 Ref: all-MiniLM-L6-v2 (384-d)\n• Proposed Backbone: all-mpnet-base-v2 (768-d)\n• Zero fine-tuning (4.3–25.2 ms/req)\n• Row-wise L2 Normalization → X_sbert",
        fc="#eff6ff", ec="#2563eb", tc="#1e40af",
    )

    # Fusion
    box(
        50.5, 23.0, 12.5, 12.5,
        "3. L2 Hybrid Fusion",
        "Concatenate & Normalize:\nX = L2([X_tfidf, X_sbert])\n\nPreserves balanced\nlexical + semantic norm",
        fc="#ffffff", ec="#0f766e", tc="#0f766e",
    )

    # Resampling
    box(
        50.5, 7.5, 12.5, 12.5,
        "4. Moderated S-T",
        "Train-Fold Only:\nSMOTE-Tomek\n(cap_ratio 0.15–0.45,\nk=1..3 / fallback std)\nPrunes Tomek overlap",
        fc="#ecfdf5", ec="#059669", tc="#065f46",
    )

    # 14 Classifiers
    box(
        65.5, 12.0, 11.5, 24.5,
        "5. 14 Classifiers",
        "• LinearSVC / Ridge\n• SVM (Linear & RBF)\n• LogReg (C=1, Tuned)\n• Random Forest / DT\n• AdaBoost\n• GaussianNB / MNB\n• KNN (k = 3, 5, 7)\n\nParallel Fold Eval",
        fc="#ffffff", ec="#1e293b", tc="#0f172a",
    )

    # Output & Validation
    box(
        80.5, 11.0, 17.5, 28.0,
        "6. Two-Level Validation",
        "Metrics (Acc, W-F1,\nM-F1, Bal-Acc, MCC)\n\n• Level 1 (Per-Dataset):\n  McNemar Exact +\n  Holm-5 + Wilcoxon +\n  Cohen's d\n\n• Level 2 (Global):\n  Friedman χ² + Nemenyi\n  CD Rank (65 Blocks)\n\n• Overfit & Cost Audit",
        fc="#f8fafc", ec="#0f766e", tc="#064e3b", lw=2.0,
    )

    # Arrows
    arrow(19.6, 32.0, 23.9, 32.0, col="#d97706")
    arrow(19.6, 23.0, 23.9, 14.5, col="#2563eb")
    arrow(47.6, 32.0, 49.9, 29.5, col="#0f766e")
    arrow(47.6, 15.0, 49.9, 27.0, col="#0f766e")
    arrow(56.75, 22.4, 56.75, 20.6, col="#059669")
    arrow(63.6, 14.0, 65.0, 20.0, col="#0f766e")
    arrow(63.6, 29.8, 64.9, 29.8, col="#64748b", ls=":")  # Raw bypass track
    ax.text(64.25, 31.3, "Raw", ha="center", va="bottom", fontsize=7.8, color="#475569", fontweight="bold")
    arrow(77.6, 24.5, 79.9, 24.5, col="#0f766e", lw=2.1)

    plt.tight_layout()
    out_path = FIG_DIR / "fig1_architecture_pipeline.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 1 -> {out_path}")
    return out_path


def plot_fig2_dataset_imbalance_profiles() -> Path:
    """Plot exact class distributions & imbalance ratios across all 5 RE datasets."""

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.6))
    fig.patch.set_facecolor("white")
    axes_flat = axes.ravel()

    summary_rows = []
    ds_palette = ["#0f766e", "#2563eb", "#d97706", "#7c3aed", "#059669"]

    for i, (ds_key, ds_lbl) in enumerate(DATASETS):
        path, tc, lc, enc, n_splits = DATASET_SPECS[ds_key]
        raw = pd.read_csv(path, encoding=enc)[[tc, lc]].dropna()
        raw[tc] = raw[tc].astype(str).str.strip()
        raw[lc] = raw[lc].astype(str).str.strip()
        raw = raw[raw[tc].str.len() > 0]
        vc = raw[lc].value_counts()
        ir = float(vc.max() / max(1, vc.min()))
        summary_rows.append((ds_key, len(raw), len(vc), int(vc.max()), int(vc.min()), ir, n_splits))

        ax = axes_flat[i]
        cls_labels = [str(c)[:16] for c in vc.index]
        counts = vc.to_numpy(dtype=int)
        y_pos = np.arange(len(counts))
        bars = ax.barh(y_pos, counts, color=ds_palette[i], edgecolor="#0f172a", linewidth=0.6, alpha=0.88, zorder=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(cls_labels, fontsize=8.0, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(0, counts.max() * 1.22)
        ax.set_xlabel("Sample Count", fontsize=8.8)
        ax.set_title(f"{ds_key}  (N={len(raw):,}, C={len(vc)}, IR={ir:.1f}:1)", pad=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
        for bar, cnt in zip(bars, counts):
            pct = 100.0 * cnt / len(raw)
            ax.text(cnt + counts.max() * 0.015, bar.get_y() + bar.get_height() / 2.0, f"{cnt:,} ({pct:.1f}%)", va="center", ha="left", fontsize=7.5, color="#0f172a")

    # 6th summary panel: Imbalance Ratio & Size Overview
    ax6 = axes_flat[5]
    sdf = pd.DataFrame(summary_rows, columns=["Dataset", "N", "C", "Max", "Min", "IR", "Folds"])
    yp = np.arange(len(sdf))
    b6 = ax6.barh(yp, sdf["IR"], color=ds_palette, edgecolor="#0f172a", linewidth=0.8, zorder=3)
    ax6.set_xscale("log")
    ax6.set_yticks(yp)
    ax6.set_yticklabels(sdf["Dataset"], fontsize=9.2, fontweight="bold")
    ax6.invert_yaxis()
    ax6.set_xlim(0.7, 3000)
    ax6.set_xlabel("Imbalance Ratio (Max Class / Min Class, Log Scale)", fontsize=8.8, fontweight="bold")
    ax6.set_title(f"Imbalance Spectrum Across Benchmarks ({sdf['IR'].min():.1f}× to {sdf['IR'].max():.0f}×)", pad=8)
    ax6.grid(axis="x", which="both", linestyle="--", alpha=0.35, zorder=0)
    for bar, (_, r) in zip(b6, sdf.iterrows()):
        ax6.text(r["IR"] * 1.15, bar.get_y() + bar.get_height() / 2.0, f"{r['IR']:.1f}:1  (min={r['Min']}, max={r['Max']})", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#0f172a")

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig2_dataset_imbalance_profiles.png")


def plot_fig9_confusion_matrix_promise() -> Path:
    """Plot 12-class normalized OOF confusion matrix + top error pairs on PROMISE_exp."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cm_df = pd.read_csv(RESULTS_DIR / "confusion_matrix_mpnet.csv", index_col=0)
    err_df = pd.read_csv(RESULTS_DIR / "top_error_pairs.csv").head(12)

    classes = list(cm_df.columns)
    cm = cm_df.to_numpy(dtype=int)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.8, 7.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel (a): Confusion Matrix Heatmap
    im = ax1.imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax1.set_xticks(np.arange(len(classes)))
    ax1.set_yticks(np.arange(len(classes)))
    ax1.set_xticklabels(classes, rotation=35, ha="right", fontsize=9.0, fontweight="bold")
    ax1.set_yticklabels([f"{c} (n={s})" for c, s in zip(classes, cm.sum(axis=1))], fontsize=8.8, fontweight="bold")
    ax1.set_xlabel("Predicted Requirement Class", fontweight="bold")
    ax1.set_ylabel("True Requirement Class (Support)", fontweight="bold")
    ax1.set_title("(a) 12-Class Out-of-Fold Confusion Matrix (Enh_MPNet + Full S-T)", loc="left", pad=10)

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            if val > 0:
                txt = f"{val}\n({pct:.0f}%)" if i == j else str(val)
                txt_col = "white" if cm_norm[i, j] > 0.55 else "#0f172a"
                ax1.text(j, i, txt, ha="center", va="center", fontsize=7.6 if i == j else 8.0, fontweight="bold" if i == j else "normal", color=txt_col)
    cb = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cb.set_label("Row-Normalized Recall", fontsize=9.0)

    # Panel (b): Top 12 Misclassification Pairs
    pair_labels = [f"{r['true_class']} → {r['pred_class']}" for _, r in err_df.iterrows()]
    cnts = err_df["count"].to_numpy(dtype=int)
    yp = np.arange(len(err_df))
    cols = ["#0f766e" if "F" in (r["true_class"], r["pred_class"]) else "#d97706" for _, r in err_df.iterrows()]
    bars = ax2.barh(yp, cnts, color=cols, edgecolor="#0f172a", linewidth=0.7, zorder=3)
    ax2.set_yticks(yp)
    ax2.set_yticklabels(pair_labels, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, cnts.max() + 3.2)
    ax2.set_xlabel("Out-of-Fold Misclassified Requirements (Count)", fontweight="bold")
    ax2.set_title("(b) Top 12 Residual Error Pairs (N = 969 Total Items)", loc="left", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)

    total_errors = int(cm.sum() - np.trace(cm))
    for bar, c in zip(bars, cnts):
        ax2.text(c + 0.25, bar.get_y() + bar.get_height() / 2.0, f"{c} ({100.0*c/total_errors:.1f}% of errs)", va="center", ha="left", fontsize=8.0, color="#0f172a", fontweight="semibold")

    from matplotlib.patches import Patch

    ax2.legend(
        handles=[
            Patch(facecolor="#0f766e", edgecolor="#0f172a", label="Functional (F) Boundary Overlap"),
            Patch(facecolor="#d97706", edgecolor="#0f172a", label="Cross-NFR Semantic Overlap"),
        ],
        loc="lower right",
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.4,
    )

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig9_confusion_matrix_promise.png")


def plot_fig10_classwise_f1_promise() -> Path:
    """Plot per-class F1 scores & gain over Baseline 2 across all 12 PROMISE_exp classes."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cw = pd.read_csv(RESULTS_DIR / "classwise_comparison.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.5, 9.0), gridspec_kw={"height_ratios": [1.35, 1.0]}, sharex=True)
    fig.patch.set_facecolor("white")

    x = np.arange(len(cw))
    w = 0.20
    cls_xlabels = [f"{r['class']}\n(n={int(r['support'])})" for _, r in cw.iterrows()]

    series = [
        ("B1_LR_SMOTE_F1", "Baseline 1: Barak Or (LR + S-T)", "#94a3b8"),
        ("B2_SVML_Base_F1", "Baseline 2: Ali et al. (TF-IDF + MiniLM)", "#60a5fa"),
        ("Enh_MiniLM_F1", "Proposed: Dual TF-IDF + MiniLM (Ours)", "#f59e0b"),
        ("Enh_MPNet_F1", "Proposed: Dual TF-IDF + MPNet (Ours)", "#0f766e"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for idx, (col, lbl, color) in enumerate(series):
        vals = cw[col].to_numpy(dtype=float)
        bars = ax1.bar(x + offsets[idx], vals, width=w, color=color, edgecolor="#0f172a", linewidth=0.6, label=lbl, zorder=3)
        if col == "Enh_MPNet_F1":
            for bar, v in zip(bars, vals):
                ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.014, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#064e3b")

    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Per-Class F1-Score", fontweight="bold")
    ax1.set_title("(a) Per-Class F1-Score Across All 12 PROMISE_exp Classes (Ordered Largest → Minority Tail)", loc="left", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.6)

    # Panel (b): Net F1 Delta (Proposed Enh_MPNet minus Baseline 2)
    delta_f1 = cw["Enh_MPNet_F1"].to_numpy(dtype=float) - cw["B2_SVML_Base_F1"].to_numpy(dtype=float)
    d_cols = ["#0f766e" if d >= 0 else "#e11d48" for d in delta_f1]
    b_del = ax2.bar(x, delta_f1, width=0.52, color=d_cols, edgecolor="#0f172a", linewidth=0.7, zorder=3)
    ax2.axhline(0.0, color="#334155", linewidth=1.1, zorder=4)
    for bar, d in zip(b_del, delta_f1):
        dy = 0.008 if d >= 0 else -0.008
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            d + dy,
            f"{d:+.3f}",
            ha="center",
            va="bottom" if d >= 0 else "top",
            fontsize=8.3,
            fontweight="bold",
            color="#065f46" if d >= 0 else "#9f1239",
        )
    ax2.set_ylim(-0.06, 0.36)
    ax2.set_ylabel("ΔF1 (MPNet − B2)", fontweight="bold")
    ax2.set_title("(b) Net Minority-Class F1 Gain of Proposed Enh_MPNet Over Baseline 2", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cls_xlabels, fontsize=9.0, fontweight="bold")

    plt.tight_layout()
    return save_ultra_sharp(fig, FIG_DIR / "fig10_classwise_f1_promise.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["all", "fig2", "fig2_imb", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8", "fig9", "fig10"],
        default="all",
    )
    args = parser.parse_args()

    fn_map = {
        "fig2": plot_fig2_all_in_one,
        "fig2_imb": plot_fig2_dataset_imbalance_profiles,
        "fig3": plot_fig3_five_dataset_accuracy_mcc,
        "fig4": plot_fig4_classifier_heatmap_all_datasets,
        "fig5": plot_fig5_smote_tomek_ablation_delta,
        "fig6": plot_fig6_incremental_ablation_waterfall,
        "fig7": plot_fig7_nemenyi_critical_difference,
        "fig8": plot_fig8_generalization_gap_and_cost,
        "fig9": plot_fig9_confusion_matrix_promise,
        "fig10": plot_fig10_classwise_f1_promise,
    }
    if args.only == "all":
        for fn in fn_map.values():
            fn()
    else:
        fn_map[args.only]()
