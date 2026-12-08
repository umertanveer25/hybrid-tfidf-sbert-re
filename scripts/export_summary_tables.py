"""Generate crisp paired Raw vs. SMOTE-Tomek summary tables from saved full_suite_*.csv files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from hybrid_re import ALG_ORDER, DATASET_SPECS, RESULTS_DIR, normalize_alg_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Print paired Raw vs S-T tables and export champion_summary_5datasets.csv.")
    parser.parse_args()
    summary_rows = []
    for ds_name in DATASET_SPECS:
        df = pd.read_csv(RESULTS_DIR / f"full_suite_{ds_name}.csv")
        df["alg_norm"] = df["algorithm"].map(normalize_alg_name)
        df["col"] = df.apply(lambda r: f"{r['track']}_{'ST' if bool(r['smote_tomek']) else 'Raw'}", axis=1)
        piv = df.pivot(index="alg_norm", columns="col", values="acc_mean").reindex(ALG_ORDER)
        cols = ["B1_Raw", "B1_ST", "B2_Raw", "B2_ST", "Enh_MiniLM_Raw", "Enh_MiniLM_ST", "Enh_MPNet_Raw", "Enh_MPNet_ST"]
        print(f"\n=== {ds_name} (Accuracy %) ===")
        print(piv[cols].to_string())

        for trk in ["B1", "B2", "Enh_MiniLM", "Enh_MPNet"]:
            best_acc = df[df["track"] == trk].sort_values(["acc_mean", "mcc_mean"], ascending=[False, False]).iloc[0]
            best_mcc = df[df["track"] == trk].sort_values(["mcc_mean", "acc_mean"], ascending=[False, False]).iloc[0]
            summary_rows.append(
                {
                    "dataset": ds_name,
                    "track": trk,
                    "best_acc": float(best_acc["acc_mean"]),
                    "acc_std": float(best_acc["acc_std"]),
                    "acc_mode": ("Mod S-T" if trk.startswith("Enh_") else "S-T") if bool(best_acc["smote_tomek"]) else "Raw",
                    "acc_algorithm": str(best_acc["algorithm"]),
                    "best_mcc": float(best_mcc["mcc_mean"]),
                    "mcc_mode": ("Mod S-T" if trk.startswith("Enh_") else "S-T") if bool(best_mcc["smote_tomek"]) else "Raw",
                    "mcc_algorithm": str(best_mcc["algorithm"]),
                }
            )

    out_path = RESULTS_DIR / "champion_summary_5datasets.csv"
    pd.DataFrame(summary_rows).to_csv(out_path, index=False)
    print(f"\nSaved champion summary -> {out_path}")


if __name__ == "__main__":
    main()
