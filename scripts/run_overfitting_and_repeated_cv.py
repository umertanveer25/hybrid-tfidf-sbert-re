"""Reproduce Train-Validation Generalization Gap & 10x10 Repeated CV Audits on PROMISE_exp.

Generates cleanly inside results/:
  - overfitting_train_val_gap.csv
  - repeated_10x10_cv.csv

Usage:
    python scripts/run_overfitting_and_repeated_cv.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from scipy.stats import ttest_rel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import SVC, LinearSVC

from hybrid_re import RANDOM_STATE, RESULTS_DIR, load_dataset, load_sbert, make_moderated_strategy


def build_enhanced_features(tr_texts, va_texts, emb_tr, emb_va, w_tfidf: float = 1.0, w_sbert: float = 1.0):
    vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000, stop_words=None)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=3000)
    X_tr_tf = normalize(np.hstack([vw.fit_transform(tr_texts).toarray(), 0.7 * vc.fit_transform(tr_texts).toarray()])).astype(np.float32)
    X_va_tf = normalize(np.hstack([vw.transform(va_texts).toarray(), 0.7 * vc.transform(va_texts).toarray()])).astype(np.float32)
    X_tr = normalize(np.hstack([w_tfidf * X_tr_tf, w_sbert * normalize(emb_tr.astype(np.float32))]))
    X_va = normalize(np.hstack([w_tfidf * X_va_tf, w_sbert * normalize(emb_va.astype(np.float32))]))
    return X_tr, X_va


def run_train_val_gap_check(texts: np.ndarray, y: np.ndarray, minilm: np.ndarray, mpnet: np.ndarray) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    tracks = [
        "B1: TF-IDF + ST (LR)",
        "B2: TF-IDF(1000)+MiniLM (SVM Linear)",
        "Enh MiniLM NoSMOTE (LinearSVC C=1.5)",
        "Enh MiniLM ModSMOTE (LinearSVC C=2.5)",
        "Enh MPNet NoSMOTE (LinearSVC C=1.5)",
        "Enh MPNet ModSMOTE (LinearSVC C=1.0)",
    ]
    stats = {t: {"tr_acc": [], "va_acc": [], "va_f1": [], "va_mcc": []} for t in tracks}

    for fold_idx, (tr, va) in enumerate(skf.split(texts, y)):
        v1 = TfidfVectorizer()
        X1_tr, y1_tr = SMOTETomek(random_state=RANDOM_STATE + fold_idx).fit_resample(v1.fit_transform(texts[tr]), y[tr])
        m1 = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X1_tr, y1_tr)
        p1 = m1.predict(v1.transform(texts[va]))
        stats[tracks[0]]["tr_acc"].append(accuracy_score(y1_tr, m1.predict(X1_tr)) * 100.0)
        stats[tracks[0]]["va_acc"].append(accuracy_score(y[va], p1) * 100.0)
        stats[tracks[0]]["va_f1"].append(f1_score(y[va], p1, average="weighted", zero_division=0) * 100.0)
        stats[tracks[0]]["va_mcc"].append(matthews_corrcoef(y[va], p1))

        v2 = TfidfVectorizer(stop_words="english", max_features=1000)
        X2_tr = np.hstack([v2.fit_transform(texts[tr]).toarray(), minilm[tr]])
        X2_va = np.hstack([v2.transform(texts[va]).toarray(), minilm[va]])
        m2 = SVC(kernel="linear", random_state=RANDOM_STATE).fit(X2_tr, y[tr])
        p2 = m2.predict(X2_va)
        stats[tracks[1]]["tr_acc"].append(accuracy_score(y[tr], m2.predict(X2_tr)) * 100.0)
        stats[tracks[1]]["va_acc"].append(accuracy_score(y[va], p2) * 100.0)
        stats[tracks[1]]["va_f1"].append(f1_score(y[va], p2, average="weighted", zero_division=0) * 100.0)
        stats[tracks[1]]["va_mcc"].append(matthews_corrcoef(y[va], p2))

        strat = make_moderated_strategy(y[tr], 60, 0.45)
        Xm_tr, Xm_va = build_enhanced_features(texts[tr], texts[va], minilm[tr], minilm[va], 1.2, 1.0)
        m3 = LinearSVC(C=1.5, random_state=RANDOM_STATE).fit(Xm_tr, y[tr])
        p3 = m3.predict(Xm_va)
        stats[tracks[2]]["tr_acc"].append(accuracy_score(y[tr], m3.predict(Xm_tr)) * 100.0)
        stats[tracks[2]]["va_acc"].append(accuracy_score(y[va], p3) * 100.0)
        stats[tracks[2]]["va_f1"].append(f1_score(y[va], p3, average="weighted", zero_division=0) * 100.0)
        stats[tracks[2]]["va_mcc"].append(matthews_corrcoef(y[va], p3))

        Xm_res, ym_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat, k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx).fit_resample(Xm_tr, y[tr])
        m4 = LinearSVC(C=2.5, random_state=RANDOM_STATE).fit(Xm_res, ym_res)
        p4 = m4.predict(Xm_va)
        stats[tracks[3]]["tr_acc"].append(accuracy_score(y[tr], m4.predict(Xm_tr)) * 100.0)
        stats[tracks[3]]["va_acc"].append(accuracy_score(y[va], p4) * 100.0)
        stats[tracks[3]]["va_f1"].append(f1_score(y[va], p4, average="weighted", zero_division=0) * 100.0)
        stats[tracks[3]]["va_mcc"].append(matthews_corrcoef(y[va], p4))

        Xp_tr, Xp_va = build_enhanced_features(texts[tr], texts[va], mpnet[tr], mpnet[va], 1.0, 1.0)
        m5 = LinearSVC(C=1.5, random_state=RANDOM_STATE).fit(Xp_tr, y[tr])
        p5 = m5.predict(Xp_va)
        stats[tracks[4]]["tr_acc"].append(accuracy_score(y[tr], m5.predict(Xp_tr)) * 100.0)
        stats[tracks[4]]["va_acc"].append(accuracy_score(y[va], p5) * 100.0)
        stats[tracks[4]]["va_f1"].append(f1_score(y[va], p5, average="weighted", zero_division=0) * 100.0)
        stats[tracks[4]]["va_mcc"].append(matthews_corrcoef(y[va], p5))

        Xp_res, yp_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat, k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx).fit_resample(Xp_tr, y[tr])
        m6 = LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(Xp_res, yp_res)
        p6 = m6.predict(Xp_va)
        stats[tracks[5]]["tr_acc"].append(accuracy_score(y[tr], m6.predict(Xp_tr)) * 100.0)
        stats[tracks[5]]["va_acc"].append(accuracy_score(y[va], p6) * 100.0)
        stats[tracks[5]]["va_f1"].append(f1_score(y[va], p6, average="weighted", zero_division=0) * 100.0)
        stats[tracks[5]]["va_mcc"].append(matthews_corrcoef(y[va], p6))

    rows = [
        {
            "model": t,
            "train_acc": round(float(np.mean(stats[t]["tr_acc"])), 2),
            "val_acc_mean": round(float(np.mean(stats[t]["va_acc"])), 2),
            "val_acc_std": round(float(np.std(stats[t]["va_acc"])), 2),
            "train_val_gap_pp": round(float(np.mean(stats[t]["tr_acc"]) - np.mean(stats[t]["va_acc"])), 2),
            "val_f1_mean": round(float(np.mean(stats[t]["va_f1"])), 2),
            "val_mcc_mean": round(float(np.mean(stats[t]["va_mcc"])), 4),
        }
        for t in tracks
    ]
    return pd.DataFrame(rows)


def run_repeated_10x10_cv(texts: np.ndarray, y: np.ndarray, minilm: np.ndarray, mpnet: np.ndarray) -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=1000)
    keys = ["B1_LR_SMOTE", "B2_SVML_Base", "Enh_MiniLM_ModSMOTE", "Enh_MPNet_ModSMOTE"]
    res = {k: {"acc": [], "f1": [], "mcc": []} for k in keys}
    t0 = time.perf_counter()

    for fold_idx, (tr, va) in enumerate(rskf.split(texts, y)):
        v1 = TfidfVectorizer()
        X1_tr, y1_tr = SMOTETomek(random_state=1000 + fold_idx).fit_resample(v1.fit_transform(texts[tr]), y[tr])
        p1 = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X1_tr, y1_tr).predict(v1.transform(texts[va]))

        v2 = TfidfVectorizer(stop_words="english", max_features=1000)
        p2 = SVC(kernel="linear", random_state=RANDOM_STATE).fit(np.hstack([v2.fit_transform(texts[tr]).toarray(), minilm[tr]]), y[tr]).predict(np.hstack([v2.transform(texts[va]).toarray(), minilm[va]]))

        strat = make_moderated_strategy(y[tr], 60, 0.45)
        Xm_tr, Xm_va = build_enhanced_features(texts[tr], texts[va], minilm[tr], minilm[va], 1.0, 1.0)
        Xm_res, ym_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat, k_neighbors=3, random_state=1000 + fold_idx), random_state=1000 + fold_idx).fit_resample(Xm_tr, y[tr])
        p3 = LinearSVC(C=1.5, random_state=RANDOM_STATE).fit(Xm_res, ym_res).predict(Xm_va)

        Xp_tr, Xp_va = build_enhanced_features(texts[tr], texts[va], mpnet[tr], mpnet[va], 1.0, 1.0)
        Xp_res, yp_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat, k_neighbors=3, random_state=1000 + fold_idx), random_state=1000 + fold_idx).fit_resample(Xp_tr, y[tr])
        p4 = LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(Xp_res, yp_res).predict(Xp_va)

        for k, pred in zip(keys, [p1, p2, p3, p4]):
            res[k]["acc"].append(accuracy_score(y[va], pred) * 100.0)
            res[k]["f1"].append(f1_score(y[va], pred, average="weighted", zero_division=0) * 100.0)
            res[k]["mcc"].append(matthews_corrcoef(y[va], pred))

    out_rows = [
        {
            "track": k,
            "acc_mean": round(float(np.mean(res[k]["acc"])), 2),
            "acc_std": round(float(np.std(res[k]["acc"])), 2),
            "f1_mean": round(float(np.mean(res[k]["f1"])), 2),
            "f1_std": round(float(np.std(res[k]["f1"])), 2),
            "mcc_mean": round(float(np.mean(res[k]["mcc"])), 4),
            "mcc_std": round(float(np.std(res[k]["mcc"])), 4),
        }
        for k in keys
    ]
    print(f"Completed 10x10 Repeated CV in {time.perf_counter() - t0:.1f}s")
    for ek in ["Enh_MiniLM_ModSMOTE", "Enh_MPNet_ModSMOTE"]:
        for bk in ["B1_LR_SMOTE", "B2_SVML_Base"]:
            _, p_a = ttest_rel(res[ek]["acc"], res[bk]["acc"])
            _, p_m = ttest_rel(res[ek]["mcc"], res[bk]["mcc"])
            print(f"  {ek} vs {bk}: dAcc={np.mean(res[ek]['acc']) - np.mean(res[bk]['acc']):+.2f}pp (p_acc={p_a:.2e}, p_mcc={p_m:.2e})")
    return pd.DataFrame(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Train-Validation Generalization Gap and 10x10 Repeated CV audits.")
    parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("PROMISE_exp")
    texts, y = ds["texts"], ds["y"]
    minilm = load_sbert("all-MiniLM-L6-v2").encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)
    mpnet = load_sbert("all-mpnet-base-v2").encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)

    df_gap = run_train_val_gap_check(texts, y, minilm, mpnet)
    df_rep = run_repeated_10x10_cv(texts, y, minilm, mpnet)
    df_gap.to_csv(RESULTS_DIR / "overfitting_train_val_gap.csv", index=False)
    df_rep.to_csv(RESULTS_DIR / "repeated_10x10_cv.csv", index=False)


if __name__ == "__main__":
    main()
