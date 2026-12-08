"""Reproduce component ablation, 10x5 nested CV, runtime cost, error/interpretability, and per-class F1 on PROMISE_exp.

Generates cleanly inside results/:
  - ablation_study.csv
  - nested_cv_results.csv
  - computational_cost.csv
  - confusion_matrix_mpnet.csv, top_error_pairs.csv, top_features_per_class.csv
  - classwise_comparison.csv

Usage:
    python scripts/run_ablation_and_audits.py --only all
    python scripts/run_ablation_and_audits.py --only ablation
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import SVC, LinearSVC

from hybrid_re import RANDOM_STATE, RESULTS_DIR, load_dataset, load_sbert, make_moderated_strategy


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "acc": accuracy_score(y_true, y_pred) * 100.0,
        "bal_acc": balanced_accuracy_score(y_true, y_pred) * 100.0,
        "w_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0,
        "m_f1": f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0,
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def _dual_tfidf_split(tr_texts: np.ndarray, va_texts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000, stop_words=None)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=3000)
    Xtf_tr = normalize(np.hstack([vw.fit_transform(tr_texts).toarray(), 0.7 * vc.fit_transform(tr_texts).toarray()])).astype(np.float32)
    Xtf_va = normalize(np.hstack([vw.transform(va_texts).toarray(), 0.7 * vc.transform(va_texts).toarray()])).astype(np.float32)
    return Xtf_tr, Xtf_va


def run_ablation(texts: np.ndarray, y: np.ndarray, emb_mini: np.ndarray, emb_mpnet: np.ndarray) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    steps = [
        "1. Baseline 2 Exact: TF-IDF(1000,eng) + MiniLM + SVC(C=1)",
        "2. + Domain TF-IDF (keep stop-words, 1-2 grams, sublinear)",
        "3. + Char n-grams (char_wb 3-5)",
        "4. + L2-Normalized Hybrid Fusion (LinearSVC C=1.0)",
        "5. + SMOTE-Tomek (k=3, Full) [MiniLM, LinearSVC C=1.5]",
        "6. + ModSMOTE-Tomek + Weight(1.2:1) + C=2.5 [MiniLM]",
        "7. + Upgraded SBERT (all-mpnet-base-v2) + FullSMOTE [C=1.0]",
        "8. + Upgraded SBERT (all-mpnet-base-v2) + ModSMOTE [C=1.0]",
    ]
    res = {s: [] for s in steps}

    for fold_idx, (tr, va) in enumerate(skf.split(texts, y)):
        y_tr, y_va = y[tr], y[va]

        v1 = TfidfVectorizer(stop_words="english", max_features=1000)
        X1_tr = np.hstack([v1.fit_transform(texts[tr]).toarray(), emb_mini[tr]])
        X1_va = np.hstack([v1.transform(texts[va]).toarray(), emb_mini[va]])
        res[steps[0]].append(_eval_metrics(y_va, SVC(kernel="linear", random_state=RANDOM_STATE).fit(X1_tr, y_tr).predict(X1_va)))

        v2 = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000, stop_words=None)
        Xw_tr = v2.fit_transform(texts[tr]).toarray().astype(np.float32)
        Xw_va = v2.transform(texts[va]).toarray().astype(np.float32)
        res[steps[1]].append(_eval_metrics(y_va, SVC(kernel="linear", random_state=RANDOM_STATE).fit(np.hstack([Xw_tr, emb_mini[tr].astype(np.float32)]), y_tr).predict(np.hstack([Xw_va, emb_mini[va].astype(np.float32)]))))

        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=3000)
        Xc_tr = vc.fit_transform(texts[tr]).toarray().astype(np.float32)
        Xc_va = vc.transform(texts[va]).toarray().astype(np.float32)
        res[steps[2]].append(_eval_metrics(y_va, SVC(kernel="linear", random_state=RANDOM_STATE).fit(np.hstack([Xw_tr, 0.7 * Xc_tr, emb_mini[tr].astype(np.float32)]), y_tr).predict(np.hstack([Xw_va, 0.7 * Xc_va, emb_mini[va].astype(np.float32)]))))

        Xtf_tr = normalize(np.hstack([Xw_tr, 0.7 * Xc_tr])).astype(np.float32)
        Xtf_va = normalize(np.hstack([Xw_va, 0.7 * Xc_va])).astype(np.float32)
        X4_tr = normalize(np.hstack([Xtf_tr, normalize(emb_mini[tr].astype(np.float32))]))
        X4_va = normalize(np.hstack([Xtf_va, normalize(emb_mini[va].astype(np.float32))]))
        res[steps[3]].append(_eval_metrics(y_va, LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(X4_tr, y_tr).predict(X4_va)))

        smt_full = SMOTETomek(smote=SMOTE(k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx)
        X5_res, y5_res = smt_full.fit_resample(X4_tr, y_tr)
        res[steps[4]].append(_eval_metrics(y_va, LinearSVC(C=1.5, random_state=RANDOM_STATE).fit(X5_res, y5_res).predict(X4_va)))

        X6_tr = normalize(np.hstack([1.2 * Xtf_tr, normalize(emb_mini[tr].astype(np.float32))]))
        X6_va = normalize(np.hstack([1.2 * Xtf_va, normalize(emb_mini[va].astype(np.float32))]))
        strat = make_moderated_strategy(y_tr, 60, 0.45)
        smt_mod = SMOTETomek(smote=SMOTE(sampling_strategy=strat, k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx)
        X6_res, y6_res = smt_mod.fit_resample(X6_tr, y_tr)
        res[steps[5]].append(_eval_metrics(y_va, LinearSVC(C=2.5, random_state=RANDOM_STATE).fit(X6_res, y6_res).predict(X6_va)))

        Xp_tr = normalize(np.hstack([Xtf_tr, normalize(emb_mpnet[tr].astype(np.float32))]))
        Xp_va = normalize(np.hstack([Xtf_va, normalize(emb_mpnet[va].astype(np.float32))]))
        Xp_full, yp_full = smt_full.fit_resample(Xp_tr, y_tr)
        res[steps[6]].append(_eval_metrics(y_va, LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(Xp_full, yp_full).predict(Xp_va)))

        Xp_mod, yp_mod = smt_mod.fit_resample(Xp_tr, y_tr)
        res[steps[7]].append(_eval_metrics(y_va, LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(Xp_mod, yp_mod).predict(Xp_va)))

    rows = [
        {
            "step": s,
            "acc_mean": round(float(np.mean([m["acc"] for m in res[s]])), 2),
            "acc_std": round(float(np.std([m["acc"] for m in res[s]])), 2),
            "w_f1_mean": round(float(np.mean([m["w_f1"] for m in res[s]])), 2),
            "m_f1_mean": round(float(np.mean([m["m_f1"] for m in res[s]])), 2),
            "bal_acc_mean": round(float(np.mean([m["bal_acc"] for m in res[s]])), 2),
            "mcc_mean": round(float(np.mean([m["mcc"] for m in res[s]])), 4),
            "mcc_std": round(float(np.std([m["mcc"] for m in res[s]])), 4),
        }
        for s in steps
    ]
    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "ablation_study.csv", index=False)
    print(df_out.to_string(index=False))
    return df_out


def run_nested_cv(texts: np.ndarray, y: np.ndarray, emb_mini: np.ndarray, emb_mpnet: np.ndarray) -> pd.DataFrame:
    """Strict 10-outer x 5-inner Nested CV selecting (w_tfidf, C) strictly on inner folds."""
    outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    candidates = [(w, c) for w in [0.9, 1.0, 1.2] for c in [0.8, 1.0, 1.5, 2.5]]
    rows = []

    for name, emb in [("Enhanced MiniLM (Nested CV)", emb_mini), ("Enhanced MPNet (Nested CV)", emb_mpnet)]:
        outer_metrics, chosen_params = [], []
        for fold_idx, (tr, va) in enumerate(outer_cv.split(texts, y)):
            inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + fold_idx)
            inner_cache: dict[float, list] = {w: [] for w in [0.9, 1.0, 1.2]}
            for in_idx, (itr, iva) in enumerate(inner_cv.split(texts[tr], y[tr])):
                tr_sub, va_sub = tr[itr], tr[iva]
                Xtf_itr, Xtf_iva = _dual_tfidf_split(texts[tr_sub], texts[va_sub])
                sb_itr = normalize(emb[tr_sub].astype(np.float32))
                sb_iva = normalize(emb[va_sub].astype(np.float32))
                strat_in = make_moderated_strategy(y[tr_sub], 50, 0.45)
                _, cnt_in = np.unique(y[tr_sub], return_counts=True)
                k_in = max(1, min(3, int(cnt_in.min()) - 1))
                for w in [0.9, 1.0, 1.2]:
                    Xi_tr = normalize(np.hstack([w * Xtf_itr, sb_itr]))
                    Xi_va = normalize(np.hstack([w * Xtf_iva, sb_iva]))
                    Xi_res, yi_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat_in, k_neighbors=k_in, random_state=100 + in_idx), random_state=100 + in_idx).fit_resample(Xi_tr, y[tr_sub])
                    inner_cache[w].append((Xi_res, yi_res, Xi_va, y[va_sub]))

            best_score, best_cfg = -1.0, (1.0, 1.0)
            for w, c_val in candidates:
                mean_in = float(np.mean([matthews_corrcoef(yi_va, LinearSVC(C=c_val, random_state=RANDOM_STATE).fit(Xi_res, yi_res).predict(Xi_va)) for Xi_res, yi_res, Xi_va, yi_va in inner_cache[w]]))
                if mean_in > best_score:
                    best_score, best_cfg = mean_in, (w, c_val)
            chosen_params.append(best_cfg)

            w_best, c_best = best_cfg
            Xtf_tr, Xtf_va = _dual_tfidf_split(texts[tr], texts[va])
            Xo_tr = normalize(np.hstack([w_best * Xtf_tr, normalize(emb[tr].astype(np.float32))]))
            Xo_va = normalize(np.hstack([w_best * Xtf_va, normalize(emb[va].astype(np.float32))]))
            strat_out = make_moderated_strategy(y[tr], 60, 0.45)
            Xo_res, yo_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat_out, k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx).fit_resample(Xo_tr, y[tr])
            outer_metrics.append(_eval_metrics(y[va], LinearSVC(C=c_best, random_state=RANDOM_STATE).fit(Xo_res, yo_res).predict(Xo_va)))

        rows.append(
            {
                "track": name,
                "acc_mean": round(float(np.mean([m["acc"] for m in outer_metrics])), 2),
                "acc_std": round(float(np.std([m["acc"] for m in outer_metrics])), 2),
                "w_f1_mean": round(float(np.mean([m["w_f1"] for m in outer_metrics])), 2),
                "m_f1_mean": round(float(np.mean([m["m_f1"] for m in outer_metrics])), 2),
                "bal_acc_mean": round(float(np.mean([m["bal_acc"] for m in outer_metrics])), 2),
                "mcc_mean": round(float(np.mean([m["mcc"] for m in outer_metrics])), 4),
                "mcc_std": round(float(np.std([m["mcc"] for m in outer_metrics])), 4),
                "selected_configs": str(chosen_params),
            }
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "nested_cv_results.csv", index=False)
    print(df_out.to_string(index=False))
    return df_out


def run_cost_benchmark(texts: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    tr, va = next(skf.split(texts, y))
    rows = []
    for sbert_name in ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]:
        t0 = time.perf_counter()
        sbert = load_sbert(sbert_name)
        t_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        emb_tr = sbert.encode(texts[tr].tolist(), show_progress_bar=False, convert_to_numpy=True)
        t_sb_tr = time.perf_counter() - t0
        t0 = time.perf_counter()
        emb_va = sbert.encode(texts[va].tolist(), show_progress_bar=False, convert_to_numpy=True)
        t_sb_va = time.perf_counter() - t0

        t0 = time.perf_counter()
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=3000)
        Xtf_tr = normalize(np.hstack([vw.fit_transform(texts[tr]).toarray(), 0.7 * vc.fit_transform(texts[tr]).toarray()])).astype(np.float32)
        t_tf_tr = time.perf_counter() - t0
        t0 = time.perf_counter()
        Xtf_va = normalize(np.hstack([vw.transform(texts[va]).toarray(), 0.7 * vc.transform(texts[va]).toarray()])).astype(np.float32)
        t_tf_va = time.perf_counter() - t0

        X_tr = normalize(np.hstack([Xtf_tr, normalize(emb_tr.astype(np.float32))]))
        X_va = normalize(np.hstack([Xtf_va, normalize(emb_va.astype(np.float32))]))
        t0 = time.perf_counter()
        strat = make_moderated_strategy(y[tr], 60, 0.45)
        X_res, y_res = SMOTETomek(smote=SMOTE(sampling_strategy=strat, k_neighbors=3, random_state=RANDOM_STATE), random_state=RANDOM_STATE).fit_resample(X_tr, y[tr])
        t_smt = time.perf_counter() - t0
        t0 = time.perf_counter()
        clf = LinearSVC(C=1.5, random_state=RANDOM_STATE).fit(X_res, y_res)
        t_clf_tr = time.perf_counter() - t0
        t0 = time.perf_counter()
        _ = clf.predict(X_va)
        t_clf_va = time.perf_counter() - t0

        param_bytes = sum(p.numel() * p.element_size() for p in sbert.parameters())
        rows.append(
            {
                "backbone": sbert_name,
                "sbert_param_mb": round(param_bytes / (1024**2), 1),
                "sbert_load_s": round(t_load, 2),
                "tfidf_train_s": round(t_tf_tr, 3),
                "tfidf_infer_s": round(t_tf_va, 4),
                "sbert_train_s": round(t_sb_tr, 2),
                "sbert_infer_s": round(t_sb_va, 3),
                "modsmote_s": round(t_smt, 2),
                "linearsvc_train_s": round(t_clf_tr, 3),
                "linearsvc_infer_s": round(t_clf_va, 4),
                "total_train_s": round(t_tf_tr + t_sb_tr + t_smt + t_clf_tr, 2),
                "total_infer_s": round(t_tf_va + t_sb_va + t_clf_va, 3),
            }
        )
    df_cost = pd.DataFrame(rows)
    df_cost.to_csv(RESULTS_DIR / "computational_cost.csv", index=False)
    print(df_cost.to_string(index=False))
    return df_cost


def run_error_and_interpretability(texts: np.ndarray, y: np.ndarray, class_names: list[str], emb_mpnet: np.ndarray) -> None:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    oof_pred = np.zeros_like(y)
    for fold_idx, (tr, va) in enumerate(skf.split(texts, y)):
        Xtf_tr, Xtf_va = _dual_tfidf_split(texts[tr], texts[va])
        X_tr = normalize(np.hstack([Xtf_tr, normalize(emb_mpnet[tr].astype(np.float32))]))
        X_va = normalize(np.hstack([Xtf_va, normalize(emb_mpnet[va].astype(np.float32))]))
        X_res, y_res = SMOTETomek(smote=SMOTE(k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx).fit_resample(X_tr, y[tr])
        oof_pred[va] = LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(X_res, y_res).predict(X_va)

    counts = pd.Series(y).value_counts()
    ordered_idx = sorted(range(len(class_names)), key=lambda i: counts[i], reverse=True)
    ordered_names = [class_names[i] for i in ordered_idx]
    cm = confusion_matrix(y, oof_pred, labels=ordered_idx)
    pd.DataFrame(cm, index=ordered_names, columns=ordered_names).to_csv(RESULTS_DIR / "confusion_matrix_mpnet.csv")

    err_pairs = [(int(cm[i, j]), ordered_names[i], ordered_names[j]) for i in range(len(ordered_names)) for j in range(len(ordered_names)) if i != j and cm[i, j] > 0]
    err_pairs.sort(reverse=True)
    pd.DataFrame(err_pairs[:15], columns=["count", "true_class", "pred_class"]).to_csv(RESULTS_DIR / "top_error_pairs.csv", index=False)

    vw_all = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000)
    vc_all = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=3000)
    Xtf_all = normalize(np.hstack([vw_all.fit_transform(texts).toarray(), 0.7 * vc_all.fit_transform(texts).toarray()])).astype(np.float32)
    X_all = normalize(np.hstack([Xtf_all, normalize(emb_mpnet.astype(np.float32))]))
    X_res_all, y_res_all = SMOTETomek(smote=SMOTE(k_neighbors=3, random_state=RANDOM_STATE), random_state=RANDOM_STATE).fit_resample(X_all, y)
    clf_all = LinearSVC(C=1.0, random_state=RANDOM_STATE).fit(X_res_all, y_res_all)

    word_feats = np.array(vw_all.get_feature_names_out())
    n_word = len(word_feats)
    interp_rows = []
    for cls_idx in ordered_idx:
        w_coef = clf_all.coef_[cls_idx, :n_word]
        top_idx = np.argsort(w_coef)[-8:][::-1]
        interp_rows.append({"class": class_names[cls_idx], "top_word_ngrams": ", ".join(f"{word_feats[k]} ({w_coef[k]:.2f})" for k in top_idx)})
    pd.DataFrame(interp_rows).to_csv(RESULTS_DIR / "top_features_per_class.csv", index=False)


def run_classwise_comparison(texts: np.ndarray, y: np.ndarray, class_names: list[str], emb_mini: np.ndarray, emb_mpnet: np.ndarray) -> pd.DataFrame:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    oof = {k: np.zeros_like(y) for k in ["B1_LR_SMOTE", "B2_SVML_Base", "Enh_MiniLM_FullSMOTE", "Enh_MPNet_FullSMOTE"]}

    for fold_idx, (tr, va) in enumerate(skf.split(texts, y)):
        v1 = TfidfVectorizer()
        X1_res, y1_res = SMOTETomek(random_state=RANDOM_STATE + fold_idx).fit_resample(v1.fit_transform(texts[tr]), y[tr])
        oof["B1_LR_SMOTE"][va] = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X1_res, y1_res).predict(v1.transform(texts[va]))

        v2 = TfidfVectorizer(stop_words="english", max_features=1000)
        oof["B2_SVML_Base"][va] = SVC(kernel="linear", random_state=RANDOM_STATE).fit(np.hstack([v2.fit_transform(texts[tr]).toarray(), emb_mini[tr]]), y[tr]).predict(np.hstack([v2.transform(texts[va]).toarray(), emb_mini[va]]))

        Xtr_tf, Xva_tf = _dual_tfidf_split(texts[tr], texts[va])
        for key, emb, c_val in [("Enh_MiniLM_FullSMOTE", emb_mini, 1.5), ("Enh_MPNet_FullSMOTE", emb_mpnet, 1.0)]:
            X_tr_h = normalize(np.hstack([Xtr_tf, normalize(emb[tr].astype(np.float32))]))
            X_va_h = normalize(np.hstack([Xva_tf, normalize(emb[va].astype(np.float32))]))
            X_res, y_res = SMOTETomek(smote=SMOTE(k_neighbors=3, random_state=RANDOM_STATE + fold_idx), random_state=RANDOM_STATE + fold_idx).fit_resample(X_tr_h, y[tr])
            oof[key][va] = LinearSVC(C=c_val, random_state=RANDOM_STATE).fit(X_res, y_res).predict(X_va_h)

    reports = {k: classification_report(y, preds, target_names=class_names, output_dict=True, zero_division=0) for k, preds in oof.items()}
    ordered = sorted(class_names, key=lambda c: reports["B2_SVML_Base"][c]["support"], reverse=True)
    rows = [
        {
            "class": c,
            "support": int(reports["B2_SVML_Base"][c]["support"]),
            "B1_LR_SMOTE_F1": round(reports["B1_LR_SMOTE"][c]["f1-score"], 4),
            "B2_SVML_Base_F1": round(reports["B2_SVML_Base"][c]["f1-score"], 4),
            "Enh_MiniLM_F1": round(reports["Enh_MiniLM_FullSMOTE"][c]["f1-score"], 4),
            "Enh_MPNet_F1": round(reports["Enh_MPNet_FullSMOTE"][c]["f1-score"], 4),
        }
        for c in ordered
    ]
    df_out = pd.DataFrame(rows)
    df_out.to_csv(RESULTS_DIR / "classwise_comparison.csv", index=False)
    return df_out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "ablation", "nested", "cost", "error", "classwise"], default="all")
    args = parser.parse_args()

    ds = load_dataset("PROMISE_exp")
    texts, y, class_names = ds["texts"], ds["y"], ds["classes"]

    if args.only == "cost":
        run_cost_benchmark(texts, y)
        return

    emb_mini = load_sbert("all-MiniLM-L6-v2").encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)
    emb_mpnet = load_sbert("all-mpnet-base-v2").encode(texts.tolist(), show_progress_bar=False, convert_to_numpy=True)

    if args.only in ("all", "ablation"):
        run_ablation(texts, y, emb_mini, emb_mpnet)
    if args.only in ("all", "nested"):
        run_nested_cv(texts, y, emb_mini, emb_mpnet)
    if args.only == "all":
        run_cost_benchmark(texts, y)
    if args.only in ("all", "error"):
        run_error_and_interpretability(texts, y, class_names, emb_mpnet)
    if args.only in ("all", "classwise"):
        run_classwise_comparison(texts, y, class_names, emb_mini, emb_mpnet)


if __name__ == "__main__":
    main()
