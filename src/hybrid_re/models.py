"""14-classifier benchmark suite and fold evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .datasets import RANDOM_STATE

ALG_ORDER = [
    "Decision Tree",
    "Random Forest",
    "SVM Linear (C=1.0)",
    "SVM RBF (C=1.0)",
    "Naive Bayes (GaussianNB)",
    "MultinomialNB",
    "Logistic Regression (C=1.0)",
    "Logistic Regression (Tuned)",
    "KNN (k=3)",
    "KNN (k=5)",
    "KNN (k=7)",
    "AdaBoost",
    "LinearSVC (Tuned)",
    "RidgeClassifier (alpha=1.0)",
]

ALG_SHORT = [
    "Decision Tree",
    "Random Forest",
    "SVM Linear (C=1)",
    "SVM RBF (C=1)",
    "GaussianNB",
    "MultinomialNB",
    "LogReg (C=1)",
    "LogReg (Tuned)",
    "KNN (k=3)",
    "KNN (k=5)",
    "KNN (k=7)",
    "AdaBoost",
    "LinearSVC (Tuned)",
    "RidgeClassifier",
]


def normalize_alg_name(alg: str) -> str:
    """Map track-specific Naive Bayes and LinearSVC labels onto shared 14-row keys."""
    if alg in ("Naive Bayes (MNB)", "MultinomialNB (MinMax)"):
        return "MultinomialNB"
    if alg.startswith("LinearSVC"):
        return "LinearSVC (Tuned)"
    return alg


def get_models(track: str, n_samples: int) -> list[tuple[str, object]]:
    """Return the 13 (sparse B1) or 14 (dense B2 / Enh_*) classical ML classifiers."""
    svm_lin = (
        SVC(kernel="linear", random_state=RANDOM_STATE)
        if n_samples <= 2000
        else LinearSVC(C=1.0, random_state=RANDOM_STATE)
    )
    c_tuned = 2.0 if track == "Enh_MiniLM" else 1.5
    models: list[tuple[str, object]] = [
        ("Decision Tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1)),
        ("SVM Linear (C=1.0)", svm_lin),
        ("SVM RBF (C=1.0)", SVC(kernel="rbf", random_state=RANDOM_STATE)),
    ]
    if track == "B1":
        models.append(("Naive Bayes (MNB)", MultinomialNB()))
    else:
        models.append(("Naive Bayes (GaussianNB)", GaussianNB()))
        models.append(("MultinomialNB (MinMax)", make_pipeline(MinMaxScaler(), MultinomialNB())))
    models.extend(
        [
            ("Logistic Regression (C=1.0)", LogisticRegression(max_iter=500, random_state=RANDOM_STATE)),
            ("Logistic Regression (Tuned)", LogisticRegression(C=8.0, max_iter=500, random_state=RANDOM_STATE)),
            ("KNN (k=3)", KNeighborsClassifier(n_neighbors=3)),
            ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5)),
            ("KNN (k=7)", KNeighborsClassifier(n_neighbors=7)),
            ("AdaBoost", AdaBoostClassifier(random_state=RANDOM_STATE)),
            (f"LinearSVC (C={c_tuned})", LinearSVC(C=c_tuned, random_state=RANDOM_STATE)),
            ("RidgeClassifier (alpha=1.0)", RidgeClassifier(alpha=1.0, random_state=RANDOM_STATE)),
        ]
    )
    return models


def evaluate_fold(clf_tpl, X_tr, y_tr, X_va, y_va) -> tuple[float, float, float, float, float]:
    """Fit one classifier clone on a prepared fold and compute 5 standard metrics."""
    clf = clone(clf_tpl)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_va)
    return (
        accuracy_score(y_va, y_pred) * 100.0,
        f1_score(y_va, y_pred, average="weighted", zero_division=0) * 100.0,
        f1_score(y_va, y_pred, average="macro", zero_division=0) * 100.0,
        balanced_accuracy_score(y_va, y_pred) * 100.0,
        matthews_corrcoef(y_va, y_pred),
    )
