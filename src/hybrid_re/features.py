"""Strict inside-fold feature engineering and moderated SMOTE-Tomek resampling."""

from __future__ import annotations

import numbers

import numpy as np
from imblearn.base import BaseSampler
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils._param_validation import Interval

from .datasets import RANDOM_STATE


def make_moderated_strategy(
    y_train: np.ndarray,
    target_floor: int = 60,
    cap_ratio: float = 0.45,
    growth_cap: float = 3.0,
) -> dict[int, int]:
    """Compute bounded per-class oversampling targets (prevents extreme minority synthetic flooding)."""
    classes, counts = np.unique(y_train, return_counts=True)
    max_count = int(counts.max())
    cap = max(target_floor, int(round(max_count * cap_ratio)))
    strategy: dict[int, int] = {}
    for cls, cnt in zip(classes, counts):
        if cnt < max_count:
            desired = min(max_count, max(target_floor, min(cap, int(round(cnt * growth_cap)))))
            if desired > cnt:
                strategy[int(cls)] = int(desired)
    return strategy


class ModSMOTETomek(BaseSampler):
    """Moderated SMOTE-Tomek sampler compatible with imblearn and scikit-learn pipelines."""

    _sampling_type = "over-sampling"
    _parameter_constraints = {
        "sampling_strategy": SMOTETomek._parameter_constraints["sampling_strategy"],
        "target_floor": [Interval(numbers.Integral, 1, None, closed="left")],
        "cap_ratio": [Interval(numbers.Real, 0.0, 1.0, closed="right")],
        "growth_cap": [Interval(numbers.Real, 1.0, None, closed="left")],
        "k_safe": [Interval(numbers.Integral, 1, None, closed="left")],
        "k_std": [Interval(numbers.Integral, 1, None, closed="left")],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        sampling_strategy: str | dict | callable = "auto",
        target_floor: int = 60,
        cap_ratio: float = 0.45,
        growth_cap: float = 3.0,
        k_safe: int = 3,
        k_std: int = 5,
        random_state: int | None = RANDOM_STATE,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.target_floor = target_floor
        self.cap_ratio = cap_ratio
        self.growth_cap = growth_cap
        self.k_safe = k_safe
        self.k_std = k_std
        self.random_state = random_state

    def _fit_resample(self, X: object, y: np.ndarray) -> tuple[object, np.ndarray]:
        _, counts = np.unique(y, return_counts=True)
        strat = make_moderated_strategy(
            y,
            target_floor=self.target_floor,
            cap_ratio=self.cap_ratio,
            growth_cap=self.growth_cap,
        )
        if strat:
            k_n = max(1, min(self.k_safe, int(counts.min()) - 1))
            smt = SMOTETomek(
                smote=SMOTE(sampling_strategy=strat, k_neighbors=k_n, random_state=self.random_state),
                random_state=self.random_state,
            )
        else:
            k_n = max(1, min(self.k_std, int(counts.min()) - 1))
            smt = SMOTETomek(
                smote=SMOTE(
                    sampling_strategy=self.sampling_strategy,
                    k_neighbors=k_n,
                    random_state=self.random_state,
                ),
                random_state=self.random_state,
            )
        return smt.fit_resample(X, y)


def prepare_fold(
    fold_idx: int,
    tr: np.ndarray,
    va: np.ndarray,
    ds_name: str,
    track: str,
    texts: np.ndarray,
    y: np.ndarray,
    emb_mini: np.ndarray | None,
    emb_mpnet: np.ndarray | None,
    use_st: bool,
    full_st_override: bool = False,
) -> tuple[object, np.ndarray, object, np.ndarray]:
    """Fit vectorizers, block-wise L2 fusion, and SMOTE-Tomek strictly on training indices ``tr``."""
    y_tr, y_va = y[tr], y[va]
    _, cnts = np.unique(y_tr, return_counts=True)
    k_safe = max(1, min(3, int(cnts.min()) - 1))
    k_std = max(1, min(5, int(cnts.min()) - 1))

    if track == "B1":
        v = TfidfVectorizer()
        X_tr = v.fit_transform(texts[tr])
        X_va = v.transform(texts[va])
        if use_st:
            if ds_name == "FNFC" and not full_st_override:
                smt = ModSMOTETomek(
                    target_floor=80,
                    cap_ratio=0.15,
                    random_state=RANDOM_STATE + fold_idx,
                )
            else:
                smt = SMOTETomek(
                    smote=SMOTE(k_neighbors=k_std, random_state=RANDOM_STATE + fold_idx),
                    random_state=RANDOM_STATE + fold_idx,
                )
            X_tr, y_tr = smt.fit_resample(X_tr, y_tr)
        if hasattr(X_tr, "sort_indices"):
            X_tr.sort_indices()
        if hasattr(X_va, "sort_indices"):
            X_va.sort_indices()
        return X_tr, y_tr, X_va, y_va

    if track == "B2":
        if emb_mini is None:
            raise ValueError("emb_mini is required for B2.")
        v = TfidfVectorizer(stop_words="english", max_features=1000)
        X_tr = np.hstack([v.fit_transform(texts[tr]).toarray().astype(np.float32), emb_mini[tr].astype(np.float32)])
        X_va = np.hstack([v.transform(texts[va]).toarray().astype(np.float32), emb_mini[va].astype(np.float32)])
        if use_st:
            if ds_name == "FNFC" and not full_st_override:
                smt = ModSMOTETomek(
                    target_floor=80,
                    cap_ratio=0.15,
                    random_state=RANDOM_STATE + fold_idx,
                )
            else:
                smt = SMOTETomek(
                    smote=SMOTE(k_neighbors=k_std, random_state=RANDOM_STATE + fold_idx),
                    random_state=RANDOM_STATE + fold_idx,
                )
            X_tr, y_tr = smt.fit_resample(X_tr, y_tr)
        return X_tr, y_tr, X_va, y_va

    if track not in ("Enh_MiniLM", "Enh_MPNet"):
        raise ValueError(f"Unknown track: {track!r}")
    emb = emb_mini if track == "Enh_MiniLM" else emb_mpnet
    if emb is None:
        raise ValueError(f"Missing SBERT embeddings for track {track!r}.")

    # Dual lexical (Word 1-2g, stop_words retained) + morphological (char_wb 3-5g) TF-IDF
    vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=3000, stop_words=None)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=3000)
    Xtf_tr = normalize(np.hstack([vw.fit_transform(texts[tr]).toarray(), 0.7 * vc.fit_transform(texts[tr]).toarray()])).astype(np.float32)
    Xtf_va = normalize(np.hstack([vw.transform(texts[va]).toarray(), 0.7 * vc.transform(texts[va]).toarray()])).astype(np.float32)
    X_tr = normalize(np.hstack([Xtf_tr, normalize(emb[tr].astype(np.float32))]))
    X_va = normalize(np.hstack([Xtf_va, normalize(emb[va].astype(np.float32))]))

    if use_st:
        if full_st_override:
            smt = SMOTETomek(
                smote=SMOTE(k_neighbors=k_safe, random_state=RANDOM_STATE + fold_idx),
                random_state=RANDOM_STATE + fold_idx,
            )
        else:
            cap_r = 0.15 if ds_name == "FNFC" else 0.45
            floor = 80 if ds_name == "FNFC" else 60
            smt = ModSMOTETomek(
                target_floor=floor,
                cap_ratio=cap_r,
                random_state=RANDOM_STATE + fold_idx,
            )
        X_tr, y_tr = smt.fit_resample(X_tr, y_tr)
    return X_tr, y_tr, X_va, y_va
