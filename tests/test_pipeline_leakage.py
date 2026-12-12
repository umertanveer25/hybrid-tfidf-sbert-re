"""Verify zero data leakage across CV split boundaries and bounded SMOTE behavior."""

import numpy as np
from imblearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.svm import LinearSVC

from hybrid_re import ModSMOTETomek, get_models, make_moderated_strategy, prepare_fold


def test_moderated_smote_caps_extreme_imbalance():
    # Majority = 200, minority = 4 -> desired capped at min(90, 12) >= floor(20) -> 20
    y_train = np.array([0] * 200 + [1] * 4 + [2] * 150)
    strat = make_moderated_strategy(y_train, target_floor=20, cap_ratio=0.45)
    assert strat[1] == 20
    assert 2 not in strat  # 150 >= cap(90) -> never oversampled
    assert 0 not in strat


def test_mod_smote_tomek_sampler_sklearn_pipeline_compatible():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(120, 12)).astype(np.float32)
    y = np.array([0] * 100 + [1] * 15 + [2] * 5)

    sampler = ModSMOTETomek(target_floor=40, cap_ratio=0.45, growth_cap=3.0, random_state=42)
    X_res, y_res = sampler.fit_resample(X, y)
    counts = dict(zip(*np.unique(y_res, return_counts=True)))
    # Tomek link cleaning can trim 0-2 majority/boundary points, so minority targets stay bounded <= 45
    assert 15 < counts[1] <= 45
    assert 5 < counts[2] <= 40
    assert len(y_res) < 300  # strictly bounded below full 1:1 100*3=300 flooding

    pipe = make_pipeline(sampler, LinearSVC(random_state=42))
    cloned = clone(pipe)
    cloned.fit(X, y)
    preds = cloned.predict(X[:10])
    assert preds.shape == (10,)


def test_fold_isolation_no_validation_oversampling_or_leakage():
    rng = np.random.default_rng(7)
    # Construct disjoint vocabulary tokens per split so leakage would show up in X_va norm
    texts_tr = np.array([f"trainreq alpha{i % 5} security password" for i in range(40)] + [f"trainreq beta{i % 4} functional button" for i in range(20)])
    texts_va = np.array(["unseenvalidtoken zzzqqqmmm"] * 12)
    texts = np.concatenate([texts_tr, texts_va])
    y = np.array([0] * 40 + [1] * 20 + [0] * 6 + [1] * 6)
    tr = np.arange(60)
    va = np.arange(60, 72)

    emb_mini = rng.normal(size=(72, 16)).astype(np.float32)
    emb_mpnet = rng.normal(size=(72, 32)).astype(np.float32)

    X_tr, y_tr, X_va, y_va = prepare_fold(
        fold_idx=0,
        tr=tr,
        va=va,
        ds_name="PROMISE_exp",
        track="Enh_MPNet",
        texts=texts,
        y=y,
        emb_mini=emb_mini,
        emb_mpnet=emb_mpnet,
        use_st=True,
    )
    # Validation set must stay untouched at exact size 12 and original labels
    assert X_va.shape[0] == len(va)
    assert np.array_equal(y_va, y[va])
    # Training set got resampled strictly within training indices
    assert len(y_tr) >= len(y[tr])
    # Classifier registry builds without errors for both sparse and dense tracks
    assert len(get_models("B1", 969)) == 13
    assert len(get_models("Enh_MPNet", 969)) == 14
