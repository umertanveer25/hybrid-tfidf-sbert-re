"""Verify Holm-Bonferroni step-down monotonicity, McNemar exact test, and effect sizes."""

import numpy as np

from hybrid_re import cliffs_delta, holm_bonferroni, mcnemar_test, paired_cohens_d


def test_holm_bonferroni_monotonicity_and_bounds():
    raw = [0.001, 0.04, 0.02, 0.5]
    adj = holm_bonferroni(raw)
    assert len(adj) == 4
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert abs(adj[0] - 0.004) < 1e-12  # smallest p * 4
    assert abs(adj[2] - 0.06) < 1e-12   # 2nd smallest p * 3
    assert abs(adj[1] - 0.08) < 1e-12   # 3rd smallest p * 2


def test_mcnemar_exact_and_effect_sizes():
    y_true = np.array([1] * 20)
    pred_a = np.array([1] * 18 + [0, 0])
    pred_b = np.array([1] * 10 + [0] * 10)
    mc = mcnemar_test(y_true, pred_a, pred_b)
    assert mc["n10_wins"] == 8
    assert mc["n01_losses"] == 0
    assert mc["p_mcnemar_exact"] < 0.01

    a = np.array([85.0, 84.0, 86.0, 85.5, 84.5])
    b = np.array([80.0, 79.5, 81.0, 80.5, 80.0])
    assert paired_cohens_d(a, b) > 5.0
    assert cliffs_delta(a, b) == 1.0
