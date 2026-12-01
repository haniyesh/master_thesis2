import numpy as np

from phase_03_evaluation.experiment29_frozen_feature_heads import (
    fit_linear_svm_head,
    scan_aware_negative_subset,
)


def test_scan_aware_negative_subset_is_deterministic_and_label_safe():
    rows = np.arange(12, dtype=np.int64)
    labels = {int(row): int(row in {0, 4, 8}) for row in rows}
    groups = {int(row): f"scan-{int(row) // 4}" for row in rows}

    first, audit = scan_aware_negative_subset(rows, labels, groups, max_negatives=6, seed=29)
    second, _ = scan_aware_negative_subset(rows, labels, groups, max_negatives=6, seed=29)

    assert np.array_equal(first, second)
    assert len(first) == 6
    assert len(np.unique(first)) == 6
    assert all(labels[int(row)] == 0 for row in first)
    assert audit["training_negative_rows_selected"] == 6
    assert audit["scan_count_with_selected_negatives"] == 3


def test_scan_aware_subset_uses_all_negatives_when_under_cap():
    rows = np.arange(5, dtype=np.int64)
    labels = {0: 1, 1: 0, 2: 0, 3: 1, 4: 0}
    groups = {0: "a", 1: "a", 2: "a", 3: "b", 4: "b"}
    selected, audit = scan_aware_negative_subset(rows, labels, groups, max_negatives=10, seed=3)
    assert selected.tolist() == [1, 2, 4]
    assert audit["training_negative_rows_available"] == 3
    assert audit["training_negative_rows_selected"] == 3


def test_linear_svm_head_returns_finite_decision_scores():
    rng = np.random.default_rng(29)
    y = np.tile(np.array([0, 1], dtype=np.int64), 40)
    x = rng.normal(size=(len(y), 8)).astype(np.float32)
    x[y == 1, 0] += 1.5
    head, status = fit_linear_svm_head(x, y, seed=29)
    scores = head.decision_function(x)
    assert np.isfinite(scores).all()
    assert status["max_iter"] == 20000
    assert status["tol"] == 1e-3
