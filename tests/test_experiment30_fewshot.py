import numpy as np
import pandas as pd

from phase_03_evaluation.experiment30_fewshot import fit_adam_logistic, select_fewshot_rows
from phase_03_evaluation.experiment30_32_utils import make_group_folds


def test_outer_folds_are_scan_disjoint_and_cover_all_rows():
    row_groups = pd.DataFrame({
        "row_index": np.arange(12),
        "LNDbID": np.repeat([10, 11, 12, 13, 14, 15], 2),
    })
    folds = make_group_folds(row_groups, n_splits=3)
    tests = np.concatenate([split["test"] for split in folds])
    assert sorted(tests.tolist()) == list(range(12))
    for split in folds:
        train_scans = set(row_groups.loc[split["train"], "LNDbID"])
        test_scans = set(row_groups.loc[split["test"], "LNDbID"])
        assert train_scans.isdisjoint(test_scans)


def test_fewshot_sampler_is_deterministic_balanced_and_training_only():
    train_rows = np.arange(12, dtype=np.int64)
    labels = {int(row): int(row % 2) for row in train_rows}
    groups = {int(row): f"scan-{int(row) // 2}" for row in train_rows}
    first, audit1 = select_fewshot_rows(train_rows[:8], labels, groups, budget=2, seed=31)
    second, audit2 = select_fewshot_rows(train_rows[:8], labels, groups, budget=2, seed=31)
    assert np.array_equal(first, second)
    assert set(first).issubset(set(train_rows[:8]))
    assert audit1 == audit2
    assert audit1["actual_positive_examples"] == 2
    assert audit1["actual_negative_examples"] == 2
    assert audit1["actual_labeled_candidates"] == 4


def test_adam_logistic_finetuning_returns_finite_scores():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(20, 6))
    y = np.array([0, 1] * 10, dtype=np.int64)
    x[y == 1, 0] += 1.0
    w0 = np.zeros(x.shape[1])
    weights, bias = fit_adam_logistic(x, y, w0, 0.0, seed=4, steps=20, learning_rate=0.01)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(x @ weights + bias, -40, 40)))
    assert np.isfinite(weights).all()
    assert np.isfinite(probabilities).all()
