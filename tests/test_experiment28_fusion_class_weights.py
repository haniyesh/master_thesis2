import numpy as np

from phase_03_evaluation.experiment28_fusion_class_weights import (
    normalized_sample_weights,
    score_distribution,
    threshold_for_specificity,
)


def test_explicit_weight_ratios_are_normalized_without_changing_ratio():
    labels = np.array([1, 1, 0, 0, 0, 0], dtype=np.int64)
    for setting, expected_ratio in (("ratio_2", 2.0), ("ratio_5", 5.0), ("ratio_100", 100.0)):
        weights = normalized_sample_weights(labels, setting)
        assert np.isclose(weights.mean(), 1.0)
        assert np.isclose(weights[labels == 1].mean() / weights[labels == 0].mean(), expected_ratio)


def test_balanced_and_unweighted_weights_have_unit_mean():
    labels = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    unweighted = normalized_sample_weights(labels, "unweighted")
    balanced = normalized_sample_weights(labels, "balanced")
    assert np.allclose(unweighted, 1.0)
    assert np.isclose(balanced.mean(), 1.0)
    assert np.isclose(balanced[labels == 1].mean() / balanced[labels == 0].mean(), 4.0)


def test_source_threshold_and_score_distribution_are_finite():
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    threshold, achieved = threshold_for_specificity(y, scores, 0.95)
    assert achieved >= 0.95
    assert np.isfinite(threshold)
    distribution = score_distribution(y, scores)
    assert distribution["positive"]["n"] == 3
    assert distribution["negative"]["n"] == 3
    assert distribution["positive"]["median"] > distribution["negative"]["median"]
