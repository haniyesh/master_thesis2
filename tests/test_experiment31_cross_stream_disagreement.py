import numpy as np
from sklearn.linear_model import LogisticRegression

from phase_03_evaluation.experiment31_cross_stream_disagreement import (
    bernoulli_js_divergence,
    calibrated_probability,
    error_detection_scores,
    logistic_logit,
    make_diagnostics,
)


def test_bernoulli_js_is_symmetric_nonnegative_and_bounded():
    p = np.array([0.1, 0.3, 0.9])
    q = np.array([0.2, 0.7, 0.8])
    js_pq = bernoulli_js_divergence(p, q)
    js_qp = bernoulli_js_divergence(q, p)
    assert np.all(js_pq >= 0)
    assert np.allclose(js_pq, js_qp)
    assert np.all(js_pq <= np.log(2) + 1e-12)


def test_platt_calibration_and_diagnostics_are_finite():
    source_scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    labels = np.array([0, 0, 0, 1, 1, 1])
    calibrator = LogisticRegression(C=1.0, solver="lbfgs").fit(
        logistic_logit(source_scores).reshape(-1, 1), labels)
    calibrated = calibrated_probability(calibrator, source_scores)
    assert np.all(np.diff(calibrated) > 0)
    diagnostics = make_diagnostics(
        calibrated, calibrated[::-1], calibrated,
        threshold_zi=0.5, threshold_zo=0.5, threshold_fusion=0.5)
    assert np.isfinite(diagnostics.select_dtypes(include=[np.number]).to_numpy()).all()
    assert "max_confidence" in diagnostics
    assert "jensen_shannon_nats" in diagnostics


def test_error_detection_returns_none_when_only_one_outcome_exists():
    result = error_detection_scores(np.array([0, 0]), np.array([0.1, 0.2]))
    assert result["n"] == 2
    assert result["roc_auc"] is None
    assert result["average_precision"] is None
