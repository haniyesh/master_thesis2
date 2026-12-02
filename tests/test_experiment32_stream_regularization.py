import numpy as np

from phase_03_evaluation.experiment32_stream_regularization import (
    adaptive_lambda_shares,
    choose_alpha,
    paired_bootstrap_differences,
)


def test_adaptive_lambda_shares_track_source_stream_instability():
    in_share, out_share = adaptive_lambda_shares(3.0, 1.0)
    assert np.isclose(in_share, 0.75)
    assert np.isclose(out_share, 0.25)
    assert adaptive_lambda_shares(0.0, 0.0) == (0.5, 0.5)


def test_perturbation_scale_uses_source_validation_constraints():
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    base = np.array([0.1, 0.2, 0.8, 0.9])
    candidates = {
        0.01: [base.copy(), base.copy()],
        0.02: [np.array([0.1, 0.22, 0.8, 0.88])],
        0.05: [np.array([0.8, 0.2, 0.2, 0.8])],
    }
    selected, details = choose_alpha(y, base, candidates, max_auc_drop=0.01, max_flip_rate=0.02)
    assert selected == 0.02
    assert details["selected_by_source_validation_only"] is True


def test_paired_bootstrap_reports_method_a_minus_b_and_valid_counts():
    labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    strong = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
    weak = np.array([0.8, 0.2, 0.7, 0.3, 0.6, 0.4])
    result = paired_bootstrap_differences(
        labels, groups, {"strong": strong, "weak": weak},
        pairs=(("strong", "weak"),), repetitions=40, seed=32)
    difference = result["strong_minus_weak"]
    assert difference["point_difference"] > 0
    assert difference["valid_replicates"] == 40
    assert difference["replicates_requested"] == 40
