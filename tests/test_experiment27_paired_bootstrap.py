import numpy as np

from phase_03_evaluation.experiment27_paired_bootstrap import (
    cluster_resample_indices,
    paired_cluster_bootstrap,
)


def test_cluster_bootstrap_resamples_whole_scans_deterministically():
    groups = np.array(["scan-a", "scan-a", "scan-b", "scan-c", "scan-c"])
    first = list(cluster_resample_indices(groups, repetitions=8, seed=27))
    second = list(cluster_resample_indices(groups, repetitions=8, seed=27))
    assert len(first) == 8
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    for indices in first:
        sampled_groups = groups[indices]
        counts = {scan: np.count_nonzero(sampled_groups == scan) for scan in np.unique(groups)}
        for scan in np.unique(groups):
            assert counts[scan] % np.count_nonzero(groups == scan) == 0


def test_paired_bootstrap_uses_same_draws_and_reports_zero_differences():
    y = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    base = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    scores = {
        "original_mgi_cnn": base,
        "fusion": base.copy(),
        "zoom_in": base.copy(),
    }
    result = paired_cluster_bootstrap(y, groups, scores, repetitions=25, seed=3)
    assert result["valid_replicates_common_to_all_methods"] == 25
    for comparison in result["comparisons"].values():
        for metric in comparison["metrics"].values():
            assert metric["point_difference"] == 0.0
            assert metric["ci_95_percentile"] == [0.0, 0.0]
            assert metric["valid_replicates"] == 25
            assert metric["ci_excludes_zero"] is False


def test_paired_bootstrap_difference_direction_is_method_a_minus_b():
    y = np.array([1, 0, 1, 0, 1, 0], dtype=np.int64)
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    strong = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3])
    weak = np.array([0.5, 0.6, 0.7, 0.8, 0.4, 0.3])
    result = paired_cluster_bootstrap(
        y, groups,
        {"original_mgi_cnn": weak, "fusion": strong, "zoom_in": strong},
        repetitions=30,
        seed=27,
    )
    diff = result["comparisons"]["original_mgi_cnn_minus_fusion"]["metrics"]["roc_auc"]["point_difference"]
    assert diff < 0.0
