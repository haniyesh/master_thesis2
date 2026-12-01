import numpy as np
import pandas as pd

from phase_03_evaluation.experiment26_size_aware_routing import (
    match_positive_candidates,
    route_to_zoom_in,
    size_bin_labels,
    source_size_auc,
    threshold_for_specificity,
)


def test_size_bins_use_requested_boundaries():
    assert size_bin_labels(np.array([4.999, 5.0, 7.999, 8.0, np.nan], dtype=float)).tolist() == [
        "<5 mm", "5-<8 mm", "5-<8 mm", ">=8 mm", ""
    ]


def test_route_only_when_conservative_interval_is_below_five_mm():
    predicted = np.array([3.0, 4.49, 4.5, 5.0, np.nan, -0.1])
    assert route_to_zoom_in(predicted, 0.5).tolist() == [True, True, False, False, False, False]


def test_annotation_matching_is_strict_and_one_to_one():
    candidates = pd.DataFrame([
        {"dataset_row": 1, "seriesuid": "s1", "coordX": 0.0, "coordY": 0.0, "coordZ": 0.0, "label": 1},
        {"dataset_row": 2, "seriesuid": "s1", "coordX": 1.0, "coordY": 0.0, "coordZ": 0.0, "label": 1},
        {"dataset_row": 3, "seriesuid": "s1", "coordX": 5.0, "coordY": 0.0, "coordZ": 0.0, "label": 1},
    ])
    annotations = pd.DataFrame([
        {"seriesuid": "s1", "coordX": 0.0, "coordY": 0.0, "coordZ": 0.0, "diameter_mm": 10.0},
    ])
    matched, stats = match_positive_candidates(candidates, annotations)
    assert matched["dataset_row"].tolist() == [1]
    assert stats["matched_positive_candidates"] == 1
    assert stats["unmatched_positive_candidates"] == 2


def test_size_stratified_auc_reuses_identical_negative_set():
    frame = pd.DataFrame({
        "label": [1, 1, 1, 0, 0],
        "diameter_true_mm": [4.0, 6.0, 8.0, np.nan, np.nan],
        "p": [0.9, 0.8, 0.7, 0.2, 0.1],
    })
    result = source_size_auc(frame, {"probe": "p"})
    bins = result["methods"]["probe"]
    assert [bins[name]["positive_candidates"] for name in ("<5 mm", "5-<8 mm", ">=8 mm")] == [1, 1, 1]
    assert [bins[name]["negative_candidates"] for name in ("<5 mm", "5-<8 mm", ">=8 mm")] == [2, 2, 2]
    assert [bins[name]["roc_auc"] for name in ("<5 mm", "5-<8 mm", ">=8 mm")] == [1.0, 1.0, 1.0]


def test_source_threshold_meets_requested_specificity():
    y = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    threshold, specificity = threshold_for_specificity(y, scores, 0.75)
    assert specificity >= 0.75
    assert np.mean(scores[y == 0] < threshold) >= 0.75
