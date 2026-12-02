import numpy as np
import pandas as pd
import pytest

from phase_03_evaluation.experiment33_annotation_harmonization import (
    annotate_merged_findings,
    bernoulli_metrics,
    bootstrap_method_differences,
    bootstrap_subset_differences,
    build_raw_vote_lookup,
    derive_hypothesis_masks,
    parse_int_list,
    row_vector_from_table,
)


def test_parse_radid_and_finding_id_lists():
    assert parse_int_list("1, 2, 3") == [1, 2, 3]
    assert parse_int_list("[3, 4]") == [3, 4]
    assert parse_int_list(5) == [5]
    assert parse_int_list(np.nan) == []


def test_raw_annotation_crosswalk_reconstructs_class_votes():
    raw = pd.DataFrame([
        {"LNDbID": 10, "RadID": 1, "FindingID": 4, "Nodule": 1},
        {"LNDbID": 10, "RadID": 2, "FindingID": 7, "Nodule": 1},
        {"LNDbID": 10, "RadID": 3, "FindingID": 8, "Nodule": 0},
    ])
    lookup = build_raw_vote_lookup(raw)
    merged = pd.DataFrame([
        {"LNDbID": 10, "RadID": "1,2,3", "RadFindingID": "4,7,8", "FindingID": 11,
         "Nodule": 1, "AgrLevel": 2, "Volume": 100.0}
    ])
    result = annotate_merged_findings(merged, lookup, {10: 3}).iloc[0]
    assert result["vote_map_complete"]
    assert result["raw_nodule_votes"] == 2
    assert result["raw_non_nodule_votes"] == 1
    assert result["AgrLevel_equals_raw_nodule_votes"]
    assert result["class_vote_fraction_of_scan_readers"] == pytest.approx(2 / 3)


def test_hypothesis_masks_keep_negatives_and_do_not_promote_unknown_size():
    metadata = pd.DataFrame({
        "row_index": [0, 1, 2, 3],
        "LNDbID": [10, 10, 20, 20],
        "FindingID": [1, 2, 1, 2],
        "class_label": [1, 1, 0, 0],
        "AgrLevel": [3, 2, 0, 0],
    })
    annotation_audit = pd.DataFrame({
        "row_index": [0, 1, 2, 3],
        "LNDbID": [10, 10, 20, 20],
        "FindingID": [1, 2, 1, 2],
        "class_label": [1, 1, 0, 0],
        "nodule_label_merged": [1, 1, 0, 0],
        "AgrLevel_raw": [3, 2, 0, 0],
        "vote_map_complete": [True, True, True, True],
        "merged_class_supported_by_raw_votes": [True, True, True, True],
        "class_vote_fraction_of_scan_readers": [1.0, 2 / 3, 1.0, 2 / 3],
        "size_status": ["approx_at_or_above_3mm", "sentinel_or_exact_3mm_unknown",
                        "not_applicable_negative", "not_applicable_negative"],
    })
    masks, joined = derive_hypothesis_masks(metadata, annotation_audit)
    assert masks["H0"].all()
    np.testing.assert_array_equal(masks["H1"], [True, False, True, True])
    np.testing.assert_array_equal(masks["H2"], [True, False, True, False])
    np.testing.assert_array_equal(masks["H3"], [True, False, True, False])
    # With RadN=3, >=75% agreement requires unanimity.
    np.testing.assert_array_equal(masks["H2"], masks["H4"])
    np.testing.assert_array_equal(joined["class_label"].to_numpy(), metadata["class_label"].to_numpy())


def test_standard_prediction_loader_requires_exact_row_alignment(tmp_path):
    path = tmp_path / "scores.csv"
    pd.DataFrame({"row_index": [0, 1, 2], "score": [0.1, 0.5, 0.9]}).to_csv(path, index=False)
    np.testing.assert_allclose(row_vector_from_table(path, "score", 3), [0.1, 0.5, 0.9])
    pd.DataFrame({"row_index": [0, 2, 3], "score": [0.1, 0.5, 0.9]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        row_vector_from_table(path, "score", 3)


def test_linear_svm_margin_accepts_unbounded_scores_and_uses_zero_cutoff(tmp_path):
    path = tmp_path / "svm.csv"
    margins = np.array([-1.5, 0.2, 1.7, -0.4])
    pd.DataFrame({"row_index": np.arange(4), "margin": margins}).to_csv(path, index=False)
    loaded = row_vector_from_table(path, "margin", 4, probability=False)
    np.testing.assert_allclose(loaded, margins)
    result = bernoulli_metrics(np.array([0, 1, 1, 0]), loaded, threshold=0.0)
    assert result["threshold"] == 0.0
    assert result["tp"] == 2 and result["tn"] == 2


def test_duplicate_raw_rater_keys_are_rejected():
    raw = pd.DataFrame([
        {"LNDbID": 10, "RadID": 1, "FindingID": 4, "Nodule": 1},
        {"LNDbID": 10, "RadID": 1, "FindingID": 4, "Nodule": 1},
    ])
    with pytest.raises(ValueError):
        build_raw_vote_lookup(raw)


def test_cluster_bootstraps_preserve_paired_ct_draws_and_valid_counts():
    groups = np.repeat(np.array([f"scan-{i}" for i in range(12)]), 2)
    labels = np.tile(np.array([0, 1]), 12)
    base = np.where(labels == 1, 0.65, 0.35)
    stronger = np.where(labels == 1, 0.85, 0.15)
    scores = {"source": base, "candidate": stronger}
    result = bootstrap_method_differences(
        labels, groups, scores, np.ones(len(labels), dtype=bool), "source", 100, 33
    )
    assert result["valid_replicates"] == 100
    assert result["attempts"] == 100
    assert result["comparisons"]["candidate"]["roc_auc"]["difference_vs_reference"] == pytest.approx(0.0)

    subset = labels == 1
    # Make a valid two-class subset by keeping one candidate from each scan.
    subset = np.repeat(np.arange(12) < 8, 2)
    result2 = bootstrap_subset_differences(
        labels, groups, scores, np.ones(len(labels), dtype=bool), subset, 100, 34
    )
    assert result2["valid_replicates"] == 100
    assert result2["attempts"] == 100
