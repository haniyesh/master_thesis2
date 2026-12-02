#!/usr/bin/env python3
"""Experiment 33: conservative, post-hoc LNDb annotation harmonization.

No CNN or classifier is fitted here. The runner audits the source annotation
metadata, freezes H0-H4 eligibility masks, then re-evaluates saved held-out
candidate scores on those masks. The target cohort consists of radiologist-
annotated findings, not detector-generated candidates.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CACHE_DIR = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43"
DERIVED_GT = PROJECT_ROOT / "data/LNDb/lndb_eligible_ground_truth.csv"
SOURCE_META_DIR = Path.home() / "LNDb/metadata"
RAW_ANNOTATIONS = SOURCE_META_DIR / "trainNodules.csv"
MERGED_ANNOTATIONS = SOURCE_META_DIR / "trainNodules_gt.csv"
SCAN_REVIEWERS = SOURCE_META_DIR / "trainCTs.csv"
LUNA_ANNOTATIONS = PROJECT_ROOT / "data/annotations/annotations.csv"
LUNA_EXCLUDED = PROJECT_ROOT / "data/annotations/annotations_excluded.csv"
RUN_ROOT = PROJECT_ROOT / "runs/experiment33_annotation_harmonization"
ROOT_AUDIT = PROJECT_ROOT / "annotation_harmonization_audit.csv"
ROOT_RESULTS = PROJECT_ROOT / "EXPERIMENT_33_RESULTS.csv"
ROOT_REPORT = PROJECT_ROOT / "EXPERIMENT_33_HARMONIZATION_REPORT.md"
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 3301
NOMINAL_SIZE_MM = 3.0
VOLUME_3MM_SPHERE_MM3 = (4.0 / 3.0) * math.pi * (NOMINAL_SIZE_MM / 2.0) ** 3
VOLUME_SENTINEL_TOLERANCE_MM3 = 1e-6
AGREEMENT_RATIO = 0.75

METHOD_FILES: dict[str, tuple[Path, str]] = {
    "original_mgi_cnn": (PROJECT_ROOT / "runs/size_aware_routing_v1/target/lndb_predictions_unlabeled.csv", "p_original"),
    "online_tent": (PROJECT_ROOT / "runs/lndb_online_tent_prequential_43/predictions.csv", "online_tent"),
    "frozen_bn_tent": (PROJECT_ROOT / "runs/lndb_online_tent_frozen_bn_43/predictions.csv", "online_tent_frozen_bn"),
    "fusion_logistic_regression": (PROJECT_ROOT / "runs/size_aware_routing_v1/target/lndb_predictions_unlabeled.csv", "p_fusion"),
    "linear_svm": (PROJECT_ROOT / "runs/experiment29_frozen_feature_heads/lndb_predictions_unlabeled.csv", "p_linear_svm"),
    "mc_dropout_k10": (PROJECT_ROOT / "runs/lndb_mc_dropout_abc/A/per_candidate_predictions_unlabeled.csv", "predictive_mean_k10"),
    "mc_dropout_k20": (PROJECT_ROOT / "runs/lndb_mc_dropout_abc/A/per_candidate_predictions_unlabeled.csv", "predictive_mean_k20"),
    "mc_dropout_k50": (PROJECT_ROOT / "runs/lndb_mc_dropout_abc/A/per_candidate_predictions_unlabeled.csv", "predictive_mean_k50"),
    "supervised_zoom_in_probe": (PROJECT_ROOT / "runs/lndb_experiment20_frozen_probe/oof_predictions.csv", "Zoom-in GAP"),
}
FEWSHOT_PATH = PROJECT_ROOT / "runs/experiment30_fewshot/fewshot_oof_predictions_unlabeled.csv"
METHOD_THRESHOLDS = {name: 0.5 for name in (*METHOD_FILES.keys(), "fewshot_zoom_in_40")}
# LinearSVC stores an uncalibrated decision_function; its native boundary is zero.
METHOD_THRESHOLDS["linear_svm"] = 0.0


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        result = float(value)
        return result if np.isfinite(result) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=json_default) + "\n")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def prepare_output(output_dir: Path, resume: bool, config: dict[str, Any]) -> Path:
    output = output_dir.resolve()
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(f"Refusing to overwrite non-empty Experiment 33 output: {output}")
        if not config_path.is_file():
            raise RuntimeError("Existing Experiment 33 output has no run_config.json")
        previous = json.loads(config_path.read_text())
        if previous != config:
            # Safe one-time config migration after the audit-only phase: the
            # decision threshold was made explicit for the SVM margin. Do not
            # migrate if any score/evaluation artifact already exists.
            migration_ok = (
                set(config) - set(previous) == {"binary_thresholds"}
                and all(previous.get(key) == config.get(key) for key in previous)
                and not (output / "model_scores_unlabeled.csv").exists()
                and not (output / "EXPERIMENT_33_RESULTS.csv").exists()
            )
            if not migration_ok:
                raise RuntimeError("Existing Experiment 33 output has a different run configuration")
            atomic_json(config_path, config)
    else:
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(config_path, config)
    for name in ("figures", "bootstrap", "predictions"):
        (output / name).mkdir(parents=True, exist_ok=True)
    return output


def parse_int_list(value: Any) -> list[int]:
    """Parse official comma/list-coded RadID and RadFindingID fields safely."""
    if value is None or pd.isna(value):
        return []
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [int(item) for item in parsed]
        if isinstance(parsed, (int, np.integer)):
            return [int(parsed)]
    except (ValueError, SyntaxError, TypeError):
        pass
    return [int(item) for item in re.findall(r"\d+", text)]


def validate_binary(values: pd.Series, field: str) -> np.ndarray:
    result = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.int64)
    if not set(np.unique(result)).issubset({0, 1}):
        raise ValueError(f"{field} must be binary 0/1")
    return result


def build_raw_vote_lookup(raw: pd.DataFrame) -> dict[tuple[int, int, int], int]:
    required = {"LNDbID", "RadID", "FindingID", "Nodule"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw LNDb annotations missing {sorted(missing)}")
    labels = validate_binary(raw["Nodule"], "trainNodules.Nodule")
    lookup: dict[tuple[int, int, int], int] = {}
    for row, label in zip(raw.itertuples(index=False), labels):
        key = (int(row.LNDbID), int(row.RadID), int(row.FindingID))
        if key in lookup:
            raise ValueError("Duplicate raw `(LNDbID, RadID, FindingID)` annotation key")
        lookup[key] = int(label)
    return lookup


def annotate_merged_findings(merged: pd.DataFrame, raw_lookup: dict[tuple[int, int, int], int],
                             scan_radn: dict[int, int]) -> pd.DataFrame:
    required = {"LNDbID", "RadID", "RadFindingID", "FindingID", "Nodule", "AgrLevel", "Volume"}
    missing = required - set(merged.columns)
    if missing:
        raise ValueError(f"Merged LNDb annotations missing {sorted(missing)}")
    if merged.duplicated(["LNDbID", "FindingID"]).any():
        raise ValueError("Merged GT has duplicate `(LNDbID, FindingID)` keys")
    merged_labels = validate_binary(merged["Nodule"], "trainNodules_gt.Nodule")
    audit_rows: list[dict[str, Any]] = []
    for row, merged_label in zip(merged.itertuples(index=False), merged_labels):
        scan_id = int(row.LNDbID)
        rad_ids = parse_int_list(row.RadID)
        rad_finding_ids = parse_int_list(row.RadFindingID)
        pair_lengths_match = len(rad_ids) == len(rad_finding_ids)
        pairs = list(zip(rad_ids, rad_finding_ids)) if pair_lengths_match else []
        duplicate_pairs = len(pairs) != len(set(pairs))
        votes = [raw_lookup[(scan_id, int(rad), int(fid))]
                 for rad, fid in pairs if (scan_id, int(rad), int(fid)) in raw_lookup]
        missing_pair_count = len(pairs) - len(votes)
        nodule_votes = int(sum(vote == 1 for vote in votes))
        non_nodule_votes = int(sum(vote == 0 for vote in votes))
        radn = scan_radn.get(scan_id)
        agr_level = int(row.AgrLevel) if pd.notna(row.AgrLevel) else None
        agrlevel_matches_nodule_votes = (
            agr_level is not None and agr_level == nodule_votes and pair_lengths_match and not missing_pair_count
        )
        merged_class_matches_votes = (
            (nodule_votes > 0 if int(merged_label) == 1 else nodule_votes == 0)
            and pair_lengths_match and not missing_pair_count and not duplicate_pairs
        )
        vote_map_complete = bool(
            pair_lengths_match and not missing_pair_count and not duplicate_pairs
            and len(votes) == len(pairs) and len(pairs) > 0
        )
        class_votes = nodule_votes if int(merged_label) == 1 else non_nodule_votes
        class_vote_fraction = (
            float(class_votes / radn) if radn is not None and radn > 0 and vote_map_complete else np.nan
        )
        volume = pd.to_numeric(pd.Series([row.Volume]), errors="coerce").iloc[0]
        volume = float(volume) if pd.notna(volume) and np.isfinite(float(volume)) else np.nan
        is_volume_sentinel = bool(
            np.isfinite(volume) and abs(volume - VOLUME_3MM_SPHERE_MM3) <= VOLUME_SENTINEL_TOLERANCE_MM3
        )
        if int(merged_label) == 0:
            d_eq = np.nan
            size_status = "not_applicable_negative"
        elif not np.isfinite(volume) or volume <= 0:
            d_eq = np.nan
            size_status = "unknown_volume"
        elif is_volume_sentinel:
            # This repeated sphere-volume value is not trusted as a measured size.
            d_eq = np.nan
            size_status = "sentinel_or_exact_3mm_unknown"
        else:
            d_eq = float((6.0 * volume / math.pi) ** (1.0 / 3.0))
            size_status = "approx_below_3mm" if d_eq < 3.0 else "approx_at_or_above_3mm"
        audit_rows.append({
            "LNDbID": scan_id,
            "FindingID": int(row.FindingID),
            "nodule_label_merged": int(merged_label),
            "AgrLevel_raw": agr_level,
            "n_radiologists_scan_RadN": radn,
            "RadID_list_length": int(len(rad_ids)),
            "RadFindingID_list_length": int(len(rad_finding_ids)),
            "raw_vote_pairs_matched": int(len(votes)),
            "raw_vote_pairs_missing": int(missing_pair_count),
            "raw_nodule_votes": nodule_votes,
            "raw_non_nodule_votes": non_nodule_votes,
            "raw_class_vote_count": int(class_votes),
            "class_vote_fraction_of_scan_readers": class_vote_fraction,
            "AgrLevel_equals_raw_nodule_votes": bool(agrlevel_matches_nodule_votes),
            "merged_class_supported_by_raw_votes": bool(merged_class_matches_votes),
            "vote_map_complete": bool(vote_map_complete),
            "duplicate_raw_vote_pairs": bool(duplicate_pairs),
            "Volume_raw": volume,
            "Volume_interpretation": "mm^3 by official LNDb volume-based evaluation usage; sentinel values remain unverified",
            "volume_equals_3mm_sphere_sentinel": is_volume_sentinel,
            "volume_equivalent_diameter_approx_mm": d_eq,
            "size_status": size_status,
        })
    return pd.DataFrame(audit_rows)


def derive_hypothesis_masks(metadata: pd.DataFrame, annotation_audit: pd.DataFrame) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    joined = metadata.merge(annotation_audit, on=["LNDbID", "FindingID"], how="left",
                            validate="one_to_one", suffixes=("", "_source"))
    if joined["vote_map_complete"].isna().any():
        raise ValueError("One or more candidate rows failed exact source GT annotation matching")
    if "row_index_source" in joined and not np.array_equal(
        joined["row_index"].to_numpy(dtype=np.int64), joined["row_index_source"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Candidate audit row_index does not align with cache metadata")
    if "class_label_source" in joined and not np.array_equal(
        joined["class_label"].to_numpy(dtype=np.int64), joined["class_label_source"].to_numpy(dtype=np.int64)
    ):
        raise ValueError("Candidate audit class_label does not align with cache metadata")
    if not np.array_equal(joined["class_label"].to_numpy(dtype=np.int64),
                          joined["nodule_label_merged"].to_numpy(dtype=np.int64)):
        raise ValueError("Project class_label does not match original merged Nodule field")
    labels = joined["class_label"].to_numpy(dtype=np.int64)
    joined = joined.drop(columns=[name for name in ("row_index_source", "class_label_source") if name in joined])
    size_status = joined["size_status"].astype(str).to_numpy()
    fraction = joined["class_vote_fraction_of_scan_readers"].to_numpy(dtype=float)
    vote_complete = joined["vote_map_complete"].to_numpy(dtype=bool)
    class_supported = joined["merged_class_supported_by_raw_votes"].to_numpy(dtype=bool)
    h0 = np.ones(len(joined), dtype=bool)
    h1 = (labels == 0) | ((labels == 1) & (size_status == "approx_at_or_above_3mm"))
    h2 = vote_complete & class_supported & np.isfinite(fraction) & (fraction + 1e-12 >= AGREEMENT_RATIO)
    h3 = h1 & h2
    h4 = vote_complete & class_supported & np.isfinite(fraction) & (fraction >= 1.0 - 1e-12)
    masks = {"H0": h0, "H1": h1, "H2": h2, "H3": h3, "H4": h4}
    if np.any((labels == 0) & ~h0) or not np.array_equal(joined["class_label"].to_numpy(), labels):
        raise ValueError("Annotation filters altered or relabeled an original negative")
    if np.any((labels == 1) & (h1 & (size_status != "approx_at_or_above_3mm"))):
        raise ValueError("H1 admitted an unknown or below-threshold positive")
    joined["H0_eligible"] = h0
    for name, mask in masks.items():
        joined[f"{name}_eligible"] = mask
    joined["H1_exclusion_reason"] = np.where(
        h1, "", np.where(size_status == "approx_below_3mm", "positive_approx_size_below_3mm",
                          np.where(labels == 1, "positive_size_unknown_or_sentinel", ""))
    )
    joined["H2_exclusion_reason"] = np.where(
        h2, "", np.where(~vote_complete, "vote_mapping_unavailable",
                          "class_vote_fraction_below_75_percent")
    )
    joined["H3_exclusion_reason"] = np.where(
        h3, "", np.where(~h1 & ~h2, "size_and_agreement", np.where(~h1, "size", "agreement"))
    )
    joined["H4_exclusion_reason"] = np.where(
        h4, "", np.where(~vote_complete, "vote_mapping_unavailable", "not_unanimous")
    )
    return masks, joined


def fixed_run_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": 33,
        "analysis_type": "post-hoc annotation subset evaluation; no model fitting or inference",
        "cache_metadata": str(args.metadata.resolve()),
        "derived_ground_truth": str(args.derived_ground_truth.resolve()),
        "raw_annotations": str(args.raw_annotations.resolve()),
        "merged_annotations": str(args.merged_annotations.resolve()),
        "scan_reader_metadata": str(args.scan_readers.resolve()),
        "luna_annotations": str(args.luna_annotations.resolve()),
        "luna_excluded_annotations": str(args.luna_excluded.resolve()),
        "size_threshold_mm": NOMINAL_SIZE_MM,
        "size_measure": "approximate volume-equivalent diameter from the official volume-based annotation field (mm^3 usage documented in LNDb Evaluation); no local segmentation masks; sentinel/exact-3mm values are unknown",
        "size_sentinel_mm3": VOLUME_3MM_SPHERE_MM3,
        "size_sentinel_policy": "positive sentinel/unknown volume is excluded as unknown from H1, never relabeled negative; negative Volume is not used as size",
        "agreement_rule": "class-specific raw annotation votes divided by per-scan RadN; >=0.75",
        "strict_consensus_rule": "class-specific raw annotation votes equal RadN",
        "hypotheses": ["H0", "H1", "H2", "H3", "H4"],
        "methods": list(METHOD_FILES) + ["fewshot_zoom_in_40"],
        "fewshot_protocol": "post-hoc reevaluation of saved E30 outer-fold held-out predictions; no head retraining",
        "supervised_probe_protocol": "post-hoc reevaluation of saved E20 OOF predictions; no head retraining",
        "bootstrap_valid_replicates": int(args.bootstrap_replicates),
        "bootstrap_seed": int(args.bootstrap_seed),
        "resampling_unit": "LNDbID scan cluster",
        "criteria_frozen_before_model_scores": True,
        "target_labels_used_for_training_or_filter_tuning": False,
    }


def prepare_output(output_dir: Path, resume: bool, config: dict[str, Any]) -> Path:
    output = output_dir.resolve()
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(f"Refusing to overwrite non-empty E33 output: {output}")
        if not config_path.is_file():
            raise RuntimeError("Existing E33 output has no run_config.json")
        previous = json.loads(config_path.read_text())
        if previous != config:
            migration_ok = (
                set(config) - set(previous) == {"binary_thresholds"}
                and all(previous.get(key) == config.get(key) for key in previous)
                and not (output / "model_scores_unlabeled.csv").exists()
                and not (output / "EXPERIMENT_33_RESULTS.csv").exists()
            )
            if not migration_ok:
                raise RuntimeError("Existing E33 output configuration differs; refusing to resume")
            # This adds the explicitly recorded LinearSVC boundary to an audit-only
            # run; it is forbidden after any score or metric artifact exists.
            atomic_json(config_path, config)
    else:
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(config_path, config)
    for name in ("figures", "bootstrap", "predictions"):
        (output / name).mkdir(parents=True, exist_ok=True)
    return output


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, default=json_default) + "\n")
    os.replace(temp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def row_vector_from_table(path: Path, score_column: str, n_rows: int,
                          probability: bool = True) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, usecols=["row_index", score_column])
    frame["row_index"] = pd.to_numeric(frame["row_index"], errors="raise").astype(np.int64)
    frame = frame.sort_values("row_index").reset_index(drop=True)
    rows = frame["row_index"].to_numpy(dtype=np.int64)
    if frame["row_index"].duplicated().any() or not np.array_equal(rows, np.arange(n_rows)):
        raise ValueError(f"{path} does not have one score for each row_index")
    scores = pd.to_numeric(frame[score_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores in {path}:{score_column}")
    if probability and np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Expected probabilities in [0,1] for {path}:{score_column}")
    return scores


def load_fewshot_predictions(path: Path, n_rows: int,
                             fold_manifest: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    columns = ["row_index", "outer_fold", "seed", "budget_per_class", "budget_label", "feature", "method", "score"]
    frame = pd.read_csv(path, usecols=columns)
    budget_numeric = pd.to_numeric(frame["budget_per_class"], errors="coerce")
    is_budget_40 = budget_numeric.eq(40) | frame["budget_label"].astype(str).str.strip().isin({"40", "40.0"})
    selected = frame[
        is_budget_40
        & frame["feature"].astype(str).eq("zoom_in")
        & frame["method"].astype(str).eq("target_only_lr")
    ].copy()
    selected["row_index"] = pd.to_numeric(selected["row_index"], errors="raise").astype(np.int64)
    selected["outer_fold"] = pd.to_numeric(selected["outer_fold"], errors="raise").astype(np.int64)
    selected["seed"] = pd.to_numeric(selected["seed"], errors="raise").astype(np.int64)
    selected["score"] = pd.to_numeric(selected["score"], errors="raise").astype(np.float64)
    if not np.isfinite(selected["score"]).all() or ((selected["score"] < 0) | (selected["score"] > 1)).any():
        raise ValueError("E30 few-shot scores must be finite probabilities")
    expected_fold = fold_manifest.set_index("row_index")["fold"]
    if not np.array_equal(selected["outer_fold"].to_numpy(),
                          selected["row_index"].map(expected_fold).to_numpy(dtype=np.int64)):
        raise ValueError("E30 saved outer_fold does not match its original held-out row mapping")
    if selected.duplicated(["seed", "row_index"]).any():
        raise ValueError("E30 40-shot Zoom-in predictions duplicate seed/row_index keys")
    seeds = sorted(selected["seed"].unique().tolist())
    if len(seeds) != 20:
        raise ValueError(f"Expected 20 E30 few-shot seeds, found {len(seeds)}")
    matrix = np.full((len(seeds), n_rows), np.nan, dtype=np.float64)
    for i, seed in enumerate(seeds):
        part = selected[selected["seed"] == seed].sort_values("row_index")
        if not np.array_equal(part["row_index"].to_numpy(), np.arange(n_rows)):
            raise ValueError(f"E30 seed {seed} is missing one or more held-out prediction rows")
        matrix[i] = part["score"].to_numpy(dtype=np.float64)
    return matrix.mean(axis=0), matrix, seeds


def load_method_scores(n_rows: int, fold_manifest: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    scores = {
        method: row_vector_from_table(path, column, n_rows,
                                      probability=(method != "linear_svm"))
        for method, (path, column) in METHOD_FILES.items()
    }
    fewshot_mean, fewshot_by_seed, fewshot_seeds = load_fewshot_predictions(FEWSHOT_PATH, n_rows, fold_manifest)
    scores["fewshot_zoom_in_40"] = fewshot_mean
    metadata = {
        method: {"path": str(path), "score_column": column, "source": "saved prediction; no E33 fitting"}
        for method, (path, column) in METHOD_FILES.items()
    }
    metadata["fewshot_zoom_in_40"] = {
        "path": str(FEWSHOT_PATH), "score_column": "score",
        "source": "saved E30 post-hoc subset re-evaluation", "seeds": fewshot_seeds,
    }
    return scores, {"fewshot_by_seed": fewshot_by_seed, "fewshot_seeds": fewshot_seeds,
                    "method_manifest": metadata}


def bernoulli_metrics(labels: np.ndarray, scores: np.ndarray,
                      threshold: float = 0.5) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=np.float64)
    if len(y) != len(p) or not len(y):
        return {"n": int(len(y)), "status": "empty", "roc_auc": None, "average_precision": None}
    if not np.isfinite(p).all():
        raise ValueError("Metric scores must be finite")
    if not np.isfinite(threshold):
        raise ValueError("Confusion threshold must be finite")
    tn, fp, fn, tp = confusion_matrix(y, p >= float(threshold), labels=[0, 1]).ravel()
    has_both = np.unique(y).size == 2
    result = {
        "n": int(len(y)), "positive_count": int(np.sum(y == 1)), "negative_count": int(np.sum(y == 0)),
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)) if has_both else None,
        "average_precision": float(average_precision_score(y, p)) if has_both else None,
        "sensitivity_at_threshold": float(tp / (tp + fn)) if tp + fn else None,
        "specificity_at_threshold": float(tn / (tn + fp)) if tn + fp else None,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    for target in (0.90, 0.95):
        if has_both:
            fpr, tpr, _ = roc_curve(y, p)
            eligible = np.flatnonzero((1.0 - fpr) + 1e-12 >= target)
            result[f"sensitivity_at_{int(target*100)}pct_specificity"] = (
                float(np.max(tpr[eligible])) if len(eligible) else 0.0
            )
        else:
            result[f"sensitivity_at_{int(target*100)}pct_specificity"] = None
    result["status"] = "ok" if has_both else "non_estimable_single_class"
    return result


def bootstrap_method_differences(labels: np.ndarray, groups: np.ndarray,
                                 scores: dict[str, np.ndarray], mask: np.ndarray,
                                 reference: str, reps: int, seed: int,
                                 max_attempts: int = 500_000) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups).astype(str)
    m = np.asarray(mask, dtype=bool)
    ids = np.unique(g[m])
    if np.unique(y[m]).size < 2:
        return {"status": "non_estimable_single_class", "n": int(m.sum()), "valid_replicates": 0,
                "replicates_requested": int(reps), "comparisons": {}}
    if reference not in scores:
        raise ValueError(f"Missing reference score: {reference}")
    by_group = {scan: np.flatnonzero((g == scan) & m) for scan in ids}
    names = [name for name in scores if name != reference]
    samples = {name: {metric: [] for metric in ("roc_auc", "average_precision", "sensitivity_at_90pct_specificity", "sensitivity_at_95pct_specificity")} for name in names}
    rng = np.random.default_rng(seed)
    valid = attempts = 0
    while valid < reps and attempts < max_attempts:
        attempts += 1
        draw = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([by_group[scan] for scan in draw])
        yb = y[idx]
        if np.unique(yb).size < 2:
            continue
        ref = np.asarray(scores[reference])[idx]
        ref_auc = float(roc_auc_score(yb, ref))
        ref_ap = float(average_precision_score(yb, ref))
        fpr_ref, tpr_ref, _ = roc_curve(yb, ref)
        for name in names:
            p = np.asarray(scores[name])[idx]
            fpr, tpr, _ = roc_curve(yb, p)
            for target in (0.90, 0.95):
                idx_ref = np.flatnonzero((1.0 - fpr_ref) + 1e-12 >= target)
                idx_method = np.flatnonzero((1.0 - fpr) + 1e-12 >= target)
                ref_sens = float(np.max(tpr_ref[idx_ref])) if len(idx_ref) else 0.0
                method_sens = float(np.max(tpr[idx_method])) if len(idx_method) else 0.0
                samples[name][f"sensitivity_at_{int(target*100)}pct_specificity"].append(method_sens - ref_sens)
            samples[name]["roc_auc"].append(float(roc_auc_score(yb, p)) - ref_auc)
            samples[name]["average_precision"].append(float(average_precision_score(yb, p)) - ref_ap)
        valid += 1
    if valid < reps:
        return {"status": "insufficient_valid_resamples", "n": int(m.sum()), "valid_replicates": int(valid),
                "attempts": int(attempts), "replicates_requested": int(reps), "comparisons": {}}
    point = bernoulli_metrics(y[m], np.asarray(scores[reference])[m])
    comparisons: dict[str, Any] = {}
    for name in names:
        method_point = bernoulli_metrics(y[m], np.asarray(scores[name])[m])
        comparisons[name] = {}
        for metric, diffs in samples[name].items():
            point_diff = method_point[metric] - point[metric]
            low, high = np.quantile(np.asarray(diffs), [0.025, 0.975])
            comparisons[name][metric] = {
                "difference_vs_reference": float(point_diff),
                "ci_95": [float(low), float(high)],
                "valid_replicates": int(valid), "replicates_requested": int(reps), "attempts": int(attempts),
            }
    return {"status": "ok", "resampling_unit": "LNDbID CT cluster", "n_scans": int(len(ids)),
            "n_candidates": int(m.sum()), "reference": reference, "seed": int(seed),
            "valid_replicates": int(valid), "attempts": int(attempts), "comparisons": comparisons}


def bootstrap_subset_differences(labels: np.ndarray, groups: np.ndarray, scores: dict[str, np.ndarray],
                                 mask_reference: np.ndarray, mask_candidate: np.ndarray,
                                 reps: int, seed: int, max_attempts: int = 500_000) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups).astype(str)
    mask_a = np.asarray(mask_reference, dtype=bool)
    mask_b = np.asarray(mask_candidate, dtype=bool)
    if np.unique(y[mask_a]).size < 2 or np.unique(y[mask_b]).size < 2:
        return {"status": "non_estimable_single_class", "reference_n": int(mask_a.sum()),
                "candidate_n": int(mask_b.sum()), "valid_replicates": 0,
                "replicates_requested": int(reps), "comparisons": {}}
    ids = np.unique(g)
    by_group = {scan: np.flatnonzero(g == scan) for scan in ids}
    names = list(scores)
    metrics = ("roc_auc", "average_precision", "sensitivity_at_90pct_specificity", "sensitivity_at_95pct_specificity")
    samples = {name: {metric: [] for metric in metrics} for name in names}
    rng = np.random.default_rng(seed)
    valid = attempts = 0
    while valid < reps and attempts < max_attempts:
        draw = rng.choice(ids, size=len(ids), replace=True)
        attempts += 1
        idx = np.concatenate([by_group[scan] for scan in draw])
        idx_a = idx[mask_a[idx]]
        idx_b = idx[mask_b[idx]]
        if np.unique(y[idx_a]).size < 2 or np.unique(y[idx_b]).size < 2:
            continue
        for name in names:
            pa = np.asarray(scores[name])[idx_a]
            pb = np.asarray(scores[name])[idx_b]
            ya, yb = y[idx_a], y[idx_b]
            fa, ta, _ = roc_curve(ya, pa)
            fb, tb, _ = roc_curve(yb, pb)
            for target in (0.90, 0.95):
                ia = np.flatnonzero((1.0 - fa) + 1e-12 >= target)
                ib = np.flatnonzero((1.0 - fb) + 1e-12 >= target)
                sa = float(np.max(ta[ia])) if len(ia) else 0.0
                sb = float(np.max(tb[ib])) if len(ib) else 0.0
                samples[name][f"sensitivity_at_{int(target*100)}pct_specificity"].append(sb - sa)
            samples[name]["roc_auc"].append(float(roc_auc_score(yb, pb)) - float(roc_auc_score(ya, pa)))
            samples[name]["average_precision"].append(float(average_precision_score(yb, pb)) - float(average_precision_score(ya, pa)))
        valid += 1
    if valid < reps:
        return {"status": "insufficient_valid_resamples", "reference_n": int(mask_a.sum()),
                "candidate_n": int(mask_b.sum()), "valid_replicates": int(valid),
                "attempts": int(attempts), "replicates_requested": int(reps), "comparisons": {}}
    comparisons: dict[str, Any] = {}
    for name in names:
        a = bernoulli_metrics(y[mask_a], np.asarray(scores[name])[mask_a])
        b = bernoulli_metrics(y[mask_b], np.asarray(scores[name])[mask_b])
        comparisons[name] = {}
        for metric, values in samples[name].items():
            point_diff = b[metric] - a[metric]
            low, high = np.quantile(np.asarray(values), [0.025, 0.975])
            comparisons[name][metric] = {
                "difference_candidate_minus_reference": float(point_diff),
                "ci_95": [float(low), float(high)], "valid_replicates": int(valid),
                "replicates_requested": int(reps), "attempts": int(attempts),
            }
    return {"status": "ok", "resampling_unit": "LNDbID CT cluster; same scan draws for both populations",
            "n_scans_reference": int(len(np.unique(g[mask_a]))),
            "n_scans_candidate": int(len(np.unique(g[mask_b]))),
            "reference_n": int(mask_a.sum()), "candidate_n": int(mask_b.sum()),
            "seed": int(seed), "valid_replicates": int(valid), "attempts": int(attempts),
            "comparisons": comparisons}


def load_annotation_audit_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    metadata = pd.read_csv(args.metadata, usecols=["row_index", "LNDbID", "FindingID", "class_label", "AgrLevel"])
    metadata["row_index"] = pd.to_numeric(metadata["row_index"], errors="raise").astype(np.int64)
    metadata["LNDbID"] = pd.to_numeric(metadata["LNDbID"], errors="raise").astype(np.int64)
    metadata["FindingID"] = pd.to_numeric(metadata["FindingID"], errors="raise").astype(np.int64)
    metadata["class_label"] = pd.to_numeric(metadata["class_label"], errors="raise").astype(np.int64)
    metadata["AgrLevel"] = pd.to_numeric(metadata["AgrLevel"], errors="raise").astype(np.int64)
    metadata = metadata.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(metadata["row_index"].to_numpy(), np.arange(len(metadata))):
        raise ValueError("Target metadata row_index must be contiguous and ordered 0..N-1")

    raw = pd.read_csv(args.raw_annotations)
    merged = pd.read_csv(args.merged_annotations)
    readers = pd.read_csv(args.scan_readers)
    derived = pd.read_csv(args.derived_ground_truth)
    if not {"LNDbID", "RadN"}.issubset(readers.columns):
        raise ValueError("trainCTs.csv must contain LNDbID and RadN")
    readers["LNDbID"] = pd.to_numeric(readers["LNDbID"], errors="raise").astype(np.int64)
    readers["RadN"] = pd.to_numeric(readers["RadN"], errors="raise").astype(np.int64)
    if readers["LNDbID"].duplicated().any() or not set(readers["RadN"].unique()).issubset({1, 2, 3}):
        raise ValueError("Invalid per-scan RadN metadata")
    if not {"LNDbID", "FindingID", "Nodule", "AgrLevel", "Volume"}.issubset(merged.columns):
        raise ValueError("Merged LNDb GT schema is missing required annotation fields")
    if not {"LNDbID", "FindingID", "Nodule", "AgrLevel", "Volume"}.issubset(derived.columns):
        raise ValueError("Project-derived LNDb GT schema is incomplete")
    merged["LNDbID"] = pd.to_numeric(merged["LNDbID"], errors="raise").astype(np.int64)
    merged["FindingID"] = pd.to_numeric(merged["FindingID"], errors="raise").astype(np.int64)
    derived["LNDbID"] = pd.to_numeric(derived["LNDbID"], errors="raise").astype(np.int64)
    derived["FindingID"] = pd.to_numeric(derived["FindingID"], errors="raise").astype(np.int64)
    if merged.duplicated(["LNDbID", "FindingID"]).any() or derived.duplicated(["LNDbID", "FindingID"]).any():
        raise ValueError("Duplicate finding key in merged LNDb annotation sources")
    if set(zip(merged.LNDbID, merged.FindingID)) != set(zip(derived.LNDbID, derived.FindingID)):
        raise ValueError("Project-derived eligible ground truth differs in finding keys from original source")

    raw_lookup = build_raw_vote_lookup(raw)
    scan_radn = dict(zip(readers["LNDbID"].astype(int), readers["RadN"].astype(int)))
    merged_vote_audit = annotate_merged_findings(merged, raw_lookup, scan_radn)
    merged_vote_audit.insert(0, "LNDbID", merged["LNDbID"].to_numpy(dtype=np.int64))
    merged_vote_audit.insert(1, "FindingID", merged["FindingID"].to_numpy(dtype=np.int64))
    # Assert the local derived GT is a faithful projection of the original source.
    derived_idx = derived.set_index(["LNDbID", "FindingID"])
    for row in merged.itertuples(index=False):
        d = derived_idx.loc[(int(row.LNDbID), int(row.FindingID))]
        if int(d.Nodule) != int(row.Nodule) or int(d.AgrLevel) != int(row.AgrLevel):
            raise ValueError("Local derived GT class/AgrLevel differs from source merged GT")
        v0 = float(d.Volume) if pd.notna(d.Volume) else np.nan
        v1 = float(row.Volume) if pd.notna(row.Volume) else np.nan
        if not (np.isnan(v0) and np.isnan(v1)) and not np.isclose(v0, v1, rtol=0.0, atol=1e-8, equal_nan=True):
            raise ValueError("Local derived GT Volume differs from source merged GT")

    source_idx = merged_vote_audit.set_index(["LNDbID", "FindingID"])
    cache_keys = list(zip(metadata["LNDbID"].astype(int), metadata["FindingID"].astype(int)))
    missing = [key for key in cache_keys if key not in source_idx.index]
    if missing:
        raise ValueError(f"{len(missing)} cached findings are missing from source merged GT")
    candidate_audit = pd.DataFrame([
        source_idx.loc[key].to_dict() for key in cache_keys
    ])
    candidate_audit.insert(0, "row_index", metadata["row_index"].to_numpy(dtype=np.int64))
    candidate_audit.insert(1, "LNDbID", metadata["LNDbID"].to_numpy(dtype=np.int64))
    candidate_audit.insert(2, "FindingID", metadata["FindingID"].to_numpy(dtype=np.int64))
    candidate_audit["class_label"] = metadata["class_label"].to_numpy(dtype=np.int64)
    candidate_audit["AgrLevel_cache"] = metadata["AgrLevel"].to_numpy(dtype=np.int64)
    if not np.array_equal(candidate_audit["nodule_label_merged"].to_numpy(dtype=np.int64),
                          metadata["class_label"].to_numpy(dtype=np.int64)):
        raise ValueError("Current class_label differs from source Nodule; refusing to harmonize")
    if not np.array_equal(candidate_audit["AgrLevel_raw"].to_numpy(dtype=np.int64),
                          metadata["AgrLevel"].to_numpy(dtype=np.int64)):
        raise ValueError("Current AgrLevel differs from source merged annotation")
    if candidate_audit["row_index"].duplicated().any() or candidate_audit.duplicated(["LNDbID", "FindingID"]).any():
        raise ValueError("Duplicate row/finding identifiers in candidate audit")

    if args.eligible_scans.is_file():
        eligible_scan_table = pd.read_csv(args.eligible_scans, usecols=["LNDbID"])
        eligible_image_scans = int(eligible_scan_table["LNDbID"].nunique())
    else:
        eligible_image_scans = None
    candidate_groups = set(metadata["LNDbID"].astype(int))
    candidate_radn = readers[readers["LNDbID"].isin(candidate_groups)]["RadN"].value_counts().sort_index()
    source_counts: dict[str, Any] = {
        "candidate_rows": int(len(metadata)),
        "candidate_bearing_scans": int(metadata["LNDbID"].nunique()),
        "eligible_image_scans_in_project_manifest": eligible_image_scans,
        "positive_candidates": int(np.sum(metadata["class_label"] == 1)),
        "negative_candidates": int(np.sum(metadata["class_label"] == 0)),
        "source_trainCTs_rows": int(len(readers)),
        "RadN_distribution_trainCTs": {int(k): int(v) for k, v in readers["RadN"].value_counts().sort_index().items()},
        "RadN_distribution_candidate_bearing_scans": {int(k): int(v) for k, v in candidate_radn.items()},
        "source_raw_rater_annotations": int(len(raw)),
        "source_merged_findings": int(len(merged)),
        "merged_finding_vote_maps_complete": int(merged_vote_audit["vote_map_complete"].sum()),
        "merged_finding_vote_maps_incomplete": int((~merged_vote_audit["vote_map_complete"]).sum()),
        "source_AgrLevel_matches_positive_vote_count": int(merged_vote_audit["AgrLevel_equals_raw_nodule_votes"].sum()),
        "source_merged_labels_supported_by_raw_votes": int(merged_vote_audit["merged_class_supported_by_raw_votes"].sum()),
        "source_Nodule_counts": {int(k): int(v) for k, v in merged["Nodule"].value_counts().sort_index().items()},
        "candidate_AgrLevel_distribution": {int(k): int(v) for k, v in metadata["AgrLevel"].value_counts().sort_index().items()},
    }
    return metadata, candidate_audit, source_counts


def load_source_annotations(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load local annotation metadata and validate row/rater crosswalks.

    This function prints no per-finding identifiers or records. It only returns
    frames for local artifact generation and aggregate provenance checks.
    """
    for path in (args.metadata, args.derived_ground_truth, args.raw_annotations,
                 args.merged_annotations, args.scan_readers):
        if not path.is_file():
            raise FileNotFoundError(path)
    metadata_cols = ["row_index", "LNDbID", "FindingID", "class_label", "AgrLevel"]
    metadata = pd.read_csv(args.metadata, usecols=metadata_cols)
    for col in ("row_index", "LNDbID", "FindingID", "class_label", "AgrLevel"):
        metadata[col] = pd.to_numeric(metadata[col], errors="raise")
    metadata["row_index"] = metadata["row_index"].astype(np.int64)
    metadata["LNDbID"] = metadata["LNDbID"].astype(np.int64)
    metadata["FindingID"] = metadata["FindingID"].astype(np.int64)
    metadata["class_label"] = metadata["class_label"].astype(np.int64)
    metadata["AgrLevel"] = metadata["AgrLevel"].astype(np.int64)
    metadata = metadata.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(metadata["row_index"].to_numpy(), np.arange(len(metadata))):
        raise ValueError("Current target cache row_index must be contiguous and ordered")
    if metadata.duplicated(["LNDbID", "FindingID"]).any():
        raise ValueError("Duplicate target `(LNDbID, FindingID)` rows")
    if not set(np.unique(metadata["class_label"])).issubset({0, 1}):
        raise ValueError("Current target class_label is not binary")

    source_gt_cols = ["LNDbID", "RadID", "RadFindingID", "FindingID", "Nodule", "AgrLevel", "Volume"]
    merged = pd.read_csv(args.merged_annotations, usecols=source_gt_cols)
    derived = pd.read_csv(args.derived_ground_truth,
                          usecols=["LNDbID", "FindingID", "Nodule", "AgrLevel", "Volume"])
    raw = pd.read_csv(args.raw_annotations,
                      usecols=["LNDbID", "RadID", "FindingID", "Nodule", "Volume"])
    scan_readers = pd.read_csv(args.scan_readers, usecols=["LNDbID", "RadN"])
    for frame in (merged, derived, raw, scan_readers):
        frame["LNDbID"] = pd.to_numeric(frame["LNDbID"], errors="raise").astype(np.int64)
    for frame in (merged, derived):
        frame["FindingID"] = pd.to_numeric(frame["FindingID"], errors="raise").astype(np.int64)
        frame["Nodule"] = pd.to_numeric(frame["Nodule"], errors="raise").astype(np.int64)
        frame["AgrLevel"] = pd.to_numeric(frame["AgrLevel"], errors="raise").astype(np.int64)
        frame["Volume"] = pd.to_numeric(frame["Volume"], errors="coerce").astype(float)
    raw["RadID"] = pd.to_numeric(raw["RadID"], errors="raise").astype(np.int64)
    raw["FindingID"] = pd.to_numeric(raw["FindingID"], errors="raise").astype(np.int64)
    raw["Nodule"] = pd.to_numeric(raw["Nodule"], errors="raise").astype(np.int64)
    raw["Volume"] = pd.to_numeric(raw["Volume"], errors="coerce").astype(float)
    scan_readers["RadN"] = pd.to_numeric(scan_readers["RadN"], errors="raise").astype(np.int64)
    if scan_readers["LNDbID"].duplicated().any():
        raise ValueError("trainCTs.csv contains duplicate scan IDs")
    if not set(scan_readers["RadN"].unique()).issubset({1, 2, 3}):
        raise ValueError("Unexpected per-scan RadN values; inspect the official source before harmonizing")
    if merged.duplicated(["LNDbID", "FindingID"]).any() or derived.duplicated(["LNDbID", "FindingID"]).any():
        raise ValueError("Merged/derived annotation table contains duplicate finding keys")
    raw_lookup = build_raw_vote_lookup(raw)
    scan_radn = dict(zip(scan_readers["LNDbID"].astype(int), scan_readers["RadN"].astype(int)))
    enriched = annotate_merged_findings(merged, raw_lookup, scan_radn)
    # The project-derived table is intentionally a scan-availability subset of
    # the original merged GT; validate subset inclusion and exact values.
    merged_keys = set(zip(merged.LNDbID.astype(int), merged.FindingID.astype(int)))
    derived_keys = set(zip(derived.LNDbID.astype(int), derived.FindingID.astype(int)))
    if not derived_keys.issubset(merged_keys):
        raise ValueError("Project-derived eligible GT contains keys absent from original merged LNDb GT")
    merged_by_key = merged.set_index(["LNDbID", "FindingID"])
    for row in derived.itertuples(index=False):
        source = merged_by_key.loc[(int(row.LNDbID), int(row.FindingID))]
        if int(source.Nodule) != int(row.Nodule) or int(source.AgrLevel) != int(row.AgrLevel):
            raise ValueError("Project-derived GT label/AgrLevel differs from original merged annotation")
        source_volume = float(source.Volume) if pd.notna(source.Volume) else np.nan
        derived_volume = float(row.Volume) if pd.notna(row.Volume) else np.nan
        if not (np.isnan(source_volume) and np.isnan(derived_volume)) and not np.isclose(
            source_volume, derived_volume, rtol=0.0, atol=1e-8, equal_nan=True
        ):
            raise ValueError("Project-derived GT Volume differs from original merged annotation")
    local_keys = set(zip(metadata.LNDbID.astype(int), metadata.FindingID.astype(int)))
    if not local_keys.issubset(merged_keys):
        raise ValueError("One or more cached candidates do not match an original merged finding")
    merged_by_key = merged.set_index(["LNDbID", "FindingID"])
    for row in metadata.itertuples(index=False):
        source = merged_by_key.loc[(int(row.LNDbID), int(row.FindingID))]
        if int(source.Nodule) != int(row.class_label):
            raise ValueError("Cache class_label differs from original merged Nodule field")
        if int(source.AgrLevel) != int(row.AgrLevel):
            raise ValueError("Cache AgrLevel differs from original merged annotation")

    candidate_scan_ids = set(metadata.LNDbID.astype(int))
    missing_radn = sorted(candidate_scan_ids - set(scan_radn))
    if missing_radn:
        raise ValueError(f"Missing trainCTs RadN for {len(missing_radn)} candidate-bearing scans")
    eligible_scan_manifest = pd.read_csv(args.eligible_scans, usecols=["LNDbID"])
    eligible_scan_manifest["LNDbID"] = pd.to_numeric(eligible_scan_manifest["LNDbID"], errors="raise").astype(np.int64)
    eligible_scan_ids = set(eligible_scan_manifest["LNDbID"].unique().tolist())
    if not candidate_scan_ids.issubset(eligible_scan_ids):
        raise ValueError("Candidate-bearing LNDb scans are not covered by the eligible scan manifest")
    missing_eligible_radn = eligible_scan_ids - set(scan_radn)
    if missing_eligible_radn:
        raise ValueError(f"Missing RadN for {len(missing_eligible_radn)} eligible scans")
    # Verify source-table counts against published train-fold counts. The 58 held-out
    # scans in the original paper account for the difference to whole-cohort counts.
    radn_all = {int(k): int(v) for k, v in scan_readers.RadN.value_counts().sort_index().items()}
    candidate_radn = {int(k): int(v) for k, v in scan_readers[
        scan_readers.LNDbID.isin(candidate_scan_ids)].RadN.value_counts().sort_index().items()}
    raw_scan_raters = raw.groupby("LNDbID").RadID.nunique()
    observed_readers_match = int(sum(
        int(raw_scan_raters.get(scan, 0)) == int(scan_radn[scan]) for scan in candidate_scan_ids
    ))
    source_counts = {
        "current_cache_rows": int(len(metadata)),
        "current_cache_candidate_scans": int(metadata.LNDbID.nunique()),
        "eligible_image_scans": int(len(eligible_scan_ids)),
        "eligible_scans_with_no_cached_findings": int(len(eligible_scan_ids - candidate_scan_ids)),
        "trainCTs_rows": int(len(scan_readers)),
        "RadN_distribution_train_table": radn_all,
        "RadN_distribution_candidate_scans": candidate_radn,
        "candidate_scans_with_at_least_one_raw_annotation_rater_per_RadN": observed_readers_match,
        "candidate_scans_with_raw_annotation_rater_count_mismatch": int(len(candidate_scan_ids) - observed_readers_match),
        "raw_annotation_rows": int(len(raw)),
        "merged_source_findings": int(len(merged)),
        "merged_raw_vote_crosswalk_complete_findings": int(enriched.vote_map_complete.sum()),
        "merged_findings_missing_or_ambiguous_vote_mapping": int((~enriched.vote_map_complete).sum()),
        "AgrLevel_matches_raw_positive_vote_count": int(enriched.AgrLevel_equals_raw_nodule_votes.sum()),
        "merged_class_supported_by_raw_votes": int(enriched.merged_class_supported_by_raw_votes.sum()),
        "source_Nodule_counts": {int(k): int(v) for k, v in merged.Nodule.value_counts().sort_index().items()},
        "candidate_cache_Nodule_counts": {int(k): int(v) for k, v in metadata.class_label.value_counts().sort_index().items()},
        "candidate_radn_scan_ids_missing": int(len(missing_radn)),
    }
    return metadata, merged, raw, scan_readers, enriched, source_counts


def load_luna_reference(args: argparse.Namespace) -> dict[str, Any]:
    """Aggregate the local LUNA16 annotation references without exposing rows."""
    if not args.luna_annotations.is_file() or not args.luna_excluded.is_file():
        raise FileNotFoundError("LUNA16 annotations.csv/annotations_excluded.csv are required for the protocol audit")
    annotations = pd.read_csv(args.luna_annotations, usecols=["seriesuid", "diameter_mm"])
    excluded = pd.read_csv(args.luna_excluded, usecols=["seriesuid", "diameter_mm"])
    diam = pd.to_numeric(annotations["diameter_mm"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(diam).all() or np.any(diam <= 0):
        raise ValueError("LUNA annotations contain invalid diameter_mm")
    return {
        "annotation_csv": str(args.luna_annotations.resolve()),
        "excluded_annotation_csv": str(args.luna_excluded.resolve()),
        "consensus_positive_annotations": int(len(annotations)),
        "consensus_positive_scans": int(annotations["seriesuid"].nunique()),
        "diameter_mm_summary": {
            "min": float(np.min(diam)), "q25": float(np.quantile(diam, 0.25)),
            "median": float(np.median(diam)), "q75": float(np.quantile(diam, 0.75)),
            "max": float(np.max(diam)),
        },
        "excluded_annotation_rows": int(len(excluded)),
        "excluded_diameter_mm_nonmissing": int(pd.to_numeric(excluded["diameter_mm"], errors="coerce").notna().sum()),
        "annotation_size_semantics": "official annotations.csv provides diameter_mm for LUNA16 reference nodules; this is not volume-equivalent diameter",
    }


def cohort_summaries(audit: pd.DataFrame, masks: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = audit["class_label"].to_numpy(dtype=np.int64)
    rows = []
    size_rows = []
    agreement_rows = []
    for name, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        y = labels[mask]
        part = audit.loc[mask]
        excluded = ~mask
        size_excluded = (labels == 1) & ~np.asarray(masks["H1"], dtype=bool)
        agreement_excluded = ~np.asarray(masks["H2"], dtype=bool)
        unknown_size = (labels == 1) & audit["size_status"].astype(str).str.contains("unknown|sentinel").to_numpy()
        below_size = (labels == 1) & (audit["size_status"].to_numpy() == "approx_below_3mm")
        if name == "H0":
            reason_size = np.zeros(len(labels), dtype=bool)
            reason_agreement = np.zeros(len(labels), dtype=bool)
        elif name == "H1":
            reason_size = size_excluded
            reason_agreement = np.zeros(len(labels), dtype=bool)
        elif name == "H2":
            reason_size = np.zeros(len(labels), dtype=bool)
            reason_agreement = agreement_excluded
        elif name == "H3":
            reason_size = size_excluded
            reason_agreement = agreement_excluded
        else:  # H4 is the strict-consensus tier.
            reason_size = np.zeros(len(labels), dtype=bool)
            reason_agreement = ~np.asarray(masks["H4"], dtype=bool)
        part_radn = part[["LNDbID", "n_radiologists_scan_RadN"]].drop_duplicates("LNDbID")
        rows.append({
            "hypothesis": name,
            "eligible": bool(np.any(mask)),
            "n_candidates": int(mask.sum()),
            "n_scans": int(part["LNDbID"].nunique()),
            "positive_findings": int(np.sum(y == 1)),
            "negative_findings": int(np.sum(y == 0)),
            "excluded_from_H0": int(excluded.sum()),
            "excluded_size_below_3mm_approx": int(np.sum(excluded & reason_size & below_size)),
            "excluded_positive_size_unknown_or_sentinel": int(np.sum(excluded & reason_size & unknown_size)),
            "excluded_for_agreement_or_vote_mapping": int(np.sum(excluded & reason_agreement)),
            "excluded_by_both_size_and_agreement": int(np.sum(excluded & reason_size & reason_agreement)),
            "radn_1_scans": int((part_radn["n_radiologists_scan_RadN"] == 1).sum()),
            "radn_2_scans": int((part_radn["n_radiologists_scan_RadN"] == 2).sum()),
            "radn_3_scans": int((part_radn["n_radiologists_scan_RadN"] == 3).sum()),
        })
        for size_status, group in part[part["class_label"] == 1].groupby("size_status", dropna=False):
            size_rows.append({"hypothesis": name, "size_status": str(size_status), "n_positive": int(len(group))})
        fraction = part["class_vote_fraction_of_scan_readers"].to_numpy(dtype=float)
        categories = np.full(len(part), "unknown", dtype=object)
        finite = np.isfinite(fraction)
        categories[finite & (fraction <= 0.0)] = "0_votes"
        categories[finite & (fraction > 0.0) & (fraction < AGREEMENT_RATIO)] = "positive_fraction_below_75pct"
        categories[finite & (fraction + 1e-12 >= AGREEMENT_RATIO) & (fraction < 1.0 - 1e-12)] = "at_least_75pct_not_unanimous"
        categories[finite & (fraction >= 1.0 - 1e-12)] = "unanimous"
        for label in (0, 1):
            for category in ("0_votes", "positive_fraction_below_75pct", "at_least_75pct_not_unanimous", "unanimous", "unknown"):
                agreement_rows.append({
                    "hypothesis": name, "class_label": int(label), "class_vote_fraction_group": category,
                    "n_findings": int(np.sum((part["class_label"].to_numpy(dtype=int) == label) & (categories == category))),
                })
    return pd.DataFrame(rows), pd.DataFrame(size_rows), pd.DataFrame(agreement_rows)


def load_fewshot_fold_manifest(n_rows: int, groups: np.ndarray) -> pd.DataFrame:
    path = PROJECT_ROOT / "runs/experiment30_fewshot/outer_fold_assignments.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = pd.read_csv(path, usecols=["row_index", "fold"])
    manifest["row_index"] = pd.to_numeric(manifest["row_index"], errors="raise").astype(np.int64)
    manifest["fold"] = pd.to_numeric(manifest["fold"], errors="raise").astype(np.int64)
    manifest = manifest.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(manifest["row_index"].to_numpy(), np.arange(n_rows)):
        raise ValueError("E30 fold manifest does not cover the cache row_index set")
    group_frame = pd.DataFrame({"LNDbID": np.asarray(groups).astype(str), "fold": manifest["fold"]})
    if group_frame.groupby("LNDbID")["fold"].nunique().max() != 1:
        raise ValueError("E30 saved outer folds split an LNDbID scan")
    return manifest


def methods_for_subset(labels: np.ndarray, mask: np.ndarray, scores: dict[str, np.ndarray],
                       fewshot_by_seed: np.ndarray, fewshot_seeds: list[int],
                       hypothesis: str, thresholds: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = np.asarray(labels, dtype=np.int64)[mask]
    metrics_rows: list[dict[str, Any]] = []
    fewshot_seed_rows: list[dict[str, Any]] = []
    for method, all_scores in scores.items():
        p = np.asarray(all_scores, dtype=np.float64)[mask]
        threshold = float(thresholds.get(method, 0.5))
        base = bernoulli_metrics(y, p, threshold)
        result = dict(base)
        result["roc_auc_mean_probability"] = base["roc_auc"]
        result["average_precision_mean_probability"] = base["average_precision"]
        result.update({"hypothesis": hypothesis, "method": method, "score_aggregation": "single saved score"})
        if method == "fewshot_zoom_in_40":
            per_seed = []
            for seed, seed_scores in zip(fewshot_seeds, fewshot_by_seed):
                seed_metric = bernoulli_metrics(y, np.asarray(seed_scores, dtype=float)[mask], threshold)
                per_seed.append(seed_metric)
                fewshot_seed_rows.append({"hypothesis": hypothesis, "seed": int(seed), **seed_metric})
            for key in ("roc_auc", "average_precision", "sensitivity_at_threshold", "specificity_at_threshold",
                        "sensitivity_at_90pct_specificity", "sensitivity_at_95pct_specificity"):
                vals = np.asarray([entry[key] for entry in per_seed if entry[key] is not None], dtype=float)
                result[key] = float(vals.mean()) if len(vals) else None
                result[f"{key}_seed_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else (0.0 if len(vals) == 1 else None)
            # Confusion counts use the mean of seed probabilities; model ranking summaries are
            # the mean of the per-seed held-out metrics above.
            mean_p = np.asarray(scores[method], dtype=float)[mask]
            point = bernoulli_metrics(y, mean_p, threshold)
            for key in ("tp", "fp", "fn", "tn", "n", "positive_count", "negative_count"):
                result[key] = point[key]
            result["roc_auc_mean_probability"] = point["roc_auc"]
            result["average_precision_mean_probability"] = point["average_precision"]
            result["score_aggregation"] = "AUC/AP are seed means; threshold counts and paired bootstrap use mean probability across 20 saved E30 seeds"
        else:
            for key in ("roc_auc", "average_precision", "sensitivity_at_threshold", "specificity_at_threshold",
                        "sensitivity_at_90pct_specificity", "sensitivity_at_95pct_specificity"):
                result[f"{key}_seed_sd"] = 0.0 if result[key] is not None else None
        metrics_rows.append(result)
    return pd.DataFrame(metrics_rows), pd.DataFrame(fewshot_seed_rows)


def summarize_size_and_protocol(audit: pd.DataFrame, luna_summary: dict[str, Any]) -> dict[str, Any]:
    positives = audit[audit["class_label"] == 1]
    negatives = audit[audit["class_label"] == 0]
    status_counts = {str(k): int(v) for k, v in positives["size_status"].value_counts(dropna=False).items()}
    d_eq = positives["volume_equivalent_diameter_approx_mm"].to_numpy(dtype=float)
    valid = np.isfinite(d_eq)
    measured = d_eq[valid]
    return {
        "luna16": luna_summary,
        "lndb_target": {
            "candidate_rows": int(len(audit)), "candidate_bearing_scans": int(audit["LNDbID"].nunique()),
            "positive_findings": int(len(positives)), "negative_findings": int(len(negatives)),
            "positive_size_status_counts": status_counts,
            "positive_volume_equivalent_diameter_mm_summary_for_non_sentinel_rows": (
                {"n": int(len(measured)), "min": float(np.min(measured)),
                 "q25": float(np.quantile(measured, 0.25)), "median": float(np.median(measured)),
                 "q75": float(np.quantile(measured, 0.75)), "max": float(np.max(measured))}
                if len(measured) else None
            ),
            "volume_sentinel_value_mm3": float(VOLUME_3MM_SPHERE_MM3),
            "volume_units_evidence": "LNDb official Evaluation uses volume thresholds in mm^3 and states volumes come from segmentation; local Volume values include a 3-mm-sphere sentinel and no local segmentation masks are available.",
            "volume_equivalent_diameter_is_approximate": True,
            "negative_volume_used_as_size": False,
            "local_segmentation_masks_available": False,
        },
    }


def build_failure_analysis(audit: pd.DataFrame, masks: dict[str, np.ndarray], scores: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = audit["class_label"].to_numpy(dtype=np.int64)
    p = np.asarray(scores["original_mgi_cnn"], dtype=float)
    pred = p >= 0.5
    fn = (y == 1) & ~pred
    fp = (y == 0) & pred
    high_conf_fn = (y == 1) & (p < 0.01)
    status_rows = []
    for name, mask in masks.items():
        m = np.asarray(mask, dtype=bool)
        positives = (y == 1) & m
        status_rows.append({
            "hypothesis": name,
            "eligible_positive_findings": int(positives.sum()),
            "eligible_negative_findings": int(np.sum((y == 0) & m)),
            "false_negatives_original_at_0_5": int(np.sum(fn & m)),
            "false_positive_original_at_0_5": int(np.sum(fp & m)),
            "high_confidence_false_negatives_p_lt_0.01": int(np.sum(high_conf_fn & m)),
            "excluded_high_confidence_false_negatives_vs_H0": int(np.sum(high_conf_fn & ~m)),
        })

    size_rows = []
    for size_status, part in audit[(y == 1)].groupby("size_status", dropna=False):
        idx = part.index.to_numpy(dtype=np.int64)
        n = len(idx)
        fn_count = int(np.sum(fn[idx]))
        size_rows.append({
            "analysis": "original classifier FN rate by positive size-status",
            "stratum": str(size_status), "n_positive_findings": n,
            "false_negatives_at_0_5": fn_count,
            "false_negative_rate": float(fn_count / n) if n else None,
        })
    agreement_rows = []
    fraction = audit["class_vote_fraction_of_scan_readers"].to_numpy(dtype=float)
    vote_group = np.full(len(y), "unknown", dtype=object)
    finite = np.isfinite(fraction)
    vote_group[finite & (fraction <= 0)] = "0"
    vote_group[finite & (fraction > 0) & (fraction < AGREEMENT_RATIO)] = "positive_fraction_below_75pct"
    vote_group[finite & (fraction + 1e-12 >= AGREEMENT_RATIO) & (fraction < 1 - 1e-12)] = "at_least_75pct_not_unanimous"
    vote_group[finite & (fraction >= 1 - 1e-12)] = "unanimous"
    for group_name in ("0", "positive_fraction_below_75pct", "at_least_75pct_not_unanimous", "unanimous", "unknown"):
        idx = np.flatnonzero((y == 1) & (vote_group == group_name))
        fn_count = int(np.sum(fn[idx]))
        agreement_rows.append({
            "analysis": "original classifier FN rate by positive class-vote fraction",
            "stratum": group_name, "n_positive_findings": int(len(idx)),
            "false_negatives_at_0_5": fn_count,
            "false_negative_rate": float(fn_count / len(idx)) if len(idx) else None,
        })
    return pd.DataFrame(status_rows), pd.DataFrame(size_rows + agreement_rows)


def build_reference_manifest() -> pd.DataFrame:
    expected = {
        "original_mgi_cnn": 0.6893,
        "online_tent": 0.6733,
        "frozen_bn_tent": 0.6898,
        "mc_dropout_k10": 0.6979,
        "mc_dropout_k20": 0.6979,
        "mc_dropout_k50": 0.6979,
        "fusion_logistic_regression": 0.7408,
        "linear_svm": 0.7601,
        "fewshot_zoom_in_40": 0.8392,
        "supervised_zoom_in_probe": 0.8540,
    }
    return pd.DataFrame([{"method": name, "reference_h0_roc_auc": value}
                         for name, value in expected.items()])


def make_run_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": 33,
        "study": "Cross-dataset annotation harmonization; post-hoc re-evaluation only",
        "inputs": {
            "candidate_cache": str(args.metadata.resolve()),
            "derived_gt": str(args.derived_ground_truth.resolve()),
            "raw_annotations": str(args.raw_annotations.resolve()),
            "merged_annotations": str(args.merged_annotations.resolve()),
            "scan_reader_counts": str(args.scan_readers.resolve()),
            "luna_annotations": str(args.luna_annotations.resolve()),
            "luna_excluded_annotations": str(args.luna_excluded.resolve()),
        },
        "hypotheses": {
            "H0": "original candidate-level binary labels, no filtering",
            "H1": "negatives unchanged; positives retained only with non-sentinel volume-equivalent diameter >=3mm; unknown/sentinel size excluded as unknown",
            "H2": "class-specific raw-rater votes / per-scan RadN >=0.75; no relabeling",
            "H3": "H1 AND H2",
            "H4": "class-specific unanimous raw-rater votes / RadN ==1.0",
        },
        "size": {
            "volume_units": "interpreted as mm^3 from official LNDb volume-based evaluation; no local masks, so volume-equivalent diameter is approximate",
            "volume_sentinel_mm3": float(VOLUME_3MM_SPHERE_MM3),
            "sentinel_policy": "exact 3mm-sphere volume is treated as unknown/censored, not as a measured diameter",
            "negative_volume_used": False,
        },
        "agreement": {
            "reader_denominator": "per-scan RadN from trainCTs.csv",
            "agreement_field": "verified against raw per-radiologist Nodule votes when crosswalk is complete; do not use AgrLevel alone for negative findings",
            "ratio_threshold": AGREEMENT_RATIO,
            "strict_consensus_threshold": 1.0,
        },
        "predictions": "existing held-out/source predictions only; no E20/E30 head retraining; no CNN retraining",
        "binary_thresholds": {"default_probability_threshold": 0.5, "linear_svm_decision_function_boundary": 0.0},
        "bootstrap": {"requested_valid_replicates": int(args.bootstrap_replicates),
                      "seed": int(args.bootstrap_seed), "resampling_unit": "LNDbID cluster"},
        "criteria_frozen_before_model_scores": True,
        "no_threshold_or_cohort_selection_by_target_AUC": True,
        "limitations": [
            "LNDb is a repeated exploratory 42-scan candidate-level cohort, not full detection/FROC/CPM.",
            "Volume-equivalent diameter is not the maximum in-plane diameter used by the LNDb annotation rule or necessarily the LUNA16 diameter definition.",
            "Missing/centroid-only size evidence is unknown, not below-threshold and never relabeled negative.",
        ],
    }


def write_method_scores_unlabeled(path: Path, metadata: pd.DataFrame,
                                  scores: dict[str, np.ndarray]) -> None:
    frame = metadata[["row_index", "LNDbID", "FindingID"]].copy()
    for name, value in scores.items():
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (len(frame),) or not np.isfinite(array).all():
            raise ValueError(f"Invalid score vector for {name}")
        frame[name] = array
    atomic_csv(path, frame)


def evaluate_all_hypotheses(audit: pd.DataFrame, masks: dict[str, np.ndarray],
                            scores: dict[str, np.ndarray], fewshot_by_seed: np.ndarray,
                            fewshot_seeds: list[int], thresholds: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = audit["class_label"].to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []
    fewshot_seed_rows: list[dict[str, Any]] = []
    for hypothesis, mask in masks.items():
        result, fewshot_rows = methods_for_subset(
            labels, mask, scores, fewshot_by_seed, fewshot_seeds, hypothesis, thresholds
        )
        rows.extend(result.to_dict("records"))
        fewshot_seed_rows.extend(fewshot_rows.to_dict("records"))
    results = pd.DataFrame(rows)
    # Maintain the reference AUCs as audit context only; never use them to filter or tune.
    reference = build_reference_manifest()
    results = results.merge(reference, on="method", how="left", validate="many_to_one")
    results["h0_auc_difference_from_reference"] = results["roc_auc"] - results["reference_h0_roc_auc"]
    return results, pd.DataFrame(fewshot_seed_rows)


def flatten_bootstrap(bootstrap: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison, metrics in bootstrap.get("comparisons", {}).items():
        for metric, result in metrics.items():
            ci = result.get("ci_95")
            rows.append({
                "scope": scope, "comparison": comparison, "metric": metric,
                "difference": result.get("difference_vs_reference", result.get("difference_candidate_minus_reference")),
                "ci_95_low": ci[0] if ci else None,
                "ci_95_high": ci[1] if ci else None,
                "valid_replicates": result.get("valid_replicates"),
                "replicates_requested": result.get("replicates_requested"),
                "attempts": result.get("attempts"),
                "status": bootstrap.get("status", "ok"),
            })
    return rows


def run_bootstraps(labels: np.ndarray, groups: np.ndarray, scores: dict[str, np.ndarray],
                   masks: dict[str, np.ndarray], reps: int, seed: int) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    within: dict[str, Any] = {}
    between: dict[str, Any] = {}
    flat: list[dict[str, Any]] = []
    for index, (hypothesis, mask) in enumerate(masks.items()):
        result = bootstrap_method_differences(
            labels, groups, scores, mask, "original_mgi_cnn", reps, seed + index * 101
        )
        within[hypothesis] = result
        flat.extend(flatten_bootstrap(result, f"within_{hypothesis}_vs_original"))
    for index, hypothesis in enumerate(("H1", "H2", "H3", "H4"), start=1):
        result = bootstrap_subset_differences(
            labels, groups, scores, masks["H0"], masks[hypothesis],
            reps, seed + 10_000 + index * 101,
        )
        between[hypothesis] = result
        flat.extend(flatten_bootstrap(result, f"{hypothesis}_minus_H0"))
    return within, between, pd.DataFrame(flat)


def pretty_method(name: str) -> str:
    return {
        "original_mgi_cnn": "Original MGI-CNN",
        "online_tent": "Online TENT",
        "frozen_bn_tent": "Frozen-BN TENT",
        "mc_dropout_k10": "MC Dropout K=10",
        "mc_dropout_k20": "MC Dropout K=20",
        "mc_dropout_k50": "MC Dropout K=50",
        "fusion_logistic_regression": "Fusion Logistic Regression",
        "linear_svm": "Linear SVM",
        "fewshot_zoom_in_40": "Few-shot Zoom-in LR (40/class)",
        "supervised_zoom_in_probe": "Supervised Zoom-in probe",
    }.get(name, name.replace("_", " "))


def plot_protocol_comparison(output: Path, luna_summary: dict[str, Any],
                             source_summary: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    luna = [
        "888 source scans; LIDC-IDRI subset",
        "4 thoracic radiologists per scan",
        "Two-stage: blinded reads, then independent review; no forced consensus",
        "Positive reference: nodule >=3 mm and at least 3/4 reader annotations",
        "<3 mm, non-nodules, and <3-reader nodules are irrelevant findings, not negatives",
        "Published diameter_mm / world-mm coordinates; contour-derived diameter",
    ]
    lndb = [
        f"{source_summary['eligible_image_scans']} locally eligible scans; 42 with cached findings",
        "Five-reader pool; each scan read by RadN=1-3 readers",
        "Single-blind; no inter-reader consensus/review",
        "Three annotation classes: >=3 mm nodule, <3 mm nodule, non-nodule",
        "Current project binary target is Nodule 1 vs 0; all Nodule=1 sizes/agreements included in H0",
        "World-mm coordinates; >=3 mm segmented, smaller/non-nodules centroid-only",
    ]
    labels = ["Cohort", "Reviewers", "Review process", "Positive policy", "Other findings", "Size/coordinates"]
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    ax.axis("off")
    table = ax.table(
        cellText=[[labels[i], luna[i], lndb[i]] for i in range(len(labels))],
        colLabels=["Dimension", "LUNA16", "LNDb"],
        colColours=["#e7e7e7", "#257de0", "#f47230"],
        cellLoc="left", colLoc="center", colWidths=[0.17, 0.40, 0.43],
        bbox=[0.0, 0.02, 1.0, 0.95],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d4d4d4")
        if row == 0:
            cell.set_text_props(color="white" if col > 0 else "#191919", weight="bold")
        elif col == 0:
            cell.set_facecolor("#f5f5f5")
            cell.set_text_props(weight="bold", color="#191919")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#fafafa")
            cell.set_text_props(color="#191919")
    ax.set_title("Annotation protocols differ in eligibility and review design", pad=10, fontsize=13)
    fig.tight_layout()
    fig.savefig(output / "annotation_protocol_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cohort_composition(output: Path, cohort_summary: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    frame = cohort_summary.set_index("hypothesis").reindex(["H0", "H1", "H2", "H3", "H4"])
    x = np.arange(len(frame))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    pos = ax.bar(x - width / 2, frame["positive_findings"], width,
                 color="#257de0", label="Positive nodules")
    neg = ax.bar(x + width / 2, frame["negative_findings"], width,
                 color="#f47230", label="Negative non-nodules")
    ax.bar_label(pos, padding=2, fontsize=8)
    ax.bar_label(neg, padding=2, fontsize=8)
    ax.set_xticks(x, [f"{h}\n({int(n)} eligible)" if pd.notna(n) else h
                      for h, n in zip(frame.index, frame["n_candidates"])])
    ax.set_ylabel("Finding-centered candidates")
    ax.set_title("Eligible cohort composition by predeclared harmonization tier")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "cohort_composition_by_hypothesis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_size_distributions(output: Path, audit: pd.DataFrame, luna_summary: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    positive = audit[(audit["class_label"] == 1) & np.isfinite(audit["volume_equivalent_diameter_approx_mm"])]
    lndb_d = positive["volume_equivalent_diameter_approx_mm"].to_numpy(dtype=float)
    luna = pd.read_csv(LUNA_ANNOTATIONS, usecols=["diameter_mm"])
    luna_d = pd.to_numeric(luna["diameter_mm"], errors="raise").to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    axes[0].hist(luna_d, bins=24, color="#257de0", alpha=0.88)
    axes[0].axvline(3.0, color="#dc3c3d", linewidth=1.7, label="3 mm reference")
    axes[0].set_title("LUNA16 supplied diameter_mm")
    axes[0].set_xlabel("LUNA16 annotated diameter (mm)")
    axes[0].set_ylabel("Nodule count")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#e7e7e7", linewidth=0.8)
    if len(lndb_d):
        axes[1].hist(lndb_d, bins=24, color="#f47230", alpha=0.88)
        axes[1].axvline(3.0, color="#dc3c3d", linewidth=1.7, label="Approximate 3 mm cutoff")
        axes[1].legend(frameon=False)
    else:
        axes[1].text(0.5, 0.5, "No measured positive volumes", ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set_title("LNDb volume-equivalent diameter (approx.)")
    axes[1].set_xlabel("d_eq from Volume (mm; sentinel values excluded)")
    axes[1].set_ylabel("Finding count")
    axes[1].grid(axis="y", color="#e7e7e7", linewidth=0.8)
    fig.suptitle("Size distributions use different definitions; panels are not a direct equivalence test")
    fig.tight_layout()
    fig.savefig(output / "nodule_size_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_agreement_distribution(output: Path, audit: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    groups = ["0", "positive_fraction_below_75pct", "at_least_75pct_not_unanimous", "unanimous", "unknown"]
    fraction = audit["class_vote_fraction_of_scan_readers"].to_numpy(dtype=float)
    labels = audit["class_label"].to_numpy(dtype=int)
    category = np.full(len(audit), "unknown", dtype=object)
    finite = np.isfinite(fraction)
    category[finite & (fraction <= 0)] = "0"
    category[finite & (fraction > 0) & (fraction < AGREEMENT_RATIO)] = "positive_fraction_below_75pct"
    category[finite & (fraction + 1e-12 >= AGREEMENT_RATIO) & (fraction < 1 - 1e-12)] = "at_least_75pct_not_unanimous"
    category[finite & (fraction >= 1 - 1e-12)] = "unanimous"
    x = np.arange(len(groups))
    width = 0.36
    pos = [int(np.sum((labels == 1) & (category == name))) for name in groups]
    neg = [int(np.sum((labels == 0) & (category == name))) for name in groups]
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    pos_bars = ax.bar(x - width / 2, pos, width, color="#257de0", label="Nodule label=1")
    neg_bars = ax.bar(x + width / 2, neg, width, color="#f47230", label="Non-nodule label=0")
    ax.bar_label(pos_bars, padding=2, fontsize=8)
    ax.bar_label(neg_bars, padding=2, fontsize=8)
    ax.set_xticks(x, ["0 votes", "<75%", "75% to <100%", "Unanimous", "Unknown"])
    ax.set_ylabel("Finding count")
    ax.set_title("Class-specific reader support in the current LNDb annotations")
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "radiologist_agreement_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(output: Path, labels: np.ndarray, masks: dict[str, np.ndarray],
                        scores: dict[str, np.ndarray]) -> None:
    from sklearn.metrics import roc_curve, roc_auc_score
    import matplotlib.pyplot as plt

    methods = ("original_mgi_cnn", "fusion_logistic_regression", "linear_svm")
    colors = {"original_mgi_cnn": "#257de0", "fusion_logistic_regression": "#f47230", "linear_svm": "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, hypothesis in zip(axes, ("H0", "H1")):
        mask = masks[hypothesis]
        y = np.asarray(labels)[mask]
        if np.unique(y).size < 2:
            ax.text(0.5, 0.5, f"{hypothesis} has one class; ROC unavailable", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        for method in methods:
            p = scores[method][mask]
            fpr, tpr, _ = roc_curve(y, p)
            auc = roc_auc_score(y, p)
            ax.plot(fpr, tpr, color=colors[method], linewidth=1.8,
                    label=f"{pretty_method(method)} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#9c9c9c", linestyle="--", linewidth=1.0, label="Chance")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("False-positive rate")
        ax.set_ylabel("True-positive rate")
        ax.set_title(f"{hypothesis}: n={int(mask.sum())}")
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Original and source-trained heads on original vs size-filtered cohorts")
    fig.tight_layout()
    fig.savefig(output / "roc_h0_vs_h1.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_method_auc(output: Path, result_table: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    hypotheses = ["H0", "H1", "H2", "H3", "H4"]
    methods = list(result_table["method"].drop_duplicates())
    ncols = 5
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 3.1 * nrows), squeeze=False)
    for i, method in enumerate(methods):
        ax = axes.flat[i]
        part = result_table[result_table["method"] == method].set_index("hypothesis").reindex(hypotheses)
        y = pd.to_numeric(part["roc_auc"], errors="coerce").to_numpy(dtype=float)
        ax.plot(np.arange(len(hypotheses)), y, color="#257de0", marker="o", linewidth=1.7, markersize=5)
        ax.set_xticks(np.arange(len(hypotheses)), hypotheses)
        ax.set_ylim(0, 1)
        ax.set_title(pretty_method(method), fontsize=8)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_ylabel("ROC-AUC")
    for ax in axes.flat[len(methods):]:
        ax.set_axis_off()
    fig.suptitle("Classifier ranking across predeclared harmonization tiers")
    fig.tight_layout()
    fig.savefig(output / "model_auc_across_hypotheses.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_failure_analysis(output: Path, failure_size: pd.DataFrame,
                          failure_agreement: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax, frame, title in zip(axes, (failure_size, failure_agreement),
                                ("False negatives by positive size evidence", "False negatives by reader support")):
        frame = frame.copy()
        frame["false_negative_rate"] = pd.to_numeric(frame["false_negative_rate"], errors="coerce")
        frame = frame[frame["analysis"].notna() & frame["false_negative_rate"].notna()]
        if frame.empty:
            ax.text(0.5, 0.5, "No eligible strata", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        labels = frame["stratum"].astype(str).tolist()
        values = frame["false_negative_rate"].to_numpy(dtype=float)
        bars = ax.bar(np.arange(len(frame)), values, color="#257de0", width=0.62)
        ax.bar_label(bars, labels=[f"{v:.2f}\n(n={n})" for v, n in zip(values, frame["n_positive_findings"])],
                     padding=2, fontsize=7)
        ax.set_xticks(np.arange(len(frame)), labels, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("False-negative rate at p=0.5")
        ax.set_title(title)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    fig.suptitle("Descriptive failure analysis; association is not causal")
    fig.tight_layout()
    fig.savefig(output / "false_negatives_by_size_and_agreement.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def representative_rows(audit: pd.DataFrame, scores: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> list[tuple[str, int]]:
    y = audit["class_label"].to_numpy(dtype=int)
    original = np.asarray(scores["original_mgi_cnn"], dtype=float)
    selections: list[tuple[str, int]] = []
    candidates = np.flatnonzero((y == 1) & masks["H1"])
    if len(candidates):
        sizes = audit["volume_equivalent_diameter_approx_mm"].to_numpy(dtype=float)
        finite = candidates[np.isfinite(sizes[candidates])]
        if len(finite):
            row = int(finite[np.argmin(np.abs(sizes[finite] - np.median(sizes[finite])))])
            selections.append(("retained positive · approximate d_eq", row))
    unknown_size = np.flatnonzero((y == 1) & audit["size_status"].astype(str).str.contains("unknown|sentinel").to_numpy())
    if len(unknown_size):
        selections.append(("excluded positive · size sentinel/unknown", int(unknown_size[0])))
    low_agreement = np.flatnonzero((y == 1) & ~masks["H2"])
    if len(low_agreement):
        selections.append(("excluded positive · below agreement tier", int(low_agreement[0])))
    high_conf_fn = np.flatnonzero((y == 1) & (original < 0.01))
    if len(high_conf_fn):
        selections.append(("high-confidence false negative · p<0.01", int(high_conf_fn[0])))
    negative = np.flatnonzero(y == 0)
    if len(negative):
        selections.append(("original negative finding", int(negative[0])))
    # Avoid showing the same row more than once when exclusion criteria overlap.
    dedup: list[tuple[str, int]] = []
    seen: set[int] = set()
    for title, row in selections:
        if row not in seen:
            dedup.append((title, row))
            seen.add(row)
    return dedup


def plot_representative_patches(output: Path, inputs_path: Path, audit: pd.DataFrame,
                                scores: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    selections = representative_rows(audit, scores, masks)
    if not selections:
        return
    inputs = np.load(inputs_path, mmap_mode="r")
    fig, axes = plt.subplots(len(selections), 3, figsize=(10.0, 2.15 * len(selections)), squeeze=False)
    labels = audit["class_label"].to_numpy(dtype=int)
    for i, (title, row) in enumerate(selections):
        patch = np.asarray(inputs[row], dtype=np.float32)
        for view in range(3):
            axes[i, view].imshow(patch[view, 2], cmap="gray")
            axes[i, view].set_xticks([])
            axes[i, view].set_yticks([])
            axes[i, view].set_title(("Bottom", "Middle", "Top")[view], fontsize=9)
        axes[i, 0].text(-0.08, 0.5, f"{title}\nlabel={labels[row]}, p={scores['original_mgi_cnn'][row]:.3f}",
                        transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8, clip_on=False)
    fig.suptitle("Representative cached finding-centered LNDb patches (no identifiers shown)", y=0.995)
    fig.subplots_adjust(left=0.25, right=0.99, top=0.97, bottom=0.02, wspace=0.08, hspace=0.34)
    fig.savefig(output / "representative_retained_excluded_patches.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def protect_root_deliverables(resume: bool) -> None:
    existing = [path for path in (ROOT_AUDIT, ROOT_RESULTS, ROOT_REPORT) if path.exists()]
    if existing and not resume:
        raise FileExistsError("Refusing to overwrite existing E33 deliverable(s): "
                              + ", ".join(str(path) for path in existing))


def attach_bootstrap_intervals(results: pd.DataFrame,
                               within: dict[str, Any]) -> pd.DataFrame:
    frame = results.copy()
    for metric in ("roc_auc", "average_precision"):
        frame[f"{metric}_paired_diff_vs_original"] = np.nan
        frame[f"{metric}_ci95_low_vs_original"] = np.nan
        frame[f"{metric}_ci95_high_vs_original"] = np.nan
        for hypothesis, summary in within.items():
            comparisons = summary.get("comparisons", {})
            for method, metrics in comparisons.items():
                if metric not in metrics:
                    continue
                row_mask = (frame["hypothesis"] == hypothesis) & (frame["method"] == method)
                ci = metrics[metric].get("ci_95")
                frame.loc[row_mask, f"{metric}_paired_diff_vs_original"] = metrics[metric].get("difference_vs_reference")
                if ci:
                    frame.loc[row_mask, f"{metric}_ci95_low_vs_original"] = ci[0]
                    frame.loc[row_mask, f"{metric}_ci95_high_vs_original"] = ci[1]
    return frame


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    config = make_run_config(args)
    output = prepare_output(args.output_dir, args.resume, config)
    protect_root_deliverables(args.resume)

    # Annotation audit and cohort masks are written before any model-score table is read.
    metadata, merged, raw, scan_readers, merged_votes, source_counts = load_source_annotations(args)
    luna_summary = load_luna_reference(args)
    # Attach the validated raw-rater vote audit to cached candidate rows by exact keys.
    candidate_source = merged_votes.set_index(["LNDbID", "FindingID"])
    candidate_audit = pd.DataFrame([
        candidate_source.loc[(int(row.LNDbID), int(row.FindingID))].to_dict()
        for row in metadata.itertuples(index=False)
    ])
    candidate_audit["row_index"] = metadata["row_index"].to_numpy(dtype=np.int64)
    candidate_audit["LNDbID"] = metadata["LNDbID"].to_numpy(dtype=np.int64)
    candidate_audit["FindingID"] = metadata["FindingID"].to_numpy(dtype=np.int64)
    candidate_audit["class_label"] = metadata["class_label"].to_numpy(dtype=np.int64)
    candidate_audit["AgrLevel_cache"] = metadata["AgrLevel"].to_numpy(dtype=np.int64)
    if not np.array_equal(candidate_audit["nodule_label_merged"].to_numpy(dtype=np.int64),
                          metadata["class_label"].to_numpy(dtype=np.int64)):
        raise ValueError("Target class_label and source merged Nodule label differ")
    if not np.array_equal(candidate_audit["AgrLevel_raw"].to_numpy(dtype=np.int64),
                          metadata["AgrLevel"].to_numpy(dtype=np.int64)):
        raise ValueError("Target AgrLevel and source merged AgrLevel differ")
    masks, candidate_audit = derive_hypothesis_masks(metadata, candidate_audit)
    cohort_summary, size_distribution, agreement_distribution = cohort_summaries(candidate_audit, masks)
    h2_h4_identical = bool(np.array_equal(masks["H2"], masks["H4"]))
    atomic_json(output / "annotation_source_audit.json", {
        **source_counts,
        "luna16_reference": luna_summary,
        "lndb_local_observations": {
            "volume_sentinel_mm3": float(VOLUME_3MM_SPHERE_MM3),
            "volume_sentinel_note": "Repeated sentinel-like values are marked unknown; non-nodule Volume is never used as size.",
            "local_masks_found": False,
            "agreement_fraction_source": "matched raw Nodule votes / per-scan RadN",
            "AgrLevel_interpretation": "checked against positive raw-reader votes; not applied directly to negative findings",
        },
        "H2_and_H4_identical_on_candidate_rows": h2_h4_identical,
    })
    audit_path = output / "annotation_harmonization_audit.csv"
    atomic_csv(audit_path, candidate_audit)
    atomic_csv(ROOT_AUDIT, candidate_audit)
    atomic_csv(output / "cohort_summary.csv", cohort_summary)
    atomic_csv(output / "positive_size_distribution.csv", size_distribution)
    atomic_csv(output / "class_vote_distribution.csv", agreement_distribution)
    masks_frame = candidate_audit[["row_index", "LNDbID", "FindingID", "H0_eligible", "H1_eligible",
                                  "H2_eligible", "H3_eligible", "H4_eligible"]]
    atomic_csv(output / "hypothesis_masks.csv", masks_frame)

    # Audit-only mode lets the user review frozen cohort counts before any score table is opened.
    if args.stage == "audit":
        audit_summary = {
            "source_audit": source_counts,
            "luna16_reference": luna_summary,
            "cohorts": cohort_summary.to_dict(orient="records"),
            "H2_and_H4_identical": h2_h4_identical,
            "score_tables_loaded": False,
            "criteria_frozen_before_model_scores": True,
        }
        atomic_json(output / "audit_stage_summary.json", audit_summary)
        print(json.dumps(audit_summary, indent=2, default=json_default), flush=True)
        return audit_summary

    # Read prediction files only after the eligibility rules and audit are durable.
    fold_manifest = load_fewshot_fold_manifest(len(metadata), metadata["LNDbID"].to_numpy())
    scores, method_info = load_method_scores(len(metadata), fold_manifest)
    score_frame = metadata[["row_index", "LNDbID", "FindingID"]].copy()
    for method, values in scores.items():
        score_frame[method] = np.asarray(values, dtype=float)
    atomic_csv(output / "model_scores_unlabeled.csv", score_frame)
    for method, entry in method_info["method_manifest"].items():
        entry["confusion_threshold"] = float(METHOD_THRESHOLDS.get(method, 0.5))
        entry["score_type"] = "decision_function" if method == "linear_svm" else "probability"
    atomic_json(output / "method_manifest.json", method_info["method_manifest"])
    labels = metadata["class_label"].to_numpy(dtype=np.int64)
    groups = metadata["LNDbID"].astype(str).to_numpy()

    results, fewshot_seed_metrics = evaluate_all_hypotheses(
        candidate_audit, masks, scores, method_info["fewshot_by_seed"],
        method_info["fewshot_seeds"], METHOD_THRESHOLDS,
    )
    atomic_csv(output / "fewshot_seed_metrics.csv", fewshot_seed_metrics)
    within_bootstrap, between_bootstrap, bootstrap_flat = run_bootstraps(
        labels, groups, scores, masks, args.bootstrap_replicates, args.bootstrap_seed,
    )
    atomic_json(output / "paired_method_bootstrap.json", within_bootstrap)
    atomic_json(output / "paired_hypothesis_bootstrap.json", between_bootstrap)
    atomic_csv(output / "paired_bootstrap_intervals.csv", bootstrap_flat)
    results = attach_bootstrap_intervals(results, within_bootstrap)
    results = results.merge(cohort_summary[["hypothesis", "n_scans", "n_candidates",
                                            "positive_findings", "negative_findings"]],
                            on="hypothesis", how="left", validate="many_to_one")
    # Keep stable method order and explicit post-hoc training provenance.
    results["method_display"] = results["method"].map(pretty_method)
    provenance = {
        "fewshot_zoom_in_40": "E30 saved OOF scores; target-only LR; post-hoc tier filtering; 20 seeds",
        "supervised_zoom_in_probe": "E20 saved supervised OOF scores; post-hoc tier filtering; target labels used in outer-train probe only",
    }
    results["training_provenance"] = results["method"].map(provenance).fillna("existing saved source/online/MC predictions; no E33 fitting")
    result_csv = output / "EXPERIMENT_33_RESULTS.csv"
    atomic_csv(result_csv, results)
    atomic_csv(ROOT_RESULTS, results)
    reference_check = results[results["hypothesis"] == "H0"][["method", "roc_auc", "h0_auc_difference_from_reference"]].copy()
    atomic_csv(output / "h0_reference_check.csv", reference_check)

    failure_rows, failure_strata = build_failure_analysis(candidate_audit, masks, scores)
    atomic_csv(output / "false_negative_summary.csv", failure_rows)
    atomic_csv(output / "false_negative_strata.csv", failure_strata)
    summary = {
        "study": "Experiment 33: cross-dataset annotation harmonization",
        "protocol": "post-hoc candidate-level subset evaluation; saved held-out/source scores; no classifier/CNN retraining",
        "source_audit": source_counts,
        "luna16_reference": luna_summary,
        "cohorts": cohort_summary.to_dict(orient="records"),
        "H2_and_H4_identical": h2_h4_identical,
        "h2_h4_note": "With RadN restricted to 1-3, a >=75% threshold rounds to unanimity; H2/H4 may be the same subset.",
        "volume_note": "Volume-equivalent diameter is approximate; local sentinel values are treated as unknown; no segmentation masks were available.",
        "methods": list(scores),
        "metrics_file": str(result_csv),
        "paired_method_bootstrap_file": str(output / "paired_method_bootstrap.json"),
        "paired_hypothesis_bootstrap_file": str(output / "paired_hypothesis_bootstrap.json"),
        "candidate_predictions_unlabeled_file": str(output / "model_scores_unlabeled.csv"),
        "candidate_audit_file": str(audit_path),
        "target_labels_used_for_filter_selection_or_model_fitting": False,
        "limitations": [
            "LNDb is a repeated exploratory finding-centered cohort; this does not harmonize candidate generation.",
            "Volume-equivalent diameter is not the same definition as maximum in-plane diameter or LUNA16 diameter_mm.",
            "H1 excludes unknown/sentinel positives separately from verified below-3mm positives.",
            "H2/H4 are not evidence of true negative consensus unless the raw class-vote mapping is complete.",
            "E20/E30 scores are re-evaluated post hoc on tiers; those probes were not refit under harmonized training labels.",
        ],
    }
    atomic_json(output / "summary.json", summary)
    make_all_plots(output, metadata, candidate_audit, masks, scores, results,
                   cohort_summary, size_distribution, agreement_distribution,
                   failure_rows, failure_strata, luna_summary, source_counts)
    print("E33 complete; aggregate tier counts and method metrics written to the authorized outputs.", flush=True)
    return summary


def make_all_plots(output: Path, metadata: pd.DataFrame, audit: pd.DataFrame,
                   masks: dict[str, np.ndarray], scores: dict[str, np.ndarray],
                   results: pd.DataFrame, cohort_summary: pd.DataFrame,
                   size_distribution: pd.DataFrame, agreement_distribution: pd.DataFrame,
                   failure_rows: pd.DataFrame, failure_strata: pd.DataFrame,
                   luna_summary: dict[str, Any], source_counts: dict[str, Any]) -> None:
    make_protocol_comparison(output / "figures", luna_summary, {
        "eligible_image_scans": source_counts.get("eligible_image_scans"),
        "candidate_bearing_scans": int(metadata["LNDbID"].nunique())
    })
    plot_cohort_composition(output / "figures", cohort_summary)
    plot_size_distributions(output / "figures", audit, luna_summary)
    plot_agreement_distribution(output / "figures", audit)
    plot_roc_comparison(output / "figures", audit["class_label"].to_numpy(dtype=int), masks, scores)
    plot_method_auc(output / "figures", results)
    plot_failure_analysis(output / "figures", failure_strata[
        failure_strata["analysis"].str.contains("size", case=False)
    ], failure_strata[
        failure_strata["analysis"].str.contains("agreement", case=False)
    ])
    plot_representative_patches(output / "figures", CACHE_DIR / "inputs.npy", audit, scores, masks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=CACHE_DIR / "metadata.csv")
    parser.add_argument("--derived-ground-truth", type=Path, default=DERIVED_GT)
    parser.add_argument("--raw-annotations", type=Path, default=RAW_ANNOTATIONS)
    parser.add_argument("--merged-annotations", type=Path, default=MERGED_ANNOTATIONS)
    parser.add_argument("--scan-readers", type=Path, default=SCAN_REVIEWERS)
    parser.add_argument("--eligible-scans", type=Path, default=PROJECT_ROOT / "data/LNDb/lndb_eligible_scans.csv")
    parser.add_argument("--luna-annotations", type=Path, default=LUNA_ANNOTATIONS)
    parser.add_argument("--luna-excluded", type=Path, default=LUNA_EXCLUDED)
    parser.add_argument("--stage", choices=("audit", "all"), default="all",
                        help="audit writes frozen cohort/audit artifacts only; all also evaluates saved predictions")
    parser.add_argument("--output-dir", type=Path, default=RUN_ROOT)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    return args


def main() -> None:
    args = parse_args()
    for name in ("metadata", "derived_ground_truth", "raw_annotations", "merged_annotations",
                 "scan_readers", "eligible_scans", "luna_annotations", "luna_excluded", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    root_targets = (ROOT_AUDIT, ROOT_RESULTS, ROOT_REPORT)
    existing = [path for path in root_targets if path.exists()]
    if existing and not args.resume:
        raise FileExistsError("Refusing to overwrite existing E33 deliverable(s): "
                              + ", ".join(str(path) for path in existing))
    run_experiment(args)


if __name__ == "__main__":
    main()
