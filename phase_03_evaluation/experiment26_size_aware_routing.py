#!/usr/bin/env python3
"""Source-only size-aware routing study for the LUNA16 MGI-CNN.

This experiment uses LUNA16 labels and diameters for cross-fitted source
training/calibration, then makes label-blind LNDb predictions before loading
LNDb labels for final candidate-level evaluation. It is not a detector/FROC
experiment: the LNDb inputs are finding-centered patches.

Run from the repository root after activating ``.venv_tf312``:
    source activate_tf_gpu.sh
    python -m phase_03_evaluation.experiment26_size_aware_routing

A partial run can be resumed with ``--resume``. Existing experiment outputs
are never overwritten by default.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "size_aware_routing_v1"
DEFAULT_SOURCE_INPUTS = PROJECT_ROOT / "data/mgi_inputs_v2_safe/inputs.npy"
DEFAULT_SOURCE_METADATA = PROJECT_ROOT / "data/mgi_inputs_v2_safe/metadata.csv"
DEFAULT_ANNOTATIONS = PROJECT_ROOT / "data/annotations/annotations.csv"
DEFAULT_FOLD_DIR = PROJECT_ROOT / "data/mgi_scan_subset_20pct_cv"
DEFAULT_CHECKPOINT_ROOT = PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv"
DEFAULT_BASELINE_OOF = DEFAULT_CHECKPOINT_ROOT / "corrected_oof_validation_scores.csv"
DEFAULT_TARGET_INPUTS = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43/inputs.npy"
DEFAULT_TARGET_METADATA = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43/metadata.csv"

FEATURE_DIM = 256
FEATURE_NAMES = ("zoom_in", "zoom_out", "fusion", "zi_plus_zo")
SOURCE_SCORE_COLUMNS = {
    "original_mgi_cnn": "p_original",
    "zoom_in": "p_zoom_in",
    "zoom_out": "p_zoom_out",
    "fusion": "p_fusion",
    "zi_plus_zo": "p_zi_plus_zo",
    "dynamic_routing": "p_dynamic",
}
SIZE_BINS = ("<5 mm", "5-<8 mm", ">=8 mm")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source_inputs": str(args.source_inputs.resolve()),
        "source_metadata": str(args.source_metadata.resolve()),
        "annotations": str(args.annotations.resolve()),
        "fold_dir": str(args.fold_dir.resolve()),
        "checkpoint_root": str(args.checkpoint_root.resolve()),
        "baseline_oof": str(args.baseline_oof.resolve()),
        "target_inputs": str(args.target_inputs.resolve()),
        "target_metadata": str(args.target_metadata.resolve()),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "logistic_c": 0.1,
        "logistic_solver": "liblinear",
        "huber_delta_mm": 1.0,
        "huber_epochs": args.huber_epochs,
        "huber_l2": 1e-3,
        "reliability_coverage": 0.90,
        "source_specificity_target": 0.90,
        "size_bins_mm": {"small": "<5", "medium": "[5,8)", "large": ">=8"},
        "ln_db_size_metrics": "unavailable_without_documented_diameter_source",
    }


def prepare_output_dir(args: argparse.Namespace) -> Path:
    output = args.output_dir.resolve()
    config_path = output / "run_config.json"
    config = make_config(args)
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(
                f"Output directory is not empty: {output}. Use a different --output-dir "
                "or --resume to continue this exact run."
            )
        if not config_path.is_file():
            raise RuntimeError(f"Cannot resume without {config_path}")
        previous = json.loads(config_path.read_text())
        previous_fixed = {key: value for key, value in previous.items() if key != "batch_size"}
        config_fixed = {key: value for key, value in config.items() if key != "batch_size"}
        if previous_fixed != config_fixed:
            raise RuntimeError("Resume configuration differs from the existing run configuration")
        if previous.get("batch_size") != config["batch_size"]:
            # Batch size changes inference speed, not model/data semantics.
            write_json(config_path, config)
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    for name in ("features", "heads", "source", "target"):
        (output / name).mkdir(parents=True, exist_ok=True)
    return output


def configure_tensorflow():
    import tensorflow as tf

    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            # TensorFlow may already have initialized the device in this process.
            pass
    return tf


def load_source_inputs(args: argparse.Namespace) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    required_oof = {"dataset_row", "seriesuid", "coordX", "coordY", "coordZ", "label", "score"}
    required_meta = {"seriesuid", "coordX", "coordY", "coordZ", "class"}
    oof = pd.read_csv(args.baseline_oof)
    metadata = pd.read_csv(args.source_metadata, usecols=sorted(required_meta))
    missing_oof = required_oof - set(oof.columns)
    missing_meta = required_meta - set(metadata.columns)
    if missing_oof or missing_meta:
        raise ValueError(f"Missing OOF columns={sorted(missing_oof)}; metadata columns={sorted(missing_meta)}")
    oof = oof.sort_values("dataset_row").reset_index(drop=True)
    rows = oof["dataset_row"].to_numpy(dtype=np.int64)
    if len(np.unique(rows)) != len(rows) or np.any(rows < 0) or np.any(rows >= len(metadata)):
        raise ValueError("Corrected OOF dataset_row values must be unique and within metadata bounds")
    if not np.isfinite(oof["score"].to_numpy(dtype=float)).all():
        raise ValueError("Corrected OOF scores contain non-finite values")
    labels = oof["label"].to_numpy(dtype=np.int64)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Corrected OOF labels must be binary")
    meta_rows = metadata.iloc[rows].reset_index(drop=True)
    if not np.array_equal(meta_rows["class"].to_numpy(dtype=np.int64), labels):
        raise ValueError("Corrected OOF labels do not match source metadata at dataset_row")
    if not np.array_equal(meta_rows["seriesuid"].astype(str).to_numpy(), oof["seriesuid"].astype(str).to_numpy()):
        raise ValueError("Corrected OOF seriesuid does not match source metadata at dataset_row")
    for column in ("coordX", "coordY", "coordZ"):
        if not np.allclose(meta_rows[column].to_numpy(dtype=float), oof[column].to_numpy(dtype=float), rtol=0, atol=1e-4):
            raise ValueError(f"Corrected OOF {column} does not match source metadata at dataset_row")
    inputs = np.load(args.source_inputs, mmap_mode="r")
    if inputs.ndim != 5 or inputs.shape[1:] != (3, 6, 20, 20) or inputs.shape[0] != len(metadata):
        raise ValueError(f"Unexpected source inputs shape {inputs.shape}")
    return inputs, metadata, oof


def load_and_validate_folds(args: argparse.Namespace, oof_rows: np.ndarray,
                            metadata: pd.DataFrame) -> list[dict[str, np.ndarray]]:
    folds: list[dict[str, np.ndarray]] = []
    validation_rows: list[np.ndarray] = []
    expected = np.sort(oof_rows)
    for fold in range(5):
        path = args.fold_dir / f"fold{fold}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        required = {"row", "split", "seriesuid"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{path} must contain {sorted(required)}")
        if frame["row"].duplicated().any():
            raise ValueError(f"Duplicate row IDs in {path}")
        rows = frame["row"].to_numpy(dtype=np.int64)
        if not np.array_equal(np.sort(rows), expected):
            raise ValueError(f"{path} row set does not match corrected OOF candidates")
        split = frame["split"].astype(str).str.lower().to_numpy()
        train = rows[np.isin(split, ["train"])]
        validation = rows[np.isin(split, ["validation", "val"])]
        if not len(train) or not len(validation) or len(train) + len(validation) != len(rows):
            raise ValueError(f"{path} must contain nonempty train/validation rows only")
        train_scans = set(frame.loc[np.isin(split, ["train"]), "seriesuid"].astype(str))
        validation_scans = set(frame.loc[np.isin(split, ["validation", "val"]), "seriesuid"].astype(str))
        if train_scans & validation_scans:
            raise ValueError(f"Scan leakage in fold {fold}")
        if not np.array_equal(metadata.iloc[rows]["seriesuid"].astype(str).to_numpy(), frame["seriesuid"].astype(str).to_numpy()):
            raise ValueError(f"Manifest row/seriesuid mismatch in fold {fold}")
        folds.append({"train": np.sort(train), "validation": np.sort(validation)})
        validation_rows.append(np.sort(validation))
    all_validation = np.concatenate(validation_rows)
    counts = Counter(all_validation.tolist())
    if set(counts) != set(expected) or any(count != 1 for count in counts.values()):
        raise ValueError("Five validation folds must cover every corrected OOF row exactly once")
    return folds


def match_positive_candidates(oof: pd.DataFrame, annotations: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Assign each positive candidate to one included annotation by minimum distance.

    Candidate-to-annotation edges use the same strict radius rule as the FROC
    evaluator. A per-scan minimum-cost assignment prevents one finding from
    being assigned to multiple positive candidates. Unmatched candidates are
    left out of diameter training and size-stratified analysis.
    """
    required = {"seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"}
    if not required.issubset(annotations.columns):
        raise ValueError(f"Annotations missing columns: {sorted(required - set(annotations.columns))}")
    ann = annotations.copy().reset_index(drop=True)
    ann["diameter_mm"] = pd.to_numeric(ann["diameter_mm"], errors="coerce")
    ann = ann[np.isfinite(ann["diameter_mm"]) & (ann["diameter_mm"] > 0)].copy()
    positive = oof[oof["label"].astype(int) == 1].copy()
    assigned: list[dict[str, Any]] = []
    multi_hit_candidates = 0
    valid_edges = 0
    for uid, candidate_group in positive.groupby("seriesuid", sort=True):
        candidates = candidate_group.sort_values("dataset_row")
        findings = ann[ann["seriesuid"].astype(str) == str(uid)]
        if findings.empty:
            continue
        candidate_xyz = candidates[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float)
        finding_xyz = findings[["coordX", "coordY", "coordZ"]].to_numpy(dtype=float)
        diameters = findings["diameter_mm"].to_numpy(dtype=float)
        squared = np.sum((candidate_xyz[:, None, :] - finding_xyz[None, :, :]) ** 2, axis=2)
        valid = squared < (diameters[None, :] / 2.0) ** 2
        edge_count = valid.sum(axis=1)
        multi_hit_candidates += int(np.sum(edge_count > 1))
        valid_edges += int(np.sum(edge_count > 0))
        n_candidates, n_findings = valid.shape
        valid_distances = squared[valid]
        max_valid = float(valid_distances.max()) if valid_distances.size else 0.0
        dummy_cost = (max_valid + 1.0) * (min(n_candidates, n_findings) + 1) * 10.0
        cost = np.full((n_candidates, n_findings + n_candidates), dummy_cost * 2.0, dtype=float)
        cost[:, :n_findings] = np.where(valid, squared, dummy_cost * 2.0)
        cost[:, n_findings:] = dummy_cost
        candidate_indices, finding_indices = linear_sum_assignment(cost)
        candidate_records = list(candidates.to_dict("records"))
        finding_records = list(findings.to_dict("records"))
        for ci, fi in zip(candidate_indices, finding_indices):
            if fi >= n_findings or not valid[ci, fi]:
                continue
            candidate = candidate_records[int(ci)]
            finding = finding_records[int(fi)]
            assigned.append({
                "dataset_row": int(candidate["dataset_row"]),
                "diameter_mm": float(finding["diameter_mm"]),
                "annotation_index": int(findings.index[int(fi)]),
            })
    result = pd.DataFrame(assigned, columns=["dataset_row", "diameter_mm", "annotation_index"])
    if result["dataset_row"].duplicated().any():
        raise RuntimeError("Positive candidate assigned to multiple annotations")
    matched = set(result["dataset_row"].astype(int))
    stats = {
        "positive_candidates": int(len(positive)),
        "matched_positive_candidates": int(len(result)),
        "unmatched_positive_candidates": int(len(positive) - len(result)),
        "candidates_with_multiple_valid_annotations": int(multi_hit_candidates),
        "positive_candidates_with_at_least_one_valid_match": int(valid_edges),
        "matched_unique_annotations": int(result["annotation_index"].nunique()) if len(result) else 0,
    }
    if matched - set(positive["dataset_row"].astype(int)):
        raise RuntimeError("Annotation matching returned an unknown candidate row")
    return result.sort_values("dataset_row").reset_index(drop=True), stats


def size_bin_labels(diameters: np.ndarray) -> np.ndarray:
    values = np.asarray(diameters, dtype=float)
    labels = np.full(values.shape, "", dtype=object)
    finite = np.isfinite(values) & (values > 0)
    labels[finite & (values < 5.0)] = "<5 mm"
    labels[finite & (values >= 5.0) & (values < 8.0)] = "5-<8 mm"
    labels[finite & (values >= 8.0)] = ">=8 mm"
    return labels


def route_to_zoom_in(predicted_diameter_mm: np.ndarray, residual_margin_mm: float) -> np.ndarray:
    """Only route to ZI when the source-calibrated interval lies entirely below 5 mm."""
    predicted = np.asarray(predicted_diameter_mm, dtype=float)
    reliable = np.isfinite(predicted) & (predicted >= 0) & np.isfinite(residual_margin_mm)
    return reliable & ((predicted + float(residual_margin_mm)) < 5.0)


def threshold_for_specificity(y_true: np.ndarray, scores: np.ndarray,
                              target_specificity: float = 0.90) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    if len(np.unique(y)) != 2 or not np.isfinite(p).all():
        raise ValueError("Threshold calibration requires finite scores for both classes")
    fpr, tpr, thresholds = roc_curve(y, p)
    eligible = np.flatnonzero((1.0 - fpr) >= target_specificity)
    if not len(eligible):
        raise RuntimeError(f"No ROC point reaches specificity {target_specificity}")
    best = eligible[np.argmax(tpr[eligible])]
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(np.max(p), np.inf))
    return threshold, float(1.0 - fpr[best])


def sensitivity_at_specificity(y_true: np.ndarray, scores: np.ndarray,
                                target_specificity: float) -> dict[str, float]:
    """Evaluation-only ROC statistic; its threshold is never used by the router."""
    fpr, tpr, _ = roc_curve(np.asarray(y_true, dtype=np.int64), np.asarray(scores, dtype=float))
    eligible = np.flatnonzero((1.0 - fpr) >= target_specificity)
    if not len(eligible):
        return {"sensitivity": 0.0, "attained_specificity": 1.0}
    best = eligible[np.argmax(tpr[eligible])]
    return {"sensitivity": float(tpr[best]), "attained_specificity": float(1.0 - fpr[best])}


def derive_features(pooled: np.ndarray, method: str) -> np.ndarray:
    zi = pooled[..., :FEATURE_DIM]
    zo = pooled[..., FEATURE_DIM:]
    if method == "zoom_in":
        return zi
    if method == "zoom_out":
        return zo
    if method == "fusion":
        return zi + zo
    if method == "zi_plus_zo":
        return pooled
    raise ValueError(f"Unknown feature method: {method}")


def extract_frozen_features(inputs: np.ndarray, rows: np.ndarray, checkpoint: Path,
                            batch_size: int, output_features: np.ndarray | None = None,
                            output_original: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract pooled ZI/ZO features, optionally also original model probabilities."""
    tf = configure_tensorflow()
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    model = build_mgi_cnn(paper_settings=True)
    model.load_weights(str(checkpoint))
    outputs = [model.get_layer("zoom_in_b4c2_relu").output,
               model.get_layer("zoom_out_b4c2_relu").output]
    if output_original is not None:
        outputs.append(model.output)
    extractor = tf.keras.Model(model.inputs, outputs)
    infer = tf.function(lambda *views: extractor(views, training=False), reduce_retracing=True)
    pooled = output_features
    if pooled is None:
        pooled = np.empty((len(rows), FEATURE_DIM * 2), dtype=np.float32)
    original = output_original
    if output_original is not None and original is None:
        original = np.empty(len(rows), dtype=np.float32)

    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        batch_rows = rows[start:stop]
        block = np.asarray(inputs[batch_rows], dtype=np.float32)
        if block.shape[1:] != (3, 6, 20, 20):
            raise ValueError(f"Unexpected input batch shape {block.shape}")
        model_views = tuple(
            tf.convert_to_tensor(np.ascontiguousarray(block[:, view].transpose(0, 2, 3, 1)))
            for view in range(3)
        )
        result = infer(*model_views)
        zi = tf.reduce_mean(result[0], axis=(1, 2)).numpy()
        zo = tf.reduce_mean(result[1], axis=(1, 2)).numpy()
        pooled[start:stop] = np.concatenate((zi, zo), axis=1).astype(np.float32, copy=False)
        if output_original is not None:
            logits = result[2].numpy().reshape(-1)
            original[start:stop] = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    del extractor, model
    tf.keras.backend.clear_session()
    return pooled, original


def _feature_cache_paths(run_dir: Path, fold: int) -> tuple[Path, Path, Path]:
    features = run_dir / "features" / f"luna_fold{fold}.npy"
    rows = run_dir / "features" / f"luna_fold{fold}_rows.npy"
    metadata = run_dir / "features" / f"luna_fold{fold}.json"
    return features, rows, metadata


def get_luna_feature_cache(args: argparse.Namespace, run_dir: Path, fold: int,
                           inputs: np.ndarray, fold_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    feature_path, rows_path, metadata_path = _feature_cache_paths(run_dir, fold)
    sorted_rows = np.sort(np.asarray(fold_rows, dtype=np.int64))
    if feature_path.is_file() and rows_path.is_file() and metadata_path.is_file():
        cached_rows = np.load(rows_path, allow_pickle=False)
        cached = np.load(feature_path, mmap_mode="r", allow_pickle=False)
        info = json.loads(metadata_path.read_text())
        if (np.array_equal(cached_rows, sorted_rows)
                and cached.shape == (len(sorted_rows), FEATURE_DIM * 2)
                and info.get("checkpoint") == str(args.checkpoint_root / f"fold{fold}/manifest_subset/final.weights.h5")):
            return cached, cached_rows
        if not args.resume:
            raise RuntimeError(f"Invalid feature cache exists at {feature_path}; use --resume to rebuild")
    elif any(path.exists() for path in (feature_path, rows_path, metadata_path)) and not args.resume:
        raise RuntimeError(f"Partial feature cache exists for fold {fold}; use --resume to rebuild")

    checkpoint = args.checkpoint_root / f"fold{fold}" / "manifest_subset" / "final.weights.h5"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    temporary = feature_path.with_suffix(".partial.npy")
    if temporary.exists():
        temporary.unlink()
    memmap = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                       shape=(len(sorted_rows), FEATURE_DIM * 2))
    print(f"[features] fold {fold}: extracting {len(sorted_rows):,} LUNA rows")
    extract_frozen_features(inputs, sorted_rows, checkpoint, args.batch_size, output_features=memmap)
    memmap.flush()
    del memmap
    os.replace(temporary, feature_path)
    rows_tmp = rows_path.with_suffix(".partial.npy")
    np.save(rows_tmp, sorted_rows, allow_pickle=False)
    os.replace(rows_tmp, rows_path)
    write_json(metadata_path, {
        "fold": fold,
        "checkpoint": str(checkpoint),
        "rows": len(sorted_rows),
        "feature_shape": [len(sorted_rows), FEATURE_DIM * 2],
        "pooled_feature_order": ["zoom_in", "zoom_out"],
    })
    cached = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    return cached, sorted_rows


def positions_for_rows(cache_rows: np.ndarray, requested_rows: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(cache_rows, np.asarray(requested_rows, dtype=np.int64))
    if np.any(positions >= len(cache_rows)) or not np.array_equal(cache_rows[positions], requested_rows):
        raise ValueError("Requested manifest rows are absent from cached feature rows")
    return positions


def fit_classification_head(features: np.ndarray, labels: np.ndarray, seed: int):
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced",
                           solver="liblinear", random_state=seed),
    )
    head.fit(features, labels)
    return head


def fit_huber_head(tf, train_features: np.ndarray, train_diameters: np.ndarray,
                   sample_weights: np.ndarray, seed: int, epochs: int):
    tf.keras.utils.set_random_seed(seed)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_features).astype(np.float32, copy=False)
    model_input = tf.keras.Input(shape=(train_features.shape[1],), name="frozen_features")
    output = tf.keras.layers.Dense(
        1, kernel_regularizer=tf.keras.regularizers.l2(1e-3), name="diameter_mm"
    )(model_input)
    model = tf.keras.Model(model_input, output, name="linear_huber_diameter_head")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=tf.keras.losses.Huber(delta=1.0))
    model.fit(scaled, train_diameters.astype(np.float32),
              sample_weight=sample_weights.astype(np.float32),
              epochs=epochs, batch_size=min(32, len(scaled)), shuffle=True, verbose=0)
    return scaler, model


def predict_huber(tf, scaler: StandardScaler, model, features: np.ndarray) -> np.ndarray:
    scaled = scaler.transform(features).astype(np.float32, copy=False)
    return model.predict(scaled, batch_size=512, verbose=0).reshape(-1).astype(float)


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    predicted = (p >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "n_candidates": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "negative_count": int(np.sum(y == 0)),
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int | None]:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    if not valid.any():
        return {"n": 0, "MAE_mm": None, "RMSE_mm": None}
    error = p[valid] - y[valid]
    return {"n": int(valid.sum()), "MAE_mm": float(np.mean(np.abs(error))),
            "RMSE_mm": float(np.sqrt(np.mean(error ** 2)))}


def source_size_auc(frame: pd.DataFrame, score_columns: dict[str, str]) -> dict[str, Any]:
    labels = frame["label"].to_numpy(dtype=np.int64)
    negatives = np.flatnonzero(labels == 0)
    diameters = frame["diameter_true_mm"].to_numpy(dtype=float)
    bins = size_bin_labels(diameters)
    result: dict[str, Any] = {"negative_set_size_per_bin": int(len(negatives)), "methods": {}}
    for method, column in score_columns.items():
        method_result: dict[str, Any] = {}
        for bin_name in SIZE_BINS:
            positives = np.flatnonzero((labels == 1) & (bins == bin_name))
            if not len(positives) or not len(negatives):
                auc = None
            else:
                indices = np.concatenate((positives, negatives))
                binary = np.concatenate((np.ones(len(positives), dtype=np.int64),
                                         np.zeros(len(negatives), dtype=np.int64)))
                auc = float(roc_auc_score(binary, frame[column].to_numpy(dtype=float)[indices]))
            method_result[bin_name] = {
                "positive_candidates": int(len(positives)),
                "negative_candidates": int(len(negatives)),
                "roc_auc": auc,
            }
        method_result["overall"] = {
            "positive_candidates": int(np.sum(labels == 1)),
            "negative_candidates": int(np.sum(labels == 0)),
            "roc_auc": float(roc_auc_score(labels, frame[column].to_numpy(dtype=float))),
        }
        result["methods"][method] = method_result
    return result


def source_rows_for_fold(cache_rows: np.ndarray, features: np.ndarray,
                         rows: np.ndarray, method: str) -> np.ndarray:
    positions = positions_for_rows(cache_rows, rows)
    return derive_features(features[positions], method)


def run_source_stage(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "source" / "summary.json"
    oof_path = run_dir / "source" / "source_oof_predictions.csv"
    if args.resume and summary_path.is_file() and oof_path.is_file():
        return json.loads(summary_path.read_text())

    inputs, metadata, baseline = load_source_inputs(args)
    oof_rows = baseline["dataset_row"].to_numpy(dtype=np.int64)
    folds = load_and_validate_folds(args, oof_rows, metadata)
    annotations = pd.read_csv(args.annotations)
    matched, match_stats = match_positive_candidates(baseline, annotations)
    diameter_by_row = dict(zip(matched["dataset_row"].astype(int), matched["diameter_mm"].astype(float)))
    annotation_by_row = dict(zip(matched["dataset_row"].astype(int), matched["annotation_index"].astype(int)))
    labels_by_row = metadata["class"].to_numpy(dtype=np.int64)
    oof_position = {int(row): pos for pos, row in enumerate(oof_rows)}
    n = len(baseline)
    predictions = {name: np.full(n, np.nan, dtype=np.float32)
                   for name in ("p_zoom_in", "p_zoom_out", "p_fusion", "p_zi_plus_zo")}
    diameter_predictions = np.full(n, np.nan, dtype=np.float32)
    tf = configure_tensorflow()

    for fold, split in enumerate(folds):
        checkpoint = args.checkpoint_root / f"fold{fold}" / "manifest_subset" / "final.weights.h5"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        all_rows = np.sort(np.concatenate((split["train"], split["validation"])))
        features, cache_rows = get_luna_feature_cache(args, run_dir, fold, inputs, all_rows)
        train_pos = positions_for_rows(cache_rows, split["train"])
        val_pos = positions_for_rows(cache_rows, split["validation"])
        y_train = labels_by_row[split["train"]]
        val_output_pos = np.asarray([oof_position[int(row)] for row in split["validation"]], dtype=np.int64)
        print(f"[source] fold {fold}: fit heads on {len(train_pos):,} rows; OOF {len(val_pos):,}")

        for method, column in (("zoom_in", "p_zoom_in"), ("zoom_out", "p_zoom_out"),
                               ("fusion", "p_fusion"), ("zi_plus_zo", "p_zi_plus_zo")):
            x_train = derive_features(features[train_pos], method)
            head = fit_classification_head(x_train, y_train, args.seed + fold)
            head_path = run_dir / "heads" / f"fold{fold}_{method}.joblib"
            joblib.dump(head, head_path)
            x_val = derive_features(features[val_pos], method)
            predictions[column][val_output_pos] = head.predict_proba(x_val)[:, 1].astype(np.float32)
            del head, x_train, x_val

        train_rows_with_size = np.asarray([row for row in split["train"] if int(row) in diameter_by_row], dtype=np.int64)
        if len(train_rows_with_size) < 10:
            raise ValueError(f"Too few matched positive LUNA training candidates in fold {fold}")
        reg_train_pos = positions_for_rows(cache_rows, train_rows_with_size)
        reg_train_features = features[reg_train_pos]
        reg_y = np.asarray([diameter_by_row[int(row)] for row in train_rows_with_size], dtype=np.float32)
        annotation_counts = Counter(annotation_by_row[int(row)] for row in train_rows_with_size)
        weights = np.asarray([1.0 / annotation_counts[annotation_by_row[int(row)]]
                              for row in train_rows_with_size], dtype=np.float32)
        scaler, regressor = fit_huber_head(tf, reg_train_features, reg_y, weights,
                                           args.seed + 100 + fold, args.huber_epochs)
        scaler_path = run_dir / "heads" / f"fold{fold}_diameter_scaler.joblib"
        regressor_path = run_dir / "heads" / f"fold{fold}_diameter.keras"
        joblib.dump(scaler, scaler_path)
        regressor.save(regressor_path, include_optimizer=False)
        val_features = features[val_pos]
        diameter_predictions[val_output_pos] = predict_huber(tf, scaler, regressor, val_features).astype(np.float32)
        del scaler, regressor, val_features, reg_train_features, reg_y, weights
        tf.keras.backend.clear_session()

    for column, values in predictions.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Incomplete cross-fitted predictions for {column}")
    if not np.isfinite(diameter_predictions).all():
        raise RuntimeError("Incomplete cross-fitted diameter estimates")

    source_oof = baseline[["dataset_row", "seriesuid", "label", "score"]].copy()
    source_oof = source_oof.rename(columns={"score": "p_original"})
    for column, values in predictions.items():
        source_oof[column] = values
    source_oof["diameter_true_mm"] = source_oof["dataset_row"].map(diameter_by_row)
    source_oof["diameter_pred_mm"] = diameter_predictions
    residuals = np.abs(
        source_oof.loc[source_oof["diameter_true_mm"].notna(), "diameter_pred_mm"].to_numpy(dtype=float)
        - source_oof.loc[source_oof["diameter_true_mm"].notna(), "diameter_true_mm"].to_numpy(dtype=float)
    )
    if not len(residuals) or not np.isfinite(residuals).all():
        raise RuntimeError("No finite cross-fitted source diameter residuals")
    residual_margin = float(np.quantile(residuals, 0.90))
    source_oof["dynamic_route"] = np.where(
        route_to_zoom_in(source_oof["diameter_pred_mm"].to_numpy(dtype=float), residual_margin),
        "zoom_in", "fusion")
    source_oof["p_dynamic"] = np.where(source_oof["dynamic_route"] == "zoom_in",
                                       source_oof["p_zoom_in"], source_oof["p_fusion"])
    source_oof["diameter_bin"] = size_bin_labels(source_oof["diameter_true_mm"].to_numpy(dtype=float))
    write_csv(oof_path, source_oof)
    write_csv(run_dir / "source" / "luna_positive_diameter_matches.csv", matched)

    score_cols = {"zoom_in": "p_zoom_in", "zoom_out": "p_zoom_out",
                  "fusion": "p_fusion", "zi_plus_zo": "p_zi_plus_zo",
                  "original_mgi_cnn": "p_original", "dynamic_routing": "p_dynamic"}
    y = source_oof["label"].to_numpy(dtype=np.int64)
    source_thresholds: dict[str, Any] = {}
    source_metrics: dict[str, Any] = {}
    for method, column in score_cols.items():
        threshold, achieved_specificity = threshold_for_specificity(y, source_oof[column].to_numpy(dtype=float), 0.90)
        source_thresholds[method] = {"threshold": threshold, "source_oof_specificity": achieved_specificity}
        source_metrics[method] = classification_metrics(y, source_oof[column].to_numpy(dtype=float), threshold)
    size_scores = source_size_auc(source_oof, {
        "zoom_in": "p_zoom_in", "zoom_out": "p_zoom_out",
        "fusion": "p_fusion", "zi_plus_zo": "p_zi_plus_zo",
        "original_mgi_cnn": "p_original",
    })
    matched_oof = source_oof[source_oof["diameter_true_mm"].notna()]
    reg_metrics = regression_metrics(matched_oof["diameter_true_mm"].to_numpy(dtype=float),
                                     matched_oof["diameter_pred_mm"].to_numpy(dtype=float))
    per_bin_regression = {}
    for bin_name in SIZE_BINS:
        part = matched_oof[matched_oof["diameter_bin"] == bin_name]
        per_bin_regression[bin_name] = regression_metrics(
            part["diameter_true_mm"].to_numpy(dtype=float),
            part["diameter_pred_mm"].to_numpy(dtype=float))

    summary = {
        "protocol": "Five-fold scan-disjoint source-LUNA frozen-feature heads; LNDb excluded from all fitting/calibration/routing.",
        "source_candidates": int(len(source_oof)),
        "source_scans": int(source_oof["seriesuid"].nunique()),
        "source_positive_candidates": int(np.sum(y == 1)),
        "source_negative_candidates": int(np.sum(y == 0)),
        "annotation_matching": match_stats,
        "classification_heads": source_metrics,
        "size_stratified_auc": size_scores,
        "diameter_regression": {"overall": reg_metrics, "by_true_size_bin": per_bin_regression,
                                "loss": "Huber(delta=1.0 mm)", "feature": "concatenated ZI+ZO GAP",
                                "reliability_residual_q90_mm": residual_margin},
        "source_thresholds_for_target_confusion_metrics": source_thresholds,
        "folds": 5,
    }
    write_json(run_dir / "source" / "summary.json", summary)
    write_json(run_dir / "source" / "thresholds.json", source_thresholds)
    print(json.dumps(summary, indent=2, default=_json_default))
    return summary


def _lndb_feature_cache_paths(run_dir: Path, fold: int) -> tuple[Path, Path]:
    return (run_dir / "features" / f"lndb_fold{fold}.npy",
            run_dir / "features" / f"lndb_fold{fold}_original.npy")


def run_target_prediction_stage(args: argparse.Namespace, run_dir: Path) -> Path:
    output_path = run_dir / "target" / "lndb_predictions_unlabeled.csv"
    if output_path.is_file() and args.resume:
        return output_path
    source_summary_path = run_dir / "source" / "summary.json"
    if not source_summary_path.is_file():
        raise FileNotFoundError("Run the source stage before target prediction")
    source_summary = json.loads(source_summary_path.read_text())
    reliability_margin = float(source_summary["diameter_regression"]["reliability_residual_q90_mm"])
    target_metadata = pd.read_csv(args.target_metadata, usecols=["row_index"])
    target_rows = target_metadata["row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(target_rows, np.arange(len(target_rows), dtype=np.int64)):
        raise ValueError("LNDb target row_index must be a contiguous 0..N-1 sequence")
    target_inputs = np.load(args.target_inputs, mmap_mode="r")
    if target_inputs.ndim != 5 or target_inputs.shape[1:] != (3, 6, 20, 20) or target_inputs.shape[0] != len(target_rows):
        raise ValueError(f"Unexpected LNDb input shape {target_inputs.shape}")

    tf = configure_tensorflow()
    fold_probabilities: dict[str, list[np.ndarray]] = {name: [] for name in
        ("p_original", "p_zoom_in", "p_zoom_out", "p_fusion", "p_zi_plus_zo")}
    fold_diameters: list[np.ndarray] = []
    for fold in range(5):
        feature_path, original_path = _lndb_feature_cache_paths(run_dir, fold)
        if feature_path.is_file() and original_path.is_file() and args.resume:
            target_features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
            original_probability = np.load(original_path, allow_pickle=False)
            if target_features.shape != (len(target_rows), FEATURE_DIM * 2) or original_probability.shape != (len(target_rows),):
                raise ValueError(f"Invalid LNDb feature cache for fold {fold}")
        else:
            checkpoint = args.checkpoint_root / f"fold{fold}" / "manifest_subset" / "final.weights.h5"
            target_features, original_probability = extract_frozen_features(
                target_inputs, target_rows, checkpoint, args.batch_size,
                output_original=np.empty(len(target_rows), dtype=np.float32))
            temp_features = feature_path.with_suffix(".partial.npy")
            temp_original = original_path.with_suffix(".partial.npy")
            np.save(temp_features, target_features, allow_pickle=False)
            np.save(temp_original, original_probability, allow_pickle=False)
            os.replace(temp_features, feature_path)
            os.replace(temp_original, original_path)
        fold_probabilities["p_original"].append(np.asarray(original_probability, dtype=float))

        for method, output_column in (("zoom_in", "p_zoom_in"), ("zoom_out", "p_zoom_out"),
                                      ("fusion", "p_fusion"), ("zi_plus_zo", "p_zi_plus_zo")):
            head_path = run_dir / "heads" / f"fold{fold}_{method}.joblib"
            if not head_path.is_file():
                raise FileNotFoundError(head_path)
            head = joblib.load(head_path)
            features = derive_features(target_features, method)
            fold_probabilities[output_column].append(head.predict_proba(features)[:, 1].astype(float))
            del head, features

        scaler_path = run_dir / "heads" / f"fold{fold}_diameter_scaler.joblib"
        regressor_path = run_dir / "heads" / f"fold{fold}_diameter.keras"
        if not scaler_path.is_file() or not regressor_path.is_file():
            raise FileNotFoundError(f"Missing diameter head for fold {fold}")
        scaler = joblib.load(scaler_path)
        regressor = tf.keras.models.load_model(regressor_path, compile=False)
        fold_diameters.append(predict_huber(tf, scaler, regressor, target_features))
        del scaler, regressor, target_features
        tf.keras.backend.clear_session()
        print(f"[target-predict] completed LUNA fold model {fold}")

    averaged = {key: np.mean(np.stack(values, axis=0), axis=0)
                for key, values in fold_probabilities.items()}
    predicted_diameter = np.mean(np.stack(fold_diameters, axis=0), axis=0)
    zoom_in_route = route_to_zoom_in(predicted_diameter, reliability_margin)
    dynamic = np.where(zoom_in_route, averaged["p_zoom_in"], averaged["p_fusion"])
    output = pd.DataFrame({
        "row_index": target_rows,
        "p_original": averaged["p_original"],
        "p_zoom_in": averaged["p_zoom_in"],
        "p_zoom_out": averaged["p_zoom_out"],
        "p_fusion": averaged["p_fusion"],
        "p_zi_plus_zo": averaged["p_zi_plus_zo"],
        "estimated_diameter_mm": predicted_diameter,
        "dynamic_route": np.where(zoom_in_route, "zoom_in", "fusion"),
        "p_dynamic": dynamic,
    })
    if not np.isfinite(output.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
        raise ValueError("Target predictions contain non-finite numeric values")
    write_csv(output_path, output)
    route_counts = output["dynamic_route"].value_counts().to_dict()
    print(f"[target-predict] saved {len(output)} unlabeled predictions; routes={route_counts}")
    return output_path


def cluster_bootstrap(y: np.ndarray, scores: np.ndarray, thresholds: float,
                      groups: np.ndarray, repetitions: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    per_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    aucs: list[float] = []
    sensitivities: list[float] = []
    specificities: list[float] = []
    for _ in range(repetitions):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([per_group[group] for group in sampled])
        sample_y = y[indices]
        if np.unique(sample_y).size != 2:
            continue
        predicted = scores[indices] >= thresholds
        tn, fp, fn, tp = confusion_matrix(sample_y, predicted, labels=[0, 1]).ravel()
        aucs.append(float(roc_auc_score(sample_y, scores[indices])))
        sensitivities.append(float(tp / (tp + fn)) if tp + fn else 0.0)
        specificities.append(float(tn / (tn + fp)) if tn + fp else 0.0)
    def interval(values: list[float]):
        if not values:
            return None
        low, high = np.quantile(np.asarray(values), [0.025, 0.975])
        return [float(low), float(high)]
    return {"valid_replicates": len(aucs), "replicates_requested": repetitions,
            "roc_auc_95pct_ci": interval(aucs),
            "sensitivity_95pct_ci": interval(sensitivities),
            "specificity_95pct_ci": interval(specificities)}


def run_target_scoring_stage(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    metrics_path = run_dir / "target" / "metrics.json"
    if args.resume and metrics_path.is_file():
        return json.loads(metrics_path.read_text())
    prediction_path = run_dir / "target" / "lndb_predictions_unlabeled.csv"
    if not prediction_path.is_file():
        raise FileNotFoundError("Run target prediction before target scoring")
    predictions = pd.read_csv(prediction_path)
    # Labels and scan IDs are read only after the label-free predictions are saved.
    target_meta = pd.read_csv(args.target_metadata, usecols=["row_index", "LNDbID", "class_label"])
    target_meta = target_meta.sort_values("row_index").reset_index(drop=True)
    predictions = predictions.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(target_meta["row_index"].to_numpy(), predictions["row_index"].to_numpy()):
        raise ValueError("Saved target predictions do not align with LNDb metadata rows")
    y = target_meta["class_label"].to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("LNDb evaluation labels must be binary")
    groups = target_meta["LNDbID"].astype(str).to_numpy()
    source_summary = json.loads((run_dir / "source" / "summary.json").read_text())
    thresholds = source_summary["source_thresholds_for_target_confusion_metrics"]

    output_methods = {
        "original_mgi_cnn": "p_original",
        "zoom_in": "p_zoom_in",
        "fusion": "p_fusion",
        "dynamic_routing": "p_dynamic",
    }
    results: dict[str, Any] = {}
    for method, column in output_methods.items():
        scores = predictions[column].to_numpy(dtype=float)
        threshold = float(thresholds[method]["threshold"])
        result = classification_metrics(y, scores, threshold)
        result["threshold_source"] = "LUNA16 cross-fitted OOF, calibrated for 90% source specificity"
        result["scan_cluster_bootstrap_95pct_ci"] = cluster_bootstrap(
            y, scores, threshold, groups, args.bootstrap_replicates, args.seed)
        result["sensitivity_at_comparable_specificity_evaluation_only"] = {
            "90%": sensitivity_at_specificity(y, scores, 0.90),
            "95%": sensitivity_at_specificity(y, scores, 0.95),
            "note": "Computed from final-evaluation ROC only; never used to select thresholds or routing.",
        }
        results[method] = result

    summary = {
        "protocol": "Final candidate-level LNDb evaluation; target labels loaded only after unlabeled predictions were saved.",
        "n_candidates": int(len(y)),
        "n_scans": int(len(np.unique(groups))),
        "positive_candidates": int(np.sum(y == 1)),
        "negative_candidates": int(np.sum(y == 0)),
        "methods": results,
        "size_stratified_metrics": {
            "status": "unavailable",
            "reason": "LNDb ground-truth table has no documented diameter_mm; Volume units/meaning are unverified and were not converted.",
        },
        "interpretation_limit": "Finding-centered candidate classification only; not independent candidate generation, FP/scan, or FROC/CPM.",
    }
    write_json(metrics_path, summary)
    print(json.dumps(summary, indent=2, default=_json_default))
    return summary


def run(args: argparse.Namespace) -> None:
    run_dir = prepare_output_dir(args)
    if args.stage in ("source", "all"):
        run_source_stage(args, run_dir)
    if args.stage in ("target", "all"):
        run_target_prediction_stage(args, run_dir)
    if args.stage in ("score", "all"):
        run_target_scoring_stage(args, run_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "source", "target", "score"), default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-inputs", type=Path, default=DEFAULT_SOURCE_INPUTS)
    parser.add_argument("--source-metadata", type=Path, default=DEFAULT_SOURCE_METADATA)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--fold-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--baseline-oof", type=Path, default=DEFAULT_BASELINE_OOF)
    parser.add_argument("--target-inputs", type=Path, default=DEFAULT_TARGET_INPUTS)
    parser.add_argument("--target-metadata", type=Path, default=DEFAULT_TARGET_METADATA)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--huber-epochs", type=int, default=80)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse valid caches/results in this run directory; refuse config mismatches")
    args = parser.parse_args()
    if args.batch_size < 1 or args.huber_epochs < 1 or args.bootstrap_replicates < 1:
        parser.error("batch-size, huber-epochs, and bootstrap-replicates must be positive")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
