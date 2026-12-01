#!/usr/bin/env python3
"""Compare alternative classifiers on Experiment 26's frozen Fusion features.

All fitting, early stopping, scaling, sampling, and threshold calibration use
LUNA16 source folds only. LNDb predictions are persisted without labels before
LNDb labels are loaded for final evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from phase_03_evaluation.experiment26_size_aware_routing import derive_features, positions_for_rows
from phase_03_evaluation.experiment28_fusion_class_weights import (
    DEFAULT_FOLD_DIR,
    DEFAULT_TARGET_METADATA,
    EXP26_ROOT,
    fit_weighted_head,
    load_source_and_folds,
    metrics_at_threshold,
    normalized_sample_weights,
    sensitivity_at_specificity,
    threshold_for_specificity,
    validate_feature_cache,
    write_csv,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
EXP28_ROOT = ROOT / "runs/experiment28_fusion_class_weights"
DEFAULT_SOURCE_OOF = EXP28_ROOT / "source_oof_predictions.csv"
DEFAULT_TARGET_PREDICTIONS = EXP28_ROOT / "lndb_predictions_unlabeled.csv"
DEFAULT_OUTPUT = ROOT / "runs/experiment29_frozen_feature_heads"
NEW_METHODS = ("logistic_rbf_subset", "linear_svm", "rbf_svm", "mlp", "xgboost")
METHODS = ("original_mgi_cnn", "logistic_full", *NEW_METHODS)
SPECIFICITIES = (0.90, 0.95, 0.98)
RBF_MAX_NEGATIVES = 5000


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def scan_aware_negative_subset(train_rows: np.ndarray, label_by_row: dict[int, int],
                               group_by_row: dict[int, str], max_negatives: int,
                               seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample negatives with a per-scan cap, then top up deterministically."""
    rows = np.asarray(train_rows, dtype=np.int64)
    negatives = np.asarray([row for row in rows if label_by_row[int(row)] == 0], dtype=np.int64)
    if len(negatives) <= max_negatives:
        selected = np.sort(negatives)
    else:
        rng = np.random.default_rng(seed)
        by_scan: dict[str, list[int]] = {}
        for row in negatives:
            by_scan.setdefault(group_by_row[int(row)], []).append(int(row))
        scans = sorted(by_scan)
        quota = max(1, int(np.ceil(max_negatives / len(scans))))
        selected_list: list[int] = []
        for scan in scans:
            choices = np.asarray(by_scan[scan], dtype=np.int64)
            take = min(quota, len(choices))
            selected_list.extend(rng.choice(choices, size=take, replace=False).tolist())
        selected = np.asarray(selected_list, dtype=np.int64)
        if len(selected) > max_negatives:
            selected = rng.choice(selected, size=max_negatives, replace=False)
        elif len(selected) < max_negatives:
            remaining = np.setdiff1d(negatives, selected, assume_unique=False)
            extra = rng.choice(remaining, size=max_negatives - len(selected), replace=False)
            selected = np.concatenate((selected, extra))
        selected = np.sort(selected)
    selected_scans = [group_by_row[int(row)] for row in selected]
    counts = pd.Series(selected_scans).value_counts() if len(selected_scans) else pd.Series(dtype=int)
    audit = {
        "training_negative_rows_available": int(len(negatives)),
        "training_negative_rows_selected": int(len(selected)),
        "scan_count_with_selected_negatives": int(counts.size),
        "min_selected_per_scan": int(counts.min()) if len(counts) else 0,
        "max_selected_per_scan": int(counts.max()) if len(counts) else 0,
        "selection_seed": int(seed),
    }
    return selected.astype(np.int64), audit


def _tensorflow():
    import tensorflow as tf

    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            pass
    return tf


def make_mlp(tf, seed: int):
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=(256,), name="frozen_fusion_features")
    hidden = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(inputs)
    hidden = tf.keras.layers.Dropout(0.2, name="dropout_02")(hidden)
    hidden = tf.keras.layers.Dense(32, activation="relu", name="dense_32")(hidden)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="probability")(hidden)
    model = tf.keras.Model(inputs, output, name="frozen_fusion_mlp")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss=tf.keras.losses.BinaryCrossentropy())
    return model


def fit_mlp_head(tf, x_train: np.ndarray, y_train: np.ndarray, train_groups: np.ndarray,
                 x_validation: np.ndarray, x_target: np.ndarray, seed: int,
                 output_dir: Path, fold: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from tensorflow.keras.callbacks import EarlyStopping

    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    inner_train, inner_validation = next(split.split(x_train, y_train, groups=train_groups))
    inner_scaler = StandardScaler()
    x_inner_train = inner_scaler.fit_transform(x_train[inner_train]).astype(np.float32, copy=False)
    x_inner_validation = inner_scaler.transform(x_train[inner_validation]).astype(np.float32, copy=False)
    inner_train_weights = normalized_sample_weights(y_train[inner_train], "balanced").astype(np.float32)
    inner_validation_weights = normalized_sample_weights(y_train[inner_validation], "balanced").astype(np.float32)
    early_model = make_mlp(tf, seed)
    history = early_model.fit(
        x_inner_train, y_train[inner_train].astype(np.float32),
        sample_weight=inner_train_weights,
        validation_data=(x_inner_validation, y_train[inner_validation].astype(np.float32), inner_validation_weights),
        epochs=80, batch_size=512, shuffle=True, verbose=0,
        callbacks=[EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
    )
    val_loss = np.asarray(history.history.get("val_loss", []), dtype=float)
    selected_epoch = max(1, int(np.argmin(val_loss) + 1)) if len(val_loss) else 1
    del early_model, x_inner_train, x_inner_validation

    full_scaler = StandardScaler()
    full_train = full_scaler.fit_transform(x_train).astype(np.float32, copy=False)
    full_validation = full_scaler.transform(x_validation).astype(np.float32, copy=False)
    full_target = full_scaler.transform(x_target).astype(np.float32, copy=False)
    full_weights = normalized_sample_weights(y_train, "balanced").astype(np.float32)
    final_model = make_mlp(tf, seed + 10000)
    final_model.fit(full_train, y_train.astype(np.float32), sample_weight=full_weights,
                    epochs=selected_epoch, batch_size=512, shuffle=True, verbose=0)
    val_scores = final_model.predict(full_validation, batch_size=512, verbose=0).reshape(-1)
    target_scores = final_model.predict(full_target, batch_size=512, verbose=0).reshape(-1)
    scaler_path = output_dir / "heads" / f"fold{fold}_mlp_scaler.joblib"
    model_path = output_dir / "heads" / f"fold{fold}_mlp.keras"
    joblib.dump(full_scaler, scaler_path)
    final_model.save(model_path, include_optimizer=False)
    result = {
        "fold": int(fold), "inner_validation_scans": int(np.unique(train_groups[inner_validation]).size),
        "inner_training_scans": int(np.unique(train_groups[inner_train]).size),
        "selected_epoch": selected_epoch,
        "architecture": "256-Dense64-ReLU-Dropout0.2-Dense32-ReLU-Dense1-sigmoid",
        "early_stopping": "scan-grouped inner split; validation loss; patience=8; restore_best_weights",
    }
    del final_model, full_train, full_validation, full_target, full_weights
    tf.keras.backend.clear_session()
    return val_scores.astype(float), target_scores.astype(float), result


def make_config(args: argparse.Namespace, xgb_version: str) -> dict[str, Any]:
    return {
        "experiment": 29,
        "exp28_source_oof": str(args.source_oof.resolve()),
        "exp28_target_predictions": str(args.target_predictions.resolve()),
        "feature_cache": str(args.cache_root.resolve()),
        "fold_dir": str(args.fold_dir.resolve()),
        "target_metadata": str(args.target_metadata.resolve()),
        "seed": args.seed,
        "fusion_feature_dim": 256,
        "rbf_max_negatives_per_fold": args.rbf_max_negatives,
        "rbf_subset_policy": "all training positives + scan-capped, fixed-seed negatives; LR fit on same rows",
        "linear_svm": {"C": 1.0, "class_weight": "balanced", "max_iter": 20000, "tol": 0.001},
        "rbf_svm": {"C": 1.0, "gamma": "scale", "class_weight": "balanced", "cache_size_mb": 512},
        "mlp": {"dense": [64, 32], "dropout": 0.2, "early_stop_patience": 8, "max_epochs": 80},
        "xgboost": {"version": xgb_version, "n_estimators": 120, "max_depth": 3,
                    "learning_rate": 0.05, "tree_method": "hist", "device": "cpu"},
    }


def prepare_output(args: argparse.Namespace, xgb_version: str) -> Path:
    output = args.output_dir.resolve()
    config_path = output / "run_config.json"
    config = make_config(args, xgb_version)
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another path")
        if not config_path.is_file():
            raise RuntimeError("Experiment 29 resume configuration is missing")
        previous = json.loads(config_path.read_text())
        if previous != config:
            previous_fixed = {key: value for key, value in previous.items() if key != "linear_svm"}
            config_fixed = {key: value for key, value in config.items() if key != "linear_svm"}
            if not args.refresh_linear_svm or previous_fixed != config_fixed:
                raise RuntimeError("Experiment 29 resume configuration mismatch")
            write_json(config_path, config)
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    for name in ("heads", "fold_cache"):
        (output / name).mkdir(parents=True, exist_ok=True)
    return output


def per_fold_cache_path(output: Path, fold: int) -> Path:
    return output / "fold_cache" / f"fold{fold}_scores.npz"


def _load_xgb():
    from xgboost import XGBClassifier
    import xgboost
    return XGBClassifier, xgboost.__version__


def fit_linear_svm_head(x_train: np.ndarray, y_train: np.ndarray, seed: int):
    head = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=20000,
                  tol=1e-3, random_state=seed),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        head.fit(x_train, y_train)
    convergence_warnings = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
    status = {
        "C": 1.0, "class_weight": "balanced", "max_iter": 20000, "tol": 1e-3,
        "converged": convergence_warnings == 0,
        "convergence_warning_count": int(convergence_warnings),
    }
    return head, status


def refresh_linear_svm_scores(args: argparse.Namespace, output: Path, fold: int,
                              train_rows: np.ndarray, validation_rows: np.ndarray,
                              source_rows: np.ndarray, cache: np.ndarray,
                              cache_rows: np.ndarray, target_features: np.ndarray):
    train_pos = positions_for_rows(cache_rows, train_rows)
    validation_pos = positions_for_rows(cache_rows, validation_rows)
    x_train = derive_features(cache[train_pos], "fusion")
    x_validation = derive_features(cache[validation_pos], "fusion")
    x_target = derive_features(target_features, "fusion")
    source_oof = pd.read_csv(args.source_oof, usecols=["dataset_row", "label"])
    labels_by_row = dict(zip(source_oof["dataset_row"].astype(int), source_oof["label"].astype(int)))
    y_train = np.asarray([labels_by_row[int(row)] for row in train_rows], dtype=np.int64)
    head, status = fit_linear_svm_head(x_train, y_train, args.seed + fold)
    status["fold"] = int(fold)
    joblib.dump(head, output / "heads" / f"fold{fold}_linear_svm.joblib")
    scores = {
        "linear_svm_source": head.decision_function(x_validation).astype(np.float32),
        "linear_svm_target": head.decision_function(x_target).astype(np.float32),
    }
    del head, x_train, x_validation, x_target
    return scores, status


def train_fold(args: argparse.Namespace, output: Path, fold: int,
               train_rows: np.ndarray, validation_rows: np.ndarray,
               source: pd.DataFrame, source_pos: dict[int, int],
               labels_by_row: dict[int, int], groups_by_row: dict[int, str],
               cache: np.ndarray, cache_rows: np.ndarray,
               target_rows: np.ndarray, target_features: np.ndarray,
               xgb_classifier) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    train_positions = positions_for_rows(cache_rows, train_rows)
    validation_positions = positions_for_rows(cache_rows, validation_rows)
    train_labels = np.asarray([labels_by_row[int(row)] for row in train_rows], dtype=np.int64)
    validation_indices = np.asarray([source_pos[int(row)] for row in validation_rows], dtype=np.int64)
    train_groups = np.asarray([groups_by_row[int(row)] for row in train_rows])
    x_train = derive_features(cache[train_positions], "fusion")
    x_validation = derive_features(cache[validation_positions], "fusion")
    x_target = derive_features(target_features, "fusion")
    scores: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {"fold": int(fold), "train_rows": int(len(train_rows)),
                                 "validation_rows": int(len(validation_rows))}

    linear, linear_status = fit_linear_svm_head(x_train, train_labels, args.seed + fold)
    linear_status["fold"] = int(fold)
    scores["linear_svm_source"] = linear.decision_function(x_validation).astype(np.float32)
    scores["linear_svm_target"] = linear.decision_function(x_target).astype(np.float32)
    joblib.dump(linear, output / "heads" / f"fold{fold}_linear_svm.joblib")
    metadata["linear_svm"] = linear_status
    del linear

    selected_negatives, subset_audit = scan_aware_negative_subset(
        train_rows, labels_by_row, groups_by_row, args.rbf_max_negatives, args.seed + fold)
    positive_rows = np.asarray([row for row in train_rows if labels_by_row[int(row)] == 1], dtype=np.int64)
    subset_rows = np.sort(np.concatenate((positive_rows, selected_negatives)))
    subset_positions = positions_for_rows(cache_rows, subset_rows)
    x_subset = derive_features(cache[subset_positions], "fusion")
    y_subset = np.asarray([labels_by_row[int(row)] for row in subset_rows], dtype=np.int64)
    subset_lr, subset_weights = fit_weighted_head(x_subset, y_subset, "balanced", args.seed + 100 + fold)
    scores["logistic_rbf_subset_source"] = subset_lr.predict_proba(x_validation)[:, 1].astype(np.float32)
    scores["logistic_rbf_subset_target"] = subset_lr.predict_proba(x_target)[:, 1].astype(np.float32)
    joblib.dump(subset_lr, output / "heads" / f"fold{fold}_logistic_rbf_subset.joblib")

    rbf = make_pipeline(
        StandardScaler(),
        SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced",
            cache_size=512),
    )
    rbf.fit(x_subset, y_subset)
    scores["rbf_svm_source"] = rbf.decision_function(x_validation).astype(np.float32)
    scores["rbf_svm_target"] = rbf.decision_function(x_target).astype(np.float32)
    joblib.dump(rbf, output / "heads" / f"fold{fold}_rbf_svm.joblib")
    subset_audit.update({
        "fold": int(fold), "training_positive_rows_used": int(len(positive_rows)),
        "subset_total_rows": int(len(subset_rows)),
        "mean_sample_weight": float(subset_weights.mean()),
    })
    del subset_lr, rbf, x_subset, y_subset, subset_weights, subset_positions, subset_rows

    tf = _tensorflow()
    mlp_validation, mlp_target, mlp_metadata = fit_mlp_head(
        tf, x_train, train_labels, train_groups, x_validation, x_target,
        args.seed + 200 + fold, output, fold)
    scores["mlp_source"] = mlp_validation.astype(np.float32)
    scores["mlp_target"] = mlp_target.astype(np.float32)
    metadata["mlp"] = mlp_metadata
    del mlp_validation, mlp_target

    negative_count = int(np.sum(train_labels == 0))
    positive_count = int(np.sum(train_labels == 1))
    xgb = xgb_classifier(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_lambda=1.0, scale_pos_weight=negative_count / positive_count,
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        device="cpu", n_jobs=4, random_state=args.seed + 300 + fold, verbosity=0,
    )
    xgb.fit(x_train, train_labels)
    scores["xgboost_source"] = xgb.predict_proba(x_validation)[:, 1].astype(np.float32)
    scores["xgboost_target"] = xgb.predict_proba(x_target)[:, 1].astype(np.float32)
    xgb.save_model(output / "heads" / f"fold{fold}_xgboost.json")
    metadata["xgboost"] = {"scale_pos_weight": negative_count / positive_count,
                            "training_negatives": negative_count, "training_positives": positive_count}
    del xgb, x_train, x_validation, x_target
    tf.keras.backend.clear_session()
    return scores, {**metadata, "rbf_subset": subset_audit, "validation_indices": validation_indices}


def score_summary(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "sensitivity_at_specificity": {
            f"{int(spec * 100)}%": sensitivity_at_specificity(y, scores, spec)
            for spec in SPECIFICITIES
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    XGBClassifier, xgb_version = _load_xgb()
    output = prepare_output(args, xgb_version)
    source, source_pos, folds = load_source_and_folds(
        argparse.Namespace(source_oof=args.source_oof, fold_dir=args.fold_dir))
    source_rows = source["dataset_row"].to_numpy(dtype=np.int64)
    labels = source["label"].to_numpy(dtype=np.int64)
    labels_by_row = dict(zip(source_rows.astype(int), labels.astype(int)))
    groups_by_row = dict(zip(source_rows.astype(int), source["seriesuid"].astype(str)))
    base_source = {
        "original_mgi_cnn": source["p_original"].to_numpy(dtype=np.float32),
        "logistic_full": source["p_balanced"].to_numpy(dtype=np.float32),
    }

    exp28_target = pd.read_csv(args.target_predictions, usecols=["row_index", "p_original", "p_balanced"])
    exp28_target = exp28_target.sort_values("row_index").reset_index(drop=True)
    target_meta_rows = pd.read_csv(args.target_metadata, usecols=["row_index"])["row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(exp28_target["row_index"].to_numpy(dtype=np.int64), target_meta_rows):
        raise ValueError("Experiment 28 LNDb predictions do not align with target row_index")
    target_rows = target_meta_rows
    base_target = {
        "original_mgi_cnn": exp28_target["p_original"].to_numpy(dtype=np.float32),
        "logistic_full": exp28_target["p_balanced"].to_numpy(dtype=np.float32),
    }
    source_scores = {name: values.copy() for name, values in base_source.items()}
    target_scores = {name: values.copy() for name, values in base_target.items()}
    source_scores.update({name: np.full(len(source), np.nan, dtype=np.float32) for name in NEW_METHODS})
    target_scores.update({name: np.zeros(len(target_rows), dtype=np.float32) for name in NEW_METHODS})
    method_cache_names = {
        "logistic_rbf_subset": ("logistic_rbf_subset_source", "logistic_rbf_subset_target"),
        "linear_svm": ("linear_svm_source", "linear_svm_target"),
        "rbf_svm": ("rbf_svm_source", "rbf_svm_target"),
        "mlp": ("mlp_source", "mlp_target"),
        "xgboost": ("xgboost_source", "xgboost_target"),
    }
    rbf_audit: list[dict[str, Any]] = []
    mlp_audit: list[dict[str, Any]] = []
    linear_svm_audit: list[dict[str, Any]] = []

    for fold, split in enumerate(folds):
        cache_path = per_fold_cache_path(output, fold)
        fold_score_cache = output / "fold_cache" / f"fold{fold}_scores.npz"
        target_feature_path = args.cache_root / "features" / f"lndb_fold{fold}.npy"
        target_features = np.load(target_feature_path, mmap_mode="r", allow_pickle=False)
        if target_features.shape != (len(target_rows), 512):
            raise ValueError(f"Experiment 26 LNDb feature shape mismatch in fold {fold}")
        metadata_path = output / "fold_cache" / f"fold{fold}_metadata.json"
        if args.resume and fold_score_cache.is_file():
            cached = np.load(fold_score_cache, allow_pickle=False)
            if not np.array_equal(cached["source_rows"], split["validation"]) or not np.array_equal(cached["target_rows"], target_rows):
                raise ValueError(f"Experiment 29 fold cache alignment mismatch in fold {fold}")
            fold_scores = {key: cached[key] for key in cached.files if key not in {"source_rows", "target_rows"}}
            fold_meta = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            if args.refresh_linear_svm:
                cache, cache_rows = validate_feature_cache(fold, args.cache_root, source_rows)
                linear_scores, linear_status = refresh_linear_svm_scores(
                    args, output, fold, split["train"], split["validation"], source_rows,
                    cache, cache_rows, target_features)
                fold_scores.update(linear_scores)
                fold_meta["linear_svm"] = linear_status
                atomic_npz(fold_score_cache, source_rows=split["validation"], target_rows=target_rows,
                           **{key: np.asarray(value) for key, value in fold_scores.items()})
                write_json(metadata_path, fold_meta)
                del cache, cache_rows
        else:
            cache, cache_rows = validate_feature_cache(fold, args.cache_root, source_rows)
            fold_scores, fold_meta = train_fold(args, output, fold, split["train"], split["validation"],
                                                source, source_pos, labels_by_row, groups_by_row,
                                                cache, cache_rows, target_rows, target_features, XGBClassifier)
            write_json(metadata_path, fold_meta)
            atomic_npz(fold_score_cache, source_rows=split["validation"], target_rows=target_rows,
                       **{key: np.asarray(value) for key, value in fold_scores.items()})
            del cache, cache_rows
        validation_indices = np.asarray([source_pos[int(row)] for row in split["validation"]], dtype=np.int64)
        for method, (source_key, target_key) in method_cache_names.items():
            source_scores[method][validation_indices] = fold_scores[source_key]
            target_scores[method] += fold_scores[target_key] / 5.0
        if "rbf_subset" in fold_meta:
            rbf_audit.append(fold_meta["rbf_subset"])
        if "mlp" in fold_meta:
            mlp_audit.append(fold_meta["mlp"])
        if "linear_svm" in fold_meta:
            linear_svm_audit.append(fold_meta["linear_svm"])
        print(f"[alternative-heads] fold {fold} complete")
        del target_features, fold_scores

    if any(not np.isfinite(scores).all() for scores in source_scores.values()):
        raise RuntimeError("Incomplete Experiment 29 source OOF scores")
    if any(not np.isfinite(scores).all() for scores in target_scores.values()):
        raise RuntimeError("Incomplete Experiment 29 target predictions")

    source_output = source[["dataset_row", "seriesuid", "label"]].copy()
    for method, scores in source_scores.items():
        source_output[f"p_{method}"] = scores
    source_path = output / "source_oof_predictions.csv"
    write_csv(source_path, source_output)
    target_output = pd.DataFrame({"row_index": target_rows})
    for method, scores in target_scores.items():
        target_output[f"p_{method}"] = scores
    target_path = output / "lndb_predictions_unlabeled.csv"
    write_csv(target_path, target_output)

    source_thresholds: dict[str, Any] = {}
    source_metrics: dict[str, Any] = {}
    for method, scores in source_scores.items():
        source_metrics[method] = score_summary(labels, scores)
        source_thresholds[method] = {}
        for spec in SPECIFICITIES:
            threshold, achieved = threshold_for_specificity(labels, scores, spec)
            source_thresholds[method][f"{int(spec * 100)}%"] = {
                "threshold": threshold, "achieved_source_specificity": achieved}
    write_json(output / "source_metrics.json", {
        "protocol": "Five-fold scan-disjoint LUNA OOF; frozen Experiment 26 Fusion features.",
        "n_candidates": int(len(labels)), "n_scans": int(source["seriesuid"].nunique()),
        "positive_count": int(np.sum(labels == 1)), "negative_count": int(np.sum(labels == 0)),
        "methods": source_metrics,
        "thresholds_calibrated_on_luna_oof_only": source_thresholds,
        "selected_source_model": sorted(
            source_metrics,
            key=lambda method: (
                source_metrics[method]["sensitivity_at_specificity"]["95%"]["sensitivity"],
                source_metrics[method]["roc_auc"], source_metrics[method]["average_precision"]),
            reverse=True)[0],
        "selection_rule": "LUNA OOF sensitivity at 95% specificity, then ROC-AUC and AP; selection does not use LNDb.",
        "rbf_subset_by_fold": rbf_audit,
        "mlp_training_by_fold": mlp_audit,
        "linear_svm_convergence_by_fold": linear_svm_audit,
        "xgboost_version": xgb_version,
    })

    # Load target labels and scan groups only after the label-free prediction file has been saved.
    target_meta = pd.read_csv(args.target_metadata, usecols=["row_index", "LNDbID", "class_label"])
    target_meta = target_meta.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(target_meta["row_index"].to_numpy(dtype=np.int64), target_rows):
        raise ValueError("LNDb labels do not align with saved predictions")
    target_y = target_meta["class_label"].to_numpy(dtype=np.int64)
    target_groups = target_meta["LNDbID"].astype(str).to_numpy()
    target_metrics: dict[str, Any] = {}
    for method, scores in target_scores.items():
        result: dict[str, Any] = {
            "roc_auc": float(roc_auc_score(target_y, scores)),
            "average_precision": float(average_precision_score(target_y, scores)),
            "sensitivity_at_specificity_evaluation_only": {
                f"{int(spec * 100)}%": sensitivity_at_specificity(target_y, scores, spec)
                for spec in SPECIFICITIES
            },
            "source_calibrated_threshold_metrics": {},
        }
        for spec in SPECIFICITIES:
            key = f"{int(spec * 100)}%"
            threshold = source_thresholds[method][key]["threshold"]
            confusion = metrics_at_threshold(target_y, scores, threshold)
            confusion["achieved_source_specificity"] = source_thresholds[method][key]["achieved_source_specificity"]
            result["source_calibrated_threshold_metrics"][key] = confusion
        target_metrics[method] = result
    summary = {
        "protocol": "Frozen feature heads; LNDb labels used only for final scoring after predictions were persisted.",
        "n_lndb_candidates": int(len(target_y)), "n_lndb_scans": int(np.unique(target_groups).size),
        "positive_count": int(np.sum(target_y == 1)), "negative_count": int(np.sum(target_y == 0)),
        "methods": target_metrics,
        "source_thresholds_calibrated_on_luna_oof_only": source_thresholds,
        "interpretation_limit": "Finding-centered candidate classification; not detector/FROC/FP-per-scan evaluation.",
        "xgboost_version": xgb_version,
    }
    write_json(output / "target_metrics.json", summary)
    write_json(output / "summary.json", {
        "source_metrics": str((output / "source_metrics.json").relative_to(output)),
        "target_metrics": str((output / "target_metrics.json").relative_to(output)),
        "source_oof_predictions": str(source_path.relative_to(output)),
        "lndb_predictions_unlabeled": str(target_path.relative_to(output)),
        "xgboost_version": xgb_version,
        "selected_source_model": json.loads((output / "source_metrics.json").read_text())["selected_source_model"],
    })
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-root", type=Path, default=EXP26_ROOT)
    parser.add_argument("--source-oof", type=Path, default=DEFAULT_SOURCE_OOF)
    parser.add_argument("--target-predictions", type=Path, default=DEFAULT_TARGET_PREDICTIONS)
    parser.add_argument("--target-metadata", type=Path, default=DEFAULT_TARGET_METADATA)
    parser.add_argument("--fold-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--seed", type=int, default=2901)
    parser.add_argument("--rbf-max-negatives", type=int, default=RBF_MAX_NEGATIVES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-linear-svm", action="store_true",
                        help="Recompute only the cached Linear SVM scores after changing its convergence settings")
    args = parser.parse_args()
    if args.rbf_max_negatives < 1:
        parser.error("--rbf-max-negatives must be positive")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
