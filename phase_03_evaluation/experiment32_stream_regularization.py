#!/usr/bin/env python3
"""Source-only stream-specific consistency regularization on frozen MGI-CNN features.

The CNN is never trained or modified. Perturbations are independent Gaussian
noise on the two pooled feature streams, scaled from LUNA training statistics
and accepted only when source-validation stability checks pass. LNDb labels are
loaded only after label-free predictions are saved.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from phase_03_evaluation.experiment26_size_aware_routing import derive_features, positions_for_rows
from phase_03_evaluation.experiment28_fusion_class_weights import (
    DEFAULT_FOLD_DIR,
    DEFAULT_TARGET_METADATA,
    EXP26_ROOT,
    load_source_and_folds,
    normalized_sample_weights,
    sensitivity_at_specificity,
    threshold_for_specificity,
    validate_feature_cache,
    write_csv,
    write_json,
)
from phase_03_evaluation.experiment30_32_utils import (
    bootstrap_auc_ci,
    confusion_metrics,
    load_evaluation_metadata,
    load_target_row_groups,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_OOF = EXP26_ROOT / "source/source_oof_predictions.csv"
DEFAULT_TARGET_PREDICTIONS = EXP26_ROOT / "target/lndb_predictions_unlabeled.csv"
EXP29_ROOT = ROOT / "runs/experiment29_frozen_feature_heads"
EXP29_SOURCE_OOF = EXP29_ROOT / "source_oof_predictions.csv"
EXP29_TARGET_PREDICTIONS = EXP29_ROOT / "lndb_predictions_unlabeled.csv"
DEFAULT_OUTPUT = ROOT / "runs/experiment32_stream_regularization"
VARIANTS = ("no_regularization", "ordinary_noise_augmentation", "zi_only_regularization",
            "zo_only_regularization", "equal_weight_consistency", "adaptive_stream_consistency")
PERTURBATION_ALPHAS = (0.005, 0.01, 0.02, 0.05)
LAMBDA_GRID = (0.01, 0.1, 1.0)
EPOCHS = 12
TUNE_EPOCHS = 8
BATCH_SIZE = 1024
SPECIFICITIES = (0.90, 0.95, 0.98)


def configure_tensorflow():
    import tensorflow as tf

    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            pass
    return tf


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(x, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def sigmoid_tf(tf, x):
    return tf.math.sigmoid(tf.clip_by_value(x, -40.0, 40.0))


def adaptive_lambda_shares(instability_in: float, instability_out: float) -> tuple[float, float]:
    total = float(max(instability_in, 0.0) + max(instability_out, 0.0))
    if not np.isfinite(total) or total < 1e-12:
        return 0.5, 0.5
    return max(instability_in, 0.0) / total, max(instability_out, 0.0) / total


def choose_alpha(validation_y: np.ndarray, base_scores: np.ndarray,
                 perturbed_scores: dict[float, np.ndarray], max_auc_drop: float = 0.01,
                 max_flip_rate: float = 0.02) -> tuple[float, dict[str, Any]]:
    y = np.asarray(validation_y, dtype=np.int64)
    base = np.asarray(base_scores, dtype=float)
    base_auc = float(roc_auc_score(y, base))
    base_label = base >= 0.5
    records = []
    acceptable = []
    for alpha, repetitions in perturbed_scores.items():
        scores = np.mean(np.stack(repetitions, axis=0), axis=0)
        auc = float(roc_auc_score(y, scores))
        flip = float(np.mean((scores >= 0.5) != base_label))
        item = {"alpha": float(alpha), "auc": auc, "auc_drop": base_auc - auc,
                "prediction_flip_rate": flip}
        records.append(item)
        if auc >= base_auc - max_auc_drop and flip <= max_flip_rate:
            acceptable.append(float(alpha))
    selected = max(acceptable) if acceptable else min(perturbed_scores)
    return selected, {"base_validation_auc": base_auc, "max_auc_drop": max_auc_drop,
                      "max_prediction_flip_rate": max_flip_rate, "candidate_results": records,
                      "selected_alpha": float(selected),
                      "selected_by_source_validation_only": True,
                      "fallback_used": not bool(acceptable)}


def source_noise_tuning(model, validation_features: np.ndarray, validation_y: np.ndarray,
                        alpha: float, stream: str, seed: int, repeats: int = 3):
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    out = []
    for repetition in range(repeats):
        noise = rng.normal(0.0, alpha, size=validation_features.shape).astype(np.float32)
        perturbed = validation_features.copy()
        if stream == "zi":
            perturbed[:, :256] += noise[:, :256]
        elif stream == "zo":
            perturbed[:, 256:] += noise[:, 256:]
        else:
            raise ValueError(stream)
        out.append(model.predict(perturbed, batch_size=2048, verbose=0).reshape(-1))
    return out


def build_mlp(tf, seed: int):
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input(shape=(512,), name="frozen_zi_zo_features")
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(inp)
    x = tf.keras.layers.Dropout(0.2, name="dropout_02")(x)
    x = tf.keras.layers.Dense(32, activation="relu", name="dense_32")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="probability")(x)
    model = tf.keras.Model(inp, out, name="stream_regularization_mlp")
    return model


def train_variant(tf, x_train: np.ndarray, y_train: np.ndarray, sample_weights: np.ndarray,
                  variant: str, alpha_in: float, alpha_out: float,
                  lambda_in: float, lambda_out: float, seed: int,
                  epochs: int = EPOCHS) -> Any:
    tf.keras.utils.set_random_seed(seed)
    model = build_mlp(tf, seed)
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    x = np.asarray(x_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float32)
    weights = np.asarray(sample_weights, dtype=np.float32)
    rng = np.random.default_rng(seed)
    dataset_rows = np.arange(len(y))

    @tf.function(reduce_retracing=True)
    def step(xb, yb, wb, noise_in, noise_out):
        with tf.GradientTape() as tape:
            base_train = model(xb, training=True)
            base_loss_each = tf.keras.losses.binary_crossentropy(yb, base_train)
            base_loss = tf.reduce_sum(base_loss_each * wb) / tf.reduce_sum(wb)
            if variant == "ordinary_noise_augmentation":
                noisy_x = tf.concat([xb[:, :256] + noise_in, xb[:, 256:] + noise_out], axis=1)
                noisy_prob = model(noisy_x, training=True)
                noisy_loss_each = tf.keras.losses.binary_crossentropy(yb, noisy_prob)
                noisy_loss = tf.reduce_sum(noisy_loss_each * wb) / tf.reduce_sum(wb)
                loss = 0.5 * (base_loss + noisy_loss)
            elif variant in {"zi_only_regularization", "zo_only_regularization",
                             "equal_weight_consistency", "adaptive_stream_consistency"}:
                base_eval = model(xb, training=False)
                if variant in {"zi_only_regularization", "equal_weight_consistency", "adaptive_stream_consistency"}:
                    in_x = tf.concat([xb[:, :256] + noise_in, xb[:, 256:]], axis=1)
                    in_prob = model(in_x, training=False)
                    regularizer_in = tf.reduce_mean(tf.square(base_eval - in_prob))
                else:
                    regularizer_in = tf.constant(0.0, dtype=tf.float32)
                if variant in {"zo_only_regularization", "equal_weight_consistency", "adaptive_stream_consistency"}:
                    out_x = tf.concat([xb[:, :256], xb[:, 256:] + noise_out], axis=1)
                    out_prob = model(out_x, training=False)
                    regularizer_out = tf.reduce_mean(tf.square(base_eval - out_prob))
                else:
                    regularizer_out = tf.constant(0.0, dtype=tf.float32)
                loss = base_loss + lambda_in * regularizer_in + lambda_out * regularizer_out
            else:
                loss = base_loss
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    for epoch in range(epochs):
        rng.shuffle(dataset_rows)
        for start in range(0, len(dataset_rows), BATCH_SIZE):
            idx = dataset_rows[start:start + BATCH_SIZE]
            xb = x[idx]
            noise_in = rng.normal(0.0, alpha_in, size=(len(idx), 256)).astype(np.float32)
            noise_out = rng.normal(0.0, alpha_out, size=(len(idx), 256)).astype(np.float32)
            step(xb, y[idx, None], weights[idx], noise_in, noise_out)
    return model


def tune_source_perturbations(args: argparse.Namespace, tf, cache: np.ndarray,
                              cache_rows: np.ndarray, train_rows: np.ndarray,
                              validation_rows: np.ndarray, labels_by_row: dict[int, int],
                              source_oof: pd.DataFrame) -> dict[str, Any]:
    train_pos = positions_for_rows(cache_rows, train_rows)
    validation_pos = positions_for_rows(cache_rows, validation_rows)
    x_train_raw = np.asarray(cache[train_pos], dtype=np.float32)
    x_validation_raw = np.asarray(cache[validation_pos], dtype=np.float32)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw).astype(np.float32, copy=False)
    x_validation = scaler.transform(x_validation_raw).astype(np.float32, copy=False)
    y_train = np.asarray([labels_by_row[int(row)] for row in train_rows], dtype=np.int64)
    y_validation = np.asarray([labels_by_row[int(row)] for row in validation_rows], dtype=np.int64)
    weights = normalized_sample_weights(y_train, "balanced").astype(np.float32)
    base_model = train_variant(tf, x_train, y_train, weights, "no_regularization", 0.0, 0.0,
                               0.0, 0.0, args.seed + 3200, epochs=TUNE_EPOCHS)
    base_scores = base_model.predict(x_validation, batch_size=2048, verbose=0).reshape(-1)
    source_details = {}
    selected_alphas = {}
    instability = {}
    for stream in ("zi", "zo"):
        perturbed = {}
        for idx, alpha in enumerate(PERTURBATION_ALPHAS):
            perturbed[alpha] = source_noise_tuning(
                base_model, x_validation, y_validation, alpha, stream, args.seed + 3300 + idx)
        chosen, details = choose_alpha(y_validation, base_scores, perturbed)
        selected_alphas[stream] = chosen
        stream_scores = np.mean(np.stack(perturbed[chosen], axis=0), axis=0)
        base_logits = np.log(np.clip(base_scores, 1e-6, 1-1e-6) / np.clip(1-base_scores, 1e-6, 1.0))
        perturbed_logits = np.log(np.clip(stream_scores, 1e-6, 1-1e-6) / np.clip(1-stream_scores, 1e-6, 1.0))
        instability[stream] = float(np.mean((perturbed_logits - base_logits) ** 2))
        source_details[stream] = details
    lambda_scores = []
    for idx, lambda_total in enumerate(LAMBDA_GRID):
        tune_model = train_variant(tf, x_train, y_train, weights, "equal_weight_consistency",
                                   selected_alphas["zi"], selected_alphas["zo"],
                                   lambda_total / 2.0, lambda_total / 2.0,
                                   args.seed + 3400 + idx, epochs=TUNE_EPOCHS)
        val_scores = tune_model.predict(x_validation, batch_size=2048, verbose=0).reshape(-1)
        lambda_scores.append({
            "lambda_total": float(lambda_total),
            "source_validation_auc": float(roc_auc_score(y_validation, val_scores)),
            "source_validation_ap": float(average_precision_score(y_validation, val_scores)),
        })
        del tune_model
        tf.keras.backend.clear_session()
    chosen_lambda = sorted(lambda_scores, key=lambda item: (item["source_validation_auc"], item["source_validation_ap"]), reverse=True)[0]["lambda_total"]
    share_in, share_out = adaptive_lambda_shares(instability["zi"], instability["zo"])
    del base_model, x_train_raw, x_validation_raw, x_train, x_validation
    tf.keras.backend.clear_session()
    return {
        "tuning_fold": 0,
        "tuning_protocol": "fold0 LUNA train/validation only; no LNDb labels or data used to select perturbations/lambda",
        "perturbation_alphas_by_stream": selected_alphas,
        "perturbation_validation_checks": source_details,
        "stream_instability_source_validation_logit_mse": instability,
        "adaptive_lambda_shares": {"zi": share_in, "zo": share_out},
        "lambda_grid_validation_results": lambda_scores,
        "selected_lambda_total": float(chosen_lambda),
        "regularization_loss": "mean squared probability change from unperturbed to singly perturbed stream",
        "ordinary_noise_augmentation": "classification loss on original and noise-perturbed concatenated features",
    }


def prepare_output(args: argparse.Namespace, tuning: dict[str, Any] | None = None) -> Path:
    config = {
        "experiment": 32,
        "feature_cache_root": str(args.cache_root.resolve()),
        "source_oof": str(args.source_oof.resolve()),
        "target_metadata": str(args.metadata.resolve()),
        "source_folds": str(args.fold_dir.resolve()),
        "seed": args.seed,
        "epochs": EPOCHS,
        "tune_epochs": TUNE_EPOCHS,
        "batch_size": BATCH_SIZE,
        "mlp": [512, 64, 32, 1],
        "dropout": 0.2,
        "regularization_variants": list(VARIANTS),
        "perturbation_alphas": list(PERTURBATION_ALPHAS),
        "lambda_grid": list(LAMBDA_GRID),
        "xgboost_version": "3.4.1 (used only as existing baseline in outputs, not trained here)",
    }
    output = args.output_dir.resolve()
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another path")
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise RuntimeError("Experiment 32 resume configuration mismatch")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    for name in ("heads", "fold_cache", "source"):
        (output / name).mkdir(parents=True, exist_ok=True)
    return output


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = prepare_output(args)
    source_oof = pd.read_csv(args.source_oof)
    source_oof = source_oof.sort_values("dataset_row").reset_index(drop=True)
    source_rows = source_oof["dataset_row"].to_numpy(dtype=np.int64)
    source_labels = source_oof["label"].to_numpy(dtype=np.int64)
    source_pos = {int(row): i for i, row in enumerate(source_rows)}
    labels_by_row = dict(zip(source_rows.astype(int), source_labels.astype(int)))
    source_groups_by_row = dict(zip(source_rows.astype(int), source_oof["seriesuid"].astype(str)))
    source, _, folds = load_source_and_folds(
        argparse.Namespace(source_oof=args.source_oof, fold_dir=args.fold_dir))
    if not np.array_equal(source["dataset_row"].to_numpy(dtype=np.int64), source_rows):
        raise ValueError("Source OOF row mapping mismatch")
    target_row_groups = load_target_row_groups(args.metadata)
    target_rows = target_row_groups["row_index"].to_numpy(dtype=np.int64)
    exp26_target = pd.read_csv(args.target_predictions).sort_values("row_index").reset_index(drop=True)
    exp29_target = pd.read_csv(args.exp29_target_predictions).sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(exp26_target["row_index"].to_numpy(dtype=np.int64), target_rows) or not np.array_equal(exp29_target["row_index"].to_numpy(dtype=np.int64), target_rows):
        raise ValueError("Existing target predictions do not align with row_index")

    tf = configure_tensorflow()
    # Tune alpha and lambda only from the source fold-0 training/validation split.
    feature_cache0, rows_cache0 = validate_feature_cache(0, args.cache_root, source_rows)
    tuning_path = output / "source_tuning.json"
    if args.resume and tuning_path.is_file():
        tuning = json.loads(tuning_path.read_text())
    else:
        tuning = tune_source_perturbations(args, tf, feature_cache0,
                                           rows_cache0, folds[0]["train"], folds[0]["validation"],
                                           labels_by_row, source_oof)
        write_json(tuning_path, tuning)
    perturbation_rows = [
        {"stream": stream, **record}
        for stream, details in tuning["perturbation_validation_checks"].items()
        for record in details["candidate_results"]
    ]
    write_csv(output / "source" / "perturbation_validation.csv", pd.DataFrame(perturbation_rows))
    write_csv(output / "source" / "lambda_validation.csv",
              pd.DataFrame(tuning["lambda_grid_validation_results"]))
    del feature_cache0, rows_cache0

    source_scores = {
        "original_mgi_cnn": source_oof["p_original"].to_numpy(dtype=np.float32),
        "fusion_logistic": source_oof["p_fusion"].to_numpy(dtype=np.float32),
        "concatenated_logistic": source_oof["p_zi_plus_zo"].to_numpy(dtype=np.float32),
    }
    exp29_source = pd.read_csv(args.exp29_source_oof, usecols=["dataset_row", "p_linear_svm"]).sort_values("dataset_row")
    if not np.array_equal(exp29_source["dataset_row"].to_numpy(dtype=np.int64), source_rows):
        raise ValueError("Experiment 29 source rows do not align with Experiment 26 OOF rows")
    source_scores["linear_svm"] = exp29_source["p_linear_svm"].to_numpy(dtype=np.float32)
    new_variants = VARIANTS
    source_scores.update({name: np.full(len(source_rows), np.nan, dtype=np.float32) for name in new_variants})

    target_scores = {
        "original_mgi_cnn": exp26_target["p_original"].to_numpy(dtype=np.float32),
        "fusion_logistic": exp26_target["p_fusion"].to_numpy(dtype=np.float32),
        "concatenated_logistic": exp26_target["p_zi_plus_zo"].to_numpy(dtype=np.float32),
        "linear_svm": exp29_target["p_linear_svm"].to_numpy(dtype=np.float32),
    }
    target_scores.update({name: np.zeros(len(target_rows), dtype=np.float32) for name in new_variants})
    source_fold_by_row = np.full(len(source_rows), -1, dtype=np.int64)
    for fold, split in enumerate(folds):
        source_fold_by_row[[source_pos[int(row)] for row in split["validation"]]] = fold

    instability_shares = tuning["adaptive_lambda_shares"]
    lambda_total = float(tuning["selected_lambda_total"])
    alpha_zi = float(tuning["perturbation_alphas_by_stream"]["zi"])
    alpha_zo = float(tuning["perturbation_alphas_by_stream"]["zo"])
    fold_audit: list[dict[str, Any]] = []

    for fold, split in enumerate(folds):
        target_features = np.load(args.cache_root / "features" / f"lndb_fold{fold}.npy",
                                  mmap_mode="r", allow_pickle=False)
        if target_features.shape != (len(target_rows), 512):
            raise ValueError(f"Experiment 26 target feature cache mismatch in fold {fold}")
        score_cache = output / "fold_cache" / f"fold{fold}_scores.npz"
        metadata_path = output / "fold_cache" / f"fold{fold}_metadata.json"
        if args.resume and score_cache.is_file():
            cached = np.load(score_cache, allow_pickle=False)
            if not np.array_equal(cached["source_rows"], split["validation"]) or not np.array_equal(cached["target_rows"], target_rows):
                raise ValueError(f"Experiment 32 fold cache mismatch in fold {fold}")
            fold_source_scores = {name: cached[f"source_{name}"] for name in VARIANTS}
            fold_target_scores = {name: cached[f"target_{name}"] for name in VARIANTS}
            audit = json.loads(metadata_path.read_text()) if metadata_path.exists() else {"fold": fold}
        else:
            cache, cache_rows = validate_feature_cache(fold, args.cache_root, source_rows)
            train_pos = positions_for_rows(cache_rows, split["train"])
            val_pos = positions_for_rows(cache_rows, split["validation"])
            x_train_raw = np.asarray(cache[train_pos], dtype=np.float32)
            x_val_raw = np.asarray(cache[val_pos], dtype=np.float32)
            y_train = np.asarray([labels_by_row[int(row)] for row in split["train"]], dtype=np.int64)
            y_val = np.asarray([labels_by_row[int(row)] for row in split["validation"]], dtype=np.int64)
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x_train_raw).astype(np.float32, copy=False)
            x_val = scaler.transform(x_val_raw).astype(np.float32, copy=False)
            x_target = scaler.transform(np.asarray(target_features, dtype=np.float32)).astype(np.float32, copy=False)
            sample_weights = normalized_sample_weights(y_train, "balanced").astype(np.float32)
            adaptive_in = lambda_total * float(instability_shares["zi"])
            adaptive_out = lambda_total * float(instability_shares["zo"])
            lambda_config = {
                "no_regularization": (0.0, 0.0),
                "ordinary_noise_augmentation": (0.0, 0.0),
                "zi_only_regularization": (lambda_total, 0.0),
                "zo_only_regularization": (0.0, lambda_total),
                "equal_weight_consistency": (lambda_total / 2.0, lambda_total / 2.0),
                "adaptive_stream_consistency": (adaptive_in, adaptive_out),
            }
            fold_source_scores = {}
            fold_target_scores = {}
            for variant_index, variant in enumerate(VARIANTS):
                model = train_variant(
                    tf, x_train, y_train, sample_weights, variant, alpha_zi, alpha_zo,
                    *lambda_config[variant], seed=args.seed + fold * 100 + variant_index, epochs=EPOCHS)
                fold_source_scores[variant] = model.predict(x_val, batch_size=BATCH_SIZE, verbose=0).reshape(-1).astype(np.float32)
                fold_target_scores[variant] = model.predict(x_target, batch_size=BATCH_SIZE, verbose=0).reshape(-1).astype(np.float32)
                model.save(output / "heads" / f"fold{fold}_{variant}.keras", include_optimizer=False)
                del model
                tf.keras.backend.clear_session()
            fold_audit_row = {
                "fold": fold, "train_scans": int(len(set(source_groups_by_row[int(r)] for r in split["train"]))),
                "validation_scans": int(len(set(source_groups_by_row[int(r)] for r in split["validation"]))),
                "train_candidates": int(len(split["train"])), "validation_candidates": int(len(split["validation"])),
                "train_positives": int(np.sum(y_train == 1)), "train_negatives": int(np.sum(y_train == 0)),
                "validation_positives": int(np.sum(y_val == 1)), "validation_negatives": int(np.sum(y_val == 0)),
                "lambda_total": lambda_total, "lambda_in": adaptive_in, "lambda_out": adaptive_out,
                "alpha_zi": alpha_zi, "alpha_zo": alpha_zo,
            }
            audit = fold_audit_row
            atomic_npz(score_cache, source_rows=split["validation"], target_rows=target_rows,
                       **{f"source_{key}": val for key, val in fold_source_scores.items()},
                       **{f"target_{key}": val for key, val in fold_target_scores.items()})
            write_json(metadata_path, audit)
            write_json(output / "heads" / f"fold{fold}_feature_scaler.json", {
                "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                "note": "Feature scaler fitted only on source LUNA training rows."})
            del cache, cache_rows, x_train_raw, x_val_raw, x_train, x_val, x_target, scaler, sample_weights
        validation_indices = np.asarray([source_pos[int(row)] for row in split["validation"]], dtype=np.int64)
        for variant in VARIANTS:
            source_scores[variant][validation_indices] = fold_source_scores[variant]
            target_scores[variant] += fold_target_scores[variant] / 5.0
        fold_audit.append(audit)
        del target_features, fold_source_scores, fold_target_scores
        print(f"[stream-regularization] fold {fold} complete", flush=True)

    if any(not np.isfinite(values).all() for values in source_scores.values()):
        raise RuntimeError("Incomplete Experiment 32 source OOF predictions")
    if any(not np.isfinite(values).all() for values in target_scores.values()):
        raise RuntimeError("Incomplete Experiment 32 target predictions")
    source_frame = source_oof[["dataset_row", "seriesuid", "label"]].copy()
    source_frame["source_fold"] = source_fold_by_row
    for name, values in source_scores.items():
        source_frame[f"p_{name}"] = values
    source_prediction_path = output / "source_oof_predictions.csv"
    write_csv(source_prediction_path, source_frame)
    target_frame = pd.DataFrame({"row_index": target_rows})
    for name, values in target_scores.items():
        target_frame[f"p_{name}"] = values
    target_prediction_path = output / "lndb_predictions_unlabeled.csv"
    write_csv(target_prediction_path, target_frame)

    # Exclude fold 0 from primary source OOF calibration because it was used to select perturbation scales/lambda.
    calibration_mask = source_frame["source_fold"].to_numpy(dtype=np.int64) != 0
    calibration_labels = source_frame.loc[calibration_mask, "label"].to_numpy(dtype=np.int64)
    source_thresholds = {}
    source_metrics = {}
    for name, values in source_scores.items():
        calibration_scores = np.asarray(values)[calibration_mask]
        source_metrics[name] = {
            "primary_oof_folds": "1-4; fold 0 used for source-only perturbation/lambda selection",
            "roc_auc": float(roc_auc_score(calibration_labels, calibration_scores)),
            "average_precision": float(average_precision_score(calibration_labels, calibration_scores)),
            "sensitivity_at_specificity": {
                f"{int(spec * 100)}%": sensitivity_at_specificity(calibration_labels, calibration_scores, spec)
                for spec in SPECIFICITIES
            },
        }
        source_thresholds[name] = {}
        for spec in SPECIFICITIES:
            threshold, achieved = threshold_for_specificity(calibration_labels, calibration_scores, spec)
            source_thresholds[name][f"{int(spec * 100)}%"] = {
                "threshold": threshold, "achieved_source_specificity": achieved}
    write_json(output / "source_metrics.json", {
        "source_candidates_used_for_primary_metrics": int(np.sum(calibration_mask)),
        "source_scans_used_for_primary_metrics": int(source_frame.loc[calibration_mask, "seriesuid"].nunique()),
        "fold0_tuning_rows_excluded_from_primary_oof_metrics": int(np.sum(~calibration_mask)),
        "methods": source_metrics,
        "thresholds_calibrated_on_luna_folds1_4_only": source_thresholds,
        "tuning": tuning,
        "fold_training_audit": fold_audit,
    })

    # LNDb labels are loaded only after predictions and source thresholds are saved.
    target_meta = load_evaluation_metadata(args.metadata, target_rows)
    target_labels = target_meta["class_label"].to_numpy(dtype=np.int64)
    target_groups = target_meta["LNDbID"].astype(str).to_numpy()
    target_metrics = {}
    for name, values in target_scores.items():
        scores = np.asarray(values, dtype=float)
        result = {
            "roc_auc": float(roc_auc_score(target_labels, scores)),
            "average_precision": float(average_precision_score(target_labels, scores)),
            "sensitivity_at_specificity_evaluation_only": {
                f"{int(spec * 100)}%": sensitivity_at_specificity(target_labels, scores, spec)
                for spec in SPECIFICITIES
            },
            "source_calibrated_threshold_metrics": {},
        }
        for spec in SPECIFICITIES:
            key = f"{int(spec * 100)}%"
            result["source_calibrated_threshold_metrics"][key] = confusion_metrics(
                target_labels, scores, source_thresholds[name][key]["threshold"])
        target_metrics[name] = result
    paired_results = paired_bootstrap_differences(
        target_labels, target_groups, target_scores,
        pairs=(("adaptive_stream_consistency", "fusion_logistic"),
               ("adaptive_stream_consistency", "linear_svm"),
               ("adaptive_stream_consistency", "no_regularization"),
               ("adaptive_stream_consistency", "ordinary_noise_augmentation"),
               ("equal_weight_consistency", "adaptive_stream_consistency")),
        repetitions=args.bootstrap_replicates, seed=args.seed + 32)
    write_json(output / "target_metrics.json", {
        "n_candidates": int(len(target_labels)), "n_scans": int(np.unique(target_groups).size),
        "positive_count": int(np.sum(target_labels == 1)), "negative_count": int(np.sum(target_labels == 0)),
        "methods": target_metrics,
        "paired_scan_cluster_bootstrap_auc_differences": paired_results,
        "target_labels_used_only_after_predictions_saved": True,
        "interpretation_limit": "Finding-centered classification on a previously examined LNDb cohort; exploratory only.",
    })
    combined_rows = []
    for domain, metrics in (("LUNA_source_oof_folds_1_4", source_metrics), ("LNDb_final_evaluation", target_metrics)):
        for method, result in metrics.items():
            combined_rows.append({"domain": domain, "method": method, "roc_auc": result["roc_auc"],
                                  "average_precision": result["average_precision"],
                                  **{f"sensitivity_at_{key}_specificity": value["sensitivity"]
                                     for key, value in result["sensitivity_at_specificity" if domain.startswith("LUNA") else "sensitivity_at_specificity_evaluation_only"].items()}})
    write_csv(output / "regularization_results.csv", pd.DataFrame(combined_rows))
    create_plots(output, tuning, source_metrics, target_metrics, paired_results)
    summary = {
        "protocol": "Source-only perturbation/lambda tuning on LUNA fold0; cross-fitted source and target predictions with frozen CNNs.",
        "tuning": tuning,
        "source_metrics": str((output / "source_metrics.json").relative_to(output)),
        "target_metrics": str((output / "target_metrics.json").relative_to(output)),
        "regularization_results": str((output / "regularization_results.csv").relative_to(output)),
        "target_prediction_file_label_free": str(target_prediction_path.relative_to(output)),
        "novelty_claim": "Not claimed; the report compares against existing consistency/Jacobian/branch regularization literature.",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, default=str))
    return summary


def paired_bootstrap_differences(labels: np.ndarray, groups: np.ndarray, score_map: dict[str, np.ndarray],
                                  pairs: tuple[tuple[str, str], ...], repetitions: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups).astype(str)
    unique = np.unique(groups)
    per_group = {scan: np.flatnonzero(groups == scan) for scan in unique}
    result = {}
    for a, b in pairs:
        point = float(roc_auc_score(labels, score_map[a]) - roc_auc_score(labels, score_map[b]))
        values = []
        for _ in range(repetitions):
            sample_groups = rng.choice(unique, size=len(unique), replace=True)
            idx = np.concatenate([per_group[scan] for scan in sample_groups])
            if np.unique(labels[idx]).size < 2:
                continue
            values.append(float(roc_auc_score(labels[idx], score_map[a][idx])
                                - roc_auc_score(labels[idx], score_map[b][idx])))
        interval = np.quantile(values, [0.025, 0.975]).tolist() if values else None
        result[f"{a}_minus_{b}"] = {
            "point_difference": point,
            "ci_95_percentile": [float(interval[0]), float(interval[1])] if interval else None,
            "valid_replicates": int(len(values)), "replicates_requested": int(repetitions),
            "ci_excludes_zero": bool(interval[1] < 0 or interval[0] > 0) if interval else None,
        }
    return result


def create_plots(output: Path, tuning: dict[str, Any], source_metrics: dict[str, Any],
                 target_metrics: dict[str, Any], paired: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    # Tuning plot: validated perturbation scale and lambda selection on LUNA only.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, stream in zip(axes[:2], ("zi", "zo")):
        records = tuning["perturbation_validation_checks"][stream]["candidate_results"]
        alphas = [r["alpha"] for r in records]
        aucs = [r["auc"] for r in records]
        flips = [r["prediction_flip_rate"] for r in records]
        ax.plot(alphas, aucs, marker="o", label="AUC")
        ax.set_xscale("log")
        ax.set_title(f"{stream.upper()} perturbation")
        ax.set_xlabel("Noise scale × source feature std")
        ax.set_ylabel("Source validation AUC")
        ax.grid(True, alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(alphas, flips, marker="s", color="#dc2626", label="Flip rate")
        ax2.set_ylabel("Prediction flip rate")
    lambda_results = tuning["lambda_grid_validation_results"]
    axes[2].plot([r["lambda_total"] for r in lambda_results],
                  [r["source_validation_auc"] for r in lambda_results], marker="o")
    axes[2].set_xscale("log")
    axes[2].set_title("Equal-consistency lambda")
    axes[2].set_xlabel("Total lambda")
    axes[2].set_ylabel("Source validation AUC")
    axes[2].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "source_perturbation_tuning.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    methods = list(target_metrics)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(methods))
    aucs = [target_metrics[m]["roc_auc"] for m in methods]
    ap = [target_metrics[m]["average_precision"] for m in methods]
    ax.bar(x - 0.18, aucs, width=0.36, label="ROC-AUC")
    ax.bar(x + 0.18, ap, width=0.36, label="Average precision")
    ax.set_xticks(x, [m.replace("_", "\n") for m in methods], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_title("Frozen-feature stream-regularization ablation on LNDb")
    fig.tight_layout()
    fig.savefig(output / "regularization_ablation_auc_ap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for spec in SPECIFICITIES:
        key = f"{int(spec * 100)}%"
        values = [target_metrics[m]["sensitivity_at_specificity_evaluation_only"][key]["sensitivity"] for m in methods]
        ax.plot(x, values, marker="o", label=f"Sensitivity at {key} specificity")
    ax.set_xticks(x, [m.replace("_", "\n") for m in methods], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.25)
    ax.set_title("Sensitivity at comparable LNDb specificity (evaluation-only ROC points)")
    fig.tight_layout()
    fig.savefig(output / "regularization_ablation_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    pair_labels = list(paired)
    differences = [paired[key]["point_difference"] for key in pair_labels]
    intervals = [paired[key]["ci_95_percentile"] for key in pair_labels]
    lower = [differences[i] - intervals[i][0] for i in range(len(pair_labels))]
    upper = [intervals[i][1] - differences[i] for i in range(len(pair_labels))]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.errorbar(differences, np.arange(len(differences)), xerr=np.array([lower, upper]), fmt="o", capsize=3)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(np.arange(len(pair_labels)), [key.replace("_minus_", " − ").replace("_", " ") for key in pair_labels])
    ax.set_xlabel("Paired AUC difference with scan-cluster 95% CI")
    ax.set_title("Experiment 32 paired LNDb AUC comparisons")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "regularization_paired_auc_ci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-root", type=Path, default=EXP26_ROOT)
    parser.add_argument("--source-oof", type=Path, default=DEFAULT_SOURCE_OOF)
    parser.add_argument("--target-predictions", type=Path, default=DEFAULT_TARGET_PREDICTIONS)
    parser.add_argument("--exp29-source-oof", type=Path, default=EXP29_SOURCE_OOF)
    parser.add_argument("--exp29-target-predictions", type=Path, default=EXP29_TARGET_PREDICTIONS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_TARGET_METADATA)
    parser.add_argument("--fold-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--seed", type=int, default=3201)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
