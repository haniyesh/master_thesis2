"""Cross-scan test-time adaptation of MGI-CNN from LUNA16 to LNDb.

Protocol
--------
* 5-fold GroupKFold split by LNDb scan (seriesuid).
* In each fold, the 4/5 adaptation scans are used WITHOUT labels.
* The held-out 1/5 scans are only scored after adaptation.
* Each of the five original LUNA16 source checkpoints is run independently;
  probabilities are averaged to form a five-checkpoint ensemble.
* Methods: source-only, BN running-statistics adaptation, and TENT (entropy
  minimization of BatchNorm gamma/beta; BN moving statistics also update).
* Evaluation labels are loaded only after all predictions and adapted weights
  have been written.

This is candidate-level cross-dataset evaluation, not full CT candidate
generation or FROC evaluation: LNDb coordinates are radiologist annotations.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase_02_source_model.model_tf2 import build_mgi_cnn


def enable_gpu_growth() -> None:
    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError as exc:
            print(f"GPU memory-growth setting skipped for {device}: {exc}")


def make_model(checkpoint: Path, method: str) -> tf.keras.Model:
    model = build_mgi_cnn(paper_settings=True)
    model.load_weights(str(checkpoint))

    # During adaptation we want BN in training mode, but no dropout noise.
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = 0.0

    if method == "tent":
        # Only BatchNorm affine parameters (gamma/beta) are optimized.
        model.trainable = True
        for layer in model.layers:
            layer.trainable = isinstance(layer, tf.keras.layers.BatchNormalization)
        train_vars = model.trainable_variables
        if not train_vars:
            raise RuntimeError("TENT found no trainable BatchNormalization variables")
        bad = [getattr(v, "path", v.name) for v in train_vars
               if not ("gamma" in getattr(v, "path", v.name)
                       or "beta" in getattr(v, "path", v.name))]
        if bad:
            raise RuntimeError(f"Unexpected TENT trainable variables: {bad}")
    elif method in {"source", "bn"}:
        # BN layers remain trainable so training=True can update their moving
        # means/variances. No gradients/optimizer are used for BN-only mode.
        model.trainable = True
    else:
        raise ValueError(f"Unknown method: {method}")
    return model


def rows_to_model_inputs(inputs: np.ndarray, rows: np.ndarray) -> tuple[tf.Tensor, ...]:
    """[B,3,6,20,20] -> three NHWC [B,20,20,6] tensors."""
    block = np.asarray(inputs[rows], dtype=np.float32)
    if block.ndim != 5 or block.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Unexpected input block shape: {block.shape}")
    return tuple(
        tf.convert_to_tensor(np.ascontiguousarray(block[:, view].transpose(0, 2, 3, 1)))
        for view in range(3)
    )


def make_batches(rows: np.ndarray, batch_size: int) -> list[np.ndarray]:
    chunks = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    # Avoid a singleton tail batch (especially harmful for dense BN layers).
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    return chunks


def adapt_bn(model: tf.keras.Model, inputs: np.ndarray, adapt_rows: np.ndarray,
             batch_size: int, seed: int) -> int:
    """Update only BN running mean/variance using unlabeled target batches."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(adapt_rows)
    steps = 0
    for rows in make_batches(order, batch_size):
        batch = rows_to_model_inputs(inputs, rows)
        _ = model(batch, training=True)  # BN moving statistics update; no gradients.
        steps += 1
    return steps


def tent_adapt(model: tf.keras.Model, inputs: np.ndarray, adapt_rows: np.ndarray,
               batch_size: int, learning_rate: float, epochs: int, seed: int) -> list[float]:
    """TENT: minimize binary prediction entropy; update BN gamma/beta only."""
    train_vars = model.trainable_variables
    if not train_vars:
        raise RuntimeError("TENT has no trainable variables")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    rng = np.random.default_rng(seed)
    losses: list[float] = []

    for epoch in range(epochs):
        order = rng.permutation(adapt_rows)
        for rows in make_batches(order, batch_size):
            batch = rows_to_model_inputs(inputs, rows)
            with tf.GradientTape() as tape:
                logits = model(batch, training=True)
                prob = tf.sigmoid(logits)
                prob = tf.clip_by_value(prob, 1e-6, 1.0 - 1e-6)
                entropy = -(
                    prob * tf.math.log(prob)
                    + (1.0 - prob) * tf.math.log(1.0 - prob)
                )
                loss = tf.reduce_mean(entropy)
            grads = tape.gradient(loss, train_vars)
            pairs = [(g, v) for g, v in zip(grads, train_vars) if g is not None]
            if not pairs:
                raise RuntimeError("TENT produced no gradients for BN affine parameters")
            optimizer.apply_gradients(pairs)
            losses.append(float(loss.numpy()))

    return losses


def predict_rows(model: tf.keras.Model, inputs: np.ndarray, rows: np.ndarray,
                 batch_size: int) -> np.ndarray:
    scores: list[float] = []
    for batch_rows in make_batches(rows, batch_size):
        batch = rows_to_model_inputs(inputs, batch_rows)
        logits = model(batch, training=False)
        scores.extend(tf.sigmoid(logits).numpy().reshape(-1).astype(float).tolist())
    result = np.asarray(scores, dtype=np.float64)
    if len(result) != len(rows):
        raise RuntimeError(f"Prediction count mismatch: {len(result)} vs {len(rows)}")
    return result


def load_checkpoints(model_root: Path) -> list[Path]:
    checkpoints = [
        model_root / f"fold{i}" / "manifest_subset" / "final.weights.h5"
        for i in range(5)
    ]
    missing = [str(p) for p in checkpoints if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing source checkpoint(s):\n" + "\n".join(missing))
    return checkpoints


def evaluate_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    y_pred = (y_score >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n_candidates": int(len(y_true)),
        "positive_count": int(np.sum(y_true == 1)),
        "negative_count": int(np.sum(y_true == 0)),
        "accuracy_at_0_5": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_at_0_5": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_at_0_5": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity_at_0_5": float(tn / (tn + fp)) if (tn + fp) else None,
        "true_positive": int(tp), "true_negative": int(tn),
        "false_positive": int(fp), "false_negative": int(fn),
        "brier_score": float(brier_score_loss(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score))
            if np.unique(y_true).size == 2 else None,
        "pr_auc_average_precision": float(average_precision_score(y_true, y_score))
            if np.unique(y_true).size == 2 else None,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path,
                        default=Path.home() / "LNDb/processed_mgi/inputs.npy")
    parser.add_argument("--metadata", type=Path,
                        default=Path.home() / "LNDb/processed_mgi/metadata.csv")
    parser.add_argument("--labels", type=Path,
                        default=Path.home() / "LNDb/metadata/target_labels_evaluation_only.csv")
    parser.add_argument("--model-root", type=Path,
                        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv/LNDb_TTA_5fold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tent-lr", type=float, default=1e-5)
    parser.add_argument("--tent-epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.folds < 2:
        raise ValueError("--folds must be >= 2")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    enable_gpu_growth()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print("Loading LNDb target inputs and metadata ...", flush=True)
    inputs = np.load(args.inputs, mmap_mode="r")
    meta = pd.read_csv(args.metadata)
    required = {"candidate_id", "seriesuid", "coordX", "coordY", "coordZ"}
    missing_columns = required - set(meta.columns)
    if missing_columns:
        raise ValueError(f"Metadata missing required columns: {sorted(missing_columns)}")
    if len(inputs) != len(meta):
        raise ValueError(f"Input/metadata row mismatch: {len(inputs)} vs {len(meta)}")
    if inputs.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Unexpected LNDb inputs shape: {inputs.shape}")

    meta = meta.copy()
    meta["candidate_id"] = meta["candidate_id"].astype(str)
    if meta["candidate_id"].duplicated().any():
        raise ValueError("candidate_id is not unique in preprocessing metadata")
    groups = meta["seriesuid"].astype(str).to_numpy()
    unique_scans = np.unique(groups)
    if len(unique_scans) < args.folds:
        raise ValueError(f"Need at least {args.folds} scans, found {len(unique_scans)}")

    checkpoints = load_checkpoints(args.model_root)
    print(f"Candidates: {len(meta)} | scans: {len(unique_scans)} | source checkpoints: {len(checkpoints)}")
    print("Target labels are NOT loaded until all adaptation and predictions finish.", flush=True)

    # Save group assignments before model runs; no labels participate in splitting.
    splitter = GroupKFold(n_splits=args.folds)
    fold_for_row = np.full(len(meta), -1, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold, (adapt_rows, test_rows) in enumerate(
        splitter.split(np.zeros(len(meta)), groups=groups)
    ):
        if set(groups[adapt_rows]).intersection(set(groups[test_rows])):
            raise RuntimeError("Scan leakage detected between adaptation and test folds")
        fold_for_row[test_rows] = fold
        splits.append((adapt_rows.astype(np.int64), test_rows.astype(np.int64)))
        print(f"Fold {fold}: adaptation={len(adapt_rows)} candidates / "
              f"{len(np.unique(groups[adapt_rows]))} scans; "
              f"held-out={len(test_rows)} candidates / "
              f"{len(np.unique(groups[test_rows]))} scans", flush=True)

    fold_manifest = meta[["candidate_id", "seriesuid"]].copy()
    fold_manifest.insert(0, "dataset_row", np.arange(len(meta)))
    fold_manifest["fold"] = fold_for_row
    fold_manifest.to_csv(args.out_dir / "fold_assignments.csv", index=False)

    all_fold_predictions: list[pd.DataFrame] = []
    adaptation_log: dict[str, dict] = {}

    for fold, (adapt_rows, test_rows) in enumerate(splits):
        print(f"\n========== TARGET FOLD {fold + 1}/{args.folds} ==========")
        member_scores: dict[str, list[np.ndarray]] = {
            "source_only": [], "bn_adapt": [], "tent": []
        }

        for source_id, checkpoint in enumerate(checkpoints):
            print(f"  Source checkpoint {source_id}/4: {checkpoint.name}", flush=True)

            # A) Source-only control on the held-out LNDb scans.
            model = make_model(checkpoint, "source")
            member_scores["source_only"].append(
                predict_rows(model, inputs, test_rows, args.batch_size)
            )
            del model
            tf.keras.backend.clear_session()
            gc.collect()

            # B) BN-statistics adaptation on unlabeled adaptation scans.
            model = make_model(checkpoint, "bn")
            bn_steps = adapt_bn(
                model, inputs, adapt_rows, args.batch_size,
                seed=args.seed + fold * 100 + source_id
            )
            bn_scores = predict_rows(model, inputs, test_rows, args.batch_size)
            member_scores["bn_adapt"].append(bn_scores)
            bn_dir = args.out_dir / "adapted_weights" / "bn_adapt" / f"fold{fold}"
            bn_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(bn_dir / f"source_checkpoint_{source_id}.weights.h5")
            adaptation_log[f"fold{fold}_source{source_id}_bn"] = {
                "adaptation_batches": int(bn_steps),
                "adaptation_candidates": int(len(adapt_rows)),
                "adaptation_scans": int(len(np.unique(groups[adapt_rows]))),
                "target_labels_used": False,
                "updated_parameters": "BatchNormalization moving_mean/moving_variance only",
            }
            del model
            tf.keras.backend.clear_session()
            gc.collect()

            # C) TENT: entropy minimization over BN gamma/beta only.
            model = make_model(checkpoint, "tent")
            tentative_losses = tent_adapt(
                model, inputs, adapt_rows, args.batch_size,
                learning_rate=args.tent_lr, epochs=args.tent_epochs,
                seed=args.seed + 10_000 + fold * 100 + source_id
            )
            tent_scores = predict_rows(model, inputs, test_rows, args.batch_size)
            member_scores["tent"].append(tent_scores)
            tent_dir = args.out_dir / "adapted_weights" / "tent" / f"fold{fold}"
            tent_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(tent_dir / f"source_checkpoint_{source_id}.weights.h5")
            adaptation_log[f"fold{fold}_source{source_id}_tent"] = {
                "adaptation_epochs": int(args.tent_epochs),
                "adaptation_batches": int(len(tentative_losses)),
                "mean_entropy_loss": float(np.mean(tentative_losses)) if tentative_losses else None,
                "adaptation_candidates": int(len(adapt_rows)),
                "adaptation_scans": int(len(np.unique(groups[adapt_rows]))),
                "learning_rate": float(args.tent_lr),
                "target_labels_used": False,
                "updated_parameters": "BatchNormalization gamma/beta; moving statistics updated in training mode",
            }
            del model
            tf.keras.backend.clear_session()
            gc.collect()

        part = meta.iloc[test_rows].copy().reset_index(drop=True)
        part.insert(0, "dataset_row", test_rows)
        part["fold"] = fold
        for method, score_lists in member_scores.items():
            stack = np.stack(score_lists, axis=0)
            part[method] = stack.mean(axis=0)
            for source_id, scores in enumerate(score_lists):
                part[f"{method}_source{source_id}"] = scores
        all_fold_predictions.append(part)
        print(f"  Completed fold {fold + 1}; held-out candidates scored: {len(part)}", flush=True)

    # Persist predictions before opening the evaluation-only label file.
    predictions = pd.concat(all_fold_predictions, ignore_index=True)
    predictions = predictions.sort_values("dataset_row").reset_index(drop=True)
    if predictions["dataset_row"].duplicated().any() or set(predictions.dataset_row) != set(range(len(meta))):
        raise RuntimeError("OOF predictions do not cover every LNDb candidate exactly once")
    predictions_path = args.out_dir / "oof_predictions_unlabeled.csv"
    predictions.to_csv(predictions_path, index=False)

    # Labels are joined only now, after all TTA updates and held-out predictions.
    print("\nAll model adaptation and predictions are complete. Loading evaluation labels now.", flush=True)
    label_df = pd.read_csv(args.labels)
    if not {"candidate_id", "Nodule"}.issubset(label_df.columns):
        raise ValueError("Evaluation label file must contain candidate_id and Nodule")
    label_df = label_df[["candidate_id", "Nodule"]].copy()
    label_df["candidate_id"] = label_df["candidate_id"].astype(str)
    if label_df["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate_id values in evaluation labels")
    label_map = label_df.set_index("candidate_id")["Nodule"]
    predictions["label_for_evaluation_only"] = predictions["candidate_id"].astype(str).map(label_map)
    if predictions["label_for_evaluation_only"].isna().any():
        missing = predictions.loc[
            predictions.label_for_evaluation_only.isna(), "candidate_id"
        ].tolist()[:10]
        raise ValueError(f"Missing evaluation labels for candidate IDs, examples: {missing}")
    y = pd.to_numeric(predictions["label_for_evaluation_only"], errors="raise").to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"Expected binary Nodule labels 0/1, got {np.unique(y)}")

    metric_summary = {}
    for method in ["source_only", "bn_adapt", "tent"]:
        metric_summary[method] = evaluate_metrics(y, predictions[method].to_numpy(dtype=np.float64))

    # Save an explicitly labeled evaluation file separately from unlabeled predictions.
    evaluated_path = args.out_dir / "oof_predictions_with_labels_for_evaluation.csv"
    predictions.to_csv(evaluated_path, index=False)

    summary = {
        "task": "Cross-dataset candidate-level test-time adaptation: LUNA16 -> LNDb",
        "target_scanner_subset": "43 downloaded scans; 42 scans with annotated candidates",
        "target_scanner_metadata": {
            "manufacturer": "SIEMENS",
            "model": "Sensation Cardiac 64",
            "convolution_kernel": "B50f",
            "slice_thickness_mm": 1.0,
        },
        "candidate_rows": int(len(predictions)),
        "scans": int(len(unique_scans)),
        "folds": int(args.folds),
        "split_unit": "seriesuid (scan-level GroupKFold)",
        "adaptation_protocol": "80% target scans unlabeled for adaptation; disjoint 20% target scans held out for scoring in each fold",
        "ensemble": "mean of probabilities from five original LUNA16 source checkpoints",
        "methods": {
            "source_only": "Original source checkpoint weights; no target adaptation",
            "bn_adapt": "Target-only BatchNormalization moving-statistics adaptation; dropout disabled",
            "tent": "Binary entropy minimization; BatchNormalization gamma/beta trainable; other layers frozen; dropout disabled",
        },
        "tent_learning_rate": float(args.tent_lr),
        "tent_epochs": int(args.tent_epochs),
        "batch_size": int(args.batch_size),
        "target_labels_used_during_adaptation": False,
        "metrics": metric_summary,
        "files": {
            "fold_assignments": str(args.out_dir / "fold_assignments.csv"),
            "predictions_without_labels": str(predictions_path),
            "predictions_with_evaluation_labels": str(evaluated_path),
            "adapted_weights": str(args.out_dir / "adapted_weights"),
        },
        "interpretation_limitations": [
            "Current LNDb inputs are radiologist-annotated finding locations, not an independently generated detector candidate list.",
            "Metrics are candidate-level classification metrics; do not report these as full-detection FROC/CPM.",
            "Only the downloaded data0 subset (43 CT scans) is represented; findings should not be generalized to all LNDb scans.",
            "All target scans in this subset share the recorded Siemens Sensation Cardiac 64 / B50f / 1 mm acquisition metadata.",
        ],
    }
    (args.out_dir / "adaptation_log.json").write_text(json.dumps(adaptation_log, indent=2) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n========== LNDb TTA RESULTS ==========")
    print(json.dumps(metric_summary, indent=2))
    print(f"\nSaved results to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
