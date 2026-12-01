"""Uncertainty-gated test-time adaptation of MGI-CNN: LUNA16 -> LNDb.

Implements the user's proposed five-stage pipeline on the available LNDb data:
  Phase 1: already-prepared, direction-aware LNDb candidate patches
  Phase 2: five original LUNA16 source checkpoints (never modified)
  Phase 3: K-pass Monte-Carlo dropout uncertainty on unlabeled adaptation scans
  Phase 4: confidence + uncertainty gate, 1:5 pseudo-class buffer, BN-only update
  Phase 5: scan-level 5-fold evaluation on held-out LNDb scans

Important:
- Evaluation labels are loaded only after all adaptation and predictions finish.
- MC uncertainty is measured with BatchNorm frozen and Dropout active.
- BN adaptation updates moving_mean/moving_variance only; Dropout is disabled.
- This is candidate-level evaluation on radiologist-annotated coordinates, not
  full-detector candidate generation or FROC/CPM evaluation.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Iterable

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


def variable_name(variable) -> str:
    return str(getattr(variable, "path", variable.name))


def is_bn_statistic(variable) -> bool:
    name = variable_name(variable).lower()
    return name.endswith("moving_mean") or name.endswith("moving_variance")


def configure_mc_dropout(model: tf.keras.Model) -> int:
    """Freeze BN statistics/affine params while leaving Dropout stochastic."""
    model.trainable = True
    bn_count = 0
    dropout_count = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            # Keras BN with trainable=False uses stored moving stats even when
            # the enclosing model is called with training=True.
            layer.trainable = False
            bn_count += 1
        elif isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = 0.5
            dropout_count += 1
    if bn_count == 0 or dropout_count == 0:
        raise RuntimeError(
            f"Expected BatchNorm and Dropout layers; found BN={bn_count}, Dropout={dropout_count}"
        )
    return bn_count


def configure_bn_adaptation(model: tf.keras.Model) -> int:
    """Enable BN moving-stat updates; disable Dropout to isolate BN adaptation."""
    model.trainable = True
    bn_count = 0
    dropout_count = 0
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
            bn_count += 1
        elif isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = 0.0
            dropout_count += 1
    if bn_count == 0:
        raise RuntimeError("No BatchNormalization layers found for BN adaptation")
    return bn_count


def rows_to_model_inputs(inputs: np.ndarray, rows: np.ndarray) -> tuple[tf.Tensor, ...]:
    """Convert [B,3,6,20,20] -> three NHWC tensors [B,20,20,6]."""
    block = np.asarray(inputs[rows], dtype=np.float32)
    if block.ndim != 5 or block.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Unexpected input block shape: {block.shape}")
    return tuple(
        tf.convert_to_tensor(np.ascontiguousarray(block[:, view].transpose(0, 2, 3, 1)))
        for view in range(3)
    )


def make_batches(rows: np.ndarray, batch_size: int) -> list[np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64)
    chunks = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    # Avoid singleton tail batches because the model has dense BatchNorm layers.
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    return chunks


def predict_deterministic(
    model: tf.keras.Model, inputs: np.ndarray, rows: np.ndarray, batch_size: int
) -> np.ndarray:
    scores: list[float] = []
    for batch_rows in make_batches(rows, batch_size):
        batch = rows_to_model_inputs(inputs, batch_rows)
        logits = model(batch, training=False)
        scores.extend(tf.sigmoid(logits).numpy().reshape(-1).astype(float).tolist())
    result = np.asarray(scores, dtype=np.float64)
    if len(result) != len(rows):
        raise RuntimeError(f"Prediction count mismatch: {len(result)} vs {len(rows)}")
    return result


def mc_dropout_predict(
    model: tf.keras.Model,
    inputs: np.ndarray,
    rows: np.ndarray,
    batch_size: int,
    passes: int,
) -> np.ndarray:
    """Return stochastic probabilities with shape [passes, candidates]."""
    configure_mc_dropout(model)
    pass_scores: list[np.ndarray] = []
    for pass_id in range(passes):
        scores: list[float] = []
        for batch_rows in make_batches(rows, batch_size):
            batch = rows_to_model_inputs(inputs, batch_rows)
            # Dropout active; BN layers are explicitly non-trainable/frozen.
            logits = model(batch, training=True)
            scores.extend(tf.sigmoid(logits).numpy().reshape(-1).astype(float).tolist())
        arr = np.asarray(scores, dtype=np.float64)
        if len(arr) != len(rows):
            raise RuntimeError(f"MC pass {pass_id}: got {len(arr)} scores for {len(rows)} rows")
        pass_scores.append(arr)
    return np.stack(pass_scores, axis=0)


def non_bn_weights_snapshot(model: tf.keras.Model) -> dict[str, np.ndarray]:
    """Snapshot all variables except BN moving statistics."""
    snapshot = {}
    for variable in model.weights:
        if not is_bn_statistic(variable):
            snapshot[variable_name(variable)] = variable.numpy().copy()
    return snapshot


def verify_only_bn_statistics_changed(
    model: tf.keras.Model, snapshot: dict[str, np.ndarray]
) -> tuple[bool, int, list[str]]:
    changed = []
    current = {variable_name(v): v for v in model.weights}
    for name, before in snapshot.items():
        if name not in current:
            changed.append(name + " [missing]")
            continue
        if not np.array_equal(before, current[name].numpy()):
            changed.append(name)
    bn_stats_changed = 0
    for variable in model.weights:
        if is_bn_statistic(variable):
            # Count layers whose moving stats have finite values; the exact
            # before/after change is recorded separately by adaptation counts.
            bn_stats_changed += 1
    return len(changed) == 0, bn_stats_changed, changed


def adapt_bn_on_rows(
    model: tf.keras.Model,
    inputs: np.ndarray,
    rows: np.ndarray,
    batch_size: int,
    seed: int,
) -> dict:
    """Update BN moving statistics using unlabeled rows; no gradients."""
    configure_bn_adaptation(model)
    before_non_bn = non_bn_weights_snapshot(model)
    bn_before = {
        variable_name(v): v.numpy().copy()
        for v in model.weights if is_bn_statistic(v)
    }
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.asarray(rows, dtype=np.int64))
    steps = 0
    for batch_rows in make_batches(order, batch_size):
        batch = rows_to_model_inputs(inputs, batch_rows)
        _ = model(batch, training=True)
        steps += 1
    non_bn_unchanged, _, changed_non_bn = verify_only_bn_statistics_changed(
        model, before_non_bn
    )
    changed_bn_stats = [
        name for name, before in bn_before.items()
        if name in {variable_name(v): v for v in model.weights}
        and not np.array_equal(before, {
            variable_name(v): v.numpy() for v in model.weights
        }[name])
    ]
    if not non_bn_unchanged:
        raise RuntimeError(
            "Unexpected non-BN-statistic variables changed during BN adaptation: "
            + ", ".join(changed_non_bn[:10])
        )
    return {
        "adaptation_batches": int(steps),
        "adaptation_rows": int(len(rows)),
        "bn_layers_with_moving_stat_variables": int(len(bn_before) // 2),
        "bn_moving_stat_variables_changed": int(len(changed_bn_stats)),
        "non_bn_variables_unchanged_verified": bool(non_bn_unchanged),
        "updated_variables": "BatchNormalization moving_mean/moving_variance only",
    }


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
    unique = np.unique(y_true)
    return {
        "n_candidates": int(len(y_true)),
        "positive_count": int(np.sum(y_true == 1)),
        "negative_count": int(np.sum(y_true == 0)),
        "accuracy_at_0_5": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_at_0_5": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_at_0_5": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity_at_0_5": float(tn / (tn + fp)) if (tn + fp) else None,
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "brier_score": float(brier_score_loss(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if unique.size == 2 else None,
        "pr_auc_average_precision": float(average_precision_score(y_true, y_score))
            if unique.size == 2 else None,
    }


def uncertainty_gate_and_buffer(
    adapt_rows: np.ndarray,
    candidate_ids: np.ndarray,
    mean_probability: np.ndarray,
    total_variance: np.ndarray,
    mc_variance: np.ndarray,
    checkpoint_variance: np.ndarray,
    positive_threshold: float,
    negative_threshold: float,
    uncertainty_threshold: float,
    max_positive: int,
    max_negative: int,
    positive_per_batch: int,
    negative_per_batch: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, list[np.ndarray], dict]:
    """Build a conservative pseudo-label buffer without reading any GT labels."""
    low_uncertainty = total_variance <= uncertainty_threshold
    positive_mask = low_uncertainty & (mean_probability >= positive_threshold)
    negative_mask = low_uncertainty & (mean_probability <= negative_threshold)
    high_uncertainty_mask = ~low_uncertainty
    ambiguous_mask = low_uncertainty & ~positive_mask & ~negative_mask

    positive_local = np.flatnonzero(positive_mask)
    negative_local = np.flatnonzero(negative_mask)

    # Confidence-prioritized selection: lower variance first, then farther from 0.5.
    positive_order = sorted(
        positive_local.tolist(),
        key=lambda i: (total_variance[i], -mean_probability[i])
    )[:max_positive]
    negative_order = sorted(
        negative_local.tolist(),
        key=lambda i: (total_variance[i], mean_probability[i])
    )[:max_negative]

    # Enforce the 1:5 buffer ratio shown in the user's proposed pipeline.
    n_batches = min(
        len(positive_order) // positive_per_batch,
        len(negative_order) // negative_per_batch,
    )
    used_positive = positive_order[:n_batches * positive_per_batch]
    used_negative = negative_order[:n_batches * negative_per_batch]

    rng = np.random.default_rng(seed)
    buffer_batches: list[np.ndarray] = []
    for batch_index in range(n_batches):
        p0 = batch_index * positive_per_batch
        n0 = batch_index * negative_per_batch
        rows_batch = np.concatenate([
            adapt_rows[np.asarray(used_positive[p0:p0 + positive_per_batch], dtype=np.int64)],
            adapt_rows[np.asarray(used_negative[n0:n0 + negative_per_batch], dtype=np.int64)],
        ])
        rng.shuffle(rows_batch)
        buffer_batches.append(rows_batch.astype(np.int64))

    selected_pos_set = set(used_positive)
    selected_neg_set = set(used_negative)
    pseudo_labels = np.zeros(len(adapt_rows), dtype=np.int8)
    pseudo_labels[positive_mask] = 1
    pseudo_labels[negative_mask] = -1
    selected = np.zeros(len(adapt_rows), dtype=bool)
    selected[used_positive] = True
    selected[used_negative] = True

    reason = np.full(len(adapt_rows), "ambiguous_probability", dtype=object)
    reason[high_uncertainty_mask] = "high_uncertainty_discarded"
    reason[positive_mask] = "high_confidence_pseudo_positive_not_in_buffer"
    reason[negative_mask] = "high_confidence_pseudo_negative_not_in_buffer"
    reason[used_positive] = "selected_pseudo_positive"
    reason[used_negative] = "selected_pseudo_negative"

    gate_df = pd.DataFrame({
        "dataset_row": adapt_rows,
        "candidate_id": candidate_ids,
        "mean_probability": mean_probability,
        "total_predictive_variance": total_variance,
        "mean_within_checkpoint_mc_variance": mc_variance,
        "between_checkpoint_variance": checkpoint_variance,
        "low_uncertainty": low_uncertainty,
        "pseudo_label": pseudo_labels,
        "selected_in_buffer": selected,
        "gate_reason": reason,
    })

    summary = {
        "adaptation_candidates": int(len(adapt_rows)),
        "mc_passes_per_source_checkpoint": None,
        "positive_confidence_threshold": float(positive_threshold),
        "negative_confidence_threshold": float(negative_threshold),
        "uncertainty_variance_threshold": float(uncertainty_threshold),
        "low_uncertainty_candidates": int(low_uncertainty.sum()),
        "high_uncertainty_discarded": int(high_uncertainty_mask.sum()),
        "ambiguous_probability_discarded": int(ambiguous_mask.sum()),
        "eligible_pseudo_positive_before_cap": int(len(positive_local)),
        "eligible_pseudo_negative_before_cap": int(len(negative_local)),
        "buffer_positive_selected": int(len(used_positive)),
        "buffer_negative_selected": int(len(used_negative)),
        "buffer_ratio_positive_to_negative": f"1:{negative_per_batch // positive_per_batch}",
        "buffer_batch_size": int(positive_per_batch + negative_per_batch),
        "buffer_batches": int(n_batches),
        "adaptation_skipped_insufficient_balanced_buffer": bool(n_batches == 0),
    }
    return gate_df, np.concatenate(buffer_batches) if buffer_batches else np.array([], dtype=np.int64), buffer_batches, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Uncertainty-gated BN-only TTA for LUNA16-trained MGI-CNN on LNDb"
    )
    parser.add_argument("--inputs", type=Path,
                        default=Path.home() / "LNDb/processed_mgi/inputs.npy")
    parser.add_argument("--metadata", type=Path,
                        default=Path.home() / "LNDb/processed_mgi/metadata.csv")
    parser.add_argument("--labels", type=Path,
                        default=Path.home() / "LNDb/metadata/target_labels_evaluation_only.csv")
    parser.add_argument("--model-root", type=Path,
                        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv")
    parser.add_argument("--out-dir", type=Path,
                        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv/LNDb_UncertaintyGated_TTA_5fold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mc-passes", type=int, default=10)
    parser.add_argument("--positive-threshold", type=float, default=0.90)
    parser.add_argument("--negative-threshold", type=float, default=0.10)
    parser.add_argument("--uncertainty-threshold", type=float, default=0.05)
    parser.add_argument("--max-positive", type=int, default=20)
    parser.add_argument("--max-negative", type=int, default=100)
    parser.add_argument("--positive-per-batch", type=int, default=4)
    parser.add_argument("--negative-per-batch", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.folds < 2:
        raise ValueError("--folds must be >= 2")
    if args.mc_passes < 2:
        raise ValueError("--mc-passes must be >= 2 for variance estimation")
    if not (0.5 < args.positive_threshold <= 1.0):
        raise ValueError("--positive-threshold must be in (0.5, 1]")
    if not (0.0 <= args.negative_threshold < 0.5):
        raise ValueError("--negative-threshold must be in [0, 0.5)")
    if args.negative_per_batch % args.positive_per_batch != 0:
        raise ValueError("The negative/positive batch counts must form an integer ratio")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    enable_gpu_growth()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print("Loading unlabeled LNDb inputs and metadata ...", flush=True)
    inputs = np.load(args.inputs, mmap_mode="r")
    meta = pd.read_csv(args.metadata)
    required = {"candidate_id", "seriesuid", "coordX", "coordY", "coordZ"}
    missing_columns = required - set(meta.columns)
    if missing_columns:
        raise ValueError(f"Metadata missing required columns: {sorted(missing_columns)}")
    if len(inputs) != len(meta):
        raise ValueError(f"Input/metadata row mismatch: {len(inputs)} vs {len(meta)}")
    if inputs.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Unexpected LNDb input shape: {inputs.shape}")

    meta = meta.copy().reset_index(drop=True)
    meta["candidate_id"] = meta["candidate_id"].astype(str)
    if meta["candidate_id"].duplicated().any():
        raise ValueError("candidate_id is not unique")
    groups = meta["seriesuid"].astype(str).to_numpy()
    unique_scans = np.unique(groups)
    if len(unique_scans) < args.folds:
        raise ValueError(f"Need at least {args.folds} scans, found {len(unique_scans)}")

    checkpoints = load_checkpoints(args.model_root)
    print(
        f"Candidates={len(meta)} | scans={len(unique_scans)} | source checkpoints={len(checkpoints)}"
    )
    print("Ground-truth labels are not loaded during uncertainty estimation or adaptation.", flush=True)

    splitter = GroupKFold(n_splits=args.folds)
    fold_for_row = np.full(len(meta), -1, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold, (adapt_rows, test_rows) in enumerate(
        splitter.split(np.zeros(len(meta)), groups=groups)
    ):
        if set(groups[adapt_rows]).intersection(set(groups[test_rows])):
            raise RuntimeError("Scan leakage between adaptation and held-out evaluation")
        fold_for_row[test_rows] = fold
        splits.append((adapt_rows.astype(np.int64), test_rows.astype(np.int64)))
        print(
            f"Fold {fold}: adapt {len(adapt_rows)} candidates/{len(np.unique(groups[adapt_rows]))} scans; "
            f"held out {len(test_rows)} candidates/{len(np.unique(groups[test_rows]))} scans",
            flush=True,
        )

    manifest = meta[["candidate_id", "seriesuid"]].copy()
    manifest.insert(0, "dataset_row", np.arange(len(meta)))
    manifest["fold"] = fold_for_row
    manifest.to_csv(args.out_dir / "fold_assignments.csv", index=False)

    all_predictions: list[pd.DataFrame] = []
    adaptation_log: dict[str, dict] = {}
    all_gate_manifests: list[pd.DataFrame] = []

    for fold, (adapt_rows, test_rows) in enumerate(splits):
        print(f"\n========== FOLD {fold + 1}/{args.folds} ==========")
        source_member_scores: list[np.ndarray] = []
        mc_by_checkpoint: list[np.ndarray] = []

        # Phase 2 control + Phase 3 uncertainty quantification.
        for source_id, checkpoint in enumerate(checkpoints):
            print(f"Phase 3: checkpoint {source_id + 1}/5, MC passes={args.mc_passes}", flush=True)
            model = build_mgi_cnn(paper_settings=True)
            model.load_weights(str(checkpoint))

            # Deterministic source-only scores for the held-out scans.
            source_member_scores.append(
                predict_deterministic(model, inputs, test_rows, args.batch_size)
            )

            # MC Dropout over adaptation scans only; BN is frozen throughout.
            mc_samples = mc_dropout_predict(
                model, inputs, adapt_rows, args.batch_size, args.mc_passes
            )
            mc_by_checkpoint.append(mc_samples)
            del model
            tf.keras.backend.clear_session()
            gc.collect()

        # Shape: [source checkpoints, MC passes, adaptation candidates].
        mc_cube = np.stack(mc_by_checkpoint, axis=0)
        flat_mc = mc_cube.reshape(-1, len(adapt_rows))
        mean_probability = flat_mc.mean(axis=0)
        total_variance = flat_mc.var(axis=0, ddof=1)
        within_checkpoint_mc_variance = mc_cube.var(axis=1, ddof=1).mean(axis=0)
        checkpoint_means = mc_cube.mean(axis=1)
        between_checkpoint_variance = checkpoint_means.var(axis=0, ddof=1)

        gate_df, buffer_rows, buffer_batches, gate_summary = uncertainty_gate_and_buffer(
            adapt_rows=adapt_rows,
            candidate_ids=meta.iloc[adapt_rows]["candidate_id"].to_numpy(),
            mean_probability=mean_probability,
            total_variance=total_variance,
            mc_variance=within_checkpoint_mc_variance,
            checkpoint_variance=between_checkpoint_variance,
            positive_threshold=args.positive_threshold,
            negative_threshold=args.negative_threshold,
            uncertainty_threshold=args.uncertainty_threshold,
            max_positive=args.max_positive,
            max_negative=args.max_negative,
            positive_per_batch=args.positive_per_batch,
            negative_per_batch=args.negative_per_batch,
            seed=args.seed + fold,
        )
        gate_summary["mc_passes_per_source_checkpoint"] = int(args.mc_passes)
        gate_summary["source_checkpoints_for_uncertainty_ensemble"] = int(len(checkpoints))
        gate_summary["effective_stochastic_forward_passes_per_candidate"] = int(
            len(checkpoints) * args.mc_passes
        )

        gate_path = args.out_dir / f"uncertainty_gate_fold{fold}.csv"
        gate_df.insert(0, "fold", fold)
        gate_df.to_csv(gate_path, index=False)
        all_gate_manifests.append(gate_df)
        adaptation_log[f"fold{fold}_uncertainty_gate"] = gate_summary

        if len(buffer_rows):
            # Keep the exact interleaved 1:5 adaptation-buffer order and attach
            # gate statistics by the original dataset_row (not by DataFrame index).
            buffer_meta = meta.iloc[buffer_rows].copy().reset_index(drop=True)
            selected_info = gate_df.set_index("dataset_row")
            buffer_meta["mean_probability"] = [
                float(selected_info.loc[int(row), "mean_probability"]) for row in buffer_rows
            ]
            buffer_meta["total_predictive_variance"] = [
                float(selected_info.loc[int(row), "total_predictive_variance"]) for row in buffer_rows
            ]
            buffer_meta["pseudo_label"] = [
                int(selected_info.loc[int(row), "pseudo_label"]) for row in buffer_rows
            ]
            buffer_meta.to_csv(args.out_dir / f"balanced_buffer_fold{fold}.csv", index=False)
        else:
            pd.DataFrame(columns=["dataset_row", "candidate_id", "pseudo_label"]).to_csv(
                args.out_dir / f"balanced_buffer_fold{fold}.csv", index=False
            )

        print(
            "Gate: eligible +={eligible_pseudo_positive_before_cap}, -={eligible_pseudo_negative_before_cap}; "
            "buffer +={buffer_positive_selected}, -={buffer_negative_selected}, batches={buffer_batches}".format(
                **gate_summary
            ),
            flush=True,
        )

        # Per-fold ensemble outputs.
        fold_scores: dict[str, list[np.ndarray]] = {
            "source_only": source_member_scores,
            "bn_all_target": [],
            "uncertainty_gated_bn": [],
        }

        for source_id, checkpoint in enumerate(checkpoints):
            # Control: simple BN-statistics adaptation on all unlabeled target
            # adaptation candidates (same method as prior BN experiment).
            model = build_mgi_cnn(paper_settings=True)
            model.load_weights(str(checkpoint))
            bn_all_log = adapt_bn_on_rows(
                model, inputs, adapt_rows, args.batch_size,
                seed=args.seed + fold * 100 + source_id,
            )
            fold_scores["bn_all_target"].append(
                predict_deterministic(model, inputs, test_rows, args.batch_size)
            )
            bn_all_dir = args.out_dir / "adapted_weights" / "bn_all_target" / f"fold{fold}"
            bn_all_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(bn_all_dir / f"source_checkpoint_{source_id}.weights.h5")
            adaptation_log[f"fold{fold}_source{source_id}_bn_all"] = bn_all_log
            del model
            tf.keras.backend.clear_session()
            gc.collect()

            # Proposed method: BN moving statistics updated only from the
            # uncertainty-gated 1:5 balanced pseudo-label memory buffer.
            model = build_mgi_cnn(paper_settings=True)
            model.load_weights(str(checkpoint))
            if len(buffer_batches) > 0:
                # Flatten batches only for the helper; preserve batch composition
                # by applying them explicitly below.
                configure_bn_adaptation(model)
                before_non_bn = non_bn_weights_snapshot(model)
                bn_before = {
                    variable_name(v): v.numpy().copy()
                    for v in model.weights if is_bn_statistic(v)
                }
                gated_steps = 0
                for selected_batch_rows in buffer_batches:
                    batch = rows_to_model_inputs(inputs, selected_batch_rows)
                    _ = model(batch, training=True)
                    gated_steps += 1
                non_bn_unchanged, _, changed_non_bn = verify_only_bn_statistics_changed(
                    model, before_non_bn
                )
                if not non_bn_unchanged:
                    raise RuntimeError(
                        "Non-BN variables changed in uncertainty-gated adaptation: "
                        + ", ".join(changed_non_bn[:10])
                    )
                bn_after = {variable_name(v): v.numpy() for v in model.weights}
                changed_bn = [
                    name for name, before in bn_before.items()
                    if name in bn_after and not np.array_equal(before, bn_after[name])
                ]
                ugate_log = {
                    "adaptation_batches": int(gated_steps),
                    "adaptation_rows": int(sum(len(b) for b in buffer_batches)),
                    "adaptation_ratio": "1 pseudo-positive : 5 pseudo-negatives",
                    "bn_moving_stat_variables_changed": int(len(changed_bn)),
                    "non_bn_variables_unchanged_verified": bool(non_bn_unchanged),
                    "updated_variables": "BatchNormalization moving_mean/moving_variance only",
                    "target_ground_truth_labels_used": False,
                }
            else:
                # Not enough balanced high-confidence pseudo-labels: preserve
                # the original source model; never weaken the gate post hoc.
                gated_steps = 0
                ugate_log = {
                    "adaptation_batches": 0,
                    "adaptation_rows": 0,
                    "adaptation_skipped": True,
                    "skip_reason": "Insufficient high-confidence low-uncertainty pseudo-labels for a full 1:5 BN batch",
                    "updated_variables": "None; source checkpoint preserved",
                    "target_ground_truth_labels_used": False,
                }
            fold_scores["uncertainty_gated_bn"].append(
                predict_deterministic(model, inputs, test_rows, args.batch_size)
            )
            ugate_dir = args.out_dir / "adapted_weights" / "uncertainty_gated_bn" / f"fold{fold}"
            ugate_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(ugate_dir / f"source_checkpoint_{source_id}.weights.h5")
            adaptation_log[f"fold{fold}_source{source_id}_uncertainty_gated_bn"] = ugate_log
            del model
            tf.keras.backend.clear_session()
            gc.collect()

        part = meta.iloc[test_rows].copy().reset_index(drop=True)
        part.insert(0, "dataset_row", test_rows)
        part.insert(1, "fold", fold)
        for method, score_lists in fold_scores.items():
            part[method] = np.stack(score_lists, axis=0).mean(axis=0)
            for source_id, scores in enumerate(score_lists):
                part[f"{method}_source{source_id}"] = scores
        all_predictions.append(part)
        print(f"Fold {fold} finished: {len(part)} held-out candidates", flush=True)

    # Store all predictions without labels before opening the label file.
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions = predictions.sort_values("dataset_row").reset_index(drop=True)
    if predictions["dataset_row"].duplicated().any() or set(predictions.dataset_row) != set(range(len(meta))):
        raise RuntimeError("OOF predictions do not cover every LNDb candidate exactly once")
    unlabeled_path = args.out_dir / "oof_predictions_unlabeled.csv"
    predictions.to_csv(unlabeled_path, index=False)

    print("\nAll uncertainty estimation, adaptation, and held-out prediction completed.", flush=True)
    print("Loading the evaluation-only label file now.", flush=True)
    label_df = pd.read_csv(args.labels)
    if not {"candidate_id", "Nodule"}.issubset(label_df.columns):
        raise ValueError("Evaluation labels must contain candidate_id and Nodule")
    label_df = label_df[["candidate_id", "Nodule"]].copy()
    label_df["candidate_id"] = label_df["candidate_id"].astype(str)
    if label_df["candidate_id"].duplicated().any():
        raise ValueError("Duplicate candidate_id values in evaluation labels")
    label_map = label_df.set_index("candidate_id")["Nodule"]
    predictions["label_for_evaluation_only"] = predictions["candidate_id"].map(label_map)
    if predictions["label_for_evaluation_only"].isna().any():
        raise ValueError("At least one candidate has no evaluation-only label")
    y = pd.to_numeric(
        predictions["label_for_evaluation_only"], errors="raise"
    ).to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"Expected binary Nodule labels 0/1; got {np.unique(y)}")

    methods = ["source_only", "bn_all_target", "uncertainty_gated_bn"]
    metrics = {
        method: evaluate_metrics(y, predictions[method].to_numpy(dtype=np.float64))
        for method in methods
    }
    fold_metrics = {}
    for fold, part in predictions.groupby("fold"):
        yy = part["label_for_evaluation_only"].to_numpy(dtype=np.int64)
        fold_metrics[str(int(fold))] = {
            method: evaluate_metrics(yy, part[method].to_numpy(dtype=np.float64))
            for method in methods
        }

    evaluated_path = args.out_dir / "oof_predictions_with_labels_for_evaluation.csv"
    predictions.to_csv(evaluated_path, index=False)
    gate_all_path = args.out_dir / "all_uncertainty_gate_manifests.csv"
    pd.concat(all_gate_manifests, ignore_index=True).to_csv(gate_all_path, index=False)
    adaptation_log_path = args.out_dir / "adaptation_log.json"
    adaptation_log_path.write_text(json.dumps(adaptation_log, indent=2) + "\n")

    summary = {
        "task": "Uncertainty-gated BN-only cross-scan TTA: LUNA16-trained MGI-CNN -> LNDb",
        "target_subset": "43 data0 scans; 42 scans contain annotated candidates",
        "target_scanner": {
            "manufacturer": "SIEMENS",
            "model": "Sensation Cardiac 64",
            "reconstruction_kernel": "B50f",
            "slice_thickness_mm": 1.0,
        },
        "candidate_rows": int(len(predictions)),
        "scans": int(len(unique_scans)),
        "folds": int(args.folds),
        "split_unit": "seriesuid (GroupKFold; no scan appears in both adaptation and held-out evaluation within a fold)",
        "source_ensemble": "five original LUNA16 CV checkpoints; averaged probabilities",
        "phase3_uncertainty": {
            "method": "Monte Carlo Dropout",
            "passes_per_checkpoint": int(args.mc_passes),
            "source_checkpoints": int(len(checkpoints)),
            "stochastic_predictions_per_adaptation_candidate": int(args.mc_passes * len(checkpoints)),
            "uncertainty_metric": "sample variance across all MC predictions from all five source checkpoints",
            "batchnorm_during_mc": "frozen in inference behavior; no moving-stat updates",
            "dropout_during_mc": "active",
        },
        "phase4_gate_and_memory": {
            "positive_pseudo_label_rule": f"mean_probability >= {args.positive_threshold} and variance <= {args.uncertainty_threshold}",
            "negative_pseudo_label_rule": f"mean_probability <= {args.negative_threshold} and variance <= {args.uncertainty_threshold}",
            "high_uncertainty_rule": f"variance > {args.uncertainty_threshold}: discard",
            "max_pseudo_positives": int(args.max_positive),
            "max_pseudo_negatives": int(args.max_negative),
            "batch_composition": f"{args.positive_per_batch} pseudo-positives + {args.negative_per_batch} pseudo-negatives",
            "buffer_ratio": f"1:{args.negative_per_batch // args.positive_per_batch}",
            "adaptation": "BN moving_mean/moving_variance only; no gradients; Dropout disabled",
            "insufficient_buffer_policy": "skip adaptation for that fold; do not relax thresholds after seeing labels",
        },
        "methods": {
            "source_only": "Original LUNA16 checkpoints without target adaptation",
            "bn_all_target": "Control: BN moving-statistics update using every unlabeled adaptation candidate",
            "uncertainty_gated_bn": "Proposed: MC-Dropout uncertainty gate + high-confidence pseudo-label buffer + BN-only update",
        },
        "target_ground_truth_labels_used_during_adaptation": False,
        "metrics_over_all_oof_candidates": metrics,
        "metrics_by_heldout_fold": fold_metrics,
        "outputs": {
            "fold_assignments": str(args.out_dir / "fold_assignments.csv"),
            "uncertainty_gate_manifests": str(gate_all_path),
            "per_fold_gate_manifests": [str(args.out_dir / f"uncertainty_gate_fold{i}.csv") for i in range(args.folds)],
            "balanced_buffers": [str(args.out_dir / f"balanced_buffer_fold{i}.csv") for i in range(args.folds)],
            "predictions_without_labels": str(unlabeled_path),
            "predictions_with_evaluation_labels": str(evaluated_path),
            "adaptation_log": str(adaptation_log_path),
            "adapted_weights": str(args.out_dir / "adapted_weights"),
        },
        "limitations": [
            "The current 265 LNDb candidate locations are radiologist-annotated findings, not an independently generated detector candidate list.",
            "Metrics are candidate-level classification metrics; they are not full-detection FROC/CPM.",
            "Only the downloaded data0 subset is evaluated; do not generalize results to all LNDb.",
            "The held-out data are split by scan; adaptation uses unlabeled candidates from other scans in the same target subset.",
        ],
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n========== LNDb UNCERTAINTY-GATED TTA RESULTS ==========")
    print(json.dumps(metrics, indent=2))
    print("\n========== PER-FOLD GATE SUMMARY ==========")
    for key, value in adaptation_log.items():
        if key.endswith("_uncertainty_gate"):
            print(key, json.dumps(value, indent=2))
    print(f"\nSaved results to: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
