"""Controlled BN-layer ablation for uncertainty-gated LUNA16 -> LNDb TTA.

Reuses the already-created scan-level folds and uncertainty-gated balanced
buffers. It does NOT rerun uncertainty selection and never reads target labels
until every held-out prediction has been generated.

Compared adaptation scopes:
  all_bn          : all 21 BN layers
  no_logit_bn     : all BN layers except logit_bn (20)
  conv_bn_only    : convolutional BN layers (zoom_* and head_conv*) (18)
  gfe_bn_only     : GFE tower BN layers (zoom_in_* and zoom_out_*) (16)

Only moving_mean and moving_variance of selected BN layers may change. No
optimizer/gradient update is used; dropout is disabled during adaptation.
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
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, precision_score, recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase_02_source_model.model_tf2 import build_mgi_cnn


def enable_gpu_growth():
    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError as exc:
            print(f"GPU memory-growth setting skipped for {device}: {exc}")


def vname(v) -> str:
    return str(getattr(v, "path", v.name))


def is_bn_stat(v) -> bool:
    n = vname(v).lower()
    return n.endswith("moving_mean") or n.endswith("moving_variance")


def bn_layer_scope(layer_name: str, mode: str) -> bool:
    if mode == "all_bn":
        return True
    if mode == "no_logit_bn":
        return layer_name != "logit_bn"
    if mode == "conv_bn_only":
        return layer_name.startswith(("zoom_in_", "zoom_out_", "head_conv"))
    if mode == "gfe_bn_only":
        return layer_name.startswith(("zoom_in_", "zoom_out_"))
    raise ValueError(f"Unknown BN scope: {mode}")


def configure_bn_scope(model: tf.keras.Model, mode: str) -> list[str]:
    """Enable moving-stat updates only for BN layers included in `mode`."""
    model.trainable = True
    selected, all_bn = [], []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            all_bn.append(layer.name)
            layer.trainable = bn_layer_scope(layer.name, mode)
            if layer.trainable:
                selected.append(layer.name)
        elif isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = 0.0
            layer.trainable = False
    if not selected:
        raise RuntimeError(f"No BatchNormalization layers selected for mode={mode}")
    return selected


def rows_to_inputs(inputs, rows):
    block = np.asarray(inputs[np.asarray(rows, dtype=np.int64)], dtype=np.float32)
    if block.ndim != 5 or block.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Unexpected input block shape: {block.shape}")
    return tuple(
        tf.convert_to_tensor(np.ascontiguousarray(block[:, i].transpose(0, 2, 3, 1)))
        for i in range(3)
    )


def make_batches(rows, batch_size):
    rows = np.asarray(rows, dtype=np.int64)
    batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2] = np.concatenate([batches[-2], batches[-1]])
        batches.pop()
    return batches


def predict(model, inputs, rows, batch_size):
    scores = []
    for batch_rows in make_batches(rows, batch_size):
        logits = model(rows_to_inputs(inputs, batch_rows), training=False)
        scores.extend(tf.sigmoid(logits).numpy().reshape(-1).astype(float).tolist())
    result = np.asarray(scores, dtype=np.float64)
    if len(result) != len(rows):
        raise RuntimeError(f"Prediction mismatch: {len(result)} vs {len(rows)}")
    return result


def adapt_selected_bn(model, inputs, buffer_batches, mode):
    selected_names = configure_bn_scope(model, mode)
    before = {vname(v): v.numpy().copy() for v in model.weights}
    steps = 0
    for batch_rows in buffer_batches:
        _ = model(rows_to_inputs(inputs, batch_rows), training=True)
        steps += 1

    changed_bn_stats = []
    unexpected_changes = []
    current = {vname(v): v for v in model.weights}
    selected_prefixes = tuple(name + "/" for name in selected_names)

    for name, old in before.items():
        new_var = current.get(name)
        if new_var is None:
            unexpected_changes.append(name + " [missing]")
            continue
        changed = not np.array_equal(old, new_var.numpy())
        if not changed:
            continue
        # A permitted change must be a moving statistic belonging to a selected BN.
        path_parts = name.split("/")
        layer_parts = path_parts[:-1]
        is_selected_stat = (
            (path_parts[-1] in {"moving_mean", "moving_variance"})
            and any(layer_name in layer_parts for layer_name in selected_names)
        )
        if is_selected_stat:
            changed_bn_stats.append(name)
        else:
            unexpected_changes.append(name)

    if unexpected_changes:
        raise RuntimeError(
            f"Unexpected changed variables in {mode}: {unexpected_changes[:12]}"
        )
    if not changed_bn_stats:
        raise RuntimeError(f"No BN moving statistics changed in mode={mode}")

    return {
        "bn_scope": mode,
        "selected_bn_layers": selected_names,
        "selected_bn_layer_count": len(selected_names),
        "adaptation_batches": int(steps),
        "adaptation_rows": int(sum(len(b) for b in buffer_batches)),
        "changed_bn_stat_variables": int(len(changed_bn_stats)),
        "changed_bn_stat_names": changed_bn_stats,
        "unexpected_changed_variables": unexpected_changes,
        "non_selected_bn_and_all_other_variables_unchanged": True,
        "optimizer_used": False,
        "dropout_during_adaptation": False,
    }


def metrics(y, score):
    pred = (score >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n_candidates": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "negative_count": int(np.sum(y == 0)),
        "accuracy_at_0_5": float(accuracy_score(y, pred)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, pred)),
        "precision_at_0_5": float(precision_score(y, pred, zero_division=0)),
        "sensitivity_at_0_5": float(recall_score(y, pred, zero_division=0)),
        "specificity_at_0_5": float(tn / (tn + fp)) if tn + fp else None,
        "true_positive": int(tp), "true_negative": int(tn),
        "false_positive": int(fp), "false_negative": int(fn),
        "brier_score": float(brier_score_loss(y, score)),
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "pr_auc_average_precision": float(average_precision_score(y, score))
            if len(np.unique(y)) == 2 else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path,
        default=Path.home() / "LNDb/processed_mgi/inputs.npy")
    parser.add_argument("--metadata", type=Path,
        default=Path.home() / "LNDb/processed_mgi/metadata.csv")
    parser.add_argument("--labels", type=Path,
        default=Path.home() / "LNDb/metadata/target_labels_evaluation_only.csv")
    parser.add_argument("--model-root", type=Path,
        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv")
    parser.add_argument("--prior-results", type=Path,
        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv/LNDb_UncertaintyGated_TTA_5fold")
    parser.add_argument("--out-dir", type=Path,
        default=PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv/LNDb_BN_Layer_Ablation_5fold")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    enable_gpu_growth()

    inputs = np.load(args.inputs, mmap_mode="r")
    meta = pd.read_csv(args.metadata).reset_index(drop=True)
    if len(inputs) != len(meta) or inputs.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Inputs/metadata mismatch or invalid shape: {inputs.shape}, {len(meta)}")

    fold_manifest = pd.read_csv(args.prior_results / "fold_assignments.csv")
    if len(fold_manifest) != len(meta):
        raise ValueError("Prior fold manifest length does not match LNDb metadata")
    if not np.array_equal(fold_manifest["dataset_row"].to_numpy(), np.arange(len(meta))):
        raise ValueError("Prior fold manifest dataset_row order mismatch")

    checkpoints = [
        args.model_root / f"fold{i}" / "manifest_subset" / "final.weights.h5"
        for i in range(5)
    ]
    missing = [str(p) for p in checkpoints if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing source checkpoints:\n" + "\n".join(missing))

    # Explicit scope names and expected architecture layer counts.
    modes = ["all_bn", "no_logit_bn", "conv_bn_only", "gfe_bn_only"]
    predictions_by_fold = []
    audit_log = {}
    total_folds = sorted(fold_manifest["fold"].unique().tolist())

    print(f"Candidates={len(meta)} | folds={len(total_folds)} | source checkpoints=5")
    print("Reusing existing fold assignments and exact saved uncertainty-gated buffers.")
    print("No LNDb ground-truth labels will be read until all predictions are complete.")

    for fold in total_folds:
        fold = int(fold)
        print(f"\n========== FOLD {fold + 1}/{len(total_folds)} ==========")
        test_rows = fold_manifest.loc[fold_manifest.fold == fold, "dataset_row"].to_numpy(dtype=np.int64)
        adapt_rows = fold_manifest.loc[fold_manifest.fold != fold, "dataset_row"].to_numpy(dtype=np.int64)
        if set(meta.iloc[adapt_rows].seriesuid.astype(str)) & set(meta.iloc[test_rows].seriesuid.astype(str)):
            raise RuntimeError(f"Scan leakage in fold {fold}")

        buffer_path = args.prior_results / f"balanced_buffer_fold{fold}.csv"
        buffer_df = pd.read_csv(buffer_path)
        if len(buffer_df) == 0:
            buffer_batches = []
        else:
            required_columns = {"candidate_id", "pseudo_label"}
            missing_columns = required_columns - set(buffer_df.columns)
            if missing_columns:
                raise ValueError(
                    f"Buffer file missing required columns {missing_columns}: {buffer_path}"
                )

            # Map candidate_id to the positional row index in metadata.
            meta_ids = pd.to_numeric(
                meta["candidate_id"], errors="raise"
            ).astype(np.int64).astype(str)

            if meta_ids.duplicated().any():
                raise RuntimeError("metadata.csv contains duplicate candidate_id values")

            candidate_to_row = pd.Series(
                np.arange(len(meta), dtype=np.int64),
                index=meta_ids
            )

            buffer_ids = pd.to_numeric(
                buffer_df["candidate_id"], errors="raise"
            ).astype(np.int64).astype(str)

            unknown_ids = sorted(set(buffer_ids) - set(candidate_to_row.index))
            if unknown_ids:
                raise ValueError(
                    f"Unknown candidate_id values in buffer: {unknown_ids[:10]}"
                )

            buffer_rows = buffer_ids.map(candidate_to_row).to_numpy(dtype=np.int64)

            if len(np.unique(buffer_rows)) != len(buffer_rows):
                raise RuntimeError(f"Fold {fold}: duplicate candidates in buffer")

            if not set(buffer_rows).issubset(set(adapt_rows)):
                raise RuntimeError(f"Buffer for fold {fold} contains held-out rows")
            # Original gate batches were saved sequentially as 24-row chunks.
            if len(buffer_rows) % 24 != 0:
                raise RuntimeError(f"Fold {fold}: buffer length {len(buffer_rows)} is not a multiple of 24")
            buffer_batches = [buffer_rows[i:i + 24] for i in range(0, len(buffer_rows), 24)]
            for b in range(len(buffer_batches)):
                labels_batch = buffer_df.pseudo_label.iloc[b * 24:(b + 1) * 24].to_numpy()
                npos = int(np.sum(labels_batch == 1))
                nneg = int(np.sum(labels_batch == -1))
                if (npos, nneg) != (4, 20):
                    raise RuntimeError(f"Fold {fold} batch {b}: expected 4/20 pseudo composition, got {npos}/{nneg}")

        fold_part = meta.iloc[test_rows].copy().reset_index(drop=True)
        fold_part.insert(0, "dataset_row", test_rows)
        fold_part.insert(1, "fold", fold)

        method_scores = {mode: [] for mode in modes}
        source_scores = []
        for source_id, checkpoint in enumerate(checkpoints):
            print(f"Fold {fold}: checkpoint {source_id + 1}/5")

            # Source-only reference for this source checkpoint.
            source_model = build_mgi_cnn(paper_settings=True)
            source_model.load_weights(str(checkpoint))
            source_scores.append(predict(source_model, inputs, test_rows, args.batch_size))
            del source_model
            tf.keras.backend.clear_session()
            gc.collect()

            # Reinitialize from the exact same source checkpoint for every scope.
            for mode in modes:
                model = build_mgi_cnn(paper_settings=True)
                model.load_weights(str(checkpoint))
                log = adapt_selected_bn(model, inputs, buffer_batches, mode)
                score = predict(model, inputs, test_rows, args.batch_size)
                method_scores[mode].append(score)

                weights_dir = args.out_dir / "adapted_weights" / mode / f"fold{fold}"
                weights_dir.mkdir(parents=True, exist_ok=True)
                model.save_weights(weights_dir / f"source_checkpoint_{source_id}.weights.h5")
                audit_log[f"fold{fold}_source{source_id}_{mode}"] = log
                print(
                    f"  {mode}: selected BN={log['selected_bn_layer_count']}, "
                    f"changed stats={log['changed_bn_stat_variables']}, "
                    f"batches={log['adaptation_batches']}"
                )
                del model
                tf.keras.backend.clear_session()
                gc.collect()

        fold_part["source_only"] = np.stack(source_scores).mean(axis=0)
        for mode in modes:
            mode_score_list = method_scores[mode]
            fold_part[mode] = np.stack(mode_score_list).mean(axis=0)
            for source_id, scores in enumerate(mode_score_list):
                fold_part[f"{mode}_source{source_id}"] = scores
        predictions_by_fold.append(fold_part)
        print(f"Fold {fold} complete: {len(test_rows)} held-out candidates")

    # Finish all predictions before loading target labels.
    predictions = pd.concat(predictions_by_fold, ignore_index=True)
    predictions = predictions.sort_values("dataset_row").reset_index(drop=True)
    if predictions.dataset_row.duplicated().any() or set(predictions.dataset_row) != set(range(len(meta))):
        raise RuntimeError("OOF predictions do not cover each candidate exactly once")
    unlabeled_path = args.out_dir / "oof_predictions_unlabeled.csv"
    predictions.to_csv(unlabeled_path, index=False)
    (args.out_dir / "bn_layer_ablation_log.json").write_text(json.dumps(audit_log, indent=2) + "\n")

    print("\nAll ablation predictions completed. Loading evaluation-only labels now.")
    label_df = pd.read_csv(args.labels, usecols=["candidate_id", "Nodule"])
    label_df["candidate_id"] = label_df["candidate_id"].astype(str)
    label_map = label_df.set_index("candidate_id")["Nodule"]
    predictions["label_for_evaluation_only"] = predictions.candidate_id.astype(str).map(label_map)
    if predictions.label_for_evaluation_only.isna().any():
        raise ValueError("Missing labels for one or more candidates")
    y = predictions.label_for_evaluation_only.to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Expected binary labels {0,1}")

    all_methods = ["source_only"] + modes
    overall = {name: metrics(y, predictions[name].to_numpy(dtype=np.float64)) for name in all_methods}
    by_fold = {}
    for fold, part in predictions.groupby("fold"):
        yy = part.label_for_evaluation_only.to_numpy(dtype=np.int64)
        by_fold[str(int(fold))] = {
            name: metrics(yy, part[name].to_numpy(dtype=np.float64)) for name in all_methods
        }

    predictions.to_csv(args.out_dir / "oof_predictions_with_labels_for_evaluation.csv", index=False)
    summary = {
        "task": "Controlled BN-layer-scope ablation for uncertainty-gated LUNA16-to-LNDb TTA",
        "folds_reused_from_prior_uncertainty_gated_experiment": True,
        "buffers_reused_exactly_from_prior_uncertainty_gated_experiment": True,
        "source_checkpoints": [str(p) for p in checkpoints],
        "adaptation_data": "Previously selected unlabeled LNDb candidates in saved balanced buffers",
        "fold_split": "Reused scan-level GroupKFold; held-out scans excluded from adaptation",
        "bn_scopes": {
            "all_bn": "All BatchNormalization layers",
            "no_logit_bn": "All BatchNormalization layers except logit_bn",
            "conv_bn_only": "Convolutional BN layers in zoom_in, zoom_out, and head_conv blocks; excludes FC and logit BN",
            "gfe_bn_only": "Only zoom_in and zoom_out GFE tower BN layers; excludes head-convolution, FC, and logit BN",
        },
        "adaptation": "Only selected BN moving_mean/moving_variance; no gradient; Dropout disabled",
        "labels_used_during_adaptation": False,
        "overall_metrics": overall,
        "metrics_by_fold": by_fold,
        "outputs": {
            "predictions_unlabeled": str(unlabeled_path),
            "predictions_with_labels_for_evaluation": str(args.out_dir / "oof_predictions_with_labels_for_evaluation.csv"),
            "bn_layer_ablation_log": str(args.out_dir / "bn_layer_ablation_log.json"),
            "adapted_weights": str(args.out_dir / "adapted_weights"),
        },
        "limitations": [
            "Candidate locations are radiologist-annotated findings, not an independently generated detector proposal list.",
            "Metrics are candidate-level and not full-detector FROC/CPM.",
            "Only the available LNDb data0 subset is represented.",
        ],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n========== BN LAYER ABLATION RESULTS ==========")
    print(json.dumps(overall, indent=2))
    print(f"\nSaved results to: {args.out_dir}")


if __name__ == "__main__":
    main()
