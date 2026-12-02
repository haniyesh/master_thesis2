#!/usr/bin/env python3
"""Run the nonduplicative LNDb MC Dropout A–C study.

This runner never fits the CNN. MC inference activates only the two trained
classifier Dropout layers, while all weights and BatchNorm inference statistics
remain frozen. Adaptation uses unlabeled, scan-grouped transductive folds; target
labels are read only after label-free predictions have been persisted.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase_03_evaluation.mc_dropout_study_utils import (
    bernoulli_entropy,
    choose_budget_rows,
    decompose_uncertainty,
    evaluate_scores,
    group_fold_assignments,
    paired_cluster_bootstrap,
)

DEFAULT_INPUT_DIR = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43"
DEFAULT_SOURCE_PREDICTIONS = PROJECT_ROOT / "runs/size_aware_routing_v1/target/lndb_predictions_unlabeled.csv"
DEFAULT_WEIGHTS_ROOT = PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/lndb_mc_dropout_abc"
PASSES = (10, 20, 50)
N_SEEDS = 5
BATCH_SIZE = 16
MC_CHUNK_ROWS = 2
BUDGETS = (0.25, 0.50, 0.75)
TENT_LR = 1e-5
TENT_EPOCHS = 1


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, default=json_default) + "\n")
    os.replace(temp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temp, path)


def fixed_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "study": "LNDb MC Dropout A-C, exploratory finding-centered candidate classification",
        "schema_version": 1,
        "input_dir": str(args.input_dir.resolve()),
        "deterministic_source_predictions": str(args.source_predictions.resolve()),
        "weights_root": str(args.weights_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "seeds": [int(args.seed + 1009 * i) for i in range(N_SEEDS)],
        "mc_passes_per_checkpoint": list(PASSES),
        "mc_chunk_rows": int(args.mc_chunk_rows),
        "adaptation_batch_size": int(args.batch_size),
        "target_group_column": "LNDbID",
        "folds": 5,
        "adaptation_protocol": "transductive GroupKFold: 80% target scan groups for unlabeled adaptation; disjoint 20% held out",
        "tent": {
            "learning_rate": TENT_LR,
            "epochs": TENT_EPOCHS,
            "updated_parameters": "BatchNorm gamma/beta only; moving statistics frozen",
        },
        "selection_budgets": list(BUDGETS),
        "selection_budget_rounding": "ceil(fraction * adaptation candidate count)",
        "selection_order": "ascending row_index within adaptation batches; ties broken by row_index",
        "bootstrap": {
            "valid_replicates": int(args.bootstrap_replicates),
            "seed": int(args.bootstrap_seed),
            "resampling_unit": "LNDbID scan cluster",
        },
        "target_labels_used_for_selection_or_adaptation": False,
        "cnn_retrained": False,
    }


def prepare_output(args: argparse.Namespace) -> Path:
    root = args.output_root.resolve()
    config_path = root / "run_config.json"
    config = fixed_config(args)
    if root.exists() and any(root.iterdir()):
        if not args.resume:
            raise FileExistsError(
                f"Refusing to overwrite non-empty study output: {root}; "
                "use --resume with the same config or choose another --output-root"
            )
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise RuntimeError("Existing study configuration differs; refusing to resume")
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(config_path, config)
    for stage in ("A", "B", "C"):
        (root / stage).mkdir(parents=True, exist_ok=True)
    return root


def load_target_cache(input_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    inputs_path = input_dir / "inputs.npy"
    metadata_path = input_dir / "metadata.csv"
    if not inputs_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Expected inputs.npy and metadata.csv in {input_dir}")
    inputs = np.load(inputs_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path, usecols=["row_index", "LNDbID"])
    metadata["row_index"] = pd.to_numeric(metadata["row_index"], errors="raise").astype(np.int64)
    metadata["LNDbID"] = metadata["LNDbID"].astype(str)
    if inputs.ndim != 5 or inputs.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Expected [N,3,6,20,20] cache; got {inputs.shape}")
    if len(inputs) != len(metadata):
        raise ValueError(f"Cache/metadata row count mismatch: {len(inputs)} vs {len(metadata)}")
    metadata = metadata.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(metadata["row_index"].to_numpy(), np.arange(len(inputs))):
        raise ValueError("metadata row_index must align exactly with inputs.npy positions")
    if metadata["LNDbID"].isna().any():
        raise ValueError("LNDbID contains missing scan identifiers")
    return inputs, metadata


def load_deterministic_baseline(path: Path, n_rows: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved deterministic source scores: {path}")
    frame = pd.read_csv(path, usecols=["row_index", "p_original"])
    frame = frame.sort_values("row_index").reset_index(drop=True)
    rows = frame["row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(rows, np.arange(n_rows)):
        raise ValueError("Saved source-only scores do not cover the LNDb cache row_index set")
    probability = frame["p_original"].to_numpy(dtype=np.float64)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Saved deterministic source probabilities are invalid")
    return probability


def load_evaluation_labels(metadata_path: Path, expected_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Call only after the stage's label-free predictions have been written."""
    frame = pd.read_csv(metadata_path, usecols=["row_index", "LNDbID", "class_label"])
    frame["row_index"] = pd.to_numeric(frame["row_index"], errors="raise").astype(np.int64)
    frame = frame.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(frame["row_index"].to_numpy(), np.arange(expected_rows)):
        raise ValueError("Evaluation labels do not align with the target cache row_index")
    y = pd.to_numeric(frame["class_label"], errors="raise").to_numpy(dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Evaluation labels must be binary")
    return y, frame["LNDbID"].astype(str).to_numpy()


def tensorflow_runtime():
    import tensorflow as tf
    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            pass
    return tf


def always_on_dropout_class(tf):
    class AlwaysOnDropout(tf.keras.layers.Dropout):
        """Existing Dropout layer with stochastic behavior in inference calls."""
        def call(self, inputs, training=None):
            return super().call(inputs, training=True)
    return AlwaysOnDropout


def build_mc_model(tf, checkpoint: Path):
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    dropout_cls = always_on_dropout_class(tf)
    base = build_mgi_cnn(paper_settings=True)

    def clone_layer(layer):
        config = layer.get_config()
        if isinstance(layer, tf.keras.layers.Dropout):
            return dropout_cls.from_config(config)
        return layer.__class__.from_config(config)

    model = tf.keras.models.clone_model(base, clone_function=clone_layer)
    model.load_weights(str(checkpoint))
    model.trainable = False
    for layer in model.layers:
        layer.trainable = False
    dropout_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
    bn_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
    if len(dropout_layers) != 2 or not bn_layers:
        raise RuntimeError(
            f"Expected the trained two-Dropout MGI-CNN head and BatchNorm; "
            f"found Dropout={len(dropout_layers)}, BatchNorm={len(bn_layers)}"
        )
    return model


def model_inputs(tf, inputs: np.ndarray, rows: np.ndarray):
    block = np.asarray(inputs[np.asarray(rows, dtype=np.int64)], dtype=np.float32)
    if block.ndim != 5 or block.shape[1:] != (3, 6, 20, 20):
        raise ValueError(f"Unexpected model input shape: {block.shape}")
    return tuple(
        tf.convert_to_tensor(np.ascontiguousarray(block[:, view].transpose(0, 2, 3, 1)))
        for view in range(3)
    )


def model_weight_snapshot(model) -> list[np.ndarray]:
    return [np.asarray(weight.numpy()).copy() for weight in model.weights]


def assert_weights_unchanged(model, before: list[np.ndarray], context: str) -> None:
    after = model.weights
    if len(after) != len(before):
        raise RuntimeError(f"Model weight count changed during {context}")
    changed = [i for i, (old, variable) in enumerate(zip(before, after))
               if not np.array_equal(old, variable.numpy())]
    if changed:
        raise RuntimeError(f"Model weights changed during frozen MC inference: indices={changed[:8]}")


def mc_predict_model(tf, model, inputs: np.ndarray, rows: np.ndarray,
                     passes: int, seed: int, chunk_rows: int) -> np.ndarray:
    """Vectorized per-candidate MC draws; return [passes, len(rows)]."""
    selected = np.asarray(rows, dtype=np.int64)
    result = np.empty((passes, len(selected)), dtype=np.float32)
    for chunk_index, start in enumerate(range(0, len(selected), chunk_rows)):
        chunk_rows_ids = selected[start:start + chunk_rows]
        block = np.asarray(inputs[chunk_rows_ids], dtype=np.float32)
        repeated = np.repeat(block[None, ...], passes, axis=0)
        repeated = repeated.reshape(passes * len(block), 3, 6, 20, 20)
        views = tuple(
            tf.convert_to_tensor(np.ascontiguousarray(repeated[:, view].transpose(0, 2, 3, 1)))
            for view in range(3)
        )
        tf.keras.utils.set_random_seed(int(seed + chunk_index * 10007))
        probabilities = tf.sigmoid(model(views, training=False)).numpy().reshape(passes, len(block))
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Non-finite MC probability encountered")
        result[:, start:start + len(block)] = probabilities.astype(np.float32)
    if len(result.T) != len(selected):
        raise RuntimeError("MC pass output length mismatch")
    return result


def summarize_seed_k(raw: np.ndarray, k: int) -> dict[str, np.ndarray]:
    # raw: [seeds, checkpoints, max_passes, candidates]
    return {
        "seed_" + key: np.stack([
            decompose_uncertainty(raw[seed_index, :, :k, :])[key]
            for seed_index in range(raw.shape[0])
        ], axis=0)
        for key in decompose_uncertainty(raw[0, :, :k, :]).keys()
    }


def confusion_transitions(y: np.ndarray, baseline: np.ndarray, candidate: np.ndarray) -> dict[str, int]:
    true = np.asarray(y, dtype=np.int64)
    base_error = (np.asarray(baseline) >= 0.5) != true
    candidate_error = (np.asarray(candidate) >= 0.5) != true
    base_pred = np.asarray(baseline) >= 0.5
    candidate_pred = np.asarray(candidate) >= 0.5
    return {
        "baseline_errors": int(base_error.sum()),
        "corrected_errors": int(np.sum(base_error & ~candidate_error)),
        "newly_introduced_errors": int(np.sum(~base_error & candidate_error)),
        "fn_to_tp": int(np.sum((true == 1) & ~base_pred & candidate_pred)),
        "tp_to_fn": int(np.sum((true == 1) & base_pred & ~candidate_pred)),
        "fp_to_tn": int(np.sum((true == 0) & base_pred & ~candidate_pred)),
        "tn_to_fp": int(np.sum((true == 0) & ~base_pred & candidate_pred)),
    }


def run_stage_a(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    output = root / "A"
    pass_path = output / "mc_pass_predictions.npy"
    inputs, identifiers = load_target_cache(args.input_dir)
    baseline = load_deterministic_baseline(args.source_predictions, len(inputs))
    checkpoint_paths = [
        args.weights_root / f"fold{i}" / "manifest_subset" / "final.weights.h5"
        for i in range(5)
    ]
    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing source checkpoint(s): " + ", ".join(missing))

    seeds = [int(args.seed + 1009 * i) for i in range(N_SEEDS)]
    expected_shape = (N_SEEDS, len(checkpoint_paths), max(PASSES), len(inputs))
    raw = None
    if args.resume and pass_path.is_file():
        raw = np.load(pass_path, mmap_mode="r")
        if raw.shape != expected_shape or not np.isfinite(raw).all():
            raise ValueError(f"Saved MC pass array has invalid shape/content: {raw.shape}")
        raw = np.asarray(raw, dtype=np.float32)
    else:
        tf = tensorflow_runtime()
        raw = np.empty(expected_shape, dtype=np.float32)
        cache_dir = output / "pass_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for model_index, checkpoint in enumerate(checkpoint_paths):
            print(f"A: loading checkpoint {model_index + 1}/5", flush=True)
            model = build_mc_model(tf, checkpoint)
            snapshot = model_weight_snapshot(model)
            for seed_index, seed in enumerate(seeds):
                cache_path = cache_dir / f"seed_{seed}_checkpoint_{model_index}.npy"
                if args.resume and cache_path.is_file():
                    draws = np.load(cache_path, allow_pickle=False)
                    if draws.shape != (max(PASSES), len(inputs)) or not np.isfinite(draws).all():
                        raise ValueError(f"Invalid cached MC draws: {cache_path}")
                else:
                    draws = mc_predict_model(
                        tf, model, inputs, np.arange(len(inputs), dtype=np.int64),
                        max(PASSES), seed + 7919 * model_index,
                        args.mc_chunk_rows,
                    )
                    atomic_npy(cache_path, draws)
                raw[seed_index, model_index] = draws
                print(f"  seed {seed_index + 1}/{N_SEEDS}: {len(inputs)} candidates × {max(PASSES)} passes", flush=True)
            assert_weights_unchanged(model, snapshot, f"checkpoint {model_index}")
            del model, snapshot
            tf.keras.backend.clear_session()
            gc.collect()
        atomic_npy(pass_path, raw)

    # First durable output contains identifiers and predictions only.
    per_candidate = identifiers.copy()
    per_candidate["p_deterministic"] = baseline
    per_seed_uncertainty: dict[int, list[dict[str, np.ndarray]]] = {}
    for k in PASSES:
        seed_components = [
            decompose_uncertainty(raw[s, :, :k, :]) for s in range(N_SEEDS)
        ]
        per_seed_uncertainty[k] = seed_components
        for key in seed_components[0]:
            stack = np.stack([item[key] for item in seed_components], axis=0)
            per_candidate[f"{key}_k{k}"] = stack.mean(axis=0)
            if key == "predictive_mean":
                per_candidate[f"predictive_mean_sd_across_seeds_k{k}"] = stack.std(axis=0, ddof=1)
    unlabeled_path = output / "per_candidate_predictions_unlabeled.csv"
    atomic_csv(unlabeled_path, per_candidate)

    # Labels are opened only after MC passes and candidate predictions are saved.
    y, groups = load_evaluation_labels(args.input_dir / "metadata.csv", len(inputs))
    base_metrics = evaluate_scores(y, baseline)
    matched_specificity = base_metrics["specificity_at_0_5"]
    base_metrics = evaluate_scores(y, baseline, matched_specificity)
    seed_rows: list[dict[str, Any]] = []
    aggregate_scores: dict[str, np.ndarray] = {"source_only": baseline}
    uncertainty_summary: dict[str, Any] = {}
    for k in PASSES:
        per_seed_scores = []
        components = per_seed_uncertainty[k]
        for seed_index, component in enumerate(components):
            p_mc = component["predictive_mean"]
            per_seed_scores.append(p_mc)
            metric = evaluate_scores(y, p_mc, matched_specificity)
            seed_rows.append({"seed": seeds[seed_index], "K": k, "method": "MC_dropout", **metric})
        mean_score = np.mean(np.stack(per_seed_scores), axis=0)
        aggregate_scores[f"mc_k{k}"] = mean_score
        aggregate_metric = evaluate_scores(y, mean_score, matched_specificity)
        seed_metric_frame = pd.DataFrame([
            row for row in seed_rows if row["K"] == k
        ])
        uncertainty_summary[str(k)] = {
            "aggregate_probability_metrics": aggregate_metric,
            "seed_metric_mean": {
                name: float(seed_metric_frame[name].mean())
                for name in ("roc_auc", "average_precision", "sensitivity_at_0_5",
                             "specificity_at_0_5", "sensitivity_at_matched_specificity", "brier_score")
            },
            "seed_metric_sd": {
                name: float(seed_metric_frame[name].std(ddof=1))
                for name in ("roc_auc", "average_precision", "sensitivity_at_0_5",
                             "specificity_at_0_5", "sensitivity_at_matched_specificity", "brier_score")
            },
            "mean_uncertainty_components": {
                key: float(per_candidate[f"{key}_k{k}"].mean())
                for key in components[0]
                if key != "predictive_mean"
            },
            "error_transitions_vs_deterministic": confusion_transitions(y, baseline, mean_score),
        }
    source_metric_row = {"seed": None, "K": 0, "method": "deterministic_source_only",
                         **evaluate_scores(y, baseline, matched_specificity)}
    atomic_csv(output / "metrics_by_seed.csv", pd.DataFrame([source_metric_row] + seed_rows))
    bootstrap = paired_cluster_bootstrap(
        y, groups, aggregate_scores, "source_only",
        valid_replicates=args.bootstrap_replicates, seed=args.bootstrap_seed,
    )
    atomic_json(output / "paired_cluster_bootstrap.json", bootstrap)
    summary = {
        "study": "Experiment A: matched LNDb MC Dropout pass-count comparison",
        "n_candidates": int(len(y)), "n_scans": int(len(np.unique(groups))),
        "source_checkpoints": int(len(checkpoint_paths)), "seeds": seeds,
        "passes_per_checkpoint": list(PASSES),
        "dropout_layers": ["head_dropout1", "head_dropout2"],
        "batchnorm_mode": "inference; moving statistics unchanged",
        "weights_updated": False,
        "deterministic_baseline": base_metrics,
        "baseline_specificity_at_0_5_used_for_matched_sensitivity": matched_specificity,
        "results_by_K": uncertainty_summary,
        "paired_bootstrap_file": str(output / "paired_cluster_bootstrap.json"),
        "unlabeled_predictions_file": str(unlabeled_path),
        "pass_predictions_file": str(pass_path),
        "prior_work_note": "Existing E1 K=20 was LUNA16-only; LNDb K=10/checkpoint was a separate uncertainty-gated TTA protocol, not this matched sweep.",
        "cohort_limitations": "42 scans with 265 radiologist-finding-centered candidates; candidate-level exploratory analysis, not full-detection FROC/CPM.",
    }
    atomic_json(output / "summary.json", summary)
    make_plot_a(output, pd.DataFrame([source_metric_row] + seed_rows), uncertainty_summary)
    print("A complete: saved MC predictions, aggregate metrics, and paired CT bootstrap.", flush=True)
    return summary


def make_plot_a(output: Path, metrics: pd.DataFrame, summaries: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    ks = list(PASSES)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for ax, metric, title in zip(axes, ("roc_auc", "average_precision"), ("ROC-AUC", "Average precision")):
        rows = metrics[(metrics["method"] == "MC_dropout") & metrics["K"].isin(ks)]
        means = [float(rows.loc[rows["K"] == k, metric].mean()) for k in ks]
        sds = [float(rows.loc[rows["K"] == k, metric].std(ddof=1)) for k in ks]
        ax.errorbar(ks, means, yerr=sds, color="#257de0", marker="o", linewidth=2,
                    markersize=7, capsize=3, label="MC Dropout")
        ax.set_xticks(ks)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Passes per checkpoint (K)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    fig.suptitle("LNDb ranking stability across MC sample counts\n"
                 "Markers show seed means; error bars show ±1 SD (five seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(output / "k_stability_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    component_sets = [
        ("Variance", "within_model_variance", "between_model_variance"),
        ("Mutual information", "within_model_mi", "between_model_mi"),
    ]
    colors = ("#257de0", "#f47230")
    for ax, (title, within_key, between_key) in zip(axes, component_sets):
        within = [summaries[str(k)]["mean_uncertainty_components"][within_key] for k in ks]
        between = [summaries[str(k)]["mean_uncertainty_components"][between_key] for k in ks]
        x = np.arange(len(ks))
        ax.bar(x, within, color=colors[0], width=0.58, label="Within-checkpoint Dropout")
        ax.bar(x, between, bottom=within, color=colors[1], width=0.58,
               label="Between-checkpoint disagreement")
        ax.set_xticks(x, [str(k) for k in ks])
        ax.set_xlabel("Passes per checkpoint (K)")
        ax.set_ylabel("Mean probability variance" if title == "Variance" else "Mean mutual information (nats)")
        ax.set_title(title)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93),
               ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Within-model and between-model uncertainty components", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    fig.savefig(output / "uncertainty_decomposition.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def error_detection_metrics(target: np.ndarray, risk: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(target, dtype=np.int64)
    values = np.asarray(risk, dtype=np.float64)
    if len(y) != len(values):
        raise ValueError("risk scores and error target must align")
    if not len(y) or np.unique(y).size < 2:
        return {"n": int(len(y)), "positive_errors": int(y.sum()) if len(y) else 0,
                "roc_auc": None, "average_precision": None}
    return {"n": int(len(y)), "positive_errors": int(y.sum()),
            "roc_auc": float(roc_auc_score(y, values)),
            "average_precision": float(average_precision_score(y, values))}


def make_patch_figure(output: Path, inputs: np.ndarray, y: np.ndarray,
                      frame: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    p_det = frame["p_deterministic"].to_numpy(dtype=float)
    p_mc = frame["predictive_mean_k50"].to_numpy(dtype=float)
    total_mi = frame["total_mi_k50"].to_numpy(dtype=float)
    pred = p_det >= 0.5
    group_masks = {
        "True positive": (y == 1) & pred,
        "True negative": (y == 0) & ~pred,
        "False positive": (y == 0) & pred,
        "False negative": (y == 1) & ~pred,
        "High-confidence FN": (y == 1) & (p_det < 0.01),
    }
    representatives: list[tuple[str, int]] = []
    for name, mask in group_masks.items():
        candidates = np.flatnonzero(mask)
        if len(candidates):
            # Select the most epistemically uncertain example within each fixed outcome group.
            row = int(candidates[np.argmax(total_mi[candidates])])
            representatives.append((name, row))
    if not representatives:
        return
    fig, axes = plt.subplots(len(representatives), 3,
                             figsize=(10.5, 2.25 * len(representatives)), squeeze=False)
    for row_pos, (name, row) in enumerate(representatives):
        patch = np.asarray(inputs[row], dtype=np.float32)
        for view in range(3):
            image = patch[view, 2]
            axes[row_pos, view].imshow(image, cmap="gray")
            axes[row_pos, view].set_xticks([])
            axes[row_pos, view].set_yticks([])
            axes[row_pos, view].set_title(("Bottom", "Middle", "Top")[view], fontsize=9)
        axes[row_pos, 0].text(
            -0.08, 0.5,
            f"{name}\npdet={p_det[row]:.3f} · pMC={p_mc[row]:.3f}\nMI={total_mi[row]:.4g}",
            transform=axes[row_pos, 0].transAxes, ha="right", va="center",
            fontsize=8, clip_on=False,
        )
    fig.suptitle("Representative cached three-view LNDb patches", y=0.995)
    fig.subplots_adjust(left=0.23, right=0.99, top=0.97, bottom=0.02,
                        wspace=0.08, hspace=0.35)
    fig.savefig(output / "representative_ct_patches.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_stage_b(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    output = root / "B"
    predictions_path = root / "A" / "per_candidate_predictions_unlabeled.csv"
    if not predictions_path.is_file():
        raise FileNotFoundError("Run Experiment A first; its label-free predictions are missing")
    frame = pd.read_csv(predictions_path).sort_values("row_index").reset_index(drop=True)
    y, groups = load_evaluation_labels(args.input_dir / "metadata.csv", len(frame))
    if not np.array_equal(frame["row_index"].to_numpy(dtype=np.int64), np.arange(len(frame))):
        raise ValueError("Experiment A predictions are not aligned by row_index")
    if not np.array_equal(frame["LNDbID"].astype(str).to_numpy(), groups):
        raise ValueError("Experiment A predictions and evaluation scan IDs do not align")
    p_det = frame["p_deterministic"].to_numpy(dtype=float)
    pred_det = p_det >= 0.5
    incorrect = pred_det != y
    false_negative = (y == 1) & ~pred_det
    true_positive = (y == 1) & pred_det
    high_conf_fn = (y == 1) & (p_det < 0.01)
    true_negative = (y == 0) & ~pred_det
    deterministic_entropy = bernoulli_entropy(p_det)
    inverse_confidence = 1.0 - np.maximum(p_det, 1.0 - p_det)
    negative_boundary_distance = -np.abs(p_det - 0.5)
    risk_map = {
        "within_variance_k50": frame["within_model_variance_k50"].to_numpy(dtype=float),
        "between_model_variance_k50": frame["between_model_variance_k50"].to_numpy(dtype=float),
        "total_variance_k50": frame["total_variance_k50"].to_numpy(dtype=float),
        "within_dropout_mi_k50": frame["within_model_mi_k50"].to_numpy(dtype=float),
        "between_model_mi_k50": frame["between_model_mi_k50"].to_numpy(dtype=float),
        "total_mi_k50": frame["total_mi_k50"].to_numpy(dtype=float),
        "mc_predictive_entropy_k50": frame["predictive_entropy_k50"].to_numpy(dtype=float),
        "mc_expected_entropy_k50": frame["expected_entropy_k50"].to_numpy(dtype=float),
        "deterministic_entropy": deterministic_entropy,
        "inverse_max_confidence": inverse_confidence,
        "negative_boundary_distance": negative_boundary_distance,
    }
    comparisons: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "incorrect_vs_correct": (incorrect, np.ones(len(y), dtype=bool)),
        "false_negative_vs_true_positive": (false_negative, y == 1),
        "high_confidence_fn_vs_true_negative": (high_conf_fn, high_conf_fn | true_negative),
    }
    metric_rows: list[dict[str, Any]] = []
    for comparison, (positive_mask, include_mask) in comparisons.items():
        local_target = positive_mask[include_mask].astype(np.int64)
        for name, risk in risk_map.items():
            result = error_detection_metrics(local_target, risk[include_mask])
            metric_rows.append({"comparison": comparison, "risk_score": name, **result})
    metrics_frame = pd.DataFrame(metric_rows)
    atomic_csv(output / "error_detection_metrics.csv", metrics_frame)

    # Paired cluster intervals assess whether MC risk signals add information
    # beyond deterministic entropy; labels remain final-evaluation-only.
    bootstrap_summaries: dict[str, Any] = {}
    for comparison_index, (comparison, (positive_mask, include_mask)) in enumerate(comparisons.items()):
        local_target = positive_mask[include_mask].astype(np.int64)
        local_groups = groups[include_mask]
        if np.unique(local_target).size < 2:
            bootstrap_summaries[comparison] = {
                "status": "undefined: comparison subset has one class",
                "n": int(len(local_target)),
                "positive_errors": int(local_target.sum()),
            }
            continue
        local_scores = {name: risk[include_mask] for name, risk in risk_map.items()}
        bootstrap_summaries[comparison] = paired_cluster_bootstrap(
            local_target, local_groups, local_scores, "deterministic_entropy",
            valid_replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed + 100 + comparison_index,
        )
    bootstrap_path = output / "error_detection_paired_bootstrap.json"
    atomic_json(bootstrap_path, bootstrap_summaries)

    outcome = np.where(y == 1, np.where(pred_det, "TP", "FN"), np.where(pred_det, "FP", "TN"))
    distribution_rows = []
    for name, risk in risk_map.items():
        for group_name in ("TP", "TN", "FP", "FN"):
            values = risk[outcome == group_name]
            distribution_rows.append({
                "risk_score": name, "outcome": group_name, "n": int(len(values)),
                "mean": float(np.mean(values)) if len(values) else None,
                "median": float(np.median(values)) if len(values) else None,
                "q25": float(np.quantile(values, 0.25)) if len(values) else None,
                "q75": float(np.quantile(values, 0.75)) if len(values) else None,
            })
        values = risk[high_conf_fn]
        distribution_rows.append({
            "risk_score": name, "outcome": "high_confidence_FN_p_lt_0.01",
            "n": int(len(values)), "mean": float(np.mean(values)) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "q25": float(np.quantile(values, 0.25)) if len(values) else None,
            "q75": float(np.quantile(values, 0.75)) if len(values) else None,
        })
    distribution_frame = pd.DataFrame(distribution_rows)
    atomic_csv(output / "uncertainty_by_outcome.csv", distribution_frame)

    class_counts = {
        "TP": int(np.sum(outcome == "TP")), "TN": int(np.sum(outcome == "TN")),
        "FP": int(np.sum(outcome == "FP")), "FN": int(np.sum(outcome == "FN")),
        "high_confidence_FN_p_lt_0.01": int(high_conf_fn.sum()),
        "true_negative_control": int(true_negative.sum()),
        "n_scans": int(len(np.unique(groups))),
    }
    summary = {
        "study": "Experiment B: MC uncertainty as post-hoc error-detection signal",
        "n_candidates": int(len(y)), "outcome_counts": class_counts,
        "deterministic_threshold": 0.5,
        "high_confidence_false_negative_definition": "class_label=1 and deterministic p_original < 0.01",
        "no_uncertainty_threshold_tuned_on_target_labels": True,
        "metrics_file": str(output / "error_detection_metrics.csv"),
        "paired_error_detection_bootstrap_file": str(bootstrap_path),
        "group_summaries_file": str(output / "uncertainty_by_outcome.csv"),
        "undefined_subgroup_policy": "ROC-AUC/AP are null when a comparison subset has one class or no cases.",
    }
    atomic_json(output / "summary.json", summary)
    make_plot_b(output, risk_map, outcome, high_conf_fn, true_negative, metrics_frame)
    inputs, _ = load_target_cache(args.input_dir)
    make_patch_figure(output, inputs, y, frame)
    print("B complete: saved aggregate error-detection metrics and diagnostic plots.", flush=True)
    return summary


def make_plot_b(output: Path, risk_map: dict[str, np.ndarray], outcome: np.ndarray,
                high_conf_fn: np.ndarray, true_negative: np.ndarray,
                metrics_frame: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    palette = {"TP": "#257de0", "TN": "#f47230", "FP": "#00b894", "FN": "#f2a600"}
    selected_scores = ("total_variance_k50", "total_mi_k50", "deterministic_entropy")
    fig, axes = plt.subplots(1, len(selected_scores), figsize=(12.0, 4.1))
    for ax, score_name in zip(axes, selected_scores):
        data = [risk_map[score_name][outcome == name] for name in ("TP", "TN", "FP", "FN")]
        boxes = ax.boxplot(data, tick_labels=["TP", "TN", "FP", "FN"],
                           patch_artist=True, showfliers=False)
        if score_name in {"total_variance_k50", "total_mi_k50"}:
            ax.set_yscale("symlog", linthresh=1e-6)
        for patch, name in zip(boxes["boxes"], ("TP", "TN", "FP", "FN")):
            patch.set_facecolor(palette[name])
            patch.set_alpha(0.82)
            patch.set_linewidth(0.8)
        ax.set_title(score_name.replace("_", " "), fontsize=9)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_ylabel("Per-candidate risk score")
    fig.suptitle("MC uncertainty and deterministic entropy by deterministic outcome")
    fig.tight_layout()
    fig.savefig(output / "uncertainty_distributions_by_outcome.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    comparisons = list(metrics_frame["comparison"].drop_duplicates())
    fig, axes = plt.subplots(1, len(comparisons), figsize=(15.0, 5.0), squeeze=False)
    for ax, comparison in zip(axes[0], comparisons):
        rows = metrics_frame[metrics_frame["comparison"] == comparison].copy()
        rows = rows.sort_values("roc_auc", ascending=True, na_position="first")
        vals = rows["roc_auc"].to_numpy(dtype=float)
        labels = [str(v).replace("_", " ") for v in rows["risk_score"]]
        ax.barh(np.arange(len(rows)), np.nan_to_num(vals, nan=0.0), color="#257de0", height=0.68)
        ax.set_yticks(np.arange(len(rows)), labels, fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Error-detection ROC-AUC")
        ax.set_title(comparison.replace("_", " "), fontsize=8)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        for index, value in enumerate(vals):
            ax.text(0.02 if not np.isfinite(value) else min(value + 0.015, 0.94), index,
                    "NA" if not np.isfinite(value) else f"{value:.2f}", va="center", fontsize=7)
    fig.suptitle("Error-detection ranking: MC uncertainty vs deterministic confidence signals")
    fig.tight_layout()
    fig.savefig(output / "error_detection_roc_auc.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
    if not high_conf_fn.any():
        for ax in axes:
            ax.text(0.5, 0.5, "No deterministic p < 0.01 false negatives",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        group_names = ("True negative", "High-confidence FN")
        colors = ("#f47230", "#f2a600")
        for ax, score_name in zip(axes, ("total_variance_k50", "total_mi_k50", "deterministic_entropy")):
            values = [risk_map[score_name][true_negative], risk_map[score_name][high_conf_fn]]
            boxes = ax.boxplot(values, tick_labels=group_names, patch_artist=True, showfliers=False)
            for patch, color in zip(boxes["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.82)
            if score_name in {"total_variance_k50", "total_mi_k50"}:
                ax.set_yscale("symlog", linthresh=1e-6)
            ax.set_title(score_name.replace("_", " "), fontsize=9)
            ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    fig.suptitle("Fixed high-confidence FN subgroup (deterministic p < 0.01)")
    fig.tight_layout()
    fig.savefig(output / "high_confidence_fn_vs_tn.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def variable_name(variable) -> str:
    return str(getattr(variable, "path", variable.name))


def is_bn_statistic(variable) -> bool:
    name = variable_name(variable).lower().rsplit("/", 1)[-1]
    return name in {"moving_mean", "moving_variance"}


def is_bn_affine(variable) -> bool:
    name = variable_name(variable).lower().rsplit("/", 1)[-1]
    return name in {"gamma", "beta"}


def adaptation_snapshot(model) -> dict[str, np.ndarray]:
    return {variable_name(v): np.asarray(v.numpy()).copy() for v in model.weights}


def changed_variables(model, before: dict[str, np.ndarray]) -> list[str]:
    current = {variable_name(v): v for v in model.weights}
    return [name for name, old in before.items()
            if name not in current or not np.array_equal(old, current[name].numpy())]


def configure_adaptation_model(tf, model, method: str) -> list[Any]:
    if method not in {"bn", "tent"}:
        raise ValueError(f"Unknown adaptation method: {method}")
    model.trainable = True
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = 0.0
            layer.trainable = False
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = False
    if method == "tent":
        variables = model.trainable_variables
        if not variables or any(not is_bn_affine(v) for v in variables):
            names = [variable_name(v) for v in variables]
            raise RuntimeError(f"Affine-only TENT expected only BN gamma/beta, got {names}")
        return variables
    # BatchNorm must remain trainable for Keras to update moving moments when
    # called with training=True. No optimizer or GradientTape is used in this arm;
    # the post-update snapshot below verifies gamma/beta stay unchanged.
    return []


def make_batches(rows: np.ndarray, batch_size: int) -> list[np.ndarray]:
    values = np.sort(np.asarray(rows, dtype=np.int64))
    batches = [values[i:i + batch_size] for i in range(0, len(values), batch_size)]
    if len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2] = np.concatenate([batches[-2], batches[-1]])
        batches.pop()
    return batches


def adapt_bn(tf, model, inputs: np.ndarray, rows: np.ndarray, batch_size: int) -> dict[str, Any]:
    configure_adaptation_model(tf, model, "bn")
    before = adaptation_snapshot(model)
    for batch_rows in make_batches(rows, batch_size):
        _ = model(model_inputs(tf, inputs, batch_rows), training=True)
    changed = changed_variables(model, before)
    unexpected = [name for name in changed if not name.lower().endswith(("moving_mean", "moving_variance"))]
    if unexpected:
        raise RuntimeError(f"BN-only adaptation changed unexpected weights: {unexpected[:10]}")
    return {
        "update_batches": int(len(make_batches(rows, batch_size))),
        "selected_rows": int(len(rows)),
        "changed_bn_running_statistics": int(len(changed)),
        "unexpected_changed_variables": 0,
        "dropout_disabled": True,
        "method": "BN moving-statistics only",
    }


def adapt_tent(tf, model, inputs: np.ndarray, rows: np.ndarray, batch_size: int,
               learning_rate: float, epochs: int) -> dict[str, Any]:
    train_variables = configure_adaptation_model(tf, model, "tent")
    before = adaptation_snapshot(model)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    losses: list[float] = []
    for _ in range(epochs):
        for batch_rows in make_batches(rows, batch_size):
            batch = model_inputs(tf, inputs, batch_rows)
            with tf.GradientTape() as tape:
                # training=False keeps BN moving statistics fixed and Dropout is disabled.
                logits = model(batch, training=False)
                probability = tf.clip_by_value(tf.sigmoid(logits), 1e-6, 1.0 - 1e-6)
                entropy = -(probability * tf.math.log(probability)
                            + (1.0 - probability) * tf.math.log(1.0 - probability))
                loss = tf.reduce_mean(entropy)
            gradients = tape.gradient(loss, train_variables)
            pairs = [(gradient, variable) for gradient, variable in zip(gradients, train_variables)
                     if gradient is not None]
            if not pairs:
                raise RuntimeError("TENT produced no BN affine gradients")
            optimizer.apply_gradients(pairs)
            losses.append(float(loss.numpy()))
    changed = changed_variables(model, before)
    unexpected = [name for name in changed if not is_bn_affine_by_name(name)]
    if unexpected:
        raise RuntimeError(f"Affine-only TENT changed unexpected weights: {unexpected[:10]}")
    return {
        "update_batches": int(len(losses)), "selected_rows": int(len(rows)),
        "changed_bn_affine_variables": int(len(changed)),
        "bn_running_statistics_frozen": not any(name.lower().endswith(("moving_mean", "moving_variance")) for name in changed),
        "mean_entropy_loss": float(np.mean(losses)) if losses else None,
        "learning_rate": float(learning_rate), "epochs": int(epochs),
        "dropout_disabled": True, "method": "TENT BN gamma/beta only",
    }


def is_bn_affine_by_name(name: str) -> bool:
    return name.lower().rsplit("/", 1)[-1] in {"gamma", "beta"}


def predict_deterministic(tf, model, inputs: np.ndarray, rows: np.ndarray,
                          batch_size: int) -> np.ndarray:
    result = np.empty(len(rows), dtype=np.float64)
    selected = np.asarray(rows, dtype=np.int64)
    offset = 0
    for batch_rows in make_batches(selected, batch_size):
        probabilities = tf.sigmoid(model(model_inputs(tf, inputs, batch_rows), training=False)).numpy().reshape(-1)
        result[offset:offset + len(probabilities)] = probabilities
        offset += len(probabilities)
    if offset != len(selected) or not np.isfinite(result).all():
        raise RuntimeError("Adapted model prediction coverage/value check failed")
    return result


def adaptation_arms() -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = [
        {"name": "bn_full", "adaptation": "bn", "selector": "all", "budget": 1.0},
        {"name": "tent_full", "adaptation": "tent", "selector": "all", "budget": 1.0},
    ]
    selector_specs = [
        ("variance", "low"), ("variance", "high"),
        ("mi", "low"), ("mi", "high"),
        ("entropy", "high"), ("random", "random"),
    ]
    for criterion, direction in selector_specs:
        for fraction in BUDGETS:
            budget = int(round(100 * fraction))
            for method in ("bn", "tent"):
                name = (f"{method}_random_{budget}" if criterion == "random" else
                        f"{method}_{direction}_{criterion}_{budget}")
                arms.append({
                    "name": name, "adaptation": method, "selector": criterion,
                    "direction": direction, "budget": fraction,
                })
    return arms


def run_stage_c(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    output = root / "C"
    saved_predictions = output / "predictions_unlabeled.csv"
    inputs, identifiers = load_target_cache(args.input_dir)
    baseline = load_deterministic_baseline(args.source_predictions, len(inputs))
    raw_path = root / "A" / "mc_pass_predictions.npy"
    if not raw_path.is_file():
        raise FileNotFoundError("Run Experiment A first; its pass predictions are needed by C")
    raw = np.load(raw_path, mmap_mode="r")
    expected_raw = (N_SEEDS, 5, max(PASSES), len(inputs))
    if raw.shape != expected_raw:
        raise ValueError(f"MC pass cache shape {raw.shape}, expected {expected_raw}")
    seeds = [int(args.seed + 1009 * i) for i in range(N_SEEDS)]
    arms = adaptation_arms()
    if args.resume and saved_predictions.is_file():
        prediction_frame = pd.read_csv(saved_predictions)
        expected_methods = {"source_only", "mc_dropout_only", *(arm["name"] for arm in arms)}
        if set(prediction_frame["method"].unique()) != expected_methods:
            raise ValueError("Saved C predictions do not contain the current complete method set")
        if prediction_frame.duplicated(["method", "seed", "row_index"]).any():
            raise ValueError("Saved C predictions contain duplicate method/seed/row keys")
        for (_, _), part in prediction_frame.groupby(["method", "seed"], sort=False):
            rows = part["row_index"].to_numpy(dtype=np.int64)
            if not np.array_equal(np.sort(rows), np.arange(len(inputs))):
                raise ValueError("Saved C predictions do not cover every row exactly once")
    else:
        tf = tensorflow_runtime()
        group_ids = identifiers["LNDbID"].to_numpy(dtype=str)
        fold_for_row = group_fold_assignments(group_ids, n_splits=5)
        assignments = identifiers.copy()
        assignments["fold"] = fold_for_row
        atomic_csv(output / "fold_assignments.csv", assignments)

        prediction_arrays: dict[str, np.ndarray] = {
            "source_only": np.tile(baseline[None, :], (N_SEEDS, 1)).astype(np.float32),
            "mc_dropout_only": np.empty((N_SEEDS, len(inputs)), dtype=np.float32),
        }
        seed_uncertainties = []
        for seed_index in range(N_SEEDS):
            seed_uncertainties.append(decompose_uncertainty(raw[seed_index, :, :10, :]))
            prediction_arrays["mc_dropout_only"][seed_index] = seed_uncertainties[-1]["predictive_mean"]
        for arm in arms:
            prediction_arrays[arm["name"]] = np.full((N_SEEDS, len(inputs)), np.nan, dtype=np.float32)

        checkpoint_paths = [
            args.weights_root / f"fold{i}" / "manifest_subset" / "final.weights.h5"
            for i in range(5)
        ]
        if any(not path.is_file() for path in checkpoint_paths):
            raise FileNotFoundError("One or more source checkpoints are missing")
        selection_records: list[dict[str, Any]] = []
        adaptation_records: list[dict[str, Any]] = []

        for fold in range(5):
            test_rows = np.flatnonzero(fold_for_row == fold).astype(np.int64)
            adapt_rows = np.flatnonzero(fold_for_row != fold).astype(np.int64)
            if set(group_ids[test_rows]) & set(group_ids[adapt_rows]):
                raise RuntimeError(f"Scan-group leakage in C fold {fold}")
            print(f"C fold {fold + 1}/5: adapt {len(adapt_rows)} rows; test {len(test_rows)} rows", flush=True)
            for seed_index, seed in enumerate(seeds):
                scores = seed_uncertainties[seed_index]
                selected_by_arm: dict[str, np.ndarray] = {}
                logged_selections: set[tuple[str, int]] = set()
                for arm in arms:
                    if arm["selector"] == "all":
                        selected = adapt_rows.copy()
                    else:
                        criterion = arm["selector"]
                        direction = arm["direction"]
                        if criterion == "variance":
                            values = scores["total_variance"][adapt_rows]
                        elif criterion == "mi":
                            values = scores["total_mi"][adapt_rows]
                        elif criterion == "entropy":
                            values = scores["predictive_entropy"][adapt_rows]
                        else:
                            values = None
                        random_seed = int(seed + 100_003 * fold + int(arm["budget"] * 1000))
                        selected = choose_budget_rows(
                            adapt_rows, values, float(arm["budget"]), direction, random_seed
                        )
                        selector_name = ("random" if criterion == "random" else
                                         f"{direction}_{criterion}")
                        selection_key = (selector_name, int(round(100 * arm["budget"])))
                        # The same selected set is shared by BN and TENT; log it once.
                        if selection_key not in logged_selections:
                            for row in selected:
                                selection_records.append({
                                    "fold": fold, "seed": seed, "selector": selector_name,
                                    "budget": float(arm["budget"]), "row_index": int(row),
                                    "LNDbID": str(group_ids[row]),
                                })
                            logged_selections.add(selection_key)
                    selected_by_arm[arm["name"]] = np.sort(selected)

                member_scores: dict[str, list[np.ndarray]] = {arm["name"]: [] for arm in arms}
                for checkpoint_index, checkpoint in enumerate(checkpoint_paths):
                    from phase_02_source_model.model_tf2 import build_mgi_cnn
                    model = build_mgi_cnn(paper_settings=True)
                    model.load_weights(str(checkpoint))
                    base_weights = model_weight_snapshot(model)
                    for arm in arms:
                        model.set_weights(base_weights)
                        selected_rows = selected_by_arm[arm["name"]]
                        if arm["adaptation"] == "bn":
                            audit = adapt_bn(tf, model, inputs, selected_rows, args.batch_size)
                        else:
                            audit = adapt_tent(
                                tf, model, inputs, selected_rows, args.batch_size,
                                TENT_LR, TENT_EPOCHS,
                            )
                        scores_test = predict_deterministic(
                            tf, model, inputs, test_rows, args.batch_size
                        )
                        member_scores[arm["name"]].append(scores_test)
                        adaptation_records.append({
                            "fold": fold, "seed": seed, "checkpoint": checkpoint_index,
                            "method": arm["name"], "selector": arm["selector"],
                            "budget": float(arm["budget"]), **audit,
                        })
                    del model, base_weights
                    tf.keras.backend.clear_session()
                    gc.collect()
                for arm in arms:
                    prediction_arrays[arm["name"]][seed_index, test_rows] = np.mean(
                        np.stack(member_scores[arm["name"]], axis=0), axis=0
                    ).astype(np.float32)
                print(f"  seed {seed_index + 1}/{N_SEEDS}: adapted and scored fold", flush=True)

        for name, values in prediction_arrays.items():
            if values.shape != (N_SEEDS, len(inputs)) or not np.isfinite(values).all():
                raise RuntimeError(f"C predictions missing/invalid for method {name}")
        rows = []
        for method, values in prediction_arrays.items():
            for seed_index, seed in enumerate(seeds):
                part = identifiers.copy()
                part["fold"] = fold_for_row
                part["seed"] = seed
                part["method"] = method
                part["probability"] = values[seed_index]
                rows.append(part)
        prediction_frame = pd.concat(rows, ignore_index=True)
        atomic_csv(saved_predictions, prediction_frame)
        if selection_records:
            atomic_csv(output / "selection_manifest.csv", pd.DataFrame(selection_records))
        atomic_csv(output / "adaptation_log.csv", pd.DataFrame(adaptation_records))
        atomic_csv(output / "method_manifest.csv", pd.DataFrame([
            {"method": "source_only", "type": "source", "selector": "none", "budget": 0.0},
            {"method": "mc_dropout_only", "type": "MC-only", "selector": "none", "budget": 0.0},
            *[{"method": arm["name"], "type": arm["adaptation"],
               "selector": arm["selector"], "budget": arm["budget"]} for arm in arms],
        ]))

    # Labels are read only after all C fold predictions are durably stored.
    y, groups = load_evaluation_labels(args.input_dir / "metadata.csv", len(inputs))
    source_specificity = evaluate_scores(y, baseline)["specificity_at_0_5"]
    seed_metric_rows: list[dict[str, Any]] = []
    aggregate_scores: dict[str, np.ndarray] = {}
    for method, part in prediction_frame.groupby("method", sort=False):
        per_seed = []
        for seed in seeds:
            p = part.loc[part["seed"] == seed].sort_values("row_index")["probability"].to_numpy(dtype=float)
            if len(p) != len(y):
                raise ValueError(f"Incomplete C predictions for method={method}, seed={seed}")
            per_seed.append(p)
            seed_metric_rows.append({
                "method": method, "seed": seed,
                **evaluate_scores(y, p, matched_specificity=source_specificity),
            })
        aggregate_scores[method] = np.mean(np.stack(per_seed), axis=0)
    metrics_frame = pd.DataFrame(seed_metric_rows)
    atomic_csv(output / "metrics_by_seed.csv", metrics_frame)
    summary_rows = []
    for method, group in metrics_frame.groupby("method", sort=False):
        row: dict[str, Any] = {"method": method}
        for metric in ("roc_auc", "average_precision", "sensitivity_at_0_5",
                       "specificity_at_0_5", "sensitivity_at_matched_specificity", "brier_score"):
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary_frame = pd.DataFrame(summary_rows)
    atomic_csv(output / "summary_metrics.csv", summary_frame)
    bootstrap = paired_cluster_bootstrap(
        y, groups, aggregate_scores, "source_only",
        valid_replicates=args.bootstrap_replicates, seed=args.bootstrap_seed + 1,
    )
    atomic_json(output / "paired_cluster_bootstrap.json", bootstrap)
    counts = {"n_candidates": int(len(y)), "n_scans": int(len(np.unique(groups))),
              "positives": int(np.sum(y == 1)), "negatives": int(np.sum(y == 0))}
    result = {
        "study": "Experiment C: matched transductive MC-guided adaptation comparison",
        "protocol": "five-fold LNDbID GroupKFold; unlabeled adaptation on 4/5 scans; held-out 1/5 scored",
        "cohort": counts,
        "seeds": seeds,
        "selection_metrics": ["total predictive variance", "total mutual information", "predictive entropy", "random matched budget"],
        "budgets": list(BUDGETS),
        "methods": int(len(summary_frame)),
        "target_labels_used_for_selection_or_adaptation": False,
        "tent_parameters": {"learning_rate": TENT_LR, "epochs": TENT_EPOCHS,
                             "updated_parameters": "BN gamma/beta only; moving statistics frozen"},
        "protocol_distinction": "These are transductive results. Existing run_lndb_online_tent.py is a separate prequential protocol and is not pooled with this table.",
        "unlabeled_predictions_file": str(saved_predictions),
        "paired_bootstrap_file": str(output / "paired_cluster_bootstrap.json"),
    }
    atomic_json(output / "summary.json", result)
    make_plot_c(output, summary_frame)
    print(f"C complete: {len(summary_frame)} methods evaluated; predictions are label-free.", flush=True)
    return result


def make_plot_c(output: Path, summary: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    plot_specs = [
        ("Variance selection", ("low_variance", "high_variance"),
         {"low_variance": "Low variance", "high_variance": "High variance"}),
        ("Mutual-information selection", ("low_mi", "high_mi"),
         {"low_mi": "Low MI", "high_mi": "High MI"}),
        ("Predictive-entropy selection", ("high_entropy",),
         {"high_entropy": "High entropy"}),
        ("Random matched-budget selection", ("random",), {"random": "Random"}),
    ]
    line_colors = {
        ("low_variance", "bn"): "#257de0", ("high_variance", "bn"): "#f47230",
        ("low_variance", "tent"): "#00b894", ("high_variance", "tent"): "#f2a600",
        ("low_mi", "bn"): "#257de0", ("high_mi", "bn"): "#f47230",
        ("low_mi", "tent"): "#00b894", ("high_mi", "tent"): "#f2a600",
        ("high_entropy", "bn"): "#257de0", ("high_entropy", "tent"): "#f47230",
        ("random", "bn"): "#257de0", ("random", "tent"): "#f47230",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), squeeze=False)
    for ax, (title, selectors, display_names) in zip(axes.flat, plot_specs):
        found = False
        for selector in selectors:
            for method in ("bn", "tent"):
                names = [f"{method}_{selector}_{budget}" for budget in (25, 50, 75)]
                rows = summary[summary["method"].isin(names)].copy()
                if not len(rows):
                    continue
                found = True
                rows["budget"] = rows["method"].str.rsplit("_", n=1).str[-1].astype(float)
                rows = rows.sort_values("budget")
                ax.plot(
                    rows["budget"], rows["roc_auc_mean"], marker="o", linewidth=1.8,
                    color=line_colors[(selector, method)],
                    label=f"{display_names[selector]} · {method.upper()}",
                )
        if not found:
            ax.text(0.5, 0.5, "No selected-row results", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()
            continue
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Adaptation-pool fraction selected (%)")
        ax.set_ylabel("ROC-AUC (mean across seeds)")
        ax.set_xticks([25, 50, 75])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Transductive adaptation under matched unlabeled sample budgets")
    fig.tight_layout()
    fig.savefig(output / "adaptation_auc_by_budget.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--source-predictions", type=Path, default=DEFAULT_SOURCE_PREDICTIONS)
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--bootstrap-seed", type=int, default=2701)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--mc-chunk-rows", type=int, default=MC_CHUNK_ROWS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_replicates < 1 or args.mc_chunk_rows < 1 or args.batch_size < 2:
        parser.error("bootstrap-replicates and mc-chunk-rows must be positive; batch-size must be >=2")
    return args


def main() -> None:
    args = parse_args()
    args.input_dir = args.input_dir.resolve()
    args.source_predictions = args.source_predictions.resolve()
    args.weights_root = args.weights_root.resolve()
    args.output_root = args.output_root.resolve()
    root = prepare_output(args)
    if args.stage in {"A", "all"}:
        run_stage_a(args, root)
    if args.stage in {"B", "all"}:
        run_stage_b(args, root)
    if args.stage in {"C", "all"}:
        run_stage_c(args, root)


if __name__ == "__main__":
    main()
