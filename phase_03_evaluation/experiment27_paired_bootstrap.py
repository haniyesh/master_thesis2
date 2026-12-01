#!/usr/bin/env python3
"""Paired CT-cluster bootstrap for the Experiment 26 LNDb predictions.

This script performs no fitting. It uses the saved, label-free Experiment 26
predictions, joins LNDb labels only for final evaluation, and writes aggregate
paired comparisons to a new output directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = ROOT / "runs/size_aware_routing_v1/target/lndb_predictions_unlabeled.csv"
DEFAULT_METADATA = ROOT / "data/LNDb/mgi_candidate_level_43/metadata.csv"
DEFAULT_OUTPUT = ROOT / "runs/experiment27_paired_bootstrap"
METHOD_COLUMNS = {
    "original_mgi_cnn": "p_original",
    "fusion": "p_fusion",
    "zoom_in": "p_zoom_in",
}
PAIRS = (
    ("original_mgi_cnn", "fusion"),
    ("original_mgi_cnn", "zoom_in"),
    ("fusion", "zoom_in"),
)
SPECIFICITIES = (0.90, 0.95)


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=json_default) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def cluster_resample_indices(groups: np.ndarray, repetitions: int, seed: int):
    """Yield row indices for scan-cluster resamples, preserving duplicate scans."""
    group_values = np.asarray(groups).astype(str)
    unique_groups = np.unique(group_values)
    if len(unique_groups) < 2:
        raise ValueError("Cluster bootstrap requires at least two scans")
    rows_by_group = {group: np.flatnonzero(group_values == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        yield np.concatenate([rows_by_group[group] for group in sampled_groups])


def sensitivity_at_specificity(y_true: np.ndarray, scores: np.ndarray,
                               target_specificity: float) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    fpr, tpr, _ = roc_curve(y, p)
    eligible = np.flatnonzero((1.0 - fpr) >= target_specificity)
    if not len(eligible):
        return 0.0
    return float(np.max(tpr[eligible]))


def evaluate_scores(y_true: np.ndarray, score_map: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    y = np.asarray(y_true, dtype=np.int64)
    result: dict[str, dict[str, float]] = {}
    for method, scores in score_map.items():
        p = np.asarray(scores, dtype=float)
        result[method] = {
            "roc_auc": float(roc_auc_score(y, p)),
            "sensitivity_at_90pct_specificity": sensitivity_at_specificity(y, p, 0.90),
            "sensitivity_at_95pct_specificity": sensitivity_at_specificity(y, p, 0.95),
        }
    return result


def paired_cluster_bootstrap(y_true: np.ndarray, groups: np.ndarray,
                             score_map: dict[str, np.ndarray], repetitions: int,
                             seed: int) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    group_values = np.asarray(groups).astype(str)
    if len(y) != len(group_values) or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels and scan IDs must align and labels must be binary")
    for method, scores in score_map.items():
        if len(scores) != len(y) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid scores for {method}")
    if np.unique(y).size != 2:
        raise ValueError("Full LNDb evaluation requires both classes")

    point = evaluate_scores(y, score_map)
    pair_samples: dict[str, dict[str, list[float]]] = {}
    for method_a, method_b in PAIRS:
        pair_key = f"{method_a}_minus_{method_b}"
        pair_samples[pair_key] = {"roc_auc": [], "sensitivity_at_90pct_specificity": [],
                                  "sensitivity_at_95pct_specificity": []}

    valid_replicates = 0
    for indices in cluster_resample_indices(group_values, repetitions, seed):
        y_boot = y[indices]
        if np.unique(y_boot).size != 2:
            continue
        scores_boot = {method: np.asarray(scores)[indices] for method, scores in score_map.items()}
        metric_boot = evaluate_scores(y_boot, scores_boot)
        valid_replicates += 1
        for method_a, method_b in PAIRS:
            pair_key = f"{method_a}_minus_{method_b}"
            for metric in pair_samples[pair_key]:
                pair_samples[pair_key][metric].append(
                    metric_boot[method_a][metric] - metric_boot[method_b][metric]
                )

    def summarize_difference(pair_key: str, metric: str, values: list[float]) -> dict[str, Any]:
        point_diff = point[pair_key.split("_minus_")[0]][metric] - point[pair_key.split("_minus_")[1]][metric]
        if values:
            low, high = np.quantile(np.asarray(values, dtype=float), [0.025, 0.975])
            ci = [float(low), float(high)]
            excludes_zero = bool(high < 0.0 or low > 0.0)
        else:
            ci = None
            excludes_zero = None
        return {
            "point_difference": float(point_diff),
            "ci_95_percentile": ci,
            "valid_replicates": len(values),
            "replicates_requested": repetitions,
            "ci_excludes_zero": excludes_zero,
        }

    pair_results: dict[str, Any] = {}
    for method_a, method_b in PAIRS:
        pair_key = f"{method_a}_minus_{method_b}"
        pair_results[pair_key] = {
            "method_a": method_a,
            "method_b": method_b,
            "difference_direction": f"{method_a} minus {method_b}",
            "metrics": {
                metric: summarize_difference(pair_key, metric, values)
                for metric, values in pair_samples[pair_key].items()
            },
        }

    return {
        "protocol": "Paired CT-cluster bootstrap; the same resampled scans are used for every method and comparison.",
        "resampling_unit": "LNDbID scan",
        "n_scans": int(np.unique(group_values).size),
        "n_candidates": int(len(y)),
        "positive_candidates": int(np.sum(y == 1)),
        "negative_candidates": int(np.sum(y == 0)),
        "seed": int(seed),
        "full_sample_metrics": point,
        "valid_replicates_common_to_all_methods": int(valid_replicates),
        "replicates_requested": int(repetitions),
        "comparisons": pair_results,
        "interpretation": "Exploratory paired evaluation on 42 LNDb scan clusters; not used for model selection.",
    }


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "predictions": str(args.predictions.resolve()),
        "metadata": str(args.metadata.resolve()),
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "seed": int(args.seed),
        "methods": METHOD_COLUMNS,
        "pairs": [list(pair) for pair in PAIRS],
        "specificities": list(SPECIFICITIES),
    }


def prepare_output(args: argparse.Namespace) -> Path:
    output = args.output_dir.resolve()
    config_path = output / "run_config.json"
    config = make_config(args)
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another path")
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise RuntimeError("Existing Experiment 27 configuration differs; refusing to overwrite")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = prepare_output(args)
    summary_path = output / "paired_bootstrap_summary.json"
    if args.resume and summary_path.is_file():
        return json.loads(summary_path.read_text())

    predictions = pd.read_csv(args.predictions)
    required_predictions = {"row_index", *METHOD_COLUMNS.values()}
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(f"Prediction file missing columns: {sorted(required_predictions - set(predictions.columns))}")
    if predictions["row_index"].duplicated().any():
        raise ValueError("Duplicate row_index in saved Experiment 26 predictions")
    if {"class_label", "label", "LNDbID"} & set(predictions.columns):
        raise ValueError("Use the label-free Experiment 26 prediction table, not a labeled prediction export")

    metadata = pd.read_csv(args.metadata, usecols=["row_index", "LNDbID", "class_label"])
    predictions = predictions.sort_values("row_index").reset_index(drop=True)
    metadata = metadata.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(predictions["row_index"].to_numpy(), metadata["row_index"].to_numpy()):
        raise ValueError("Saved predictions and LNDb metadata do not align by row_index")
    y = metadata["class_label"].to_numpy(dtype=np.int64)
    groups = metadata["LNDbID"].astype(str).to_numpy()
    score_map = {method: predictions[column].to_numpy(dtype=float)
                 for method, column in METHOD_COLUMNS.items()}
    summary = paired_cluster_bootstrap(y, groups, score_map,
                                      args.bootstrap_replicates, args.seed)
    records = []
    for pair, detail in summary["comparisons"].items():
        for metric, value in detail["metrics"].items():
            records.append({"comparison": pair, "metric": metric, **value})
    write_csv(output / "paired_differences.csv", pd.DataFrame(records))
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_replicates < 1:
        parser.error("--bootstrap-replicates must be positive")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
