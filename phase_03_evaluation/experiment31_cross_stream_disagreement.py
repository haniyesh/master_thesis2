#!/usr/bin/env python3
"""Source-calibrated cross-stream disagreement diagnostics for LNDb.

This is a diagnostic-only evaluation. The saved LNDb predictions contain no
labels; LNDb class labels are joined only after the diagnostic scores are
written. No disagreement threshold is selected using LNDb labels.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from phase_03_evaluation.experiment30_32_utils import (
    PROJECT_ROOT,
    load_evaluation_metadata,
    write_csv,
    write_json,
)

EXP26_ROOT = PROJECT_ROOT / "runs/size_aware_routing_v1"
DEFAULT_SOURCE_OOF = EXP26_ROOT / "source/source_oof_predictions.csv"
DEFAULT_TARGET_PREDICTIONS = EXP26_ROOT / "target/lndb_predictions_unlabeled.csv"
DEFAULT_METADATA = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43/metadata.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/experiment31_disagreement"
STREAMS = ("zoom_in", "zoom_out", "fusion")
RISK_SCORES = (
    "abs_probability_gap", "abs_calibrated_logit_gap", "binary_disagreement",
    "jensen_shannon_nats", "fusion_entropy", "inverse_max_confidence", "negative_boundary_distance",
)
EPSILON = 1e-6


def logistic_logit(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), EPSILON, 1.0 - EPSILON)
    return np.log(p / (1.0 - p))


def platt_calibrator(source_scores: np.ndarray, source_labels: np.ndarray):
    logits = logistic_logit(source_scores).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    calibrator.fit(logits, np.asarray(source_labels, dtype=np.int64))
    return calibrator


def calibrated_probability(calibrator, scores: np.ndarray) -> np.ndarray:
    return calibrator.predict_proba(logistic_logit(scores).reshape(-1, 1))[:, 1]


def bernoulli_js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPSILON, 1.0 - EPSILON)
    q = np.clip(np.asarray(q, dtype=float), EPSILON, 1.0 - EPSILON)
    m = 0.5 * (p + q)
    kl_pm = p * np.log(p / m) + (1 - p) * np.log((1 - p) / (1 - m))
    kl_qm = q * np.log(q / m) + (1 - q) * np.log((1 - q) / (1 - m))
    return 0.5 * (kl_pm + kl_qm)


def threshold_for_specificity(y: np.ndarray, scores: np.ndarray, specificity: float) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(np.asarray(y, dtype=np.int64), np.asarray(scores, dtype=float))
    valid = np.flatnonzero((1.0 - fpr) >= specificity)
    if not len(valid):
        raise ValueError(f"No source ROC threshold attains specificity {specificity}")
    best = valid[np.argmax(tpr[valid])]
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(np.max(scores), np.inf))
    return threshold, float(1.0 - fpr[best])


def error_detection_scores(error_target: np.ndarray, risk: np.ndarray) -> dict[str, Any]:
    y = np.asarray(error_target, dtype=np.int64)
    p = np.asarray(risk, dtype=float)
    if len(y) == 0 or np.unique(y).size < 2:
        return {"n": int(len(y)), "error_count": int(y.sum()) if len(y) else 0,
                "roc_auc": None, "average_precision": None}
    return {"n": int(len(y)), "error_count": int(y.sum()),
            "roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p))}


def make_diagnostics(p_zi: np.ndarray, p_zo: np.ndarray, p_fusion: np.ndarray,
                     threshold_zi: float, threshold_zo: float, threshold_fusion: float) -> pd.DataFrame:
    zi = np.clip(np.asarray(p_zi, dtype=float), EPSILON, 1.0 - EPSILON)
    zo = np.clip(np.asarray(p_zo, dtype=float), EPSILON, 1.0 - EPSILON)
    fusion = np.clip(np.asarray(p_fusion, dtype=float), EPSILON, 1.0 - EPSILON)
    zi_logit, zo_logit = logistic_logit(zi), logistic_logit(zo)
    confidence = np.maximum(fusion, 1.0 - fusion)
    entropy = -(fusion * np.log(fusion) + (1.0 - fusion) * np.log(1.0 - fusion))
    return pd.DataFrame({
        "p_zoom_in_calibrated": zi,
        "p_zoom_out_calibrated": zo,
        "p_fusion_calibrated": fusion,
        "abs_probability_gap": np.abs(zi - zo),
        "abs_calibrated_logit_gap": np.abs(zi_logit - zo_logit),
        "binary_disagreement": ((zi >= threshold_zi) != (zo >= threshold_zo)).astype(np.float32),
        "jensen_shannon_nats": bernoulli_js_divergence(zi, zo),
        "fusion_entropy": entropy,
        "max_confidence": confidence,
        "inverse_max_confidence": 1.0 - confidence,
        "negative_boundary_distance": -np.abs(fusion - threshold_fusion),
        "fusion_prediction": (fusion >= threshold_fusion).astype(np.int64),
    })


def config_for(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": 31,
        "source_oof": str(args.source_oof.resolve()),
        "target_predictions": str(args.target_predictions.resolve()),
        "target_metadata": str(args.metadata.resolve()),
        "calibration": "per-stream Platt logistic regression on source OOF logits",
        "source_binary_specificity_target": 0.90,
        "high_confidence_fn_cutoff": "5th percentile of calibrated source-positive Fusion scores",
        "epsilon": EPSILON,
        "risk_scores": list(RISK_SCORES),
        "seed": args.seed,
    }


def prepare_output(args: argparse.Namespace) -> Path:
    output = args.output_dir.resolve()
    config = config_for(args)
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another path")
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise RuntimeError("Experiment 31 resume configuration mismatch")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    return output


def build_roc_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    if np.unique(y).size < 2:
        return {"roc_auc": None, "average_precision": None}
    return {"roc_auc": float(roc_auc_score(y, scores)),
            "average_precision": float(average_precision_score(y, scores))}


def make_plots(output: Path, diagnostics: pd.DataFrame, eval_labels: np.ndarray,
               high_conf_fn: np.ndarray, true_negative: np.ndarray,
               error_metrics: dict[str, Any]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is needed to write Experiment 31 plots") from exc

    fusion_error = (diagnostics["fusion_prediction"].to_numpy(dtype=int) != eval_labels)
    measures = list(RISK_SCORES)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, measure in zip(axes.flat, measures):
        ax.boxplot([
            diagnostics.loc[~fusion_error, measure].to_numpy(dtype=float),
            diagnostics.loc[fusion_error, measure].to_numpy(dtype=float),
        ], tick_labels=["correct", "incorrect"], showfliers=False)
        ax.set_title(measure.replace("_", " "), fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes.flat[-1].axis("off")
    fig.suptitle("Source-calibrated stream disagreement vs Fusion prediction error")
    fig.tight_layout()
    fig.savefig(output / "disagreement_by_fusion_error.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, comparison in zip(axes, ("fusion_incorrect_vs_correct", "false_negative_vs_true_positive",
                                     "high_confidence_false_negative_vs_true_negative")):
        values = error_metrics[comparison]
        names = list(RISK_SCORES)
        aucs = [values[name]["roc_auc"] if values[name]["roc_auc"] is not None else np.nan for name in names]
        aps = [values[name]["average_precision"] if values[name]["average_precision"] is not None else np.nan for name in names]
        positions = np.arange(len(names))
        ax.bar(positions - 0.18, aucs, width=0.36, label="ROC-AUC")
        ax.bar(positions + 0.18, aps, width=0.36, label="AUPRC")
        ax.set_xticks(positions, [name.replace("_", "\n") for name in names], fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(comparison.replace("_", " "), fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[-1].legend(fontsize=8)
    fig.suptitle("Error-detection performance of disagreement and confidence signals")
    fig.tight_layout()
    fig.savefig(output / "error_detection_auc_auprc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    subset = diagnostics.loc[high_conf_fn | true_negative]
    groups = np.where(high_conf_fn[high_conf_fn | true_negative], "high-confidence FN", "TN")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, measure in zip(axes, ("abs_probability_gap", "abs_calibrated_logit_gap",
                                  "jensen_shannon_nats", "fusion_entropy")):
        values = [subset.loc[groups == group, measure].to_numpy(dtype=float)
                  for group in ("TN", "high-confidence FN")]
        ax.boxplot(values, tick_labels=["TN", "high-conf FN"], showfliers=False)
        ax.set_title(measure.replace("_", " "), fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("High-confidence false negatives vs true negatives")
    fig.tight_layout()
    fig.savefig(output / "high_confidence_fn_vs_tn.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = prepare_output(args)
    summary_path = output / "disagreement_summary.json"
    required_plots = ("disagreement_by_fusion_error.png", "error_detection_auc_auprc.png",
                      "high_confidence_fn_vs_tn.png")
    if args.resume and summary_path.is_file() and all((output / name).is_file() for name in required_plots):
        return json.loads(summary_path.read_text())

    source = pd.read_csv(args.source_oof)
    target = pd.read_csv(args.target_predictions)
    required_source = {"label", "p_zoom_in", "p_zoom_out", "p_fusion"}
    required_target = {"row_index", "p_zoom_in", "p_zoom_out", "p_fusion"}
    if not required_source.issubset(source.columns) or not required_target.issubset(target.columns):
        raise ValueError("Experiment 26 source/target score tables lack required branch columns")
    source_y = source["label"].to_numpy(dtype=np.int64)
    calibrators = {}
    calibrated_source = {}
    calibration_parameters = {}
    source_thresholds = {}
    for stream, column in (("zoom_in", "p_zoom_in"), ("zoom_out", "p_zoom_out"), ("fusion", "p_fusion")):
        calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
        calibrator.fit(logistic_logit(source[column].to_numpy(dtype=float)).reshape(-1, 1), source_y)
        calibrated = calibrated_probability(calibrator, source[column].to_numpy(dtype=float))
        calibrators[stream] = calibrator
        calibrated_source[stream] = calibrated
        threshold, achieved = threshold_for_specificity(source_y, calibrated, 0.90)
        source_thresholds[stream] = {"threshold": threshold, "achieved_source_specificity": achieved}
        calibration_parameters[stream] = {
            "coefficient": float(calibrator.coef_[0, 0]),
            "intercept": float(calibrator.intercept_[0]),
        }

    source_high_conf_cutoff = float(np.quantile(calibrated_source["fusion"][source_y == 1], 0.05))
    target = target.sort_values("row_index").reset_index(drop=True)
    row_groups = pd.read_csv(args.metadata, usecols=["row_index", "LNDbID"]).sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(target["row_index"].to_numpy(dtype=np.int64), row_groups["row_index"].to_numpy(dtype=np.int64)):
        raise ValueError("Experiment 26 target predictions do not align with LNDb row_index")
    target_diagnostics = make_diagnostics(
        calibrated_probability(calibrators["zoom_in"], target["p_zoom_in"].to_numpy(dtype=float)),
        calibrated_probability(calibrators["zoom_out"], target["p_zoom_out"].to_numpy(dtype=float)),
        calibrated_probability(calibrators["fusion"], target["p_fusion"].to_numpy(dtype=float)),
        source_thresholds["zoom_in"]["threshold"], source_thresholds["zoom_out"]["threshold"],
        source_thresholds["fusion"]["threshold"],
    )
    unlabeled = pd.concat([target[["row_index", "p_original", "p_zoom_in", "p_zoom_out", "p_fusion"]].reset_index(drop=True),
                           target_diagnostics.drop(columns=["fusion_prediction"]).reset_index(drop=True)], axis=1)
    # Keep target row-level diagnostics in memory only; persist aggregate outputs below.
    write_json(output / "source_calibration.json", {
        "calibration": "Platt logistic regression fit on LUNA source OOF logits; class labels used only for source calibration.",
        "epsilon": EPSILON,
        "platt_parameters": calibration_parameters,
        "fusion_source_threshold": source_thresholds["fusion"],
        "zoom_in_source_threshold": source_thresholds["zoom_in"],
        "zoom_out_source_threshold": source_thresholds["zoom_out"],
        "high_confidence_false_negative_cutoff": source_high_conf_cutoff,
        "high_confidence_cutoff_definition": "5th percentile of calibrated LUNA OOF positive Fusion scores.",
    })

    # Target labels and scan groups are loaded only after label-free diagnostics were written.
    target_meta = load_evaluation_metadata(args.metadata, target["row_index"].to_numpy(dtype=np.int64))
    y = target_meta["class_label"].to_numpy(dtype=np.int64)
    fusion_pred = target_diagnostics["fusion_prediction"].to_numpy(dtype=np.int64)
    fusion_error = fusion_pred != y
    positive = y == 1
    false_negative = positive & (fusion_pred == 0)
    true_positive = positive & (fusion_pred == 1)
    calibrated_fusion = target_diagnostics["p_fusion_calibrated"].to_numpy(dtype=float)
    high_conf_false_negative = positive & (calibrated_fusion <= source_high_conf_cutoff)
    true_negative = (y == 0) & (fusion_pred == 0)

    outcomes = {
        "fusion_incorrect_vs_correct": (fusion_error.astype(np.int64), np.ones(len(y), dtype=bool)),
        "false_negative_vs_true_positive": (false_negative.astype(np.int64), positive),
        "high_confidence_false_negative_vs_true_negative": (
            high_conf_false_negative.astype(np.int64), high_conf_false_negative | true_negative),
    }
    error_metrics: dict[str, Any] = {}
    for outcome_name, (binary_error, mask) in outcomes.items():
        error_metrics[outcome_name] = {}
        for measure in RISK_SCORES:
            error_metrics[outcome_name][measure] = error_detection_scores(
                binary_error[mask], target_diagnostics.loc[mask, measure].to_numpy(dtype=float))
    write_json(output / "error_detection_metrics.json", error_metrics)

    descriptive = {
        "n_candidates": int(len(y)),
        "n_scans": int(target_meta["LNDbID"].nunique()),
        "positive_candidates": int(np.sum(y == 1)),
        "negative_candidates": int(np.sum(y == 0)),
        "fusion_source_threshold": source_thresholds["fusion"],
        "fusion_false_positive_count": int(np.sum((y == 0) & (fusion_pred == 1))),
        "fusion_false_negative_count": int(np.sum(false_negative)),
        "high_confidence_false_negative_cutoff_source_only": source_high_conf_cutoff,
        "high_confidence_false_negative_count": int(np.sum(high_conf_false_negative)),
        "true_negative_count_at_source_threshold": int(np.sum(true_negative)),
        "outcome_group_metrics": error_metrics,
        "interpretation": "Target labels are used only for post hoc diagnostic metrics; no target-tuned disagreement cutoff is applied.",
        "evaluation_limit": "Finding-centered candidate classification on a previously examined 42-scan cohort; exploratory only.",
    }
    write_json(summary_path, descriptive)
    write_csv(output / "disagreement_diagnostics.csv",
              pd.DataFrame({"metric": RISK_SCORES,
                            "fusion_incorrect_auc": [error_metrics["fusion_incorrect_vs_correct"][m]["roc_auc"] for m in RISK_SCORES],
                            "fusion_incorrect_auprc": [error_metrics["fusion_incorrect_vs_correct"][m]["average_precision"] for m in RISK_SCORES],
                            "fn_vs_tp_auc": [error_metrics["false_negative_vs_true_positive"][m]["roc_auc"] for m in RISK_SCORES],
                            "fn_vs_tp_auprc": [error_metrics["false_negative_vs_true_positive"][m]["average_precision"] for m in RISK_SCORES],
                            "high_conf_fn_vs_tn_auc": [error_metrics["high_confidence_false_negative_vs_true_negative"][m]["roc_auc"] for m in RISK_SCORES],
                            "high_conf_fn_vs_tn_auprc": [error_metrics["high_confidence_false_negative_vs_true_negative"][m]["average_precision"] for m in RISK_SCORES]}))
    make_plots(output, target_diagnostics, y, high_conf_false_negative, true_negative, error_metrics)
    print(json.dumps(descriptive, indent=2))
    return descriptive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-oof", type=Path, default=DEFAULT_SOURCE_OOF)
    parser.add_argument("--target-predictions", type=Path, default=DEFAULT_TARGET_PREDICTIONS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
