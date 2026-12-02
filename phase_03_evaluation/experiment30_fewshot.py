#!/usr/bin/env python3
"""Scan-grouped few-shot adaptation using frozen MGI-CNN features.

All outer-fold sample selection is restricted to the outer training scans.
Target predictions are saved without labels before held-out labels are loaded
for final metrics. The CNN remains frozen throughout.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from phase_03_evaluation.experiment26_size_aware_routing import derive_features
from phase_03_evaluation.experiment30_32_utils import (
    PROJECT_ROOT,
    TARGET_METADATA,
    bootstrap_auc_ci,
    confusion_metrics,
    load_evaluation_metadata,
    labels_for_rows,
    load_target_row_groups,
    make_group_folds,
    prepare_output,
    sensitivity_at_specificity,
    threshold_at_specificity,
    write_csv,
    write_json,
)

EXP26_ROOT = PROJECT_ROOT / "runs/size_aware_routing_v1"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/experiment30_fewshot"
DEFAULT_METADATA = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43/metadata.csv"
DEFAULT_FOLD_DIR = PROJECT_ROOT / "data/mgi_scan_subset_20pct_cv"
FEATURE_TYPES = ("zoom_in", "zoom_out", "fusion")
METHODS = ("source_only", "target_only_lr", "source_initialized_update",
           "source_regularized", "random_init_update")
BUDGETS = (1, 5, 10, 20, 40, "full")
SEED_COUNT = 20
SOURCE_UPDATE_STEPS = 100
SOURCE_UPDATE_LR = 0.01
GLOBAL_WEIGHT_DECAY = 1e-4
SOURCE_ANCHOR_LAMBDA = 0.1


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": 30,
        "metadata": str(args.metadata.resolve()),
        "exp26_root": str(args.exp26_root.resolve()),
        "fold_dir": str(args.fold_dir.resolve()),
        "outer_folds": 5,
        "outer_split": "GroupKFold by LNDbID without labels",
        "fewshot_budgets_per_class": [1, 5, 10, 20, 40],
        "full_supervision": "all labels from outer-training scans only",
        "sampling_seeds": args.seeds,
        "feature_types": list(FEATURE_TYPES),
        "source_scaler_fixed_for_all_adaptation_methods": True,
        "target_only_logistic": {"C": 0.1, "solver": "liblinear", "class_weight": "balanced"},
        "initialized_update": {"optimizer": "Adam", "steps": SOURCE_UPDATE_STEPS,
                               "learning_rate": SOURCE_UPDATE_LR, "global_weight_decay": GLOBAL_WEIGHT_DECAY},
        "source_anchor_lambda": SOURCE_ANCHOR_LAMBDA,
        "random_init": "Xavier-scale Gaussian initialization; matched optimizer/steps/data to source-init update",
        "approach_full_reference_auc_tolerance": 0.01,
        "seed": args.seed,
    }


def fit_source_states(exp26_root: Path, feature_types: tuple[str, ...],
                      n_target: int) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, tuple[np.ndarray, float]]]]:
    scaled_features: dict[int, dict[str, np.ndarray]] = {}
    source_params: dict[int, dict[str, tuple[np.ndarray, float]]] = {}
    for source_fold in range(5):
        raw_path = exp26_root / "features" / f"lndb_fold{source_fold}.npy"
        raw_features = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        if raw_features.shape != (n_target, 512):
            raise ValueError(f"Experiment 26 LNDb cache shape mismatch in source fold {source_fold}")
        scaled_features[source_fold] = {}
        source_params[source_fold] = {}
        for feature_type in feature_types:
            head_path = exp26_root / "heads" / f"fold{source_fold}_{feature_type}.joblib"
            pipeline = joblib.load(head_path)
            scaler = pipeline.named_steps["standardscaler"]
            classifier = pipeline.named_steps["logisticregression"]
            features = derive_features(raw_features, feature_type)
            scaled_features[source_fold][feature_type] = scaler.transform(features).astype(np.float32, copy=False)
            source_params[source_fold][feature_type] = (
                classifier.coef_.reshape(-1).astype(np.float64),
                float(classifier.intercept_.reshape(-1)[0]),
            )
            del features, pipeline
        del raw_features
    return scaled_features, source_params


def select_fewshot_rows(train_rows: np.ndarray, labels: dict[int, int], groups: dict[int, str],
                        budget: int | str, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    rows = np.asarray(train_rows, dtype=np.int64)
    if budget == "full":
        selected = np.sort(rows)
    else:
        requested = int(budget)
        positive = np.asarray([row for row in rows if labels[int(row)] == 1], dtype=np.int64)
        negative = np.asarray([row for row in rows if labels[int(row)] == 0], dtype=np.int64)
        count = min(requested, len(positive), len(negative))
        rng = np.random.default_rng(seed)
        selected = np.sort(np.concatenate((
            rng.choice(positive, size=count, replace=False),
            rng.choice(negative, size=count, replace=False),
        )))
    y = np.asarray([labels[int(row)] for row in selected], dtype=np.int64)
    selected_groups = {groups[int(row)] for row in selected}
    audit = {
        "requested_per_class": budget,
        "actual_positive_examples": int(np.sum(y == 1)),
        "actual_negative_examples": int(np.sum(y == 0)),
        "actual_labeled_candidates": int(len(selected)),
        "unique_labeled_ct_scans": int(len(selected_groups)),
        "sampling_seed": int(seed),
    }
    return selected, audit


def normalized_weights(y: np.ndarray) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64)
    counts = np.bincount(labels, minlength=2).astype(float)
    if not np.all(counts > 0):
        raise ValueError("Few-shot training requires at least one sample from each class")
    w = len(labels) / (2.0 * counts[labels])
    return w / w.mean()


def fit_adam_logistic(x: np.ndarray, y: np.ndarray, w_init: np.ndarray, b_init: float,
                      seed: int, source_anchor: np.ndarray | None = None,
                      source_bias: float | None = None, source_lambda: float = 0.0,
                      steps: int = SOURCE_UPDATE_STEPS, learning_rate: float = SOURCE_UPDATE_LR) -> tuple[np.ndarray, float]:
    """Full-batch Adam for a one-layer logistic head in frozen feature space."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w_init, dtype=np.float64).copy()
    b = float(b_init)
    sample_weight = normalized_weights(y)
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_b = 0.0; v_b = 0.0
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    anchor = np.asarray(source_anchor, dtype=np.float64) if source_anchor is not None else None
    anchor_bias = float(source_bias) if source_bias is not None else 0.0
    rng = np.random.default_rng(seed)

    for step in range(1, steps + 1):
        logits = np.clip(x @ w + b, -40.0, 40.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        err = (prob - y) * sample_weight / sample_weight.sum()
        grad_w = x.T @ err + GLOBAL_WEIGHT_DECAY * w
        grad_b = float(err.sum()) + GLOBAL_WEIGHT_DECAY * b
        if anchor is not None and source_lambda > 0:
            grad_w += source_lambda * (w - anchor)
            grad_b += source_lambda * (b - anchor_bias)
        # Use a deterministic, tiny jitter only for exact-zero gradients so all
        # initialization arms follow the same numerical path.
        if step == 1 and not np.any(grad_w):
            grad_w += rng.normal(0.0, 1e-12, size=grad_w.shape)
        m_w = beta1 * m_w + (1 - beta1) * grad_w
        v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
        mhat_w = m_w / (1 - beta1 ** step)
        vhat_w = v_w / (1 - beta2 ** step)
        mhat_b = m_b / (1 - beta1 ** step)
        vhat_b = v_b / (1 - beta2 ** step)
        w -= learning_rate * mhat_w / (np.sqrt(vhat_w) + epsilon)
        b -= learning_rate * mhat_b / (np.sqrt(vhat_b) + epsilon)
    return w, b


def predict_logistic(x: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    logits = np.clip(np.asarray(x, dtype=np.float64) @ weights + bias, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def sample_seed_for(fold: int, budget: int | str, seed_index: int, base_seed: int) -> int:
    budget_code = 999 if budget == "full" else int(budget)
    return int(base_seed + fold * 100000 + budget_code * 1000 + seed_index)


def write_fold_predictions(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def run_fewshot(args: argparse.Namespace) -> Path:
    output = prepare_output(args.output_dir, make_config(args), args.resume)
    predictions_path = output / "fewshot_oof_predictions_unlabeled.csv"
    audit_path = output / "fewshot_sample_audit.csv"
    row_groups = load_target_row_groups(args.metadata)
    folds = make_group_folds(row_groups, n_splits=5)
    fold_manifest = pd.DataFrame({"row_index": np.concatenate([split["test"] for split in folds]),
                                  "fold": np.concatenate([np.full(len(split["test"]), i, dtype=np.int64)
                                                           for i, split in enumerate(folds)])})
    fold_manifest = fold_manifest.sort_values("row_index").reset_index(drop=True)
    write_csv(output / "outer_fold_assignments.csv", fold_manifest)
    groups_by_row = dict(zip(row_groups["row_index"].astype(int), row_groups["LNDbID"].astype(str)))
    n_target = len(row_groups)

    # Load only label-free target predictions and frozen source-fold representations.
    source_target_path = EXP26_ROOT / "target/lndb_predictions_unlabeled.csv"
    source_target = pd.read_csv(source_target_path).sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(source_target["row_index"].to_numpy(dtype=np.int64), row_groups["row_index"].to_numpy(dtype=np.int64)):
        raise ValueError("Experiment 26 target predictions do not align with the current LNDb row map")
    scaled_features, source_params = fit_source_states(EXP26_ROOT, FEATURE_TYPES, n_target)
    all_fold_predictions: list[pd.DataFrame] = []
    all_audits: list[pd.DataFrame] = []

    for outer_fold, split in enumerate(folds):
        fold_prediction_path = output / "fold_cache" / f"fold{outer_fold}_predictions.csv"
        fold_audit_path = output / "fold_cache" / f"fold{outer_fold}_sampling_audit.csv"
        if args.resume and fold_prediction_path.is_file() and fold_audit_path.is_file():
            all_fold_predictions.append(pd.read_csv(fold_prediction_path))
            all_audits.append(pd.read_csv(fold_audit_path))
            continue
        train_rows = split["train"]
        test_rows = split["test"]
        train_labels = labels_for_rows(args.metadata, train_rows)
        test_set = set(test_rows.tolist())
        if test_set & set(train_rows.tolist()):
            raise RuntimeError(f"Outer target fold {outer_fold} has row leakage")
        fold_records: list[dict[str, Any]] = []
        fold_audit_records: list[dict[str, Any]] = []

        # Zero-shot source-only point is independent of random few-shot sampling.
        for feature_type, source_column in (("zoom_in", "p_zoom_in"), ("zoom_out", "p_zoom_out"), ("fusion", "p_fusion")):
            for row in test_rows:
                fold_records.append({
                    "row_index": int(row), "outer_fold": outer_fold, "seed": 0,
                    "budget_per_class": 0, "budget_label": "0", "feature": feature_type,
                    "method": "source_only", "score": float(source_target.loc[int(row), source_column]),
                })

        for budget in BUDGETS:
            seeds = range(args.seeds) if budget != "full" else range(args.seeds)
            for seed_index in seeds:
                sample_seed = sample_seed_for(outer_fold, budget, seed_index, args.seed)
                selected_rows, sample_audit = select_fewshot_rows(
                    train_rows, train_labels, groups_by_row, budget, sample_seed)
                y_train = np.asarray([train_labels[int(row)] for row in selected_rows], dtype=np.int64)
                sample_audit.update({"outer_fold": outer_fold, "seed_index": seed_index,
                                     "budget_label": str(budget),
                                     "budget_per_class": np.nan if budget == "full" else int(budget)})
                fold_audit_records.append(sample_audit)
                if len(np.unique(y_train)) != 2:
                    raise ValueError("Few-shot sample must include both labels")

                for feature_type in FEATURE_TYPES:
                    test_scores: dict[str, list[np.ndarray]] = {
                        "target_only_lr": [], "source_initialized_update": [],
                        "source_regularized": [], "random_init_update": [],
                    }
                    for source_fold in range(5):
                        full_x = scaled_features[source_fold][feature_type]
                        x_train = full_x[selected_rows]
                        x_test = full_x[test_rows]
                        if feature_type == "zoom_in":
                            head_name = "zoom_in"
                        elif feature_type == "zoom_out":
                            head_name = "zoom_out"
                        else:
                            head_name = "fusion"
                        w0, b0 = source_params[source_fold][head_name]

                        target_only = LogisticRegression(
                            C=0.1, solver="liblinear", class_weight="balanced", max_iter=2000,
                            random_state=args.seed + seed_index + outer_fold,
                        )
                        target_only.fit(x_train, y_train)
                        test_scores["target_only_lr"].append(target_only.predict_proba(x_test)[:, 1])

                        w_source, b_source = fit_adam_logistic(
                            x_train, y_train, w0, b0, sample_seed + source_fold,
                            source_anchor=None, source_bias=None, source_lambda=0.0,
                        )
                        test_scores["source_initialized_update"].append(
                            predict_logistic(x_test, w_source, b_source))

                        w_regularized, b_regularized = fit_adam_logistic(
                            x_train, y_train, w0, b0, sample_seed + 1000 + source_fold,
                            source_anchor=w0, source_bias=b0, source_lambda=SOURCE_ANCHOR_LAMBDA,
                        )
                        test_scores["source_regularized"].append(
                            predict_logistic(x_test, w_regularized, b_regularized))

                        random_scale = max(float(np.std(w0)), 0.01)
                        rng = np.random.default_rng(sample_seed + 2000 + source_fold)
                        w_random = rng.normal(0.0, np.sqrt(2.0 / (len(w0) + 1)), size=len(w0))
                        b_random = 0.0
                        w_random, b_random = fit_adam_logistic(
                            x_train, y_train, w_random, b_random, sample_seed + 3000 + source_fold,
                            source_anchor=None, source_bias=None, source_lambda=0.0,
                        )
                        test_scores["random_init_update"].append(
                            predict_logistic(x_test, w_random, b_random))
                    for method, values in test_scores.items():
                        mean_score = np.mean(np.stack(values, axis=0), axis=0)
                        for row, score in zip(test_rows, mean_score):
                            fold_records.append({
                                "row_index": int(row), "outer_fold": outer_fold,
                                "seed": int(seed_index), "budget_per_class": np.nan if budget == "full" else int(budget),
                                "budget_label": str(budget), "feature": feature_type,
                                "method": method, "score": float(score),
                            })
        fold_predictions = pd.DataFrame(fold_records)
        fold_audit = pd.DataFrame(fold_audit_records)
        write_fold_predictions(fold_prediction_path, fold_predictions)
        write_fold_predictions(fold_audit_path, fold_audit)
        all_fold_predictions.append(fold_predictions)
        all_audits.append(fold_audit)
        print(f"[fewshot] completed outer fold {outer_fold}", flush=True)

    predictions = pd.concat(all_fold_predictions, ignore_index=True)
    audit = pd.concat(all_audits, ignore_index=True)
    write_fold_predictions(predictions_path, predictions)
    write_fold_predictions(audit_path, audit)
    return output


def evaluate_fewshot(output: Path, args: argparse.Namespace) -> dict[str, Any]:
    predictions_path = output / "fewshot_oof_predictions_unlabeled.csv"
    if not predictions_path.is_file():
        raise FileNotFoundError("Few-shot held-out predictions are not complete")
    predictions = pd.read_csv(predictions_path)
    row_groups = load_target_row_groups(args.metadata)
    evaluation = load_evaluation_metadata(args.metadata, row_groups["row_index"].to_numpy(dtype=np.int64))
    labels = evaluation.set_index("row_index")["class_label"]
    groups = evaluation.set_index("row_index")["LNDbID"].astype(str)
    source_oof = pd.read_csv(EXP26_ROOT / "source/source_oof_predictions.csv")
    source_thresholds = {}
    for feature_type, column in (("zoom_in", "p_zoom_in"), ("zoom_out", "p_zoom_out"), ("fusion", "p_fusion")):
        y_source = source_oof["label"].to_numpy(dtype=np.int64)
        p_source = source_oof[column].to_numpy(dtype=float)
        source_thresholds[feature_type], _ = threshold_at_specificity(y_source, p_source, 0.90)
    seed_rows: list[dict[str, Any]] = []
    grouped = predictions.groupby(["budget_label", "feature", "method", "seed"], sort=False)
    for (budget_label, feature_type, method, seed), frame in grouped:
        frame = frame.sort_values("row_index")
        row_ids = frame["row_index"].to_numpy(dtype=np.int64)
        y = labels.loc[row_ids].to_numpy(dtype=np.int64)
        score = frame["score"].to_numpy(dtype=float)
        if np.unique(y).size < 2:
            metrics = {"roc_auc": np.nan, "average_precision": np.nan}
        else:
            metrics = {"roc_auc": float(roc_auc_score(y, score)),
                       "average_precision": float(average_precision_score(y, score))}
            metrics["sens_at_90pct_target_spec"] = sensitivity_at_specificity(y, score, 0.90)["sensitivity"]
            metrics["sens_at_95pct_target_spec"] = sensitivity_at_specificity(y, score, 0.95)["sensitivity"]
        source_threshold = source_thresholds.get(feature_type)
        if source_threshold is not None:
            cm = confusion_metrics(y, score, source_threshold)
            metrics.update({f"source_threshold_{key}": value for key, value in cm.items()})
        seed_rows.append({
            "budget_label": str(budget_label), "feature": feature_type, "method": method,
            "seed": int(seed), "n_test_rows": int(len(y)), **metrics,
        })
    seed_metrics = pd.DataFrame(seed_rows)
    write_csv(output / "fewshot_seed_metrics.csv", seed_metrics)

    audit = pd.read_csv(output / "fewshot_sample_audit.csv")
    results: list[dict[str, Any]] = []
    for (budget_label, feature_type, method), frame in seed_metrics.groupby(["budget_label", "feature", "method"], sort=False):
        aucs = frame["roc_auc"].dropna().to_numpy(dtype=float)
        aps = frame["average_precision"].dropna().to_numpy(dtype=float)
        reps = predictions[(predictions["budget_label"].astype(str) == str(budget_label))
                           & (predictions["feature"] == feature_type)
                           & (predictions["method"] == method)]
        mean_scores = reps.groupby("row_index")["score"].mean().sort_index()
        row_ids = mean_scores.index.to_numpy(dtype=np.int64)
        eval_labels = labels.loc[row_ids].to_numpy(dtype=np.int64)
        eval_groups = groups.loc[row_ids].to_numpy(dtype=str)
        scan_ci = bootstrap_auc_ci(eval_labels, mean_scores.to_numpy(dtype=float), eval_groups,
                                   repetitions=args.bootstrap_replicates, seed=args.seed + 99)
        audited = audit[audit["budget_label"].astype(str) == str(budget_label)]
        audited = audited[audited["seed_index"].isin(frame["seed"].to_numpy(dtype=int))]
        results.append({
            "budget_label": str(budget_label), "feature": feature_type, "method": method,
            "n_seed_runs": int(len(aucs)), "mean_roc_auc": float(np.mean(aucs)) if len(aucs) else None,
            "seed_sd_roc_auc": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
            "seed_q025_roc_auc": float(np.quantile(aucs, 0.025)) if len(aucs) else None,
            "seed_q975_roc_auc": float(np.quantile(aucs, 0.975)) if len(aucs) else None,
            "scan_cluster_bootstrap_95ci_mean_scores": scan_ci,
            "mean_average_precision": float(np.mean(aps)) if len(aps) else None,
            "mean_sensitivity_at_90pct_target_specificity": float(frame["sens_at_90pct_target_spec"].mean()) if "sens_at_90pct_target_spec" in frame else None,
            "mean_sensitivity_at_95pct_target_specificity": float(frame["sens_at_95pct_target_spec"].mean()) if "sens_at_95pct_target_spec" in frame else None,
            "mean_labeled_candidates": float(audited["actual_labeled_candidates"].mean()) if len(audited) else 0.0,
            "mean_unique_training_ct_scans": float(audited["unique_labeled_ct_scans"].mean()) if len(audited) else 0.0,
        })
    result_frame = pd.DataFrame(results)
    write_csv(output / "fewshot_results.csv", result_frame)

    supervised_refs = {}
    for feature_type in FEATURE_TYPES:
        full_ref = result_frame[(result_frame["budget_label"] == "full")
                                & (result_frame["feature"] == feature_type)
                                & (result_frame["method"] == "target_only_lr")]
        if full_ref.empty:
            continue
        reference_auc = float(full_ref.iloc[0]["mean_roc_auc"])
        for method in METHODS:
            curve = result_frame[(result_frame["feature"] == feature_type)
                                 & (result_frame["method"] == method)
                                 & (result_frame["budget_label"].isin(["0", "1", "5", "10", "20", "40"]))]
            approached = curve[curve["mean_roc_auc"] >= reference_auc - 0.01]
            supervised_refs[f"{feature_type}:{method}"] = {
                "full_target_only_reference_auc": reference_auc,
                "approach_tolerance_auc": 0.01,
                "minimum_budget_per_class": (str(approached.sort_values("mean_labeled_candidates").iloc[0]["budget_label"])
                                              if not approached.empty else None),
            }
    write_json(output / "minimum_budget_to_full_reference.json", supervised_refs)

    plot_learning_curves(output, result_frame)
    summary = {
        "protocol": "Five-fold label-blind GroupKFold outer CV by LNDbID; few-shot samples drawn only from each outer-training fold.",
        "outer_folds": 5, "fewshot_sampling_seeds": args.seeds,
        "n_candidates": int(len(evaluation)), "n_scans": int(evaluation["LNDbID"].nunique()),
        "target_labels_loaded_after_predictions": True,
        "source_scaler_reused_for_all_adaptation_arms": True,
        "source_anchor_lambda": SOURCE_ANCHOR_LAMBDA,
        "update_steps": SOURCE_UPDATE_STEPS, "update_learning_rate": SOURCE_UPDATE_LR,
        "summary_csv": "fewshot_results.csv", "seed_metrics_csv": "fewshot_seed_metrics.csv",
        "sampling_audit_csv": "fewshot_sample_audit.csv",
        "minimum_budget_to_full_reference": supervised_refs,
        "exp20_supervised_zi_probe_auc_context_only": 0.85403,
        "interpretation": "Exploratory candidate-level evaluation on a repeatedly examined 42-scan LNDb cohort.",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def plot_learning_curves(output: Path, results: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("matplotlib is required for the requested few-shot learning curves") from exc
    budget_order = ["0", "1", "5", "10", "20", "40", "full"]
    colors = {"source_only": "#6b7280", "target_only_lr": "#2563eb",
              "source_initialized_update": "#16a34a", "source_regularized": "#9333ea",
              "random_init_update": "#ea580c"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, feature_type in zip(axes, FEATURE_TYPES):
        subset = results[results["feature"] == feature_type]
        for method, color in colors.items():
            part = subset[subset["method"] == method].set_index("budget_label").reindex(budget_order)
            if part["mean_roc_auc"].notna().sum() == 0:
                continue
            xs = np.arange(len(budget_order))
            means = part["mean_roc_auc"].to_numpy(dtype=float)
            lo = part["seed_q025_roc_auc"].to_numpy(dtype=float)
            hi = part["seed_q975_roc_auc"].to_numpy(dtype=float)
            ax.plot(xs, means, marker="o", color=color, label=method.replace("_", " "))
            valid = np.isfinite(lo) & np.isfinite(hi)
            ax.fill_between(xs[valid], lo[valid], hi[valid], color=color, alpha=0.12)
        ax.set_title(feature_type.replace("_", " ").title())
        ax.set_xticks(np.arange(len(budget_order)), budget_order)
        ax.set_xlabel("Labeled examples per class")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("ROC-AUC (mean across few-shot seeds)")
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle("Few-shot learning curves with 95% seed intervals")
    fig.tight_layout()
    fig.savefig(output / "fewshot_learning_curve_auc.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, feature_type in zip(axes, FEATURE_TYPES):
        subset = results[results["feature"] == feature_type]
        for method, color in colors.items():
            part = subset[subset["method"] == method].set_index("budget_label").reindex(budget_order)
            if part["mean_unique_training_ct_scans"].notna().sum() == 0:
                continue
            xs = np.arange(len(budget_order))
            means = part["mean_unique_training_ct_scans"].to_numpy(dtype=float)
            ax.plot(xs, means, marker="o", color=color, label=method.replace("_", " "))
        ax.set_title(feature_type.replace("_", " ").title())
        ax.set_xticks(np.arange(len(budget_order)), budget_order)
        ax.set_xlabel("Labeled examples per class")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Mean unique CT scans with labels")
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle("Few-shot labeled CT coverage")
    fig.tight_layout()
    fig.savefig(output / "fewshot_learning_curve_scans.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata", type=Path, default=TARGET_METADATA)
    parser.add_argument("--fold-dir", type=Path, default=DEFAULT_FOLD_DIR)
    parser.add_argument("--exp26-root", type=Path, default=EXP26_ROOT)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.seeds < 20:
        parser.error("At least 20 few-shot sampling seeds are required")
    output = run_fewshot(args)
    evaluate_fewshot(output, args)


if __name__ == "__main__":
    main()
