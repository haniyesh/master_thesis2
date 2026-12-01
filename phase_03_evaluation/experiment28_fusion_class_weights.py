#!/usr/bin/env python3
"""LUNA-only positive-class-weight sweep for frozen Fusion features.

Experiment 26's CNN features remain frozen. Models are fitted on the existing
scan-disjoint LUNA folds, target predictions are saved without labels, and
LNDb labels are loaded only in the final scoring stage.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase_03_evaluation.experiment26_size_aware_routing import derive_features, positions_for_rows

ROOT = Path(__file__).resolve().parents[1]
EXP26_ROOT = ROOT / "runs/size_aware_routing_v1"
DEFAULT_FOLD_DIR = ROOT / "data/mgi_scan_subset_20pct_cv"
DEFAULT_SOURCE_OOF = EXP26_ROOT / "source/source_oof_predictions.csv"
DEFAULT_TARGET_PREDICTIONS = EXP26_ROOT / "target/lndb_predictions_unlabeled.csv"
DEFAULT_TARGET_METADATA = ROOT / "data/LNDb/mgi_candidate_level_43/metadata.csv"
DEFAULT_OUTPUT = ROOT / "runs/experiment28_fusion_class_weights"
WEIGHT_SETTINGS = ("unweighted", "balanced", "ratio_2", "ratio_5", "ratio_10",
                   "ratio_20", "ratio_50", "ratio_100")
SPECIFICITIES = (0.90, 0.95, 0.98)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def normalized_sample_weights(labels: np.ndarray, setting: str) -> np.ndarray:
    y = np.asarray(labels, dtype=np.int64)
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) != 2:
        raise ValueError("Both binary classes are required to construct class weights")
    if setting == "unweighted":
        weights = np.ones(len(y), dtype=np.float64)
    elif setting == "balanced":
        counts = np.bincount(y, minlength=2).astype(float)
        weights = len(y) / (2.0 * counts[y])
    elif setting.startswith("ratio_"):
        ratio = float(setting.split("_", 1)[1])
        weights = np.where(y == 1, ratio, 1.0).astype(float)
    else:
        raise ValueError(f"Unknown class-weight setting: {setting}")
    weights /= weights.mean()
    return weights.astype(np.float64)


def threshold_for_specificity(y_true: np.ndarray, scores: np.ndarray, target: float) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    if np.unique(y).size != 2 or not np.isfinite(p).all():
        raise ValueError("Threshold calibration needs finite scores for both classes")
    fpr, tpr, thresholds = roc_curve(y, p)
    eligible = np.flatnonzero((1.0 - fpr) >= target)
    if not len(eligible):
        raise RuntimeError(f"No LUNA ROC point reaches specificity {target}")
    best = eligible[np.argmax(tpr[eligible])]
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(np.max(p), np.inf))
    return threshold, float(1.0 - fpr[best])


def sensitivity_at_specificity(y_true: np.ndarray, scores: np.ndarray, target: float) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(np.asarray(y_true, dtype=np.int64), np.asarray(scores, dtype=float))
    eligible = np.flatnonzero((1.0 - fpr) >= target)
    if not len(eligible):
        return {"sensitivity": 0.0, "attained_specificity": 1.0}
    best = eligible[np.argmax(tpr[eligible])]
    return {"sensitivity": float(tpr[best]), "attained_specificity": float(1.0 - fpr[best])}


def metrics_at_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def score_distribution(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    result: dict[str, Any] = {}
    for class_value, name in ((0, "negative"), (1, "positive")):
        values = p[y == class_value]
        if not len(values):
            result[name] = {"n": 0}
            continue
        quantiles = np.quantile(values, [0.05, 0.25, 0.50, 0.75, 0.95])
        result[name] = {
            "n": int(len(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "q05": float(quantiles[0]), "q25": float(quantiles[1]),
            "median": float(quantiles[2]), "q75": float(quantiles[3]),
            "q95": float(quantiles[4]),
        }
    return result


def load_source_and_folds(args: argparse.Namespace):
    source = pd.read_csv(args.source_oof)
    required = {"dataset_row", "seriesuid", "label", "p_original"}
    if not required.issubset(source.columns):
        raise ValueError(f"Experiment 26 source OOF missing: {sorted(required - set(source.columns))}")
    source = source.sort_values("dataset_row").reset_index(drop=True)
    rows = source["dataset_row"].to_numpy(dtype=np.int64)
    if len(np.unique(rows)) != len(rows) or not set(np.unique(source["label"])).issubset({0, 1}):
        raise ValueError("Source OOF rows must be unique and labels binary")
    source_pos = {int(row): i for i, row in enumerate(rows)}
    folds = []
    val_coverage: list[int] = []
    for fold in range(5):
        manifest = pd.read_csv(args.fold_dir / f"fold{fold}.csv")
        if not {"row", "split", "seriesuid"}.issubset(manifest.columns):
            raise ValueError(f"Fold {fold} manifest has missing columns")
        if manifest["row"].duplicated().any() or not np.array_equal(np.sort(manifest["row"].to_numpy(dtype=np.int64)), rows):
            raise ValueError(f"Fold {fold} rows do not match Experiment 26 source OOF")
        if not np.array_equal(manifest["seriesuid"].astype(str).to_numpy(),
                              source.set_index("dataset_row").loc[manifest["row"], "seriesuid"].astype(str).to_numpy()):
            raise ValueError(f"Fold {fold} row-to-scan mapping mismatch")
        split = manifest["split"].astype(str).str.lower().to_numpy()
        train = np.sort(manifest.loc[split == "train", "row"].to_numpy(dtype=np.int64))
        validation = np.sort(manifest.loc[np.isin(split, ["validation", "val"]), "row"].to_numpy(dtype=np.int64))
        if not len(train) or not len(validation):
            raise ValueError(f"Fold {fold} has an empty train or validation set")
        train_scans = set(manifest.loc[split == "train", "seriesuid"].astype(str))
        validation_scans = set(manifest.loc[np.isin(split, ["validation", "val"]), "seriesuid"].astype(str))
        if train_scans & validation_scans:
            raise ValueError(f"Fold {fold} has scan leakage")
        folds.append({"train": train, "validation": validation})
        val_coverage.extend(validation.tolist())
    counts = pd.Series(val_coverage).value_counts()
    if set(counts.index.astype(int)) != set(rows) or (counts != 1).any():
        raise ValueError("Validation folds must cover every OOF row exactly once")
    return source, source_pos, folds


def validate_feature_cache(fold: int, cache_root: Path, rows: np.ndarray):
    feature_path = cache_root / "features" / f"luna_fold{fold}.npy"
    rows_path = cache_root / "features" / f"luna_fold{fold}_rows.npy"
    features = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    cache_rows = np.load(rows_path, allow_pickle=False)
    if features.shape != (len(cache_rows), 512) or not np.array_equal(cache_rows, np.sort(rows)):
        raise ValueError(f"Invalid source feature cache for fold {fold}")
    return features, cache_rows


def fit_weighted_head(x_train: np.ndarray, y_train: np.ndarray, setting: str, seed: int):
    weights = normalized_sample_weights(y_train, setting)
    head = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, solver="liblinear", random_state=seed),
    )
    head.fit(x_train, y_train, logisticregression__sample_weight=weights)
    return head, weights


def make_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "experiment": 28,
        "source_oof": str(args.source_oof.resolve()),
        "target_predictions": str(args.target_predictions.resolve()),
        "target_metadata": str(args.target_metadata.resolve()),
        "feature_cache": str(args.cache_root.resolve()),
        "fold_dir": str(args.fold_dir.resolve()),
        "settings": list(WEIGHT_SETTINGS),
        "C": 0.1,
        "solver": "liblinear",
        "feature": "frozen pooled Fusion = ZI + ZO",
        "seed": args.seed,
    }


def prepare_output(args: argparse.Namespace) -> Path:
    output = args.output_dir.resolve()
    config_path = output / "run_config.json"
    config = make_config(args)
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another path")
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise RuntimeError("Experiment 28 resume configuration mismatch")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    (output / "heads").mkdir(parents=True, exist_ok=True)
    return output


def predict_target(args: argparse.Namespace, output: Path, fold_heads: dict[str, list[Any]]) -> Path:
    target_path = output / "lndb_predictions_unlabeled.csv"
    if args.resume and target_path.is_file():
        return target_path
    target_meta = pd.read_csv(args.target_metadata, usecols=["row_index"])
    target_rows = target_meta["row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(target_rows, np.arange(len(target_rows), dtype=np.int64)):
        raise ValueError("LNDb row_index must be contiguous and in feature-cache order")
    predictions: dict[str, list[np.ndarray]] = {setting: [] for setting in WEIGHT_SETTINGS}
    for fold in range(5):
        features_path = args.cache_root / "features" / f"lndb_fold{fold}.npy"
        features = np.load(features_path, mmap_mode="r", allow_pickle=False)
        if features.shape != (len(target_rows), 512):
            raise ValueError(f"LNDb feature cache shape mismatch in fold {fold}")
        fusion = derive_features(features, "fusion")
        for setting in WEIGHT_SETTINGS:
            predictions[setting].append(fold_heads[setting][fold].predict_proba(fusion)[:, 1].astype(np.float32))
        del fusion, features
    output_frame = pd.DataFrame({"row_index": target_rows})
    for setting, values in predictions.items():
        output_frame[f"p_{setting}"] = np.mean(np.stack(values, axis=0), axis=0)
    # Reuse the already saved original source-model predictions as a control.
    exp26_target = pd.read_csv(args.target_predictions, usecols=["row_index", "p_original"])
    exp26_target = exp26_target.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(exp26_target["row_index"].to_numpy(dtype=np.int64), target_rows):
        raise ValueError("Experiment 26 original target predictions do not match LNDb row_index")
    output_frame["p_original"] = exp26_target["p_original"].to_numpy(dtype=float)
    write_csv(target_path, output_frame)
    return target_path


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = prepare_output(args)
    source_predictions_path = output / "source_oof_predictions.csv"
    summary_path = output / "summary.json"
    if args.resume and summary_path.is_file() and source_predictions_path.is_file():
        return json.loads(summary_path.read_text())

    source, source_pos, folds = load_source_and_folds(args)
    labels = source["label"].to_numpy(dtype=np.int64)
    n_source = len(source)
    oof_scores = {setting: np.full(n_source, np.nan, dtype=np.float32) for setting in WEIGHT_SETTINGS}
    fold_heads: dict[str, list[Any]] = {setting: [] for setting in WEIGHT_SETTINGS}
    weight_audit: list[dict[str, Any]] = []

    source_rows = source["dataset_row"].to_numpy(dtype=np.int64)
    for fold, split in enumerate(folds):
        cache, cache_rows = validate_feature_cache(fold, args.cache_root, source_rows)
        train_positions = positions_for_rows(cache_rows, split["train"])
        validation_positions = positions_for_rows(cache_rows, split["validation"])
        validation_indices = np.asarray([source_pos[int(row)] for row in split["validation"]], dtype=np.int64)
        y_train = source.set_index("dataset_row").loc[split["train"], "label"].to_numpy(dtype=np.int64)
        x_train = derive_features(cache[train_positions], "fusion")
        x_validation = derive_features(cache[validation_positions], "fusion")
        print(f"[weight-sweep] fold {fold}: train={len(y_train):,}, validation={len(validation_indices):,}")
        for setting in WEIGHT_SETTINGS:
            head, sample_weights = fit_weighted_head(x_train, y_train, setting, args.seed + fold)
            joblib.dump(head, output / "heads" / f"fold{fold}_{setting}.joblib")
            oof_scores[setting][validation_indices] = head.predict_proba(x_validation)[:, 1].astype(np.float32)
            fold_heads[setting].append(head)
            positive_mean = float(sample_weights[y_train == 1].mean())
            negative_mean = float(sample_weights[y_train == 0].mean())
            weight_audit.append({
                "fold": fold, "setting": setting, "mean_sample_weight": float(sample_weights.mean()),
                "positive_mean_weight": positive_mean, "negative_mean_weight": negative_mean,
                "positive_to_negative_weight_ratio": positive_mean / negative_mean,
            })
        del cache, x_train, x_validation

    if any(not np.isfinite(values).all() for values in oof_scores.values()):
        raise RuntimeError("Incomplete LUNA OOF predictions for one or more class-weight settings")
    source_output = source[["dataset_row", "seriesuid", "label", "p_original"]].copy()
    for setting, values in oof_scores.items():
        source_output[f"p_{setting}"] = values
    write_csv(source_predictions_path, source_output)
    write_csv(output / "class_weight_audit.csv", pd.DataFrame(weight_audit))
    target_predictions_path = predict_target(args, output, fold_heads)
    del fold_heads

    source_metrics: dict[str, Any] = {}
    source_thresholds: dict[str, Any] = {}
    for method in ("original", *WEIGHT_SETTINGS):
        col = "p_original" if method == "original" else f"p_{method}"
        scores = source_output[col].to_numpy(dtype=float)
        source_metrics[method] = {
            "roc_auc": float(roc_auc_score(labels, scores)),
            "average_precision": float(average_precision_score(labels, scores)),
            "sensitivity_at_specificity": {
                f"{int(spec * 100)}%": sensitivity_at_specificity(labels, scores, spec)
                for spec in SPECIFICITIES
            },
        }
        source_thresholds[method] = {}
        for spec in SPECIFICITIES:
            threshold, achieved = threshold_for_specificity(labels, scores, spec)
            source_thresholds[method][f"{int(spec * 100)}%"] = {
                "threshold": threshold,
                "achieved_source_specificity": achieved,
            }

    candidates = [(setting, source_metrics[setting]["sensitivity_at_specificity"]["95%"]["sensitivity"],
                   source_metrics[setting]["roc_auc"], source_metrics[setting]["average_precision"])
                  for setting in WEIGHT_SETTINGS]
    selected_setting = sorted(candidates, key=lambda item: (item[1], item[2], item[3]), reverse=True)[0][0]
    write_json(output / "source_metrics.json", {
        "n_candidates": int(len(labels)),
        "n_scans": int(source["seriesuid"].nunique()),
        "positive_count": int(np.sum(labels == 1)),
        "negative_count": int(np.sum(labels == 0)),
        "methods": source_metrics,
        "thresholds_calibrated_on_luna_oof_only": source_thresholds,
        "selected_weight_setting": selected_setting,
        "selection_rule": "Maximize LUNA OOF sensitivity at 95% specificity; tie-break by ROC-AUC, then average precision.",
    })

    target_prediction_frame = pd.read_csv(target_predictions_path)
    # Labels and scan IDs are loaded only after the unlabeled target predictions have been persisted.
    target_meta = pd.read_csv(args.target_metadata, usecols=["row_index", "LNDbID", "class_label"])
    target_meta = target_meta.sort_values("row_index").reset_index(drop=True)
    target_prediction_frame = target_prediction_frame.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(target_meta["row_index"].to_numpy(dtype=np.int64),
                          target_prediction_frame["row_index"].to_numpy(dtype=np.int64)):
        raise ValueError("Final target labels do not align with saved predictions")
    target_y = target_meta["class_label"].to_numpy(dtype=np.int64)
    target_groups = target_meta["LNDbID"].astype(str).to_numpy()
    target_metrics: dict[str, Any] = {}
    distributions: list[dict[str, Any]] = []

    for method in ("original", *WEIGHT_SETTINGS):
        col = "p_original" if method == "original" else f"p_{method}"
        scores = target_prediction_frame[col].to_numpy(dtype=float)
        target_method: dict[str, Any] = {
            "roc_auc": float(roc_auc_score(target_y, scores)),
            "average_precision": float(average_precision_score(target_y, scores)),
            "sensitivity_at_specificity_evaluation_only": {
                f"{int(spec * 100)}%": sensitivity_at_specificity(target_y, scores, spec)
                for spec in SPECIFICITIES
            },
            "source_calibrated_threshold_metrics": {},
        }
        for spec in SPECIFICITIES:
            threshold = source_thresholds[method][f"{int(spec * 100)}%"]["threshold"]
            result = metrics_at_threshold(target_y, scores, threshold)
            result["source_specificity_target"] = int(spec * 100)
            result["achieved_source_specificity"] = source_thresholds[method][f"{int(spec * 100)}%"]["achieved_source_specificity"]
            target_method["source_calibrated_threshold_metrics"][f"{int(spec * 100)}%"] = result
        target_metrics[method] = target_method
        for domain, group_y, group_scores in (("LUNA16_OOF", labels, source_output[col].to_numpy(dtype=float)),
                                               ("LNDb_final", target_y, scores)):
            distribution = score_distribution(group_y, group_scores)
            for class_name, values in distribution.items():
                distributions.append({"domain": domain, "method": method, "class": class_name, **values})

    distributions_path = output / "score_distributions.csv"
    write_csv(distributions_path, pd.DataFrame(distributions))
    summary = {
        "protocol": "Five-fold scan-disjoint frozen Fusion feature LogisticRegression weight sweep; LNDb used only after predictions are saved.",
        "n_lndb_candidates": int(len(target_y)),
        "n_lndb_scans": int(np.unique(target_groups).size),
        "lndb_positive_count": int(np.sum(target_y == 1)),
        "lndb_negative_count": int(np.sum(target_y == 0)),
        "source_metrics_path": str((output / "source_metrics.json").relative_to(output)),
        "target_metrics": target_metrics,
        "score_distributions_path": str(distributions_path.relative_to(output)),
        "selection": {
            "selected_weight_setting": selected_setting,
            "criterion": "LUNA16 OOF sensitivity at 95% specificity, then ROC-AUC, then average precision.",
            "LNDb_used_for_selection": False,
        },
        "class_weights_normalized_to_mean_one": True,
    }
    write_json(output / "target_metrics.json", summary)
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
    parser.add_argument("--seed", type=int, default=2801)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
