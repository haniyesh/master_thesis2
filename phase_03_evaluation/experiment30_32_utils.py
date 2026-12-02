"""Shared, label-isolated helpers for Experiments 30–32."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_METADATA = PROJECT_ROOT / "data/LNDb/mgi_candidate_level_43/metadata.csv"


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=json_default) + "\n")
    os.replace(temporary, path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def prepare_output(output: Path, config: dict[str, Any], resume: bool) -> Path:
    output = output.resolve()
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(f"Output directory is not empty: {output}; use --resume or another path")
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise RuntimeError(f"Resume configuration mismatch in {output}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(config_path, config)
    return output


def load_target_row_groups(metadata_path: Path = TARGET_METADATA) -> pd.DataFrame:
    """Load only row and scan IDs; no target labels are read for split creation."""
    metadata = pd.read_csv(metadata_path, usecols=["row_index", "LNDbID"])
    metadata = metadata.sort_values("row_index").reset_index(drop=True)
    rows = metadata["row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(rows, np.arange(len(rows), dtype=np.int64)):
        raise ValueError("Target row_index must be contiguous and ordered 0..N-1")
    if metadata["LNDbID"].isna().any():
        raise ValueError("Target scan IDs contain missing values")
    return metadata


def make_group_folds(row_groups: pd.DataFrame, n_splits: int = 5) -> list[dict[str, np.ndarray]]:
    """Construct fixed scan-only folds without consulting class labels."""
    rows = row_groups["row_index"].to_numpy(dtype=np.int64)
    groups = row_groups["LNDbID"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=n_splits)
    folds: list[dict[str, np.ndarray]] = []
    test_rows_all: list[np.ndarray] = []
    for fold, (train_pos, test_pos) in enumerate(splitter.split(rows, groups=groups)):
        train_rows = rows[train_pos]
        test_rows = rows[test_pos]
        train_scans = set(groups[train_pos])
        test_scans = set(groups[test_pos])
        if train_scans & test_scans:
            raise ValueError(f"Target scan leakage in outer fold {fold}")
        folds.append({"train": train_rows.copy(), "test": test_rows.copy()})
        test_rows_all.append(test_rows)
    combined = np.concatenate(test_rows_all)
    if len(combined) != len(rows) or not np.array_equal(np.sort(combined), rows):
        raise ValueError("Outer GroupKFold test rows must cover every target row exactly once")
    return folds


def fold_manifest(row_groups: pd.DataFrame, folds: list[dict[str, np.ndarray]]) -> pd.DataFrame:
    assignments = np.full(len(row_groups), -1, dtype=np.int64)
    for fold, split in enumerate(folds):
        assignments[split["test"]] = fold
    if np.any(assignments < 0):
        raise ValueError("Unassigned target rows in fold manifest")
    return pd.DataFrame({"row_index": row_groups["row_index"].to_numpy(dtype=np.int64),
                         "fold": assignments})


def labels_for_rows(metadata_path: Path, requested_rows: np.ndarray,
                    chunksize: int = 64) -> dict[int, int]:
    """Read only requested target labels into the returned training subset."""
    wanted = set(np.asarray(requested_rows, dtype=np.int64).tolist())
    found: dict[int, int] = {}
    for chunk in pd.read_csv(metadata_path, usecols=["row_index", "class_label"], chunksize=chunksize):
        selected = chunk[chunk["row_index"].isin(wanted)]
        for row, label in zip(selected["row_index"].to_numpy(), selected["class_label"].to_numpy()):
            found[int(row)] = int(label)
        if len(found) == len(wanted):
            break
    if set(found) != wanted or not set(found.values()).issubset({0, 1}):
        raise ValueError("Could not load the requested binary training labels")
    return found


def load_evaluation_metadata(metadata_path: Path, expected_rows: np.ndarray) -> pd.DataFrame:
    """Load labels/scan groups only after predictions have been persisted."""
    metadata = pd.read_csv(metadata_path, usecols=["row_index", "LNDbID", "class_label"])
    metadata = metadata.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(metadata["row_index"].to_numpy(dtype=np.int64),
                          np.asarray(expected_rows, dtype=np.int64)):
        raise ValueError("Held-out evaluation metadata does not align with saved predictions")
    if not set(metadata["class_label"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("Evaluation labels must be binary")
    return metadata


def sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def threshold_at_specificity(labels: np.ndarray, scores: np.ndarray,
                              specificity: float) -> tuple[float, float]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    if np.unique(y).size != 2 or not np.isfinite(p).all():
        raise ValueError("Threshold calibration requires finite scores for both classes")
    fpr, tpr, thresholds = roc_curve(y, p)
    eligible = np.flatnonzero((1.0 - fpr) >= specificity)
    if not len(eligible):
        raise RuntimeError(f"No ROC point reaches specificity {specificity}")
    best = eligible[np.argmax(tpr[eligible])]
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(np.max(p), np.inf))
    return threshold, float(1.0 - fpr[best])


def sensitivity_at_specificity(labels: np.ndarray, scores: np.ndarray,
                                specificity: float) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    fpr, tpr, _ = roc_curve(y, p)
    eligible = np.flatnonzero((1.0 - fpr) >= specificity)
    if not len(eligible):
        return {"sensitivity": 0.0, "attained_specificity": 1.0}
    best = eligible[np.argmax(tpr[eligible])]
    return {"sensitivity": float(tpr[best]), "attained_specificity": float(1.0 - fpr[best])}


def confusion_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    prediction = p >= float(threshold)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def bootstrap_auc_ci(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray,
                     repetitions: int = 1000, seed: int = 3201) -> list[float] | None:
    """Cluster bootstrap CI for an aggregate score vector, resampling CT groups."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=float)
    g = np.asarray(groups).astype(str)
    unique = np.unique(g)
    by_group = {scan: np.flatnonzero(g == scan) for scan in unique}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(repetitions):
        selected_groups = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([by_group[scan] for scan in selected_groups])
        if np.unique(y[idx]).size < 2:
            continue
        values.append(float(roc_auc_score(y[idx], p[idx])))
    if not values:
        return None
    lower, upper = np.quantile(np.asarray(values), [0.025, 0.975])
    return [float(lower), float(upper)]
