"""Small, testable statistics helpers for the LNDb MC Dropout study."""
from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 1e-7


def bernoulli_entropy(probability: np.ndarray) -> np.ndarray:
    """Numerically stable Bernoulli entropy in nats."""
    p = np.clip(np.asarray(probability, dtype=np.float64), _EPS, 1.0 - _EPS)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


def decompose_uncertainty(pass_probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """Decompose MC uncertainty for probabilities shaped [models, passes, rows].

    Variance follows the law of total variance. Mutual information is split into
    expected within-model Dropout MI plus between-model disagreement MI.
    """
    p = np.asarray(pass_probabilities, dtype=np.float64)
    if p.ndim != 3 or p.shape[0] < 2 or p.shape[1] < 2 or p.shape[2] < 1:
        raise ValueError("Expected [at least 2 models, at least 2 passes, rows]")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Probabilities must be finite and lie in [0, 1]")

    model_means = p.mean(axis=1)
    predictive_mean = model_means.mean(axis=0)
    # Equal-weight ensemble distributions use population moments so the
    # hierarchical variance identity holds exactly for the sampled mixture.
    within_variance = p.var(axis=1, ddof=0).mean(axis=0)
    between_variance = model_means.var(axis=0, ddof=0)
    total_variance = within_variance + between_variance

    pass_entropy = bernoulli_entropy(p)
    model_mean_entropy = bernoulli_entropy(model_means)
    predictive_entropy = bernoulli_entropy(predictive_mean)
    expected_entropy = pass_entropy.mean(axis=(0, 1))
    within_model_mi = (model_mean_entropy - pass_entropy.mean(axis=1)).mean(axis=0)
    between_model_mi = predictive_entropy - model_mean_entropy.mean(axis=0)
    total_mi = predictive_entropy - expected_entropy

    # Small negative values can arise from floating-point cancellation only.
    within_model_mi = np.maximum(within_model_mi, 0.0)
    between_model_mi = np.maximum(between_model_mi, 0.0)
    total_mi = np.maximum(total_mi, 0.0)
    if not np.allclose(within_model_mi + between_model_mi, total_mi,
                       rtol=1e-8, atol=1e-10):
        raise ArithmeticError("Within/between MI decomposition did not reconcile")
    if not np.allclose(within_variance + between_variance, total_variance,
                       rtol=0.0, atol=1e-12):
        raise ArithmeticError("Within/between variance decomposition did not reconcile")

    return {
        "predictive_mean": predictive_mean,
        "within_model_variance": within_variance,
        "between_model_variance": between_variance,
        "total_variance": total_variance,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "within_model_mi": within_model_mi,
        "between_model_mi": between_model_mi,
        "total_mi": total_mi,
    }


def choose_budget_rows(
    rows: np.ndarray,
    scores: np.ndarray | None,
    fraction: float,
    direction: str,
    seed: int,
) -> np.ndarray:
    """Select an exact ceil(fraction*n) budget; ties are resolved by row index."""
    row_ids = np.asarray(rows, dtype=np.int64)
    if row_ids.ndim != 1 or len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("rows must be a one-dimensional set of unique row IDs")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if direction not in {"low", "high", "random"}:
        raise ValueError("direction must be low, high, or random")
    if not len(row_ids):
        return row_ids.copy()
    count = min(len(row_ids), int(np.ceil(fraction * len(row_ids))))
    if direction == "random":
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(row_ids, size=count, replace=False).astype(np.int64))
    if scores is None:
        raise ValueError("scores are required for low/high selection")
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != row_ids.shape or not np.isfinite(values).all():
        raise ValueError("scores must be finite and aligned with rows")
    order = np.lexsort((row_ids, values if direction == "low" else -values))
    return np.sort(row_ids[order[:count]])


def group_fold_assignments(groups: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """Return label-blind GroupKFold assignments and assert group isolation."""
    from sklearn.model_selection import GroupKFold

    values = np.asarray(groups).astype(str)
    if values.ndim != 1 or len(values) < n_splits or len(np.unique(values)) < n_splits:
        raise ValueError("groups must contain at least n_splits rows and distinct groups")
    fold_for_row = np.full(len(values), -1, dtype=np.int64)
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (_, test_rows) in enumerate(splitter.split(np.zeros(len(values)), groups=values)):
        if np.any(fold_for_row[test_rows] != -1):
            raise ValueError("a row was assigned to multiple test folds")
        fold_for_row[test_rows] = fold
    if np.any(fold_for_row < 0):
        raise ValueError("fold assignment omitted one or more rows")
    for fold in range(n_splits):
        test_groups = set(values[fold_for_row == fold])
        train_groups = set(values[fold_for_row != fold])
        if test_groups & train_groups:
            raise ValueError(f"scan leakage in fold {fold}")
    return fold_for_row


def evaluate_scores(y_true: np.ndarray, probability: np.ndarray,
                    matched_specificity: float | None = None) -> dict[str, Any]:
    """Candidate-level metrics; ROC-derived operating points are diagnostics only."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        roc_auc_score,
        roc_curve,
    )

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probability, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("labels and probabilities must be nonempty aligned vectors")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("labels must be binary")

    pred = p >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both_classes = np.unique(y).size == 2
    specificity = float(tn / (tn + fp)) if tn + fp else None
    result: dict[str, Any] = {
        "n": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "negative_count": int(np.sum(y == 0)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "accuracy_at_0_5": float(accuracy_score(y, pred)),
        "sensitivity_at_0_5": float(tp / (tp + fn)) if tp + fn else None,
        "specificity_at_0_5": specificity,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
        "average_precision": float(average_precision_score(y, p)) if both_classes else None,
        "brier_score": float(brier_score_loss(y, p)),
    }
    if matched_specificity is not None and both_classes:
        fpr, tpr, _ = roc_curve(y, p)
        eligible = np.flatnonzero((1.0 - fpr) + 1e-12 >= matched_specificity)
        result["sensitivity_at_matched_specificity"] = (
            float(np.max(tpr[eligible])) if len(eligible) else 0.0
        )
        result["matched_specificity_target"] = float(matched_specificity)
    else:
        result["sensitivity_at_matched_specificity"] = None
        result["matched_specificity_target"] = matched_specificity
    return result


def paired_cluster_bootstrap(
    y_true: np.ndarray,
    groups: np.ndarray,
    scores: dict[str, np.ndarray],
    reference: str,
    valid_replicates: int = 5000,
    seed: int = 2701,
    max_attempts: int = 500_000,
) -> dict[str, Any]:
    """Paired CT-cluster bootstrap until the requested valid two-class draws."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_true, dtype=np.int64)
    group_ids = np.asarray(groups).astype(str)
    if y.ndim != 1 or group_ids.shape != y.shape or not len(y):
        raise ValueError("labels and scan groups must be nonempty aligned vectors")
    if reference not in scores:
        raise ValueError(f"reference method {reference!r} missing from score map")
    arrays = {name: np.asarray(value, dtype=np.float64) for name, value in scores.items()}
    if any(value.shape != y.shape or not np.isfinite(value).all()
           for value in arrays.values()):
        raise ValueError("all method probabilities must be finite and label-aligned")
    unique_groups = np.unique(group_ids)
    if len(unique_groups) < 2:
        raise ValueError("at least two CT clusters are required")
    rows_by_group = {group: np.flatnonzero(group_ids == group) for group in unique_groups}
    rng = np.random.default_rng(seed)
    diffs = {name: {"roc_auc": [], "average_precision": []}
             for name in arrays if name != reference}
    valid = 0
    attempts = 0
    while valid < valid_replicates and attempts < max_attempts:
        attempts += 1
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([rows_by_group[group] for group in sampled])
        yb = y[indices]
        if np.unique(yb).size != 2:
            continue
        ref_auc = float(roc_auc_score(yb, arrays[reference][indices]))
        ref_ap = float(average_precision_score(yb, arrays[reference][indices]))
        for name in diffs:
            diffs[name]["roc_auc"].append(
                float(roc_auc_score(yb, arrays[name][indices])) - ref_auc
            )
            diffs[name]["average_precision"].append(
                float(average_precision_score(yb, arrays[name][indices])) - ref_ap
            )
        valid += 1
    if valid != valid_replicates:
        raise RuntimeError(
            f"Only {valid} valid CT-cluster resamples after {attempts} attempts; "
            f"requested {valid_replicates}"
        )

    intervals: dict[str, Any] = {}
    for name, metrics in diffs.items():
        intervals[name] = {}
        for metric, values in metrics.items():
            low, high = np.quantile(np.asarray(values, dtype=np.float64), [0.025, 0.975])
            intervals[name][metric] = {
                "difference": float(
                    (roc_auc_score(y, arrays[name]) - roc_auc_score(y, arrays[reference]))
                    if metric == "roc_auc" else
                    (average_precision_score(y, arrays[name]) - average_precision_score(y, arrays[reference]))
                ),
                "ci_95": [float(low), float(high)],
                "valid_replicates": int(valid),
                "replicates_requested": int(valid_replicates),
                "attempts": int(attempts),
            }
    return {
        "resampling_unit": "LNDbID scan cluster",
        "n_clusters": int(len(unique_groups)),
        "n_candidates": int(len(y)),
        "reference": reference,
        "seed": int(seed),
        "valid_replicates": int(valid),
        "attempts": int(attempts),
        "comparisons": intervals,
        "interpretation": "Exploratory paired inference; not used for model selection.",
    }
