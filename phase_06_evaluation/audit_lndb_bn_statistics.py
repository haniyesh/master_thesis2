from __future__ import annotations

import gc
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from phase_02_source_model.model_tf2 import build_mgi_cnn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "runs/mgi_tf2_scan20_paper_cv"
TTA_ROOT = MODEL_ROOT / "LNDb_UncertaintyGated_TTA_5fold"
METHODS = ["bn_all_target", "uncertainty_gated_bn"]
N_FOLDS = 5
N_SOURCE_MODELS = 5


def var_name(v) -> str:
    return str(getattr(v, "path", v.name))


def is_bn_stat(v) -> bool:
    n = var_name(v).lower()
    return n.endswith("moving_mean") or n.endswith("moving_variance")


def main() -> None:
    rows = []
    summary_rows = []
    missing = []

    for method in METHODS:
        for eval_fold in range(N_FOLDS):
            fold_deltas = []
            fold_changed_bn = 0
            fold_total_bn = 0
            fold_non_bn_changed = 0
            fold_pairs = 0

            for source_id in range(N_SOURCE_MODELS):
                source_ckpt = (
                    MODEL_ROOT / f"fold{source_id}" / "manifest_subset" / "final.weights.h5"
                )
                adapted_ckpt = (
                    TTA_ROOT / "adapted_weights" / method / f"fold{eval_fold}"
                    / f"source_checkpoint_{source_id}.weights.h5"
                )

                if not source_ckpt.is_file():
                    missing.append(str(source_ckpt))
                    continue
                if not adapted_ckpt.is_file():
                    missing.append(str(adapted_ckpt))
                    continue

                model = build_mgi_cnn(paper_settings=True)
                model.load_weights(str(source_ckpt))
                before = {var_name(v): v.numpy().copy() for v in model.weights}
                bn_names = {
                    var_name(v)
                    for layer in model.layers
                    if isinstance(layer, tf.keras.layers.BatchNormalization)
                    for v in (layer.moving_mean, layer.moving_variance)
                }

                model.load_weights(str(adapted_ckpt))
                after = {var_name(v): v.numpy().copy() for v in model.weights}

                if set(before) != set(after):
                    raise RuntimeError(
                        f"Variable names differ for {method}, eval fold {eval_fold}, source {source_id}"
                    )

                pair_bn_changed = 0
                pair_bn_total = 0
                pair_non_bn_changed = 0

                for name in sorted(before):
                    old = before[name]
                    new = after[name]
                    diff = np.abs(new.astype(np.float64) - old.astype(np.float64))
                    changed = bool(np.any(diff > 1e-8))

                    if name in bn_names:
                        pair_bn_total += 1
                        fold_total_bn += 1
                        if changed:
                            pair_bn_changed += 1
                            fold_changed_bn += 1
                        mean_abs = float(np.mean(diff))
                        max_abs = float(np.max(diff)) if diff.size else 0.0
                        fold_deltas.append(mean_abs)
                        rows.append({
                            "method": method,
                            "eval_fold": eval_fold,
                            "source_checkpoint": source_id,
                            "variable": name,
                            "changed": changed,
                            "mean_abs_delta": mean_abs,
                            "max_abs_delta": max_abs,
                            "source_mean": float(np.mean(old)),
                            "adapted_mean": float(np.mean(new)),
                        })
                    elif changed:
                        pair_non_bn_changed += 1
                        fold_non_bn_changed += 1

                fold_pairs += 1
                print(
                    f"{method} | eval_fold={eval_fold} | source={source_id}: "
                    f"BN stats changed {pair_bn_changed}/{pair_bn_total}; "
                    f"non-BN variables changed={pair_non_bn_changed}",
                    flush=True,
                )

                del model, before, after
                tf.keras.backend.clear_session()
                gc.collect()

            summary_rows.append({
                "method": method,
                "eval_fold": eval_fold,
                "checkpoint_pairs_loaded": fold_pairs,
                "bn_stat_variables_total": fold_total_bn,
                "bn_stat_variables_changed": fold_changed_bn,
                "bn_stat_change_fraction": (
                    fold_changed_bn / fold_total_bn if fold_total_bn else np.nan
                ),
                "mean_abs_bn_stat_delta": (
                    float(np.mean(fold_deltas)) if fold_deltas else np.nan
                ),
                "median_abs_bn_stat_delta": (
                    float(np.median(fold_deltas)) if fold_deltas else np.nan
                ),
                "non_bn_variables_changed": fold_non_bn_changed,
            })

    if missing:
        raise FileNotFoundError(
            "Some source/adapted checkpoints are missing:\n" + "\n".join(missing[:20])
        )

    detail = pd.DataFrame(rows)
    summary = pd.DataFrame(summary_rows)
    detail_path = TTA_ROOT / "bn_statistic_deltas.csv"
    summary_path = TTA_ROOT / "bn_statistic_audit_summary.csv"
    detail.to_csv(detail_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\n========== BN STATISTICS AUDIT SUMMARY ==========")
    print(summary.to_string(index=False))
    print("\n========== AGGREGATED BY METHOD ==========")
    print(
        summary.groupby("method").agg(
            checkpoint_pairs=("checkpoint_pairs_loaded", "sum"),
            bn_stat_variables_changed=("bn_stat_variables_changed", "sum"),
            bn_stat_variables_total=("bn_stat_variables_total", "sum"),
            mean_abs_bn_delta=("mean_abs_bn_stat_delta", "mean"),
            non_bn_variables_changed=("non_bn_variables_changed", "sum"),
        ).to_string()
    )
    print("\nSaved:")
    print(detail_path)
    print(summary_path)
    print("\nExpected: BN moving statistics may change; gamma/beta and all other weights should remain unchanged.")


if __name__ == "__main__":
    main()
