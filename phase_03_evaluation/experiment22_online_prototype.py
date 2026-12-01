#!/usr/bin/env python3
"""Experiment 22: frozen source-model, unlabeled prequential prototype adaptation.

This is a controlled T3A-*inspired* baseline, NOT an exact reproduction of T3A.
Source train labels initialize GAP-feature class prototypes. Every LNDb CT is
predicted BEFORE that CT updates the memory. LNDb labels are read ONLY for final
metrics/audit. No target labels, target-fitted thresholds, or source validation
examples are used in training/adaptation.

Variants: source CNN, static source prototype, online pseudo-label prototype.
All five source folds are separately initialized/adapted and ensemble-averaged.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

STREAM = 'zoom_in_b4c2_relu'


def make_views(data, rows):
    block = np.asarray(data[rows], dtype=np.float32)
    return [np.ascontiguousarray(block[:, v].transpose(0, 2, 3, 1)) for v in range(3)]


def batches(rows, bs):
    for j in range(0, len(rows), bs):
        yield rows[j:j + bs]


def gap(x):
    return np.asarray(x.numpy(), dtype=np.float32).mean(axis=(1, 2))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def scores(features, prototypes, temperature):
    # Cosine classifier; scores are NOT calibrated probabilities.
    sim = unit(features) @ unit(prototypes).T
    delta = np.clip((sim[:, 1] - sim[:, 0]) / temperature, -40, 40)
    return (1. / (1. + np.exp(-delta))).astype(np.float64)


def measure(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    return dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn),
                sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-class', type=int, default=200, help='source training candidates per class, per fold')
    ap.add_argument('--min-pseudo-confidence', type=float, default=.95,
                    help='source CNN confidence used for unlabeled pseudo-label gating')
    ap.add_argument('--max-added-per-class', type=int, default=200,
                    help='total accepted target examples per class per fold')
    ap.add_argument('--temperature', type=float, default=.10, help='fixed prototype cosine temperature')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--output', default='runs/lndb_experiment22_online_prototype')
    args = ap.parse_args()
    if args.per_class < 2 or args.max_added_per_class < 0 or args.batch_size < 1 or args.temperature <= 0:
        ap.error('Invalid count or temperature')
    if not (.5 < args.min_pseudo_confidence < 1):
        ap.error('--min-pseudo-confidence must be between .5 and 1')

    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    target_root = Path('data/LNDb/mgi_candidate_level_43')
    target_x = np.load(target_root / 'inputs.npy', mmap_mode='r')
    meta = pd.read_csv(target_root / 'metadata.csv')
    if tuple(target_x.shape) != (len(meta), 3, 6, 20, 20):
        raise ValueError('Unexpected LNDb input shape')
    # Only non-label fields used above; labels read after all model runs.
    scan_order = sorted(meta['LNDbID'].unique().tolist())
    groups = {sid: np.flatnonzero(meta['LNDbID'].to_numpy() == sid) for sid in scan_order}
    source_x = np.load('data/mgi_inputs_v2_safe/inputs.npy', mmap_mode='r')

    predictions = {k: np.full((len(meta), 5), np.nan) for k in ('source', 'static_prototype', 'online_prototype')}
    audit = []

    for fold in range(5):
        tf.keras.backend.clear_session()
        manifest = pd.read_csv(f'data/mgi_scan_subset_20pct_cv/fold{fold}.csv')
        train = manifest.loc[manifest['split'].eq('train')]
        rng = np.random.default_rng(args.seed + fold)
        sampled_by_class = []
        for cls in (0, 1):
            pool = train.loc[train['class'].eq(cls), 'row'].to_numpy(dtype=np.int64)
            if len(pool) < args.per_class:
                raise RuntimeError(f'Fold {fold}, class {cls}: only {len(pool)} training rows')
            sampled_by_class.append(rng.choice(pool, args.per_class, replace=False))

        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(f'runs/mgi_tf2_scan20_paper_cv/fold{fold}/manifest_subset/final.weights.h5')
        extractor = tf.keras.Model(model.inputs, [model.get_layer(STREAM).output, model.output])

        # Source prototype memories: equal weight per class, source *train* split only.
        base_centers = []
        for rows in sampled_by_class:
            vectors = []
            for chunk in batches(rows, args.batch_size):
                features, _ = extractor(make_views(source_x, chunk), training=False)
                vectors.append(gap(features))
            base_centers.append(unit(np.concatenate(vectors, axis=0)).sum(axis=0).astype(np.float64))
        base_sums = np.stack(base_centers)
        base_counts = np.array([args.per_class, args.per_class], dtype=np.int64)
        # Keep contributions normalized, so sample strength is comparable across source/target.
        online_sums = base_sums.copy()
        online_counts = base_counts.copy()
        accepted = np.zeros(2, dtype=np.int64)
        proposed = np.zeros(2, dtype=np.int64)

        for step, sid in enumerate(scan_order, start=1):
            rows = groups[sid]
            vec_parts, src_parts = [], []
            for chunk in batches(rows, args.batch_size):
                features, logits = extractor(make_views(target_x, chunk), training=False)
                vec_parts.append(gap(features))
                src_parts.append(tf.sigmoid(logits).numpy().reshape(-1))
            vec = np.concatenate(vec_parts)
            src_p = np.concatenate(src_parts).astype(np.float64)
            static_p = scores(vec, base_sums / base_counts[:, None], args.temperature)
            online_p = scores(vec, online_sums / online_counts[:, None], args.temperature)
            predictions['source'][rows, fold] = src_p
            predictions['static_prototype'][rows, fold] = static_p
            predictions['online_prototype'][rows, fold] = online_p

            # IMPORTANT: update AFTER predictions from full current CT are saved.
            # Gate by original source CNN confidence, but assign pseudo-label only if
            # source CNN and current prototype agree; removes conflicting predictions.
            gate = (src_p >= args.min_pseudo_confidence) | (src_p <= 1 - args.min_pseudo_confidence)
            pseudo_source = (src_p >= .5).astype(np.int64)
            pseudo_proto = (online_p >= .5).astype(np.int64)
            gate &= pseudo_source == pseudo_proto
            normalized = unit(vec).astype(np.float64)
            for cls in (0, 1):
                candidate_idx = np.flatnonzero(gate & (pseudo_source == cls))
                proposed[cls] += len(candidate_idx)
                room = args.max_added_per_class - accepted[cls]
                if room > 0 and len(candidate_idx):
                    # Stable highest source confidence first within CT.
                    conf = src_p[candidate_idx] if cls == 1 else 1 - src_p[candidate_idx]
                    selected = candidate_idx[np.argsort(-conf, kind='stable')[:room]]
                    online_sums[cls] += normalized[selected].sum(axis=0)
                    online_counts[cls] += len(selected)
                    accepted[cls] += len(selected)
            audit.append(dict(fold=fold, scan_step=step, LNDbID=sid, candidate_count=len(rows),
                              accepted_negative=int(accepted[0]), accepted_positive=int(accepted[1])))

        print(f'fold={fold}: accepted pseudo-neg={accepted[0]}, pseudo-pos={accepted[1]}; '
              f'proposed={proposed.tolist()}', flush=True)
        del model, extractor
        tf.keras.backend.clear_session()
        gc.collect()

    result = meta[['row_index', 'LNDbID', 'class_label']].copy()
    for variant, values in predictions.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f'Non-finite probabilities: {variant}')
        result[variant] = values.mean(axis=1)
        for fold in range(5):
            result[f'{variant}_fold{fold}'] = values[:, fold]

    # Evaluation only, after all inference and online adaptation is finished.
    y = result['class_label'].to_numpy(dtype=int)
    report = {name: measure(y, result[name].to_numpy()) for name in predictions}
    report['mean_abs_online_vs_static_change'] = float(np.mean(
        np.abs(result['online_prototype'] - result['static_prototype'])))
    report['mean_abs_static_vs_source_change'] = float(np.mean(
        np.abs(result['static_prototype'] - result['source'])))
    # For a diagnostic explanation only: target ground-truth used *after* adaptation.
    report['diagnostic_pseudolabel_audit_note'] = ('Pseudo-label quality cannot be inferred from counts alone. '
        'The accepted labels were never compared with LNDb truth during adaptation.')
    report['limitations'] = ('T3A-inspired prototype baseline, not exact T3A; source-trained '
        'class centers from a small balanced source sample; fixed temperature, no target tuning; '
        '42 CTs and 265 GT-selected candidates, not detection evaluation.')
    report['parameters'] = vars(args)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output/'predictions.csv', index=False)
    pd.DataFrame(audit).to_csv(output/'scan_log.csv', index=False)
    (output/'summary.json').write_text(json.dumps(report, indent=2))
    for variant in predictions:
        print(variant, report[variant])
    print('mean_abs_online_vs_static_change:', report['mean_abs_online_vs_static_change'])
    print('Saved:', output.resolve())


if __name__ == '__main__':
    main()
