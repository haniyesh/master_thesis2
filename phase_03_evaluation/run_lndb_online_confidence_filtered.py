#!/usr/bin/env python3
"""Confidence-filtered prequential online entropy adaptation with FROZEN BN statistics for five LUNA16 MGI-CNN checkpoints.

For each target CT scan: predict BEFORE adapting to that scan, then minimize
binary entropy on its unlabeled candidates (BN inference statistics frozen); persist model/optimizer to next CT.

This is a prequential variant, not an exact implementation of the original
Tent's adapt-then-predict / batch-statistics inference protocol.

No labels or scanner identities are used for adaptation; CT grouping is based
on LNDbID/source_mhd only. Candidate centers are GT-selected: classification,
NOT end-to-end detection. Gradient updates only BN gamma/beta; moving means/variances are frozen to isolate small-batch BN instability.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    return {
        'n': int(len(y)), 'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'sensitivity': float(tp / (tp + fn)) if tp + fn else None,
        'specificity': float(tn / (tn + fp)) if tn + fp else None,
        'roc_auc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        'pr_auc': float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
    }


def to_views(x: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    block = np.asarray(x[rows], dtype=np.float32)
    return [np.ascontiguousarray(block[:, v].transpose(0, 2, 3, 1)) for v in range(3)]


def chunks(rows: np.ndarray, batch_size: int) -> list[np.ndarray]:
    out = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
    if len(out) > 1 and len(out[-1]) == 1:
        out[-2] = np.concatenate([out[-2], out[-1]])
        out.pop()
    return out


def recursive_layers(model):
    seen = set()
    stack = list(model.layers)
    while stack:
        layer = stack.pop()
        if id(layer) in seen:
            continue
        seen.add(id(layer))
        yield layer
        if hasattr(layer, 'layers'):
            stack.extend(layer.layers)


def configure_tent(model, tf):
    # Do not call model(..., training=True) with active dropout noise.
    model.trainable = True
    for layer in recursive_layers(model):
        if isinstance(layer, tf.keras.layers.Dropout):
            layer.rate = 0.0
        # Nested containers must stay trainable to expose BN variables.
        if hasattr(layer, 'layers') and layer.layers:
            layer.trainable = True
        else:
            layer.trainable = isinstance(layer, tf.keras.layers.BatchNormalization)
    names = [getattr(v, 'path', v.name) for v in model.trainable_variables]
    if not names or any(not (n.endswith('/gamma') or n.endswith('/beta') or n in ('gamma', 'beta')) for n in names):
        raise RuntimeError(f'TENT should train only BN gamma/beta, got {names}')
    return model.trainable_variables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='data/LNDb/mgi_candidate_level_43')
    ap.add_argument('--weights-root', default='runs/mgi_tf2_scan20_paper_cv')
    ap.add_argument('--out-dir', default='runs/lndb_online_confidence_filtered_43')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--min-prob', type=float, default=0.05, help='Lower probability bound for entropy update')
    ap.add_argument('--max-prob', type=float, default=0.95, help='Upper probability bound for entropy update')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--order', choices=['sorted', 'random'], default='sorted')
    ap.add_argument('--min-adapt-candidates', type=int, default=2,
                    help='Skip online updates for scans with fewer candidates')
    args = ap.parse_args()
    if args.batch_size < 2 or args.min_adapt_candidates < 2:
        ap.error('batch-size and min-adapt-candidates must be >=2')
    if not 0 < args.min_prob < 0.5 < args.max_prob < 1:
        ap.error('Require 0 < min-prob < 0.5 < max-prob < 1')

    root = Path(__file__).resolve().parents[1]
    inp = (root / args.input_dir).resolve()
    out = (root / args.out_dir).resolve()
    ckpt_root = (root / args.weights_root).resolve()
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Refusing to overwrite existing outputs: {out}')
    x = np.load(inp / 'inputs.npy', mmap_mode='r')
    meta = pd.read_csv(inp / 'metadata.csv')
    if x.ndim != 5 or x.shape[1:] != (3, 6, 20, 20) or len(x) != len(meta):
        raise ValueError(f'Bad input shape/metadata: {x.shape}, {len(meta)}')
    if 'class_label' not in meta or 'LNDbID' not in meta:
        raise ValueError('metadata.csv must contain class_label and LNDbID')
    y = meta['class_label'].astype(int).to_numpy()
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError('Labels must be binary (labels used for evaluation ONLY)')
    group_ids = sorted(meta['LNDbID'].unique().tolist())
    if args.order == 'random':
        np.random.default_rng(args.seed).shuffle(group_ids)
    groups = {sid: np.flatnonzero(meta['LNDbID'].to_numpy() == sid).astype(np.int64)
              for sid in group_ids}
    paths = [ckpt_root / f'fold{k}' / 'manifest_subset' / 'final.weights.h5'
             for k in range(5)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing model checkpoints: {missing}')

    # Imported after data validation to keep failures fast.
    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    tf.random.set_seed(args.seed)
    out.mkdir(parents=True, exist_ok=False)
    p_source = np.full((len(x), 5), np.nan, dtype=np.float64)
    p_online = np.full((len(x), 5), np.nan, dtype=np.float64)
    history = []
    parameter_audit = []

    print(f'Inputs={len(x)}; CT scans={len(groups)}; TensorFlow={tf.__version__}', flush=True)
    print('Protocol: predict(training=False) -> adapt(training=False, BN affine gradients) -> next CT; persistent optimizer.', flush=True)
    for k, path in enumerate(paths):
        tf.keras.backend.clear_session()
        model_source = build_mgi_cnn(paper_settings=True)
        model_source.load_weights(str(path))
        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(str(path))
        train_vars = configure_tent(model, tf)
        optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
        initial_affine = [v.numpy().copy() for v in train_vars]
        bn_layers = [l for l in recursive_layers(model) if isinstance(l, tf.keras.layers.BatchNormalization)]
        initial_stats = [(l.moving_mean.numpy().copy(), l.moving_variance.numpy().copy()) for l in bn_layers]
        gradient_norms = []
        print(f'Checkpoint {k}: {len(train_vars)} BN trainable tensors', flush=True)
        for step, sid in enumerate(group_ids, 1):
            rows = groups[sid]
            source_probs = []
            online_probs = []
            for chunk in chunks(rows, args.batch_size):
                batch = to_views(x, chunk)
                src_logits = model_source(batch, training=False)
                cur_logits = model(batch, training=False)
                source_probs.extend(tf.sigmoid(src_logits).numpy().reshape(-1).tolist())
                online_probs.extend(tf.sigmoid(cur_logits).numpy().reshape(-1).tolist())
            p_source[rows, k] = source_probs
            p_online[rows, k] = online_probs

            losses = []
            selected_count = 0
            if len(rows) >= args.min_adapt_candidates:
                for chunk in chunks(rows, args.batch_size):
                    # training=False uses frozen BN moving statistics even for small scans.
                    # BN gamma/beta remain trainable and receive gradients.
                    batch = to_views(x, chunk)
                    with tf.GradientTape() as tape:
                        logits = model(batch, training=False)
                        # Use the same (pre-update) probabilities to select unlabeled
                        # candidates; stop_gradient prevents selection through the mask.
                        raw_prob = tf.sigmoid(logits)
                        mask = tf.stop_gradient(tf.logical_and(
                            raw_prob >= args.min_prob, raw_prob <= args.max_prob
                        ))
                        n_selected = int(tf.reduce_sum(tf.cast(mask, tf.int32)).numpy())
                        selected_count += n_selected
                        if n_selected == 0:
                            continue  # No gradients or optimizer step on this chunk.
                        prob = tf.clip_by_value(raw_prob, 1e-6, 1 - 1e-6)
                        entropy = -(prob * tf.math.log(prob) +
                                    (1 - prob) * tf.math.log(1 - prob))
                        loss = tf.reduce_sum(tf.where(mask, entropy, tf.zeros_like(entropy))) / n_selected
                    grads = tape.gradient(loss, train_vars)
                    pairs = [(g, v) for g, v in zip(grads, train_vars) if g is not None]
                    if not pairs:
                        raise RuntimeError('No BN affine parameter gradients received')
                    gradient_norms.append(float(tf.linalg.global_norm([g for g, _ in pairs]).numpy()))
                    optimizer.apply_gradients(pairs)
                    losses.append(float(loss.numpy()))
            history.append({
                'checkpoint': k, 'scan_step': step, 'LNDbID': sid,
                'candidate_count': len(rows), 'selected_candidates': selected_count,
                'adaptation_steps': len(losses),
                'mean_entropy': float(np.mean(losses)) if losses else None,
            })
            print(f'  [{k}] CT {step}/{len(group_ids)} LNDbID={sid}: '
                  f'n={len(rows)} selected={selected_count} updates={len(losses)}', flush=True)
        affine_deltas = [v.numpy() - v0 for v, v0 in zip(train_vars, initial_affine)]
        stat_deltas = [np.max(np.abs(l.moving_mean.numpy() - m0)) for l, (m0, v0) in zip(bn_layers, initial_stats)]
        stat_deltas += [np.max(np.abs(l.moving_variance.numpy() - v0)) for l, (m0, v0) in zip(bn_layers, initial_stats)]
        for v, d in zip(train_vars, affine_deltas):
            parameter_audit.append({'checkpoint': k, 'variable': getattr(v, 'path', v.name),
                                    'max_abs_delta': float(np.max(np.abs(d))),
                                    'mean_abs_delta': float(np.mean(np.abs(d))),
                                    'l2_delta': float(np.linalg.norm(d))})
        print(f'  AUDIT checkpoint={k}: max |gamma/beta delta|={max(np.max(np.abs(d)) for d in affine_deltas):.9g}; '
              f'BN moving-stats max delta={max(stat_deltas, default=0):.9g}; '
              f'mean gradient norm={np.mean(gradient_norms) if gradient_norms else float("nan"):.9g}', flush=True)
        del model, model_source, optimizer
        tf.keras.backend.clear_session()
        gc.collect()

    if np.isnan(p_source).any() or np.isnan(p_online).any():
        raise RuntimeError('Some candidates missing predictions')
    src = p_source.mean(axis=1)
    online = p_online.mean(axis=1)
    result = meta.copy()
    result['scan_step'] = result['LNDbID'].map({sid: i + 1 for i, sid in enumerate(group_ids)})
    for k in range(5):
        result[f'source_fold{k}'] = p_source[:, k]
        result[f'online_fold{k}'] = p_online[:, k]
    result['source_only'] = src
    result['online_confidence_filtered'] = online
    result.to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(history).to_csv(out / 'adaptation_log.csv', index=False)
    pd.DataFrame(parameter_audit).to_csv(out / 'parameter_audit.csv', index=False)
    report = {
        'protocol': 'prequential_predict_then_adapt (BN moving statistics frozen throughout)',
        'note': 'Confidence-filtered frozen-BN online entropy minimization, NOT original Tent; BN gamma/beta only',
        'labels_used_for_adaptation': False,
        'candidate_selection': 'LNDb GT-selected findings (NOT full detection)',
        'source_only': metrics(y, src), 'online_confidence_filtered': metrics(y, online),
        'scans': len(groups), 'candidates': len(x),
        'mean_absolute_prediction_shift': float(np.mean(np.abs(online-src))),
        'scan_order': group_ids, 'batch_size': args.batch_size,
        'learning_rate': args.lr, 'min_adapt_candidates': args.min_adapt_candidates,
        'min_prob': args.min_prob, 'max_prob': args.max_prob,
        'total_selected_candidates_across_folds_scans': int(sum(h['selected_candidates'] for h in history)),
        'total_adaptation_steps': int(sum(h['adaptation_steps'] for h in history)),
        'max_abs_gamma_beta_change': float(max(r['max_abs_delta'] for r in parameter_audit)),
    }
    (out / 'summary.json').write_text(json.dumps(report, indent=2, default=int))
    print('\nSource-only:', report['source_only'])
    print('Online confidence filtered:', report['online_confidence_filtered'])
    print('Selected across all folds:', report['total_selected_candidates_across_folds_scans'])
    print('Optimizer updates:', report['total_adaptation_steps'])
    print('Saved:', out.resolve())

if __name__ == '__main__':
    main()
