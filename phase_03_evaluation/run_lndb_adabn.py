#!/usr/bin/env python3
"""Unsupervised transductive AdaBN on LNDb findings, five source MGI-CNN checkpoints.

Uses all target X without labels for moving-stat updates; labels only for offline evaluation.
No model weights saved, no source files modified. Inference always uses training=False.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, balanced_accuracy_score, f1_score


def score(y, p, name):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(method=name, n=len(y), tp=tp, fp=fp, tn=tn, fn=fn,
                sensitivity=tp/(tp+fn) if tp+fn else np.nan,
                specificity=tn/(tn+fp) if tn+fp else np.nan,
                balanced_accuracy=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p))


def iter_batches(x, indices, batch_size):
    for start in range(0, len(indices), batch_size):
        ix = indices[start:start+batch_size]
        batch = np.asarray(x[ix], dtype=np.float32)
        yield ix, [np.ascontiguousarray(np.transpose(batch[:,v], (0,2,3,1))) for v in range(3)]


def predict(model, x, batch_size, tf):
    result = np.empty(len(x), dtype=np.float64)
    for ix, inp in iter_batches(x, np.arange(len(x)), batch_size):
        logits = np.asarray(model(inp, training=False)).ravel()
        result[ix] = tf.math.sigmoid(logits).numpy()
    if not np.isfinite(result).all():
        raise RuntimeError('Nonfinite predictions')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--input-dir', default='data/LNDb/mgi_candidate_level_43')
    parser.add_argument('--weights-root', default='runs/mgi_tf2_scan20_paper_cv')
    parser.add_argument('--out-dir', default='runs/lndb_adabn_43')
    a = parser.parse_args()
    if a.batch_size < 2:
        raise ValueError('Batch size must be >=2 for BatchNorm adaptation')
    base = Path(__file__).resolve().parents[1]
    input_dir = base/a.input_dir
    out_dir = base/a.out_dir
    weights_root = base/a.weights_root
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'Output directory already contains files: {out_dir}')
    x = np.load(input_dir/'inputs.npy', mmap_mode='r')
    meta = pd.read_csv(input_dir/'metadata.csv')
    if x.shape != (len(meta),3,6,20,20): raise ValueError('Shape / metadata mismatch')
    if not np.isfinite(x).all(): raise ValueError('Nonfinite inputs')
    if 'class_label' not in meta.columns: raise ValueError('class_label missing')
    # IMPORTANT: y is not accessed by any update step, only after predictions for metrics.
    paths = [weights_root/f'fold{k}'/'manifest_subset'/'final.weights.h5' for k in range(5)]
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError('Missing source checkpoints: ' + str([str(p) for p in paths if not p.is_file()]))
    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn
    print('TF:', tf.__version__, '| samples:',len(x))
    print('Mode: transductive unsupervised AdaBN; all target X for BN statistics; no labels during adaptation')
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(x))
    source_probs, adapted_probs = [], []
    for k, path in enumerate(paths):
        tf.keras.backend.clear_session()
        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(str(path))
        source_probs.append(predict(model, x, a.batch_size, tf))
        # Only BN moving_mean and moving_variance should change. No gradients/optimizer.
        bn_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.BatchNormalization)]
        if not bn_layers: raise RuntimeError('No BN layers found')
        # Dropout disabled during the statistics pass; otherwise BN after dropout
        # receives random masks and its statistics are noisier.
        dropout_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dropout)]
        original_rates = [layer.rate for layer in dropout_layers]
        for layer in dropout_layers: layer.rate = 0.0
        frozen_weights = [(layer.name, np.array(w.numpy(), copy=True))
                          for layer in model.layers for w in layer.trainable_weights]
        before_stats = [(layer.name, layer.moving_mean.numpy().copy(), layer.moving_variance.numpy().copy())
                        for layer in bn_layers]
        for _, inputs in iter_batches(x, order, a.batch_size):
            _ = model(inputs, training=True)  # updates BN moving stats; no gradient step
        for layer, rate in zip(dropout_layers, original_rates): layer.rate = rate
        after_weights = [(layer.name, np.array(w.numpy(), copy=True))
                         for layer in model.layers for w in layer.trainable_weights]
        if len(after_weights) != len(frozen_weights) or any(
            n1 != n2 or not np.array_equal(v1,v2)
            for (n1,v1),(n2,v2) in zip(frozen_weights,after_weights)
        ):
            raise RuntimeError(f'Fold {k}: trainable weights changed unexpectedly')
        changed_bn = sum(not (np.array_equal(m, layer.moving_mean.numpy()) and
                              np.array_equal(v, layer.moving_variance.numpy()))
                         for (name,m,v), layer in zip(before_stats,bn_layers))
        adapted_probs.append(predict(model, x, a.batch_size, tf))
        print(f'Fold {k}: {changed_bn}/{len(bn_layers)} BN statistics updated', flush=True)
        del model
    source_probs = np.stack(source_probs, axis=1)
    adapted_probs = np.stack(adapted_probs, axis=1)
    src, ada = source_probs.mean(axis=1), adapted_probs.mean(axis=1)
    y = pd.to_numeric(meta['class_label'], errors='raise').astype(int).to_numpy()
    if set(np.unique(y)) != {0, 1}: raise ValueError('Need binary 0/1 labels')
    results = [score(y,src,'source_only'), score(y,ada,'adabn')]
    out_dir.mkdir(parents=True,exist_ok=True)
    pred = meta.copy()
    for k in range(5):
        pred[f'source_fold{k}'] = source_probs[:,k]
        pred[f'adabn_fold{k}'] = adapted_probs[:,k]
    pred['source_ensemble'] = src
    pred['adabn_ensemble'] = ada
    pred.to_csv(out_dir/'predictions.csv',index=False)
    pd.DataFrame(results).to_csv(out_dir/'metrics.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print('Saved:',out_dir/'predictions.csv',out_dir/'metrics.csv')
    print('CAUTION: Transductive AdaBN uses evaluation X without labels. No detection/FP-per-scan claim.')

if __name__ == '__main__': main()
