#!/usr/bin/env python3
"""Diagnostic: test experiment-22 static prototypes on held-out LUNA16 fold 0.

Uses the SAME source class sampling, Zoom-in GAP features, cosine scoring and
weights as experiment 22. All fold-0 validation positives and a reproducible
random sample of validation negatives are evaluated. No target data used.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
import tensorflow as tf
from phase_02_source_model.model_tf2 import build_mgi_cnn
from phase_03_evaluation.experiment22_online_prototype import STREAM, make_views, batches, gap, unit, scores

FOLD = 0
PER_CLASS = 200
NEG_VALIDATION = 500
BATCH_SIZE = 16
TEMP = 0.10
SEED = 2026

manifest = pd.read_csv(f'data/mgi_scan_subset_20pct_cv/fold{FOLD}.csv')
train = manifest.loc[manifest['split'].eq('train')]
val = manifest.loc[manifest['split'].eq('val') | manifest['split'].eq('validation')]
if len(val) == 0:
    raise ValueError(f'No val/validation rows; split values: {manifest.split.unique().tolist()}')
if set(train.seriesuid).intersection(val.seriesuid):
    raise ValueError('Train/validation scan leakage')

rng = np.random.default_rng(SEED + FOLD)
source_rows = []
for cls in (0, 1):
    pool = train.loc[train['class'].eq(cls), 'row'].to_numpy(dtype=np.int64)
    source_rows.append(rng.choice(pool, PER_CLASS, replace=False))

pos_val = val.loc[val['class'].eq(1), 'row'].to_numpy(dtype=np.int64)
neg_pool = val.loc[val['class'].eq(0), 'row'].to_numpy(dtype=np.int64)
neg_val = np.random.default_rng(SEED + 700 + FOLD).choice(
    neg_pool, size=min(NEG_VALIDATION, len(neg_pool)), replace=False)
val_rows = np.r_[pos_val, neg_val]
y = np.r_[np.ones(len(pos_val), dtype=np.int64), np.zeros(len(neg_val), dtype=np.int64)]

x = np.load('data/mgi_inputs_v2_safe/inputs.npy', mmap_mode='r')
tf.keras.backend.clear_session()
model = build_mgi_cnn(paper_settings=True)
model.load_weights(f'runs/mgi_tf2_scan20_paper_cv/fold{FOLD}/manifest_subset/final.weights.h5')
extractor = tf.keras.Model(model.inputs, [model.get_layer(STREAM).output, model.output])

centers = []
for rows in source_rows:
    vectors = []
    for chunk in batches(rows, BATCH_SIZE):
        feature, _ = extractor(make_views(x, chunk), training=False)
        vectors.append(gap(feature))
    centers.append(unit(np.concatenate(vectors, axis=0)).sum(axis=0).astype(np.float64))
prototypes = np.stack(centers) / PER_CLASS

features = []
source_pred = []
for chunk in batches(val_rows, BATCH_SIZE):
    feature, logits = extractor(make_views(x, chunk), training=False)
    features.append(gap(feature))
    source_pred.append(tf.sigmoid(logits).numpy().reshape(-1))
features = np.concatenate(features)
source_pred = np.concatenate(source_pred)
proto_pred = scores(features, prototypes, TEMP)

out = Path('runs/luna_experiment25_source_prototype_validation')
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({'row':val_rows, 'class':y, 'source':source_pred,
              'prototype':proto_pred}).to_csv(out/'predictions.csv', index=False)
print(f'Fold {FOLD} held-out validation: {len(pos_val)} positives, {len(neg_val)} sampled negatives')
for name, p in [('Source CNN', source_pred), ('Static prototype', proto_pred)]:
    print(f'{name}: AUC={roc_auc_score(y,p):.4f}, AP={average_precision_score(y,p):.4f}, '
          f'mean_positive={p[y==1].mean():.4f}, mean_negative={p[y==0].mean():.4f}')
print(f'Prototype inverted diagnostic AUC: {roc_auc_score(y, 1-proto_pred):.4f}')
print(f'Saved: {out}/predictions.csv')
print('NOTE: Negative validation candidates were randomly subsampled; AP/precision do NOT reflect original source prevalence.')
