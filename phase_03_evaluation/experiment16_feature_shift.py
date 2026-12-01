#!/usr/bin/env python3
"""Exploratory source vs target feature-shift diagnostic; fold 0, no adaptation."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.spatial.distance import cdist

sys.path.insert(0, 'phase_02_source_model')
from model_tf2 import build_mgi_cnn

SEED = 42
rng = np.random.default_rng(SEED)
ROOT = Path('data')
source_dir = ROOT / 'mgi_inputs_v2_safe'
target_dir = ROOT / 'LNDb/mgi_candidate_level_43'
manifest = pd.read_csv(ROOT / 'mgi_scan_subset_20pct_cv/fold0.csv')
train_rows = manifest.loc[manifest['split'].eq('train'), 'row'].to_numpy(dtype=np.int64)
if len(train_rows) < 1200:
    raise ValueError('Insufficient train-only source candidate rows')
source_rows = rng.choice(train_rows, 1200, replace=False)

source_x = np.load(source_dir / 'inputs.npy', mmap_mode='r')
target_x = np.load(target_dir / 'inputs.npy', mmap_mode='r')
if tuple(source_x.shape[1:]) != (3, 6, 20, 20) or tuple(target_x.shape[1:]) != (3, 6, 20, 20):
    raise ValueError('Unexpected input shapes')

model = build_mgi_cnn(paper_settings=True)
model.load_weights('runs/mgi_tf2_scan20_paper_cv/fold0/manifest_subset/final.weights.h5')
names = ['zoom_in_b4c2_relu', 'zoom_out_b4c2_relu', 'elementwise_stream_fusion']
extractor = tf.keras.Model(model.inputs, [model.get_layer(n).output for n in names])

def extract(x, ids, batch_size=16):
    outputs = [[] for _ in names]
    for i in range(0, len(ids), batch_size):
        block = np.asarray(x[ids[i:i+batch_size]], dtype=np.float32)
        views = [np.ascontiguousarray(block[:, j].transpose(0, 2, 3, 1)) for j in range(3)]
        features = extractor(views, training=False)
        for bucket, feat in zip(outputs, features):
            bucket.append(np.mean(feat.numpy(), axis=(1, 2)))  # spatial global average pooling
    return [np.concatenate(a, axis=0).astype(np.float64) for a in outputs]

print(f'Source training candidates sampled: {len(source_rows)}; target candidates: {len(target_x)}', flush=True)
s_features = extract(source_x, source_rows)
t_features = extract(target_x, np.arange(len(target_x)))

def mmd2(a, b, bandwidth_sq):
    # Biased MMD^2: consistent under equal-size source-source and source-target comparisons.
    d_aa = cdist(a, a, 'sqeuclidean')
    d_bb = cdist(b, b, 'sqeuclidean')
    d_ab = cdist(a, b, 'sqeuclidean')
    return float(np.exp(-d_aa / (2 * bandwidth_sq)).mean() +
                 np.exp(-d_bb / (2 * bandwidth_sq)).mean() -
                 2 * np.exp(-d_ab / (2 * bandwidth_sq)).mean())

out = Path('runs/lndb_feature_shift_experiment16')
out.mkdir(parents=True, exist_ok=True)
results = []
n = len(target_x)
for name, src, tgt in zip(names, s_features, t_features):
    mu, sd = src.mean(axis=0), src.std(axis=0)
    sd = np.maximum(sd, 1e-5)
    s = (src - mu) / sd
    t = (tgt - mu) / sd
    # Kernel bandwidth chosen from source only, not labels or performance.
    landmark = s[rng.choice(len(s), min(300, len(s)), replace=False)]
    d = cdist(landmark, landmark, 'sqeuclidean')
    positive = d[np.triu_indices(len(d), 1)]
    bw = max(float(np.median(positive[positive > 0])), 1e-6)
    observed = mmd2(s[rng.choice(len(s), n, replace=False)], t, bw)
    null = []
    for _ in range(100):
        perm = rng.choice(len(s), 2*n, replace=False)
        null.append(mmd2(s[perm[:n]], s[perm[n:]], bw))
    p95 = float(np.percentile(null, 95))
    ratio = observed / max(p95, 1e-12)
    results.append({'stream': name, 'source_target_mmd2': observed,
                    'source_source_mmd2_median': float(np.median(null)),
                    'source_source_mmd2_p95': p95, 'ratio_to_null_p95': ratio})
    print(f'{name}: target MMD²={observed:.5f}; source-source p95={p95:.5f}; ratio={ratio:.2f}', flush=True)

pd.DataFrame(results).to_csv(out / 'shift_scores.csv', index=False)
print('Saved:', out / 'shift_scores.csv')
print('CAUTION: candidate-selection/class-balance differences confound scanner-specific interpretation.')
