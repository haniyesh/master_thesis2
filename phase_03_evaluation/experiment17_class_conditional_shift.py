#!/usr/bin/env python3
"""Diagnostic ONLY: class-conditional feature MMD for LUNA16 versus LNDb.
LNDb labels are used solely for post-hoc diagnosis, NEVER for adaptation.
Run from ~/master_thesis2; relies on existing fold-0 source weights.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from phase_02_source_model.model_tf2 import build_mgi_cnn

SEED = 2026
rng = np.random.default_rng(SEED)
ROOT = Path.cwd()
source_dir = ROOT / 'data/mgi_inputs_v2_safe'
target_dir = ROOT / 'data/LNDb/mgi_candidate_level_43'
manifest_file = ROOT / 'data/mgi_scan_subset_20pct_cv/fold0.csv'
weights = ROOT / 'runs/mgi_tf2_scan20_paper_cv/fold0/manifest_subset/final.weights.h5'
outdir = ROOT / 'runs/lndb_class_conditional_shift_experiment17'
outdir.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(manifest_file)
tr = manifest.loc[manifest['split'].eq('train')]
source_pos = tr.loc[tr['class'].eq(1), 'row'].to_numpy(dtype=int)
source_neg = tr.loc[tr['class'].eq(0), 'row'].to_numpy(dtype=int)
if len(source_pos) < 140 or len(source_neg) < 140:
    raise RuntimeError('Insufficient source rows to sample two disjoint groups of 70 per class')
source_neg = rng.choice(source_neg, size=200, replace=False)
source_rows = np.concatenate([source_pos, source_neg])
source_y = np.concatenate([np.ones(len(source_pos), dtype=int), np.zeros(len(source_neg), dtype=int)])
meta_target = pd.read_csv(target_dir / 'metadata.csv')
target_y = meta_target['class_label'].to_numpy(dtype=int)
source_x = np.load(source_dir / 'inputs.npy', mmap_mode='r')
target_x = np.load(target_dir / 'inputs.npy', mmap_mode='r')

model = build_mgi_cnn(paper_settings=True)
model.load_weights(str(weights))
layer_names = ['zoom_in_b4c2_relu', 'zoom_out_b4c2_relu', 'elementwise_stream_fusion']
extractor = tf.keras.Model(model.inputs, [model.get_layer(n).output for n in layer_names])

def extract(x, rows, batch_size=16):
    outputs = [[] for _ in layer_names]
    for start in range(0, len(rows), batch_size):
        block = np.asarray(x[rows[start:start + batch_size]], dtype=np.float32)
        views = [np.ascontiguousarray(block[:, i].transpose(0, 2, 3, 1)) for i in range(3)]
        features = extractor(views, training=False)
        for i, f in enumerate(features):
            outputs[i].append(tf.reduce_mean(f, axis=(1, 2)).numpy())
    return {name: np.concatenate(outputs[i]).astype(np.float64)
            for i, name in enumerate(layer_names)}

print(f'Source train positives={len(source_pos)}, sampled negatives={len(source_neg)}; '
      f'LNDb positives={int(sum(target_y==1))}, negatives={int(sum(target_y==0))}', flush=True)
print('Extracting source features...', flush=True)
fs = extract(source_x, source_rows)
print('Extracting LNDb features...', flush=True)
ft = extract(target_x, np.arange(len(target_y)))

# Gaussian-kernel MMD^2 (biased, nonnegative). Bandwidth fitted on SOURCE only.
def d2(a, b):
    aa = np.sum(a*a, axis=1, keepdims=True)
    bb = np.sum(b*b, axis=1, keepdims=True).T
    return np.maximum(aa + bb - 2*a@b.T, 0)

def mmd(a, b, bandwidth):
    kaa = np.exp(-d2(a, a) / (2*bandwidth))
    kbb = np.exp(-d2(b, b) / (2*bandwidth))
    kab = np.exp(-d2(a, b) / (2*bandwidth))
    return max(float(kaa.mean() + kbb.mean() - 2*kab.mean()), 0.0)

records = []
N = 70
REPEATS = 40
for name in layer_names:
    # z-score each feature channel using source samples only; fixed per layer.
    mu = fs[name].mean(axis=0)
    std = np.maximum(fs[name].std(axis=0), 1e-5)
    s = np.clip((fs[name] - mu) / std, -15, 15)
    t = np.clip((ft[name] - mu) / std, -15, 15)
    for cls, label in [(1, 'nodule'), (0, 'non_nodule')]:
        src = s[source_y == cls]
        tgt = t[target_y == cls]
        if min(len(src)//2, len(tgt)) < N:
            raise RuntimeError(f'Insufficient samples for {name} / {label}')
        # Source-only bandwidth; estimate using fixed reproducible random sample.
        band_points = src[rng.choice(len(src), size=min(180, len(src)), replace=False)]
        sq = d2(band_points, band_points)
        upper = sq[np.triu_indices(len(band_points), 1)]
        bandwidth = max(float(np.median(upper)), 1e-6)
        null_scores, target_scores = [], []
        for _ in range(REPEATS):
            source_perm = rng.choice(len(src), size=2*N, replace=False)
            A, B = src[source_perm[:N]], src[source_perm[N:]]
            T = tgt[rng.choice(len(tgt), size=N, replace=False)]
            null_scores.append(mmd(A, B, bandwidth))
            target_scores.append(mmd(A, T, bandwidth))
        null_p95 = float(np.quantile(null_scores, .95))
        target_mean = float(np.mean(target_scores))
        ratio = target_mean / max(null_p95, 1e-12)
        records.append(dict(layer=name, klass=label, n_per_group=N,
                            source_source_p95=null_p95,
                            source_target_mean=target_mean,
                            ratio_to_source_p95=ratio))
        print(f'{name:28s} {label:10s} | S-T MMD²={target_mean:.5f} '
              f'| S-S p95={null_p95:.5f} | ratio={ratio:.2f}x', flush=True)

pd.DataFrame(records).to_csv(outdir / 'class_conditional_mmd.csv', index=False)
print('Saved:', outdir / 'class_conditional_mmd.csv')
print('CAUTION: diagnostic uses LNDb labels, so not an unlabeled scanner-shift detector.')
print('Differences can include candidate selection, annotation, preprocessing and population shift.')
