#!/usr/bin/env python3
"""Diagnostic only: supervised LNDb frozen-feature linear probes with scan-grouped OOF evaluation.

Target labels are used to TRAIN the linear probe (not online TTA). No CNN weights change.
Only fold0 source CNN used for feature extraction; also prints source fold0 and ensemble baselines.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel()
    return {
        'ROC_AUC': round(float(roc_auc_score(y, p)), 5),
        'PR_AUC': round(float(average_precision_score(y, p)), 5),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
        'Sensitivity': round(float(tp/(tp+fn)), 4),
        'Specificity': round(float(tn/(tn+fp)), 4),
    }


def main():
    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    root = Path('data/LNDb/mgi_candidate_level_43')
    out = Path('runs/lndb_experiment20_frozen_probe')
    out.mkdir(parents=True, exist_ok=True)
    x = np.load(root/'inputs.npy', mmap_mode='r')
    meta = pd.read_csv(root/'metadata.csv')
    assert tuple(x.shape[1:]) == (3, 6, 20, 20)
    y = meta['class_label'].to_numpy(dtype=np.int32)
    groups = meta['LNDbID'].to_numpy()
    assert len(np.unique(groups)) >= 5 and len(y) == len(x)

    model = build_mgi_cnn(paper_settings=True)
    model.load_weights('runs/mgi_tf2_scan20_paper_cv/fold0/manifest_subset/final.weights.h5')
    names = ['zoom_in_b4c2_relu', 'zoom_out_b4c2_relu', 'elementwise_stream_fusion']
    extractor = tf.keras.Model(model.inputs, [model.get_layer(n).output for n in names] + [model.output])

    features = {n: [] for n in names}
    fold0_probs = []
    for start in range(0, len(x), 16):
        block = np.asarray(x[start:start+16], dtype=np.float32)
        views = [np.ascontiguousarray(block[:, j].transpose(0,2,3,1)) for j in range(3)]
        outputs = extractor(views, training=False)
        for name, arr in zip(names, outputs[:3]):
            # Global-average-pool spatial maps: (N,10,10,256) -> (N,256).
            features[name].append(tf.reduce_mean(arr, axis=(1,2)).numpy())
        fold0_probs.append(tf.sigmoid(outputs[3]).numpy().reshape(-1))
    features = {k: np.concatenate(v, axis=0) for k, v in features.items()}
    fold0_probs = np.concatenate(fold0_probs)

    # Deterministic grouped folds: no CT appears in train and validation together.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(np.zeros(len(y)), y, groups))
    for i, (tr, te) in enumerate(splits):
        assert not set(groups[tr]) & set(groups[te])
        print(f'CV {i}: train={len(tr)} ({sum(y[tr])} nodules), '
              f'test={len(te)} ({sum(y[te])} nodules), test CTs={len(set(groups[te]))}')

    feature_sets = {
        'Zoom-in GAP': features[names[0]],
        'Zoom-out GAP': features[names[1]],
        'Fusion GAP': features[names[2]],
        'ZI+ZO GAP': np.concatenate([features[names[0]], features[names[1]]], axis=1),
    }

    print('\nBASELINES (same 265 target candidates)')
    print('Source fold0:', metrics(y, fold0_probs))
    src_ensemble_path = Path('runs/lndb_source_only_43/predictions.csv')
    if src_ensemble_path.is_file():
        src = pd.read_csv(src_ensemble_path)
        if 'p_ensemble' in src and len(src) == len(meta):
            if 'row_index' in src and 'row_index' in meta:
                src = src.set_index('row_index').loc[meta['row_index']].reset_index()
            print('Source ensemble:', metrics(y, src['p_ensemble'].to_numpy()))
        else:
            print('Source ensemble: missing p_ensemble or mismatched length')
    else:
        print('Source ensemble: predictions.csv not found')

    results = {}
    prediction_df = meta[['row_index', 'LNDbID', 'class_label']].copy()
    prediction_df['source_fold0'] = fold0_probs
    for name, data in feature_sets.items():
        pred = np.full(len(y), np.nan)
        for train, test in splits:
            # Fit normalization on training CTs only (prevents leakage).
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=2000, class_weight='balanced', solver='liblinear', random_state=42)
            )
            clf.fit(data[train], y[train])
            pred[test] = clf.predict_proba(data[test])[:, 1]
        if not np.isfinite(pred).all():
            raise RuntimeError(f'Missing out-of-fold predictions for {name}')
        result = metrics(y, pred)
        results[name] = result
        prediction_df[name] = pred
        print(f'{name}: {result}')

    prediction_df.to_csv(out/'oof_predictions.csv', index=False)
    (out/'summary.json').write_text(json.dumps({
        'protocol': 'Supervised frozen-feature linear probe; LNDb labels used in probe training',
        'cnn_checkpoint': 'source fold0; CNN weights unchanged',
        'cv': '5-fold StratifiedGroupKFold by LNDbID; full OOF predictions',
        'probe': 'StandardScaler + LogisticRegression(C=0.1, class_weight=balanced)',
        'source_fold0': metrics(y, fold0_probs), 'probes': results,
        'n': len(y), 'scans': len(np.unique(groups))
    }, indent=2))
    print('\nSaved:', out.resolve())
    print('IMPORTANT: Probe uses LNDb labels for training; diagnostic only, NOT online TTA.')


if __name__ == '__main__':
    main()
