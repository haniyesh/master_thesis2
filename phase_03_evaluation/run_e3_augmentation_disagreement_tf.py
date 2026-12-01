"""Measure deterministic four-rotation disagreement on frozen MGI-CNN folds.

E3 attaches augmentation disagreement to the E2 MC+TTA scores. No labels are
read until all predictions are complete, and no weights are updated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from phase_02_source_model.model_tf2 import build_mgi_cnn
from phase_02_source_model.train_mgi_tf2 import enable_gpu_growth


def main():
    dataset_dir = Path('data/mgi_inputs_v2_safe')
    fold_dir = Path('data/mgi_scan_subset_20pct_cv')
    model_dir = Path('runs/mgi_tf2_scan20_paper_cv')
    e2_path = model_dir / 'E2_rotation_tta/oof_mc_predictions.csv'
    out_dir = model_dir / 'E3_augmentation_disagreement'
    out_dir.mkdir(parents=True, exist_ok=True)

    enable_gpu_growth()
    metadata_path = dataset_dir / 'metadata.csv'
    coords = pd.read_csv(metadata_path, usecols=['seriesuid', 'coordX', 'coordY', 'coordZ'])
    inputs = np.load(dataset_dir / 'inputs.npy', mmap_mode='r')
    e2 = pd.read_csv(e2_path)
    e2 = e2[['dataset_row', 'mc_mean_probability', 'score']].rename(
        columns={'mc_mean_probability': 'e2_mc_tta_mean_probability', 'score': 'score'}
    )
    if e2.dataset_row.duplicated().any():
        raise ValueError('E2 predictions contain duplicate candidate rows')

    parts = []
    for fold in range(5):
        manifest = pd.read_csv(fold_dir / f'fold{fold}.csv')
        rows = manifest.loc[manifest.split == 'validation', 'row'].to_numpy(dtype=np.int64)
        weights = model_dir / f'fold{fold}/manifest_subset/final.weights.h5'
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(weights)
        model.trainable = False

        rotation_scores = np.zeros((4, len(rows)), dtype=np.float64)
        for rotation in range(4):
            def generate(val_rows=rows, k=rotation):
                for row in val_rows:
                    arr = np.asarray(inputs[int(row)], dtype=np.float32)
                    views = []
                    for i in range(3):
                        view = arr[i].transpose(1, 2, 0)
                        views.append(np.ascontiguousarray(np.rot90(view, k=k, axes=(0, 1))))
                    yield tuple(views)

            ds = tf.data.Dataset.from_generator(
                generate,
                output_signature=(tf.TensorSpec((20, 20, 6), tf.float32),) * 3,
            ).batch(128).prefetch(1)
            offset = 0
            for batch in ds:
                probs = tf.sigmoid(model(batch, training=False)).numpy().reshape(-1)
                rotation_scores[rotation, offset:offset + len(probs)] = probs
                offset += len(probs)
            if offset != len(rows):
                raise RuntimeError(f'fold {fold}: rotation {rotation} scored {offset}/{len(rows)} rows')
            print(f'fold {fold + 1}/5 deterministic rotation {rotation + 1}/4 complete', flush=True)

        part = coords.iloc[rows].reset_index(drop=True)
        part.insert(0, 'dataset_row', rows)
        part.insert(1, 'fold', fold)
        for rotation in range(4):
            part[f'rotation_{rotation * 90}_probability'] = rotation_scores[rotation]
        part['augmentation_mean_probability'] = rotation_scores.mean(axis=0)
        part['augmentation_disagreement_variance'] = rotation_scores.var(axis=0)
        del model
        tf.keras.backend.clear_session()
        parts.append(part)
        print(f'fold {fold + 1}/5 saved disagreement for {len(rows)} candidates', flush=True)

    result = pd.concat(parts, ignore_index=True)
    expected = pd.read_csv('data/mgi_scan_subset_20pct_manifest.csv')['row'].to_numpy(dtype=np.int64)
    if result.dataset_row.duplicated().any() or set(result.dataset_row) != set(expected):
        raise ValueError('E3 rotation outputs do not cover each selected candidate exactly once')
    result = result.merge(e2, on='dataset_row', how='left', validate='one_to_one')
    if result.score.isna().any():
        raise ValueError('E3 could not join all E2 MC+TTA scores')
    # E3 adds disagreement as an uncertainty signal; its score remains E2's.
    labels = pd.read_csv(metadata_path, usecols=['class'])['class']
    result['label_for_evaluation_only'] = labels.iloc[result.dataset_row.to_numpy()].to_numpy()
    result.to_csv(out_dir / 'oof_e3_predictions.csv', index=False)
    summary = {
        'method': 'E3 E2 MC+TTA scores with deterministic four-rotation disagreement',
        'folds': 5,
        'candidate_rows': int(len(result)),
        'scans': int(result.seriesuid.nunique()),
        'disagreement': 'variance across the four deterministic rotation probabilities',
        'scored_probability': 'E2 MC+TTA mean probability; unchanged in E3',
        'weights_updated': False,
        'all_model_layers_frozen': True,
        'dropout_mode_for_disagreement': 'disabled; deterministic inference',
        'batch_normalization_mode': 'inference; moving statistics unchanged',
        'prediction_inputs_used_labels': False,
        'mean_augmentation_disagreement_variance': float(result.augmentation_disagreement_variance.mean()),
        'median_augmentation_disagreement_variance': float(result.augmentation_disagreement_variance.median()),
        'max_augmentation_disagreement_variance': float(result.augmentation_disagreement_variance.max()),
        'output': str(out_dir / 'oof_e3_predictions.csv'),
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
