"""Frozen-weight MC Dropout with optional rotation TTA for MGI-CNN CV folds.

Only Dropout layers are stochastic. BatchNormalization remains in inference
mode and no optimizer or training step is created. The prediction stage reads
coordinates only; labels are loaded separately after all folds are scored.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from phase_02_source_model.model_tf2 import build_mgi_cnn
from phase_02_source_model.train_mgi_tf2 import enable_gpu_growth


class AlwaysOnDropout(tf.keras.layers.Dropout):
    """Dropout that stays stochastic even when its parent model is in eval mode."""
    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


def build_mc_model(weights: Path) -> tf.keras.Model:
    base = build_mgi_cnn(paper_settings=True)

    def clone_layer(layer):
        config = layer.get_config()
        if isinstance(layer, tf.keras.layers.Dropout):
            return AlwaysOnDropout.from_config(config)
        return layer.__class__.from_config(config)

    model = tf.keras.models.clone_model(base, clone_function=clone_layer)
    model.load_weights(weights)
    # Freeze the entire network. Dropout has no trainable parameters.
    model.trainable = False
    for layer in model.layers:
        layer.trainable = False
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--passes', type=int, default=20,
                        help='MC samples per transformation (20 for E1; E2 uses 5 x 4 rotations)')
    parser.add_argument('--rotations', type=int, choices=(1, 4), default=1,
                        help='Use 1 (identity only) or four 90-degree in-plane rotations')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--dataset-dir', type=Path, default=Path('data/mgi_inputs_v2_safe'))
    parser.add_argument('--fold-dir', type=Path, default=Path('data/mgi_scan_subset_20pct_cv'))
    parser.add_argument('--model-dir', type=Path, default=Path('runs/mgi_tf2_scan20_paper_cv'))
    parser.add_argument('--checkpoint-set', choices=('baseline', 'e6-adapted', 'e7-adapted'), default='baseline',
                        help='Use original weights or the E6/E7 fold-adapted checkpoint')
    parser.add_argument('--out-dir', type=Path, default=Path('runs/mgi_tf2_scan20_paper_cv/E1_mc_dropout'))
    args = parser.parse_args()
    if args.passes < 2:
        parser.error('--passes must be at least 2 to estimate variance')

    enable_gpu_growth()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.dataset_dir / 'metadata.csv'
    # Labels are excluded from all inference-time data structures.
    coords = pd.read_csv(metadata_path, usecols=['seriesuid', 'coordX', 'coordY', 'coordZ'])
    inputs = np.load(args.dataset_dir / 'inputs.npy', mmap_mode='r')
    parts = []

    for fold in range(5):
        manifest = pd.read_csv(args.fold_dir / f'fold{fold}.csv')
        rows = manifest.loc[manifest.split == 'validation', 'row'].to_numpy(dtype=np.int64)
        if args.checkpoint_set == 'baseline':
            weights = args.model_dir / f'fold{fold}/manifest_subset/final.weights.h5'
        elif args.checkpoint_set == 'e6-adapted':
            weights = args.model_dir / f'E6_classifier_adaptation/fold{fold}/adapted.weights.h5'
        else:
            weights = args.model_dir / f'E7_consistency_regularization/fold{fold}/adapted.weights.h5'
        if not weights.is_file():
            raise FileNotFoundError(weights)
        tf.keras.utils.set_random_seed(args.seed + fold)
        model = build_mc_model(weights)

        def generate(val_rows=rows, rotation=0):
            for row in val_rows:
                arr = np.asarray(inputs[int(row)], dtype=np.float32)
                views = []
                for i in range(3):
                    view = arr[i].transpose(1, 2, 0)
                    view = np.rot90(view, k=rotation, axes=(0, 1))
                    views.append(np.ascontiguousarray(view))
                yield tuple(views)

        # Accumulate first and second moments online; store no pass-level tensors.
        count = 0
        mean = np.zeros(len(rows), dtype=np.float64)
        second = np.zeros(len(rows), dtype=np.float64)
        for rotation in range(args.rotations):
            ds = tf.data.Dataset.from_generator(
                lambda rotation=rotation: generate(rotation=rotation),
                output_signature=(tf.TensorSpec((20, 20, 6), tf.float32),) * 3,
            ).batch(args.batch_size).prefetch(1)
            for pass_idx in range(args.passes):
                offset = 0
                for batch in ds:
                    probs = tf.sigmoid(model(batch, training=False)).numpy().reshape(-1)
                    end = offset + len(probs)
                    mean[offset:end] += probs
                    second[offset:end] += np.square(probs)
                    offset = end
                if offset != len(rows):
                    raise RuntimeError(f'fold {fold}: got {offset} scores for {len(rows)} rows')
                count += 1
                print(f'fold {fold + 1}/5 rotation {rotation + 1}/{args.rotations} '
                      f'MC {pass_idx + 1}/{args.passes}', flush=True)
            del ds

        mean /= count
        variance = np.maximum(second / count - np.square(mean), 0.0)
        uncertainty_column = ('mc_epistemic_variance' if args.rotations == 1 else
                             'mc_tta_predictive_variance')
        part = coords.iloc[rows].reset_index(drop=True)
        part.insert(0, 'dataset_row', rows)
        part.insert(1, 'fold', fold)
        part['mc_mean_probability'] = mean
        # Standard score alias consumed by the shared LUNA16 FROC evaluator.
        part['score'] = mean
        part[uncertainty_column] = variance
        out_path = args.out_dir / f'fold{fold}_validation_mc.csv'
        part.to_csv(out_path, index=False)
        parts.append(part)
        del model
        tf.keras.backend.clear_session()
        print(f'fold {fold + 1}/5 saved {len(part)} samples: {out_path}', flush=True)

    result = pd.concat(parts, ignore_index=True)
    expected = pd.read_csv('data/mgi_scan_subset_20pct_manifest.csv')['row'].to_numpy(dtype=np.int64)
    if result.dataset_row.duplicated().any() or set(result.dataset_row) != set(expected):
        raise ValueError('E1 outputs do not cover each selected candidate exactly once')
    # Add labels only after every inference pass has finished, for evaluation use.
    labels = pd.read_csv(metadata_path, usecols=['class'])['class']
    result['label_for_evaluation_only'] = labels.iloc[result.dataset_row.to_numpy()].to_numpy()
    out_csv = args.out_dir / 'oof_mc_predictions.csv'
    result.to_csv(out_csv, index=False)
    summary = {
        'method': (
            'E1 frozen-weight MC Dropout' if args.checkpoint_set == 'baseline' and args.rotations == 1 else
            'E2 frozen-weight MC Dropout plus four-way in-plane rotation TTA' if args.checkpoint_set == 'baseline' else
            f'{args.checkpoint_set.upper()} adapted classifier plus frozen-weight MC Dropout and rotation TTA'
        ),
        'checkpoint_set': args.checkpoint_set,
        'passes_per_transformation': args.passes,
        'tta_transform_count': args.rotations,
        'total_stochastic_predictions_per_candidate': args.passes * args.rotations,
        'folds': 5,
        'candidate_rows': len(result),
        'scans': int(result.seriesuid.nunique()),
        'weights_updated': False,
        'weights_updated_during_inference': False,
        'checkpoint_adaptation_previously_applied': args.checkpoint_set != 'baseline',
        'all_model_layers_frozen': True,
        'dropout_active': True,
        'tta_transform': ('identity only' if args.rotations == 1 else
                          '0, 90, 180, and 270 degree rotation of both spatial axes, applied equally to all three input views'),
        'batch_normalization_mode': 'inference; moving statistics unchanged',
        'prediction_inputs_used_labels': False,
        'mean_probability_column': 'mc_mean_probability',
        'uncertainty_column': uncertainty_column,
        'variance_interpretation': ('MC Dropout epistemic variance' if args.rotations == 1 else
                                    'Combined MC Dropout and four-rotation predictive variance'),
        'output': str(out_csv),
    }
    (args.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
