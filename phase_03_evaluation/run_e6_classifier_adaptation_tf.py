"""Adapt only the final Dense classifier from E5 pseudo-label memory.

The MGI-CNN backbone and all BatchNormalization variables stay frozen. Target
labels are not loaded until after adapted predictions have been generated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from phase_02_source_model.model_tf2 import build_mgi_cnn
from phase_02_source_model.train_mgi_tf2 import enable_gpu_growth


def views_for_row(inputs, row):
    arr = np.asarray(inputs[int(row)], dtype=np.float32)
    return tuple(np.ascontiguousarray(arr[i].transpose(1, 2, 0)) for i in range(3))


def main():
    dataset_dir = Path('data/mgi_inputs_v2_safe')
    fold_dir = Path('data/mgi_scan_subset_20pct_cv')
    model_dir = Path('runs/mgi_tf2_scan20_paper_cv')
    memory_path = model_dir / 'E5_confidence_memory/memory_update_rows.csv'
    out_dir = model_dir / 'E6_classifier_adaptation'
    out_dir.mkdir(parents=True, exist_ok=True)
    enable_gpu_growth()

    inputs = np.load(dataset_dir / 'inputs.npy', mmap_mode='r')
    coords = pd.read_csv(dataset_dir / 'metadata.csv', usecols=['seriesuid', 'coordX', 'coordY', 'coordZ'])
    memory = pd.read_csv(memory_path)
    fold_outputs = []
    fold_summary = {}
    learning_rate = 1e-5
    loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    for fold in range(5):
        manifest = pd.read_csv(fold_dir / f'fold{fold}.csv')
        val_rows = manifest.loc[manifest.split == 'validation', 'row'].to_numpy(dtype=np.int64)
        selected = memory[memory.fold == fold].sort_values(['update_batch', 'pseudo_label'])
        checkpoint = model_dir / f'fold{fold}/manifest_subset/final.weights.h5'
        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(checkpoint)

        # Freeze every layer, then unfreeze only the final binary logit Dense.
        model.trainable = True
        for layer in model.layers:
            layer.trainable = False
        final_dense = model.get_layer('logit_dense')
        final_dense.trainable = True
        train_vars = list(model.trainable_variables)
        if len(train_vars) != 2 or any('logit_dense' not in getattr(v, 'path', v.name) for v in train_vars):
            raise RuntimeError(f'Unexpected trainable variables in fold {fold}: '
                               f'{[getattr(v, "path", v.name) for v in train_vars]}')
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # Snapshot all non-adapted variables to verify they remain unchanged.
        frozen_layers = [layer for layer in model.layers if layer.name != 'logit_dense']
        frozen_before = {layer.name: [w.numpy().copy() for w in layer.weights] for layer in frozen_layers}
        losses = []
        for update_id, batch_rows in selected.groupby('update_batch', sort=True):
            records = list(batch_rows.itertuples(index=False))
            xs = [[], [], []]
            ys = []
            for rec in records:
                views = views_for_row(inputs, rec.dataset_row)
                for i in range(3):
                    xs[i].append(views[i])
                ys.append([float(rec.pseudo_label)])
            batch = tuple(tf.convert_to_tensor(np.stack(view), dtype=tf.float32) for view in xs)
            targets = tf.convert_to_tensor(np.asarray(ys, dtype=np.float32))
            with tf.GradientTape() as tape:
                logits = model(batch, training=False)
                loss = loss_fn(targets, logits)
            grads = tape.gradient(loss, train_vars)
            optimizer.apply_gradients(zip(grads, train_vars))
            losses.append(float(loss.numpy()))

        frozen_unchanged = all(
            np.array_equal(before, after.numpy())
            for layer in frozen_layers
            for before, after in zip(frozen_before[layer.name], layer.weights)
        )
        if not frozen_unchanged:
            raise RuntimeError(f'Fold {fold}: frozen backbone or BatchNormalization weights changed')

        scores = []
        for start in range(0, len(val_rows), 128):
            rows = val_rows[start:start + 128]
            batch_views = [[], [], []]
            for row in rows:
                views = views_for_row(inputs, row)
                for i in range(3):
                    batch_views[i].append(views[i])
            batch = tuple(tf.convert_to_tensor(np.stack(view), dtype=tf.float32) for view in batch_views)
            logits = model(batch, training=False)
            scores.extend(tf.sigmoid(logits).numpy().reshape(-1).tolist())
        if len(scores) != len(val_rows):
            raise RuntimeError(f'Fold {fold}: scored {len(scores)}/{len(val_rows)} validation rows')

        fold_model_dir = out_dir / f'fold{fold}'
        fold_model_dir.mkdir(parents=True, exist_ok=True)
        model.save_weights(fold_model_dir / 'adapted.weights.h5')
        part = coords.iloc[val_rows].reset_index(drop=True)
        part.insert(0, 'dataset_row', val_rows)
        part.insert(1, 'fold', fold)
        part['score'] = scores
        part['adaptation_updates'] = int(selected.update_batch.nunique())
        part.to_csv(fold_model_dir / 'validation_scores.csv', index=False)
        fold_outputs.append(part)
        fold_summary[str(fold)] = {
            'adaptation_batches': int(selected.update_batch.nunique()),
            'pseudo_labeled_examples': int(len(selected)),
            'mean_batch_loss': float(np.mean(losses)) if losses else None,
            'adapted_variables': [getattr(v, 'path', v.name) for v in train_vars],
            'frozen_backbone_and_batchnorm_unchanged': frozen_unchanged,
            'held_out_candidates_scored': int(len(val_rows)),
        }
        del model, optimizer
        tf.keras.backend.clear_session()
        print(f'fold {fold + 1}/5: updates={len(losses)}, frozen-check={frozen_unchanged}', flush=True)

    result = pd.concat(fold_outputs, ignore_index=True)
    expected = pd.read_csv('data/mgi_scan_subset_20pct_manifest.csv')['row'].to_numpy(dtype=np.int64)
    if result.dataset_row.duplicated().any() or set(result.dataset_row) != set(expected):
        raise ValueError('E6 predictions do not cover each selected candidate exactly once')

    # Join labels only after all adaptation and inference are complete.
    labels = pd.read_csv(dataset_dir / 'metadata.csv', usecols=['class'])['class']
    result['label_for_evaluation_only'] = labels.iloc[result.dataset_row.to_numpy()].to_numpy()
    output = out_dir / 'oof_e6_adapted_predictions.csv'
    result.to_csv(output, index=False)
    summary = {
        'method': 'E6 final-classifier pseudo-label adaptation',
        'optimizer': 'Adam',
        'learning_rate': learning_rate,
        'loss': 'binary cross-entropy from logits on E5 memory pseudo-labels',
        'trainable_layer': 'logit_dense only (kernel and bias)',
        'backbone_and_batchnorm': 'frozen; verified unchanged for all folds',
        'source_baseline_checkpoints_modified': False,
        'target_labels_used_during_adaptation': False,
        'folds': 5,
        'candidate_rows': int(len(result)),
        'scans': int(result.seriesuid.nunique()),
        'fold_details': fold_summary,
        'output': str(output),
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
