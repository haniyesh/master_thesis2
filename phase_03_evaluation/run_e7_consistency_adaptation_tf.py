"""Add rotation consistency regularization to E6 final-classifier adaptation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from phase_02_source_model.model_tf2 import build_mgi_cnn
from phase_02_source_model.train_mgi_tf2 import enable_gpu_growth


def views_for_row(inputs, row, rotation=0):
    arr = np.asarray(inputs[int(row)], dtype=np.float32)
    return tuple(
        np.ascontiguousarray(np.rot90(arr[i].transpose(1, 2, 0), k=rotation, axes=(0, 1)))
        for i in range(3)
    )


def main():
    root = Path('runs/mgi_tf2_scan20_paper_cv')
    dataset_dir = Path('data/mgi_inputs_v2_safe')
    inputs = np.load(dataset_dir / 'inputs.npy', mmap_mode='r')
    memory = pd.read_csv(root / 'E5_confidence_memory/memory_update_rows.csv')
    out_dir = root / 'E7_consistency_regularization'
    out_dir.mkdir(parents=True, exist_ok=True)

    enable_gpu_growth()
    learning_rate = 1e-5
    consistency_weight = 1.0
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    details = {}

    for fold in range(5):
        source = root / f'E6_classifier_adaptation/fold{fold}/adapted.weights.h5'
        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(source)
        model.trainable = True
        for layer in model.layers:
            layer.trainable = False
        final_dense = model.get_layer('logit_dense')
        final_dense.trainable = True
        variables = list(model.trainable_variables)
        if len(variables) != 2 or any('logit_dense' not in getattr(v, 'path', v.name) for v in variables):
            raise RuntimeError(f'Only logit_dense should be trainable; got {[getattr(v, "path", v.name) for v in variables]}')
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        fold_memory = memory[memory.fold == fold].sort_values(['update_batch', 'pseudo_label'])
        sup_losses, con_losses, total_losses = [], [], []

        for _, batch_rows in fold_memory.groupby('update_batch', sort=True):
            records = list(batch_rows.itertuples(index=False))
            views0 = [[], [], []]
            views90 = [[], [], []]
            targets = []
            for row in records:
                x0 = views_for_row(inputs, row.dataset_row, rotation=0)
                x90 = views_for_row(inputs, row.dataset_row, rotation=1)
                for i in range(3):
                    views0[i].append(x0[i])
                    views90[i].append(x90[i])
                targets.append([float(row.pseudo_label)])
            x0 = tuple(tf.convert_to_tensor(np.stack(v), dtype=tf.float32) for v in views0)
            x90 = tuple(tf.convert_to_tensor(np.stack(v), dtype=tf.float32) for v in views90)
            y = tf.convert_to_tensor(np.asarray(targets, dtype=np.float32))

            with tf.GradientTape() as tape:
                logits0 = model(x0, training=False)
                logits90 = model(x90, training=False)
                supervised = bce(y, logits0)
                consistency = tf.reduce_mean(tf.square(tf.sigmoid(logits0) - tf.sigmoid(logits90)))
                loss = supervised + consistency_weight * consistency
            grads = tape.gradient(loss, variables)
            optimizer.apply_gradients(zip(grads, variables))
            sup_losses.append(float(supervised.numpy()))
            con_losses.append(float(consistency.numpy()))
            total_losses.append(float(loss.numpy()))

        frozen_layers = [layer for layer in model.layers if layer.name != 'logit_dense']
        # E7 starts from E6 weights; ensure every non-classifier layer stays unchanged.
        e6 = build_mgi_cnn(paper_settings=True)
        e6.load_weights(source)
        e6_weights = {layer.name: [w.numpy().copy() for w in layer.weights] for layer in e6.layers
                      if layer.name != 'logit_dense'}
        frozen_unchanged = all(
            np.array_equal(before, after.numpy())
            for layer in frozen_layers
            for before, after in zip(e6_weights[layer.name], layer.weights)
        )
        del e6
        if not frozen_unchanged:
            raise RuntimeError(f'Fold {fold}: backbone or BatchNormalization changed')

        fold_dir = out_dir / f'fold{fold}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        model.save_weights(fold_dir / 'adapted.weights.h5')
        details[str(fold)] = {
            'update_batches': int(len(total_losses)),
            'mean_supervised_pseudo_label_loss': float(np.mean(sup_losses)) if sup_losses else None,
            'mean_consistency_loss': float(np.mean(con_losses)) if con_losses else None,
            'mean_total_loss': float(np.mean(total_losses)) if total_losses else None,
            'adapted_variables': [getattr(v, 'path', v.name) for v in variables],
            'frozen_backbone_and_batchnorm_unchanged': frozen_unchanged,
        }
        del model, optimizer
        tf.keras.backend.clear_session()
        print(f'fold {fold + 1}/5: updates={len(total_losses)}, frozen-check={frozen_unchanged}', flush=True)

    summary = {
        'method': 'E7 E6 classifier adaptation plus rotation consistency regularization',
        'source_checkpoint': 'E6 adapted fold checkpoint',
        'optimizer': 'Adam',
        'learning_rate': learning_rate,
        'consistency_weight': consistency_weight,
        'consistency_loss': 'mean squared difference between sigmoid outputs on original and 90-degree rotated views',
        'pseudo_label_loss': 'binary cross-entropy from logits on E5 confidence-memory labels',
        'trainable_layer': 'logit_dense only (kernel and bias)',
        'backbone_and_batchnorm': 'frozen and verified unchanged',
        'target_labels_used_during_adaptation': False,
        'fold_details': details,
        'adapted_weights': 'foldN/adapted.weights.h5',
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
