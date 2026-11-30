"""Time-limited, one-fold subset run following the paper's stated protocol."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

try:
    from .model_tf2 import build_mgi_cnn
    from .train_mgi_tf2 import enable_gpu_growth, folds, views_aug
except ImportError:
    from model_tf2 import build_mgi_cnn
    from train_mgi_tf2 import enable_gpu_growth, folds, views_aug


def select_class(rows, labels, label, count, seed):
    eligible = np.asarray(rows, dtype=np.int64)
    eligible = eligible[labels[eligible] == label]
    if len(eligible) < count:
        raise ValueError(f"Need {count} class-{label} candidates; found {len(eligible)}")
    return np.random.default_rng(seed).choice(eligible, count, replace=False)


def sample_rows(rows, labels, positives, negatives, seed):
    pos = select_class(rows, labels, 1, positives, seed)
    neg = select_class(rows, labels, 0, negatives, seed + 1)
    return np.concatenate((pos, neg))


def example_generator(inputs, raw, labels, raw_index, base_rows, aug_rows, seed, shuffle_examples):
    # Shuffle original candidates and all augmentations together, each epoch.
    # Paper augmentation: 3 non-identity rotations x 3 shifts on each axis = 81.
    n_base = len(base_rows)
    order = np.arange(n_base + len(aug_rows) * 81)
    if shuffle_examples:
        np.random.default_rng(seed).shuffle(order)
    for key in order:
        if key < n_base:
            row = int(base_rows[key])
            x = np.asarray(inputs[row], dtype=np.float32)
            views = tuple(np.ascontiguousarray(x[i].transpose(1, 2, 0)) for i in range(3))
            yield views, np.asarray([labels[row]], dtype=np.float32)
        else:
            aug_key = int(key - n_base)
            row = int(aug_rows[aug_key // 81])
            z, y, x, rotation = np.unravel_index(aug_key % 81, (3, 3, 3, 3))
            raw_patch = np.asarray(raw[int(raw_index[row])])
            crop = raw_patch[z:z + 26, y:y + 40, x:x + 40]
            rotated = np.rot90(crop, k=int(rotation) + 1, axes=(1, 2))
            yield views_aug(rotated), np.asarray([1.0], dtype=np.float32)


def make_dataset(inputs, raw, labels, raw_index, base, aug, batch, seed, shuffle):
    signature = ((tf.TensorSpec((20, 20, 6), tf.float32),) * 3,
                 tf.TensorSpec((1,), tf.float32))
    count = len(base) + len(aug) * 81
    if shuffle:
        epoch = [0]
        def make_epoch():
            epoch_seed = seed + epoch[0]
            epoch[0] += 1
            return example_generator(inputs, raw, labels, raw_index, base, aug, epoch_seed, True)
        ds = tf.data.Dataset.from_generator(make_epoch, output_signature=signature)
    else:
        ds = tf.data.Dataset.from_generator(
            lambda: example_generator(inputs, raw, labels, raw_index, base, aug, seed, False),
            output_signature=signature,
        )
    ds = ds.batch(batch, drop_remainder=False)
    if shuffle:
        ds = ds.repeat()
    return ds.prefetch(1), count


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--manifest', default=None,
                   help='Optional scan-level CSV manifest with row and split columns')
    p.add_argument('--cv-fold', type=int, choices=range(5), default=None,
                   help='Fold number when manifest is one fold of a five-fold subset CV')
    p.add_argument('--out-dir', default='runs/mgi_tf2_paper_subset')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--train-positive', type=int, default=16)
    p.add_argument('--train-negative', type=int, default=7872)
    p.add_argument('--val-positive', type=int, default=50)
    p.add_argument('--val-negative', type=int, default=300)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()

    tf.keras.utils.set_random_seed(a.seed)
    enable_gpu_growth()
    meta = pd.read_csv(Path(a.dataset_dir) / 'metadata.csv')
    if len(meta) != 754975 or 'positive_raw_index' not in meta:
        raise ValueError('Expected complete LUNA16 V2 metadata with positive_raw_index')
    labels = meta['class'].to_numpy(dtype=np.int64)
    rawidx = meta['positive_raw_index'].to_numpy(dtype=np.int64)
    if a.manifest:
        manifest = pd.read_csv(a.manifest)
        required = {'row', 'split', 'seriesuid'}
        if not required.issubset(manifest.columns):
            raise ValueError(f'Manifest must include columns: {sorted(required)}')
        if manifest['row'].duplicated().any():
            raise ValueError('Manifest contains duplicate dataset row indices')
        train_meta = manifest[manifest['split'] == 'train']
        val_meta = manifest[manifest['split'] == 'validation']
        train_scans = set(train_meta.seriesuid.astype(str))
        val_scans = set(val_meta.seriesuid.astype(str))
        if not train_scans or not val_scans or train_scans & val_scans:
            raise ValueError('Manifest must have disjoint, non-empty train and validation scans')
        train_base = train_meta['row'].to_numpy(dtype=np.int64)
        val_base = val_meta['row'].to_numpy(dtype=np.int64)
        if min(train_base.min(), val_base.min()) < 0 or max(train_base.max(), val_base.max()) >= len(meta):
            raise ValueError('Manifest row index is outside the dataset')
        if not np.all(meta.iloc[train_base].seriesuid.astype(str).to_numpy() == train_meta.seriesuid.astype(str).to_numpy()):
            raise ValueError('Manifest train row indices do not match their scan IDs')
        if not np.all(meta.iloc[val_base].seriesuid.astype(str).to_numpy() == val_meta.seriesuid.astype(str).to_numpy()):
            raise ValueError('Manifest validation row indices do not match their scan IDs')
        held_scans = sorted(val_scans)
    else:
        train_rows, val_rows, held_scans = folds(meta, a.fold)
        train_base = sample_rows(train_rows, labels, a.train_positive, a.train_negative, a.seed)
        val_base = sample_rows(val_rows, labels, a.val_positive, a.val_negative, a.seed + 10)
    aug_rows = train_base[labels[train_base] == 1]
    train_positive_count = int((labels[train_base] == 1).sum())
    train_negative_count = int((labels[train_base] == 0).sum())
    val_positive_count = int((labels[val_base] == 1).sum())
    val_negative_count = int((labels[val_base] == 0).sum())

    # The augmented-positive to negative ratio approximates the paper's 1:6.
    effective_positive = len(aug_rows) * 82
    ratio = len(train_base[labels[train_base] == 0]) / effective_positive
    split_name = (f'scan-level subset CV fold {a.cv_fold + 1}/5'
                  if a.manifest and a.cv_fold is not None else
                  'manifest scan-level holdout' if a.manifest else
                  f'paper fold {a.fold + 1}/5')
    train_scan_count = len(set(meta.iloc[train_base].seriesuid.astype(str)))
    print(f'Paper-settings subset: {split_name}; train scans={train_scan_count}; '
          f'validation scans={len(held_scans)}')
    print(f'train base: {train_positive_count} positive + '
          f'{train_negative_count} negative; '
          f'augmented positive variants={len(aug_rows) * 81}; effective ratio 1:{ratio:.2f}')
    print(f'validation subset: {val_positive_count} positive + '
          f'{val_negative_count} negative; '
          f'epochs={a.epochs}, batch={a.batch_size}')

    root = Path(a.dataset_dir)
    inputs = np.load(root / 'inputs.npy', mmap_mode='r')
    raw = np.load(root / 'positive_raw.npy', mmap_mode='r')
    train_ds, train_count = make_dataset(inputs, raw, labels, rawidx, train_base,
                                         aug_rows, a.batch_size, a.seed, True)
    val_ds, _ = make_dataset(inputs, raw, labels, rawidx, val_base,
                             np.empty(0, dtype=np.int64), a.batch_size, a.seed + 1, False)
    steps = math.ceil(train_count / a.batch_size)
    lr = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.003,
        decay_steps=steps,
        decay_rate=0.975,
        staircase=True,
    )
    model = build_mgi_cnn(paper_settings=True)
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    )
    history = model.fit(train_ds, epochs=a.epochs, steps_per_epoch=steps,
                        shuffle=False, verbose=2)

    out_name = 'manifest_subset' if a.manifest else f'fold{a.fold}_subset'
    out = Path(a.out_dir) / out_name
    out.mkdir(parents=True, exist_ok=False)
    model.save_weights(out / 'final.weights.h5')
    ys, scores = [], []
    for xx, yy in val_ds:
        logits = model(xx, training=False)
        ys.extend(yy.numpy().reshape(-1).astype(int))
        scores.extend(tf.sigmoid(logits).numpy().reshape(-1))
    predictions = meta.iloc[val_base][['seriesuid', 'coordX', 'coordY', 'coordZ']].reset_index(drop=True)
    predictions.insert(0, 'dataset_row', val_base)
    predictions['label'] = ys
    predictions['score'] = scores
    predictions.to_csv(out / 'validation_scores.csv', index=False)
    summary = {
        'method': 'MGI-CNN, paper-settings subset experiment',
        'framework': f'TensorFlow {tf.__version__}',
        'dataset_dir': str(a.dataset_dir),
        'manifest': str(a.manifest) if a.manifest else None,
        'fold': a.cv_fold if a.manifest else a.fold,
        'split_protocol': split_name,
        'train_scans': train_scan_count,
        'held_out_scans': len(held_scans),
        'train_positive_base': train_positive_count,
        'train_negative_base': train_negative_count,
        'positive_augmentations_per_candidate': 81,
        'train_examples_per_epoch': train_count,
        'effective_positive_negative_ratio': f'1:{ratio:.2f}',
        'validation_positive': val_positive_count,
        'validation_negative': val_negative_count,
        'epochs': a.epochs,
        'batch_size': a.batch_size,
        'optimizer': 'SGD, momentum=0.9',
        'initial_learning_rate': 0.003,
        'learning_rate_decay_per_epoch': 0.975,
        'initializer': 'Glorot/Xavier uniform',
        'activation': 'ReLU',
        'dropout': 0.5,
        'train_loss_by_epoch': history.history['loss'],
        'warning': 'One scan-level subset split; paper reports five-fold CV on the full V2 set. CPM is subset-only.',
        'weights': 'final.weights.h5',
        'validation_scores': 'validation_scores.csv',
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved weights, validation scores, and summary in {out}')


if __name__ == '__main__':
    main()
