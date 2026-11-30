"""Create correctly row-aligned OOF predictions from trained subset CV folds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from phase_02_source_model.model_tf2 import build_mgi_cnn
from phase_02_source_model.train_mgi_tf2 import enable_gpu_growth


def main():
    dataset = Path('data/mgi_inputs_v2_safe')
    fold_manifests = Path('data/mgi_scan_subset_20pct_cv')
    model_root = Path('runs/mgi_tf2_scan20_paper_cv')
    out_root = model_root / 'corrected_validation'
    out_root.mkdir(parents=True, exist_ok=True)

    enable_gpu_growth()
    meta = pd.read_csv(dataset / 'metadata.csv')
    labels = meta['class'].to_numpy(dtype=np.int64)
    inputs = np.load(dataset / 'inputs.npy', mmap_mode='r')

    oof_parts = []
    for fold in range(5):
        manifest = pd.read_csv(fold_manifests / f'fold{fold}.csv')
        val_rows = manifest.loc[manifest.split == 'validation', 'row'].to_numpy(dtype=np.int64)
        model_path = model_root / f'fold{fold}/manifest_subset/final.weights.h5'
        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        def generate(rows=val_rows):
            for row in rows:
                x = np.asarray(inputs[int(row)], dtype=np.float32)
                views = tuple(np.ascontiguousarray(x[i].transpose(1, 2, 0)) for i in range(3))
                yield views

        ds = tf.data.Dataset.from_generator(
            generate,
            output_signature=(tf.TensorSpec((20, 20, 6), tf.float32),) * 3,
        ).batch(128).prefetch(1)
        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(model_path)
        scores = []
        for xx in ds:
            logits = model(xx, training=False)
            scores.extend(tf.sigmoid(logits).numpy().reshape(-1))
        part = meta.iloc[val_rows][['seriesuid', 'coordX', 'coordY', 'coordZ']].reset_index(drop=True)
        part.insert(0, 'dataset_row', val_rows)
        part['label'] = labels[val_rows]
        part['score'] = scores
        path = out_root / f'fold{fold}_validation_scores.csv'
        part.to_csv(path, index=False)
        oof_parts.append(part)
        del model, ds
        tf.keras.backend.clear_session()
        print(f'fold {fold + 1}/5 rescored: {len(part)} validation candidates')

    oof = pd.concat(oof_parts, ignore_index=True)
    selected = pd.read_csv('data/mgi_scan_subset_20pct_manifest.csv')
    if oof.dataset_row.duplicated().any() or set(oof.dataset_row) != set(selected.row):
        raise ValueError('Corrected OOF scores do not cover every selected row exactly once')
    oof_path = model_root / 'corrected_oof_validation_scores.csv'
    oof.to_csv(oof_path, index=False)
    summary = {
        'folds_rescored': 5,
        'candidate_rows': int(len(oof)),
        'scans': int(oof.seriesuid.nunique()),
        'validation_order': 'preserved to align model scores with candidate coordinates',
        'source_weights': [str(model_root / f'fold{i}/manifest_subset/final.weights.h5') for i in range(5)],
        'oof_predictions': str(oof_path),
    }
    (out_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
