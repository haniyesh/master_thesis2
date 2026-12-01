#!/usr/bin/env python3
"""Experiment 19: prequential, unlabeled stream-specific vs fused feature alignment.

Both adaptation strategies share the SAME source examples, target order, warmup,
strength and channel shift clipping. Warmup is counted in *candidate samples*,
NOT spatial feature-map positions (fixes Experiment 18's warmup bug).
No LNDb labels are read until the final evaluation. Feature corrections use only
previously observed LNDb scans; each CT is predicted before memory update.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

STREAMS = ('zoom_in_b4c2_relu', 'zoom_out_b4c2_relu')


def make_views(data, rows):
    block = np.asarray(data[rows], dtype=np.float32)
    return [np.ascontiguousarray(block[:, v].transpose(0, 2, 3, 1)) for v in range(3)]


def batches(rows, batch_size):
    for begin in range(0, len(rows), batch_size):
        yield rows[begin:begin + batch_size]


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= .5, labels=[0, 1]).ravel()
    return dict(roc_auc=float(roc_auc_score(y, p)), pr_auc=float(average_precision_score(y, p)),
                sensitivity=float(tp / (tp + fn)), specificity=float(tn / (tn + fp)),
                TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))


def profile(tensors, source=True):
    """Returns channel-wise mean, standard deviation and count of spatial locations."""
    sums = np.zeros(256, np.float64)
    squares = np.zeros(256, np.float64)
    count = 0
    for tensor in tensors:
        f = tensor.astype(np.float64, copy=False)
        sums += f.sum(axis=(0, 1, 2))
        squares += (f * f).sum(axis=(0, 1, 2))
        count += int(np.prod(f.shape[:3]))
    mu = sums / count
    sd = np.sqrt(np.maximum(squares / count - mu * mu, 1e-8))
    return mu, sd, count


def channel_delta(source_mean, source_sd, past_sum, past_locations, strength, clip_sd):
    past_mean = past_sum / past_locations
    change = np.clip(source_mean - past_mean, -clip_sd * source_sd, clip_sd * source_sd)
    return (strength * change).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-per-class', type=int, default=200)
    parser.add_argument('--warmup-candidates', type=int, default=30)
    parser.add_argument('--strength', type=float, default=.5)
    parser.add_argument('--max-channel-shift-sd', type=float, default=.5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', default='runs/lndb_experiment19_stream_alignment')
    args = parser.parse_args()
    if args.source_per_class < 2 or args.warmup_candidates < 1 or args.batch_size < 1:
        parser.error('Invalid sample/batch counts')
    if not (0 <= args.strength <= 1) or args.max_channel_shift_sd <= 0:
        parser.error('Invalid alignment parameters')

    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    output_dir = Path(args.output)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f'Refusing to overwrite: {output_dir}')
    src_x = np.load('data/mgi_inputs_v2_safe/inputs.npy', mmap_mode='r')
    tgt_root = Path('data/LNDb/mgi_candidate_level_43')
    tgt_x = np.load(tgt_root / 'inputs.npy', mmap_mode='r')
    meta = pd.read_csv(tgt_root / 'metadata.csv')
    if tgt_x.shape != (len(meta), 3, 6, 20, 20):
        raise ValueError(f'Unexpected target shape: {tgt_x.shape}')

    scan_ids = sorted(meta.LNDbID.unique().tolist())
    groups = {sid: np.flatnonzero(meta.LNDbID.to_numpy() == sid) for sid in scan_ids}
    predictions = {name: np.full((len(meta), 5), np.nan) for name in ('source', 'fusion', 'streams')}
    audit = []

    for fold in range(5):
        tf.keras.backend.clear_session()
        manifest = pd.read_csv(f'data/mgi_scan_subset_20pct_cv/fold{fold}.csv')
        train = manifest.loc[manifest['split'].eq('train')]
        rng = np.random.default_rng(args.seed + fold)
        sampled = []
        for cls in (0, 1):
            candidates = train.loc[train['class'].eq(cls), 'row'].to_numpy(dtype=np.int64)
            if len(candidates) < args.source_per_class:
                raise RuntimeError(f'Fold {fold} class {cls}: only {len(candidates)} training samples')
            sampled.append(rng.choice(candidates, args.source_per_class, replace=False))
        source_rows = np.concatenate(sampled)
        rng.shuffle(source_rows)

        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(f'runs/mgi_tf2_scan20_paper_cv/fold{fold}/manifest_subset/final.weights.h5')
        fusion = model.get_layer('elementwise_stream_fusion')
        extractor = tf.keras.Model(model.inputs, [model.get_layer(s).output for s in STREAMS])
        head = tf.keras.Model(fusion.output, model.output)

        src_sum = [np.zeros(256, np.float64) for _ in range(3)]
        src_sq = [np.zeros(256, np.float64) for _ in range(3)]
        src_loc = 0
        for rows in batches(source_rows, args.batch_size):
            zi, zo = extractor(make_views(src_x, rows), training=False)
            a, b = zi.numpy(), zo.numpy()
            for j, feat in enumerate((a, b, a + b)):
                f = feat.astype(np.float64, copy=False)
                src_sum[j] += f.sum(axis=(0, 1, 2))
                src_sq[j] += (f * f).sum(axis=(0, 1, 2))
            src_loc += int(np.prod(a.shape[:3]))
        src_mean = [s / src_loc for s in src_sum]
        src_sd = [np.sqrt(np.maximum(q / src_loc - m * m, 1e-8)) for q, m in zip(src_sq, src_mean)]

        past_sum = [np.zeros(256, np.float64) for _ in range(3)]
        past_locations = 0
        past_candidates = 0
        for step, sid in enumerate(scan_ids, 1):
            rows = groups[sid]
            src_parts, fused_parts, stream_parts = [], [], []
            cached = []
            activated = past_candidates >= args.warmup_candidates
            for chunk in batches(rows, args.batch_size):
                zi, zo = extractor(make_views(tgt_x, chunk), training=False)
                zi, zo = zi.numpy(), zo.numpy()
                f = zi + zo
                src_parts.append(tf.sigmoid(head(f, training=False)).numpy().ravel())
                if activated:
                    d_f = channel_delta(src_mean[2], src_sd[2], past_sum[2], past_locations,
                                        args.strength, args.max_channel_shift_sd)
                    d_zi = channel_delta(src_mean[0], src_sd[0], past_sum[0], past_locations,
                                         args.strength, args.max_channel_shift_sd)
                    d_zo = channel_delta(src_mean[1], src_sd[1], past_sum[1], past_locations,
                                         args.strength, args.max_channel_shift_sd)
                    fused_parts.append(tf.sigmoid(head(f + d_f[None, None, None, :], training=False)).numpy().ravel())
                    stream_parts.append(tf.sigmoid(head((zi + d_zi[None, None, None, :]) +
                                                        (zo + d_zo[None, None, None, :]),
                                                        training=False)).numpy().ravel())
                else:
                    fused_parts.append(src_parts[-1])
                    stream_parts.append(src_parts[-1])
                # Memory updated only after this scan's prediction has been calculated.
                # Raw stream features are cached temporarily to update after entire CT.
                cached.append((zi, zo, f))

            predictions['source'][rows, fold] = np.concatenate(src_parts)
            predictions['fusion'][rows, fold] = np.concatenate(fused_parts)
            predictions['streams'][rows, fold] = np.concatenate(stream_parts)
            for zi, zo, f in cached:
                for j, feat in enumerate((zi, zo, f)):
                    past_sum[j] += feat.astype(np.float64).sum(axis=(0, 1, 2))
                past_locations += int(np.prod(zi.shape[:3]))
            del cached
            audit.append(dict(fold=fold, scan_step=step, LNDbID=sid, candidates=len(rows),
                              prior_candidates=past_candidates, alignment_active=bool(activated)))
            past_candidates += len(rows)
        print(f'Fold {fold}: source examples={len(source_rows)}, scans={len(scan_ids)}, '
              f'aligned CTs={sum(r["alignment_active"] for r in audit if r["fold"] == fold)}', flush=True)
        del model, extractor, head
        tf.keras.backend.clear_session()
        gc.collect()

    for k, val in predictions.items():
        if not np.isfinite(val).all():
            raise RuntimeError(f'Nonfinite/missing predictions in {k}')
    final = meta.copy()
    for name in predictions:
        final[name] = predictions[name].mean(axis=1)
        for fold in range(5):
            final[f'{name}_fold{fold}'] = predictions[name][:, fold]
    # Target labels are accessed only here, after all predictions/adaptation.
    y = final.class_label.to_numpy(dtype=int)
    report = {name: metrics(y, final[name].to_numpy()) for name in predictions}
    report['mean_abs_probability_change_fusion'] = float(np.mean(np.abs(final['fusion'] - final['source'])))
    report['mean_abs_probability_change_streams'] = float(np.mean(np.abs(final['streams'] - final['source'])))
    report['params'] = vars(args)
    report['limitations'] = ('Diagnostic only: 42 CTs, GT-selected candidate classification, '
                             'class-balanced source profile vs target with unknown unlabeled class balance; '
                             'no scanner-specific causal claim. Same source samples and warmup for both variants.')
    output_dir.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_dir / 'predictions.csv', index=False)
    pd.DataFrame(audit).to_csv(output_dir / 'scan_log.csv', index=False)
    (output_dir / 'summary.json').write_text(json.dumps(report, indent=2))
    for name in ('source', 'fusion', 'streams'):
        print(f'{name}: {report[name]}')
    print('Saved:', output_dir.resolve())


if __name__ == '__main__':
    main()
