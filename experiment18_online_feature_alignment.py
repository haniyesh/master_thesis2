#!/usr/bin/env python3
"""Experiment 18: prequential source-referenced online feature-mean alignment.

Diagnostic/ablation only, not a scanner-specific adaptation method.
- Build fold-specific source feature profile from TRAIN rows only.
- Process LNDb CTs in ascending LNDbID order.
- Predict CT before its features enter the target-memory profile.
- For CTs after a fixed warmup, adjust fused features by a conservative
  channel-wise source-minus-past-target mean correction.
- No target labels used in adaptation, no weights updated, no future CT access.
"""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix


def views(data, rows):
    x = np.asarray(data[rows], dtype=np.float32)
    return [np.ascontiguousarray(x[:, i].transpose(0, 2, 3, 1)) for i in range(3)]


def score(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p >= .5, labels=[0, 1]).ravel()
    return dict(auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)),
                sensitivity=float(tp/(tp+fn)), specificity=float(tn/(tn+fp)),
                TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--source-per-class', type=int, default=200)
    pa.add_argument('--warmup-candidates', type=int, default=30)
    pa.add_argument('--strength', type=float, default=.5)
    pa.add_argument('--max-channel-shift-sd', type=float, default=.5)
    pa.add_argument('--batch-size', type=int, default=16)
    pa.add_argument('--seed', type=int, default=2026)
    pa.add_argument('--output', default='runs/lndb_experiment18_online_alignment')
    args = pa.parse_args()
    if args.source_per_class < 2 or args.warmup_candidates < 1:
        pa.error('Invalid sample counts')
    if not (0 <= args.strength <= 1) or args.max_channel_shift_sd <= 0:
        pa.error('Strength must be [0,1] and max shift must be positive')

    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn

    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Will not overwrite existing results: {out}')
    out.mkdir(parents=True, exist_ok=True)
    src_dir = Path('data/mgi_inputs_v2_safe')
    tgt_dir = Path('data/LNDb/mgi_candidate_level_43')
    src_x = np.load(src_dir / 'inputs.npy', mmap_mode='r')
    tgt_x = np.load(tgt_dir / 'inputs.npy', mmap_mode='r')
    tgt_meta = pd.read_csv(tgt_dir / 'metadata.csv')
    y = tgt_meta['class_label'].to_numpy(dtype=int)
    if len(tgt_x) != len(tgt_meta) or tgt_x.shape[1:] != (3,6,20,20):
        raise ValueError('Unexpected LNDb inputs/metadata dimensions')
    scan_ids = sorted(tgt_meta.LNDbID.unique().tolist())
    groups = {s: np.where(tgt_meta.LNDbID.to_numpy() == s)[0] for s in scan_ids}
    source_p = np.full((len(y),5), np.nan)
    adapted_p = np.full((len(y),5), np.nan)
    log = []

    for k in range(5):
        tf.keras.backend.clear_session()
        manifest = pd.read_csv(f'data/mgi_scan_subset_20pct_cv/fold{k}.csv')
        train = manifest[manifest['split'].eq('train')]
        sampled = []
        rng = np.random.default_rng(args.seed + k)
        for cls in (0,1):
            rows = train.loc[train['class'].eq(cls), 'row'].to_numpy(dtype=np.int64)
            if len(rows) < args.source_per_class:
                raise RuntimeError(f'Fold {k}: only {len(rows)} train rows in class {cls}')
            sampled.append(rng.choice(rows, size=args.source_per_class, replace=False))
        selected = np.concatenate(sampled)
        rng.shuffle(selected)

        model = build_mgi_cnn(paper_settings=True)
        model.load_weights(f'runs/mgi_tf2_scan20_paper_cv/fold{k}/manifest_subset/final.weights.h5')
        fusion = model.get_layer('elementwise_stream_fusion')
        extractor = tf.keras.Model(model.inputs, fusion.output)
        classifier = tf.keras.Model(fusion.output, model.output)

        # Source profile based on source TRAIN features, not LNDb labels.
        source_sum = np.zeros(256, np.float64)
        source_sq_sum = np.zeros(256, np.float64)
        n_src_locations = 0
        for chunk in np.array_split(selected, int(np.ceil(len(selected)/args.batch_size))):
            feat = extractor(views(src_x, chunk), training=False).numpy().astype(np.float64)
            source_sum += feat.sum(axis=(0,1,2))
            source_sq_sum += (feat*feat).sum(axis=(0,1,2))
            n_src_locations += int(np.prod(feat.shape[:3]))
        mu_s = source_sum/n_src_locations
        std_s = np.sqrt(np.maximum(source_sq_sum/n_src_locations - mu_s**2, 1e-8))
        # Past target features only; no LNDb labels used.
        past_sum = np.zeros(256,np.float64)
        past_n = 0
        for i, sid in enumerate(scan_ids, 1):
            rows = groups[sid]
            feat_parts = []
            for chunk in np.array_split(rows, int(np.ceil(len(rows)/args.batch_size))):
                feat_parts.append(extractor(views(tgt_x,chunk),training=False).numpy())
            feat = np.concatenate(feat_parts, axis=0)
            raw_logit = classifier(feat, training=False).numpy().reshape(-1)
            source_p[rows,k] = tf.sigmoid(raw_logit).numpy()
            active = past_n >= args.warmup_candidates
            if active:
                mu_t = past_sum / past_n
                delta = np.clip(mu_s - mu_t,
                                -args.max_channel_shift_sd*std_s,
                                args.max_channel_shift_sd*std_s)
                corrected_feat = feat + (args.strength*delta).astype(np.float32)[None,None,None,:]
                aligned_logit = classifier(corrected_feat,training=False).numpy().reshape(-1)
                adapted_p[rows,k] = tf.sigmoid(aligned_logit).numpy()
                normalized_shift = float(np.sqrt(np.mean(((mu_t-mu_s)/std_s)**2)))
            else:
                adapted_p[rows,k] = source_p[rows,k]
                normalized_shift = None
            # Only AFTER predictions, update memory with this CT's unadapted features.
            past_sum += feat.astype(np.float64).sum(axis=(0,1,2))
            past_n += int(np.prod(feat.shape[:3]))
            log.append(dict(fold=k, scan_step=i, LNDbID=sid,
                            candidates=len(rows), prior_candidates=sum(len(groups[s]) for s in scan_ids[:i-1]),
                            adaptation_applied=bool(active),
                            normalized_mean_shift=normalized_shift))
        print(f'Fold {k}: source profile {len(selected)} balanced candidates; scanned {len(scan_ids)} CTs',flush=True)
        del classifier,extractor,model
        tf.keras.backend.clear_session()
        gc.collect()

    if not np.isfinite(source_p).all() or not np.isfinite(adapted_p).all():
        raise RuntimeError('Missing predictions')
    src = source_p.mean(axis=1)
    online = adapted_p.mean(axis=1)
    output = tgt_meta.copy()
    output['source_only'] = src
    output['online_feature_alignment'] = online
    for k in range(5):
        output[f'source_fold{k}'] = source_p[:,k]
        output[f'online_fold{k}'] = adapted_p[:,k]
    output.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(log).to_csv(out/'adaptation_log.csv',index=False)
    report = dict(source=score(y,src), online_feature_alignment=score(y,online),
                  n_scans=len(scan_ids), n_candidates=len(y),
                  n_scans_aligned=sum(r['adaptation_applied'] for r in log if r['fold'] == 0),
                  mean_abs_probability_shift=float(np.mean(np.abs(online-src))),
                  params=vars(args), caution='Source profile is class balanced; target candidate selection differs. No LNDb labels used for adaptation. This is a diagnostic prequential feature-mean alignment, not proven scanner adaptation.')
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print('\nSource-only:', report['source'])
    print('Online feature alignment:', report['online_feature_alignment'])
    print('Mean |probability change|:', report['mean_abs_probability_shift'])
    print('Saved:',out.resolve())

if __name__ == '__main__':
    main()
