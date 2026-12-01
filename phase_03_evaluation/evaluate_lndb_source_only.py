#!/usr/bin/env python3
"""Evaluate frozen LUNA16 MGI-CNN checkpoints on LNDb labelled findings.

Candidate-level classification only; NOT detection, FP/scan or CPM.
Usage (from project root): python -m phase_03_evaluation.evaluate_lndb_source_only
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score


def get_labels(meta):
    for col in ('class_label', 'class', 'label', 'target', 'y', 'is_nodule'):
        if col in meta:
            values = pd.to_numeric(meta[col], errors='coerce')
            if values.notna().all() and set(values.unique()).issubset({0,1}):
                return values.astype(np.int64).to_numpy(), col
    raise ValueError(f'No binary 0/1 label column found. Metadata columns: {list(meta.columns)}')


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    out = dict(n=len(y), threshold=threshold, tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn),
        accuracy=accuracy_score(y,pred), balanced_accuracy=balanced_accuracy_score(y,pred),
        sensitivity=recall_score(y,pred,zero_division=0), specificity=float(tn/(tn+fp)) if tn+fp else float('nan'),
        precision=precision_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0))
    out['roc_auc'] = roc_auc_score(y,p) if len(np.unique(y))==2 else float('nan')
    out['pr_auc'] = average_precision_score(y,p) if len(np.unique(y))==2 else float('nan')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', default='data/LNDb/mgi_candidate_level_43')
    ap.add_argument('--weights-root', default='runs/mgi_tf2_scan20_paper_cv')
    ap.add_argument('--out-dir', default='runs/lndb_source_only_43')
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--threshold',type=float,default=0.5)
    ap.add_argument('--paper-settings',choices=['true','false'],default='true',help='Must match training configuration; cannot be inferred from weights!')
    ap.add_argument('--dropout',type=float,default=0.5,help='Must match checkpoint model topology.')
    args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    input_dir=(root / args.input_dir).resolve()
    weights_root=(root / args.weights_root).resolve()
    out_dir=(root / args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f'Output directory not empty: {out_dir} (move/rename before rerun)')
    path=input_dir/'inputs.npy'; metapath=input_dir/'metadata.csv'
    if not path.is_file() or not metapath.is_file():
        raise FileNotFoundError(f'Missing inputs.npy or metadata.csv in {input_dir}')
    x=np.load(path,mmap_mode='r')
    meta=pd.read_csv(metapath)
    if x.ndim!=5 or x.shape[1:]!=(3,6,20,20):
        raise ValueError(f'Unexpected input shape {x.shape}; expected [N,3,6,20,20]')
    if len(meta)!=len(x):
        raise ValueError(f'Metadata {len(meta)} rows differs from inputs {len(x)}')
    y,ycol=get_labels(meta)
    if not np.isfinite(x).all(): raise ValueError('NaN or inf in inputs')
    weight_paths=[weights_root/f'fold{k}'/'manifest_subset'/'final.weights.h5' for k in range(5)]
    missing=[str(p) for p in weight_paths if not p.is_file()]
    if missing: raise FileNotFoundError('Missing checkpoints: '+', '.join(missing))

    import tensorflow as tf
    from phase_02_source_model.model_tf2 import build_mgi_cnn
    print('TensorFlow:',tf.__version__)
    print('Samples:',len(y),'class counts:',dict(zip(*np.unique(y,return_counts=True))))
    print('paper_settings:',args.paper_settings,'(VERIFY against training command/script)')
    print('Using frozen BN inference and no adaptation; threshold:',args.threshold)
    out_dir.mkdir(parents=True)
    probs=[]
    rows=[]
    # Each input view: [6,20,20] -> [20,20,6] for Conv2D channels-last.
    for k,weights in enumerate(weight_paths):
        tf.keras.backend.clear_session()
        model=build_mgi_cnn(dropout=args.dropout,paper_settings=args.paper_settings=='true')
        model.load_weights(str(weights))
        fold_p=np.empty(len(y),dtype=np.float64)
        for start in range(0,len(y),args.batch_size):
            end=min(len(y),start+args.batch_size)
            batch=np.asarray(x[start:end],dtype=np.float32)
            inputs=[np.transpose(batch[:,v],(0,2,3,1)) for v in range(3)]
            logits=np.asarray(model(inputs,training=False)).reshape(-1)
            fold_p[start:end]=tf.math.sigmoid(logits).numpy()
        if not np.isfinite(fold_p).all():raise RuntimeError(f'Nonfinite predictions fold {k}')
        probs.append(fold_p)
        rows.append({'model':f'fold{k}',**metrics(y,fold_p,args.threshold)})
        print(f'Fold {k}: AUC={rows[-1]["roc_auc"]:.4f}, sensitivity={rows[-1]["sensitivity"]:.4f}, specificity={rows[-1]["specificity"]:.4f}',flush=True)
        del model
    probs=np.stack(probs,axis=1)
    ensemble=probs.mean(axis=1)
    rows.append({'model':'ensemble_mean_probability',**metrics(y,ensemble,args.threshold)})
    pred=meta.copy()
    for k in range(5):pred[f'p_fold{k}']=probs[:,k]
    pred['p_ensemble']=ensemble
    pred['pred_ensemble']=(ensemble>=args.threshold).astype(int)
    pred.to_csv(out_dir/'predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(out_dir/'metrics.csv',index=False)
    print('\nENSEMBLE:',rows[-1]);print('Saved:',out_dir/'predictions.csv',out_dir/'metrics.csv')
    print('IMPORTANT: Ground-truth-selected LNDb finding classification only. No FP/scan or CPM.')

if __name__=='__main__':main()
