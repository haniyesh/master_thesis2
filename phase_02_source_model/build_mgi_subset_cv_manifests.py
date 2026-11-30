"""Create reproducible scan-level five-fold manifests from the selected subset."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATASET = Path('data/mgi_inputs_v2_safe')
SUBSET = Path('data/mgi_scan_subset_20pct_manifest.csv')
OUT = Path('data/mgi_scan_subset_20pct_cv')
SEED = 2026


def main():
    meta = pd.read_csv(DATASET / 'metadata.csv')
    selected = pd.read_csv(SUBSET)
    selected_scans = set(selected.seriesuid.astype(str))
    if len(selected_scans) != 178:
        raise ValueError(f'Expected 178 selected scans, found {len(selected_scans)}')

    scan_order = [uid for uid in pd.unique(meta.seriesuid.astype(str)) if uid in selected_scans]
    edges = np.linspace(0, len(scan_order), num=6, dtype=np.int64)
    fold_by_scan = {
        uid: fold
        for fold in range(5)
        for uid in scan_order[edges[fold]:edges[fold + 1]]
    }

    selected_rows = meta[meta.seriesuid.astype(str).isin(selected_scans)].copy()
    selected_rows.insert(0, 'row', selected_rows.index.astype(np.int64))
    selected_rows['fold'] = selected_rows.seriesuid.astype(str).map(fold_by_scan)
    selected_rows['split'] = np.where(selected_rows['fold'] == 0, 'validation', 'train')
    cols = ['row', 'split', 'seriesuid', 'coordX', 'coordY', 'coordZ', 'class', 'positive_raw_index']

    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for fold in range(5):
        part = selected_rows.copy()
        part['split'] = np.where(part['fold'] == fold, 'validation', 'train')
        path = OUT / f'fold{fold}.csv'
        part[cols].to_csv(path, index=False)
        val = part[part['fold'] == fold]
        train = part[part['fold'] != fold]
        if set(train.seriesuid) & set(val.seriesuid):
            raise AssertionError('scan leakage across fold')
        summaries.append({
            'fold': fold,
            'train_scans': int(train.seriesuid.nunique()),
            'validation_scans': int(val.seriesuid.nunique()),
            'train_candidates': int(len(train)),
            'validation_candidates': int(len(val)),
            'train_positive': int(train['class'].sum()),
            'validation_positive': int(val['class'].sum()),
            'manifest': str(path),
        })
    report = {
        'dataset': str(DATASET), 'selected_manifest': str(SUBSET),
        'selected_scans': len(selected_scans), 'split': 'contiguous scan-order five-fold split, matching the paper-port protocol',
        'folds': 5, 'seed': SEED, 'fold_summaries': summaries,
    }
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
