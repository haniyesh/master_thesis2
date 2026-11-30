"""Compute a scan-subset CPM using the LUNA16 coordinate-based FROC protocol.

This is a diagnostic subset score, not the official 888-scan LUNA16 CPM.
Prediction CSV must contain seriesuid, coordX, coordY, coordZ and either
probability or score columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from phase_06_evaluation.evaluate_luna16_froc import (
    OFFICIAL_GRID, POINTS, build_froc_vectors, candidate_rows_by_scan,
    compute_froc, read_csv, read_scan_ids,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', required=True)
    p.add_argument('--excluded', required=True)
    p.add_argument('--seriesuids', required=True)
    p.add_argument('--predictions', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--bootstrap-samples', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(a.predictions)
    if not rows:
        raise ValueError('Predictions file is empty')
    if 'probability' not in rows[0] and 'score' not in rows[0]:
        raise ValueError('Predictions need a probability or score column')
    prediction_path = out / 'validation_predictions_luna_format.csv'
    with prediction_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['seriesuid', 'coordX', 'coordY', 'coordZ', 'probability'])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'seriesuid': row['seriesuid'], 'coordX': row['coordX'],
                'coordY': row['coordY'], 'coordZ': row['coordZ'],
                'probability': row.get('probability', row.get('score')),
            })

    full_order = read_scan_ids(a.seriesuids)
    requested_scans = {str(row['seriesuid']) for row in rows}
    unknown = requested_scans - set(full_order)
    if unknown:
        raise ValueError(f'Predictions contain {len(unknown)} scan IDs absent from seriesuids.csv')
    scan_ids = [uid for uid in full_order if uid in requested_scans]
    predictions = candidate_rows_by_scan(prediction_path, set(scan_ids), max_marks=100)
    included, excluded = defaultdict(list), defaultdict(list)
    for row in read_csv(a.annotations):
        if row['seriesuid'] in requested_scans:
            included[row['seriesuid']].append(row)
    for row in read_csv(a.excluded):
        if row['seriesuid'] in requested_scans:
            excluded[row['seriesuid']].append(row)

    gt, scores, scan_for_item, ignored, counts = build_froc_vectors(
        predictions, included, excluded, scan_ids)
    fps, sensitivity, _ = compute_froc(gt, scores, ignored, len(scan_ids), counts['reference_nodules'])
    grid_sensitivity = np.interp(OFFICIAL_GRID, fps, sensitivity)
    values = np.asarray([grid_sensitivity[np.argmin(np.abs(OFFICIAL_GRID - x))] for x in POINTS])
    cpm = float(values.mean())

    rng = np.random.RandomState(a.seed)
    per_scan = {uid: np.flatnonzero(scan_for_item == uid) for uid in scan_ids}
    boot = []
    for _ in range(a.bootstrap_samples):
        sampled = rng.choice(scan_ids, size=len(scan_ids), replace=True)
        idx = np.concatenate([per_scan[uid] for uid in sampled])
        nodules = int(gt[idx].sum())
        if nodules <= 0:
            continue
        bfps, bsens, _ = compute_froc(gt[idx], scores[idx], ignored[idx], len(scan_ids), nodules)
        bgrid = np.interp(OFFICIAL_GRID, bfps, bsens)
        bvalues = [bgrid[np.argmin(np.abs(OFFICIAL_GRID - x))] for x in POINTS]
        boot.append(float(np.mean(bvalues)))
    ci = None
    if boot:
        ordered = np.sort(boot)
        ci = [float(ordered[math.floor(.025 * len(ordered))]),
              float(ordered[min(math.floor(.975 * len(ordered)), len(ordered) - 1)])]

    result = {
        **counts,
        'num_scans': len(scan_ids),
        'num_candidates_after_100_mark_cap': sum(map(len, predictions.values())),
        'cpm_subset_diagnostic': cpm,
        'sensitivities_at_fp_per_scan': {str(x): float(y) for x, y in zip(POINTS, values)},
        'bootstrap_samples_requested': a.bootstrap_samples,
        'bootstrap_samples_used': len(boot),
        'bootstrap_seed': a.seed,
        'cpm_subset_95pct_percentile_ci': ci,
        'note': 'Subset CPM using official coordinate matching/cap/bootstrap rules; not comparable to the official 888-scan CPM.',
    }
    (out / 'luna16_subset_froc_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    with (out / 'luna16_subset_froc_points.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fp_per_scan', 'sensitivity'])
        writer.writerows(zip(POINTS, values))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
