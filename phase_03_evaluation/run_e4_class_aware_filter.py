"""Apply fixed class-aware pseudo-label gates to E3 predictions.

Filtering never reads target labels. Labels are joined only after pseudo-labels
and acceptance decisions have been written, for a descriptive precision check.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    root = Path('runs/mgi_tf2_scan20_paper_cv')
    e3_path = root / 'E3_augmentation_disagreement/oof_e3_predictions.csv'
    e2_path = root / 'E2_rotation_tta/oof_mc_predictions.csv'
    dataset_meta = Path('data/mgi_inputs_v2_safe/metadata.csv')
    out_dir = root / 'E4_class_aware_filter'
    out_dir.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(e3_path)
    e2 = pd.read_csv(e2_path, usecols=['dataset_row', 'mc_tta_predictive_variance'])
    pred = pred.merge(e2, on='dataset_row', how='left', validate='one_to_one')
    if pred.mc_tta_predictive_variance.isna().any():
        raise ValueError('Missing E2 uncertainty values')

    pos_threshold = 0.90
    neg_threshold = 0.10
    max_mc_variance = 0.05
    max_aug_disagreement = 0.05
    stable = (
        (pred.mc_tta_predictive_variance <= max_mc_variance)
        & (pred.augmentation_disagreement_variance <= max_aug_disagreement)
    )
    confident_positive = stable & (pred.score >= pos_threshold)
    confident_negative = stable & (pred.score <= neg_threshold)
    pred['pseudo_label'] = np.select(
        [confident_positive, confident_negative], [1, 0], default=-1
    ).astype(np.int8)
    pred['pseudo_label_status'] = np.select(
        [confident_positive, confident_negative],
        ['confident_positive', 'confident_negative'],
        default='uncertain',
    )
    pred['accepted_for_memory'] = pred.pseudo_label >= 0

    # Label join is intentionally after the predictions and gates are fixed.
    target_labels = pd.read_csv(dataset_meta, usecols=['class'])['class']
    pred['label_for_posthoc_audit_only'] = target_labels.iloc[pred.dataset_row.to_numpy()].to_numpy()
    pred.to_csv(out_dir / 'oof_e4_pseudo_labels.csv', index=False)

    accepted = pred[pred.accepted_for_memory]
    pos = accepted[accepted.pseudo_label == 1]
    neg = accepted[accepted.pseudo_label == 0]
    summary = {
        'method': 'E4 fixed class-aware confidence and uncertainty filter',
        'thresholds': {
            'pseudo_positive_probability_at_least': pos_threshold,
            'pseudo_negative_probability_at_most': neg_threshold,
            'mc_tta_variance_at_most': max_mc_variance,
            'augmentation_disagreement_variance_at_most': max_aug_disagreement,
        },
        'rows': int(len(pred)),
        'accepted_for_memory': int(len(accepted)),
        'accepted_fraction': float(len(accepted) / max(len(pred), 1)),
        'confident_positive_count': int(len(pos)),
        'confident_negative_count': int(len(neg)),
        'uncertain_count': int((~pred.accepted_for_memory).sum()),
        'posthoc_candidate_label_precision': {
            'pseudo_positive_precision': float((pos.label_for_posthoc_audit_only == 1).mean()) if len(pos) else None,
            'pseudo_negative_accuracy': float((neg.label_for_posthoc_audit_only == 0).mean()) if len(neg) else None,
            'note': 'Uses candidate CSV labels only after filtering; not lesion-level precision and not used to set gates.',
        },
        'weights_updated': False,
        'output': str(out_dir / 'oof_e4_pseudo_labels.csv'),
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
