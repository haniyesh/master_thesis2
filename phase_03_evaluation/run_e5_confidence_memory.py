"""Build per-fold confidence-prioritized balanced pseudo-label memory batches."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def keep_top(memory, item, capacity):
    memory.append(item)
    memory.sort(key=lambda x: x['confidence'], reverse=True)
    del memory[capacity:]


def main():
    root = Path('runs/mgi_tf2_scan20_paper_cv')
    source = root / 'E4_class_aware_filter/oof_e4_pseudo_labels.csv'
    out_dir = root / 'E5_confidence_memory'
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(source)
    batches = []
    fold_summaries = {}

    # Memory is fold-local. Use a 20% positive buffer and 80% negative buffer;
    # each update batch contains 4 positive and 12 negative pseudo-labels.
    for fold, frame in pred.sort_values('dataset_row').groupby('fold', sort=True):
        positive_memory = []
        negative_memory = []
        update_id = 0
        frame = frame.sort_values('dataset_row')
        for row in frame.itertuples(index=False):
            if row.pseudo_label < 0:
                continue
            item = {
                'dataset_row': int(row.dataset_row),
                'pseudo_label': int(row.pseudo_label),
                'confidence': float(row.score if row.pseudo_label == 1 else 1.0 - row.score),
            }
            if row.pseudo_label == 1:
                keep_top(positive_memory, item, 20)
            else:
                keep_top(negative_memory, item, 80)

            while len(positive_memory) >= 4 and len(negative_memory) >= 12:
                update_id += 1
                chosen_pos = positive_memory[:4]
                chosen_neg = negative_memory[:12]
                positive_memory = positive_memory[4:]
                negative_memory = negative_memory[12:]
                for sample in chosen_pos + chosen_neg:
                    batches.append({
                        'fold': int(fold),
                        'update_batch': update_id,
                        **sample,
                    })

        fold_summaries[str(int(fold))] = {
            'update_batches': update_id,
            'pseudo_positive_buffer_remaining': len(positive_memory),
            'pseudo_negative_buffer_remaining': len(negative_memory),
        }

    memory = pd.DataFrame(batches, columns=['fold', 'update_batch', 'dataset_row', 'pseudo_label', 'confidence'])
    memory.to_csv(out_dir / 'memory_update_rows.csv', index=False)
    summary = {
        'method': 'E5 per-fold confidence-prioritized balanced pseudo-label memory',
        'memory_capacity': 100,
        'positive_capacity': 20,
        'negative_capacity': 80,
        'update_batch_size': 16,
        'positive_per_update': 4,
        'negative_per_update': 12,
        'retention_policy': 'keep the highest-confidence candidates in each class buffer',
        'ordering': 'dataset row order within each held-out fold',
        'updates_per_fold': {k: v['update_batches'] for k, v in fold_summaries.items()},
        'total_update_batches': int(sum(v['update_batches'] for v in fold_summaries.values())),
        'pseudo_labeled_rows_selected': int(len(memory)),
        'selected_unique_rows': int(memory.dataset_row.nunique() if len(memory) else 0),
        'weights_updated': False,
        'fold_details': fold_summaries,
        'output': str(out_dir / 'memory_update_rows.csv'),
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
