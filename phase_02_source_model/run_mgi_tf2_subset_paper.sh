#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=/home/haniye/master_thesis2
DATASET_DIR=data/mgi_inputs_v2_safe
SUBSET_MANIFEST=data/mgi_scan_subset_20pct_manifest.csv
FOLD_MANIFEST_DIR=data/mgi_scan_subset_20pct_cv
OUTPUT_DIR=runs/mgi_tf2_scan20_paper_cv
LOG_DIR=logs

cd "$PROJECT_DIR"
if [[ -e "$OUTPUT_DIR" ]]; then
  echo "Refusing to overwrite existing output: $OUTPUT_DIR" >&2
  exit 2
fi
mkdir -p "$LOG_DIR"

source ./activate_tf_gpu.sh
python -m phase_02_source_model.build_mgi_subset_cv_manifests
mkdir -p "$OUTPUT_DIR"

for fold in 0 1 2 3 4; do
  python -u -m phase_02_source_model.train_mgi_tf2_paper_subset \
    --dataset-dir "$DATASET_DIR" \
    --manifest "$FOLD_MANIFEST_DIR/fold$fold.csv" \
    --cv-fold "$fold" \
    --epochs 40 \
    --batch-size 128 \
    --out-dir "$OUTPUT_DIR/fold$fold" \
    2>&1 | tee "$LOG_DIR/mgi_tf2_subset_paper_fold$fold.log"
done

python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path('runs/mgi_tf2_scan20_paper_cv')
files = [root / f'fold{i}/manifest_subset/validation_scores.csv' for i in range(5)]
parts = [pd.read_csv(p) for p in files]
oof = pd.concat(parts, ignore_index=True)
selected = pd.read_csv('data/mgi_scan_subset_20pct_manifest.csv')
expected = set(selected['row'].astype(int))
actual = set(oof['dataset_row'].astype(int))
if oof['dataset_row'].duplicated().any() or actual != expected:
    raise SystemExit('OOF predictions do not cover every selected candidate exactly once')
oof.to_csv(root / 'oof_validation_scores.csv', index=False)
print(f'Saved out-of-fold predictions for {len(oof)} candidates across {oof.seriesuid.nunique()} scans.')
PY

/home/haniye/.pyenv/versions/3.12.11/bin/python -m phase_03_evaluation.evaluate_luna16_froc_subset \
  --annotations data/annotations/annotations.csv \
  --excluded data/annotations/annotations_excluded.csv \
  --seriesuids data/annotations/seriesuids.csv \
  --predictions "$OUTPUT_DIR/oof_validation_scores.csv" \
  --out-dir "$OUTPUT_DIR/evaluation"
