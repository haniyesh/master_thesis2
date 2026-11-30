"""Extract candidate-centered 3D patches and write a training manifest.

Example pilot (5 positive + 5 negative):
  python -m phase_01_preprocessing.build_patch_dataset --data-dir data \
      --out-dir data/patch_pilot --limit-per-class 5

Full extraction (run only after the pilot is checked):
  python -m phase_01_preprocessing.build_patch_dataset --data-dir data \
      --out-dir data/patch_dataset
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tta.preprocess import read_mhd, normalize_hu, extract_candidate_from_normalized


def select_rows(frame, limit_per_class=None):
    """Optionally select equal small samples of each label for a pilot run."""
    if limit_per_class is None:
        return frame
    pieces = [frame[frame['class'].astype(int) == label].head(limit_per_class) for label in (0, 1)]
    return pd.concat(pieces).sort_index()


def build(data_dir, out_dir, patch_size=32, hu_min=-1000.0, hu_max=400.0,
          limit_per_class=None):
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    candidates_path = data_dir / 'annotations' / 'candidates.csv'
    if not candidates_path.is_file():
        raise FileNotFoundError(f'Candidates CSV not found: {candidates_path}')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'Output directory is not empty; choose a new path: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)
    patches_dir = out_dir / 'patches'
    patches_dir.mkdir()

    frame = pd.read_csv(candidates_path)
    required = {'seriesuid', 'coordX', 'coordY', 'coordZ', 'class'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Candidates CSV missing columns: {sorted(missing)}')
    labels = pd.to_numeric(frame['class'], errors='raise').astype(int)
    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError('Candidate class must contain only 0 and 1')
    frame['class'] = labels
    frame = select_rows(frame, limit_per_class)

    scan_paths = {}
    for p in data_dir.rglob('*.mhd'):
        if p.stem in scan_paths:
            raise ValueError(f'Duplicate MHD scan ID found: {p.stem}')
        scan_paths[p.stem] = p

    manifest_rows = []
    grouped = list(frame.groupby('seriesuid', sort=False))
    for group_index, (series_id, group) in enumerate(grouped, start=1):
        scan_path = scan_paths.get(str(series_id))
        if scan_path is None:
            raise FileNotFoundError(f'No MHD scan for candidate seriesuid={series_id}')
        raw_volume, image = read_mhd(scan_path)
        normalized_volume = normalize_hu(raw_volume, low=hu_min, high=hu_max)
        for candidate_index, row in group.iterrows():
            patch = extract_candidate_from_normalized(
                normalized_volume, image,
                (row['coordX'], row['coordY'], row['coordZ']),
                size=patch_size,
            )
            patch_path = patches_dir / str(series_id) / f'{candidate_index:07d}.npy'
            patch_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(patch_path, patch.astype(np.float32, copy=False))
            manifest_rows.append({
                'patch_path': str(patch_path),
                'label': int(row['class']),
                'patient_id': str(series_id),
                'seriesuid': str(series_id),
                'coordX': float(row['coordX']),
                'coordY': float(row['coordY']),
                'coordZ': float(row['coordZ']),
            })
        if group_index % 25 == 0 or group_index == len(grouped):
            print(f'Processed {group_index}/{len(grouped)} scans; patches={len(manifest_rows)}')

    manifest_path = out_dir / 'manifest.csv'
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    print(f'Wrote {len(manifest_rows)} patches to {patches_dir}')
    print(f'Manifest: {manifest_path}')
    print(f'Class counts: {pd.Series([r["label"] for r in manifest_rows]).value_counts().sort_index().to_dict()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--patch-size', type=int, default=32)
    parser.add_argument('--hu-min', type=float, default=-1000)
    parser.add_argument('--hu-max', type=float, default=400)
    parser.add_argument('--limit-per-class', type=int, default=None,
                        help='Pilot only: take this many examples from each class')
    args = parser.parse_args()
    build(args.data_dir, args.out_dir, args.patch_size, args.hu_min, args.hu_max, args.limit_per_class)


if __name__ == '__main__':
    main()
