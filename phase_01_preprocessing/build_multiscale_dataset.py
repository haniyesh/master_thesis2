"""Build 24^3 and 40^3 crops for the existing 32^3 candidate manifest.

The 24^3/40^3 crops are stored as uint8 to control disk use. Their source
values are normalized to [0,1]; training converts them back to float32 / 255.
This is a small quantization step (about 5.5 HU per level over [-1000,400]).
The existing 32^3 float32 patches are reused and never overwritten.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from phase_01_preprocessing.preprocess import read_mhd, normalize_hu, extract_candidate_from_normalized


def build_multiscale(data_dir, base_manifest, out_dir, hu_min=-1000.0, hu_max=400.0, limit_per_class=None, seed=42):
    data_dir = Path(data_dir).expanduser().resolve()
    base_manifest = Path(base_manifest).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    df = pd.read_csv(base_manifest)
    required = {'patch_path', 'label', 'patient_id', 'seriesuid', 'coordX', 'coordY', 'coordZ'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Base manifest missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Base manifest is empty")
    for c in ('label', 'coordX', 'coordY', 'coordZ'):
        df[c] = pd.to_numeric(df[c], errors='raise')
    if not set(df.label.astype(int).unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1")
    if limit_per_class is not None:
        pieces = [df[df.label.astype(int) == label].sample(
            n=min(int(limit_per_class), int((df.label.astype(int) == label).sum())),
            random_state=seed + label
        ) for label in (0, 1)]
        df = pd.concat(pieces).sort_index()
        print(f"PILOT MODE: selected {len(df)} candidates; do not use for final training/evaluation")
    df['patch_path'] = df.patch_path.map(
        lambda p: str((base_manifest.parent / Path(p)).resolve())
        if not Path(p).is_absolute() else str(Path(p).resolve())
    )
    for p in df.patch_path.head(3):
        if not Path(p).is_file():
            raise FileNotFoundError(f"Existing 32^3 patch not found: {p}")

    out_dir.mkdir(parents=True, exist_ok=True)
    p24_dir, p40_dir = out_dir / 'patches24', out_dir / 'patches40'
    p24_dir.mkdir(); p40_dir.mkdir()
    scan_paths = {}
    for p in data_dir.rglob('*.mhd'):
        if p.stem in scan_paths:
            raise ValueError(f"Duplicate MHD scan ID: {p.stem}")
        scan_paths[p.stem] = p

    rows = []
    groups = list(df.groupby('seriesuid', sort=False))
    for group_i, (series_id, group) in enumerate(groups, start=1):
        scan_path = scan_paths.get(str(series_id))
        if scan_path is None:
            raise FileNotFoundError(f"No .mhd scan for seriesuid={series_id}")
        raw, image = read_mhd(scan_path)
        volume = normalize_hu(raw, low=hu_min, high=hu_max)
        for index, row in group.iterrows():
            xyz = (row.coordX, row.coordY, row.coordZ)
            stem = f"{int(index):07d}.npy"
            d24, d40 = p24_dir / str(series_id), p40_dir / str(series_id)
            d24.mkdir(parents=True, exist_ok=True); d40.mkdir(parents=True, exist_ok=True)
            a24 = extract_candidate_from_normalized(volume, image, xyz, size=24)
            a40 = extract_candidate_from_normalized(volume, image, xyz, size=40)
            # Normalized [0,1] intensity quantization; avoid retaining 2 huge float32 sets.
            np.save(d24 / stem, np.rint(a24 * 255.0).astype(np.uint8))
            np.save(d40 / stem, np.rint(a40 * 255.0).astype(np.uint8))
            rows.append({
                'patch24_path': str(d24 / stem),
                'patch32_path': str(row.patch_path),
                'patch40_path': str(d40 / stem),
                'label': int(row.label),
                'patient_id': str(row.patient_id),
                'seriesuid': str(series_id),
                'coordX': float(row.coordX), 'coordY': float(row.coordY), 'coordZ': float(row.coordZ),
            })
        if group_i % 25 == 0 or group_i == len(groups):
            print(f"Processed scans {group_i}/{len(groups)}; candidates={len(rows)}")

    manifest = out_dir / 'manifest_multiscale.csv'
    pd.DataFrame(rows).to_csv(manifest, index=False)
    print(f"Wrote {len(rows)} aligned candidates to {manifest}")
    print(f"Class counts: {pd.Series([r['label'] for r in rows]).value_counts().sort_index().to_dict()}")
    print("Note: 24^3 and 40^3 crops are uint8-quantized; 32^3 float32 patches are reused unchanged.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data')
    p.add_argument('--base-manifest', default='data/patch_dataset/manifest.csv')
    p.add_argument('--out-dir', default='data/patch_dataset_multiscale')
    p.add_argument('--hu-min', type=float, default=-1000.0)
    p.add_argument('--hu-max', type=float, default=400.0)
    p.add_argument('--limit-per-class', type=int, default=None,
                   help='Small extraction pilot only; not for final training/evaluation')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    build_multiscale(a.data_dir, a.base_manifest, a.out_dir, a.hu_min, a.hu_max,
                     a.limit_per_class, a.seed)


if __name__ == '__main__':
    main()
