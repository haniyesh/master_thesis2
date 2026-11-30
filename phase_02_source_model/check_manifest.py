"""Validate a Phase 2 patch manifest and its .npy files without training."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED = {'patch_path', 'label', 'patient_id'}


def check_manifest(manifest, patch_size=32, limit=None):
    manifest = Path(manifest).expanduser().resolve()
    df = pd.read_csv(manifest)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Manifest has no rows")
    labels = pd.to_numeric(df['label'], errors='raise').astype(int)
    if not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary: 0=negative, 1=positive")
    if df['patient_id'].isna().any():
        raise ValueError("patient_id contains empty values")

    rows = df if limit is None else df.head(limit)
    missing_paths, bad_shapes, bad_values = [], [], []
    expected = (patch_size, patch_size, patch_size)
    for row in rows.itertuples(index=False):
        p = Path(row.patch_path).expanduser()
        if not p.is_absolute():
            p = manifest.parent / p
        if not p.is_file():
            missing_paths.append(str(p))
            continue
        try:
            a = np.load(p, mmap_mode='r')
        except Exception as e:
            bad_values.append(f"{p}: cannot load ({e})")
            continue
        if a.shape != expected:
            bad_shapes.append(f"{p}: found {a.shape}, expected {expected}")
        elif not np.isfinite(a).all():
            bad_values.append(f"{p}: contains NaN or infinity")
        elif a.min() < -1e-5 or a.max() > 1.00001:
            bad_values.append(f"{p}: values outside expected normalized [0,1] range; min={a.min()}, max={a.max()}")

    print(f"Manifest: {manifest}")
    print(f"Rows: {len(df)} (checked patch files: {len(rows)})")
    print(f"Unique patients: {df.patient_id.nunique()}")
    print(f"Class counts (0=negative, 1=positive): {labels.value_counts().sort_index().to_dict()}")
    if missing_paths or bad_shapes or bad_values:
        for group_name, errors in [('Missing files', missing_paths), ('Wrong shapes', bad_shapes), ('Invalid data', bad_values)]:
            if errors:
                print(f"\n{group_name} (showing up to 10):")
                print('\n'.join(errors[:10]))
        return False
    print("PASS: checked manifest rows and patch arrays meet the expected contract.")
    if limit is not None and len(rows) < len(df):
        print("Note: only a sample of patch files was checked; run without --limit for full validation.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='CSV containing patch_path,label,patient_id')
    parser.add_argument('--patch-size', type=int, default=32)
    parser.add_argument('--limit', type=int, default=None, help='Optional number of initial rows to inspect')
    args = parser.parse_args()
    raise SystemExit(0 if check_manifest(args.manifest, args.patch_size, args.limit) else 1)


if __name__ == '__main__':
    main()
