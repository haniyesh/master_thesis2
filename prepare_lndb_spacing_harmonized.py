#!/usr/bin/env python3
"""Spacing-harmonized LNDb MGI-CNN inputs (candidate-level analysis only).

Samples local 28x42x42 patches in source-voxel physical spacing, using fixed
orientation matching each LNDb image. Never uses class labels to generate patches.
Labels are copied only for subsequent evaluation. Does not overwrite baseline.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
from numpy.lib.format import open_memmap
from phase_02_source_model.prepare_mgi_inputs import make_three_views, norm_hu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, default=Path.home()/'master_thesis2')
    parser.add_argument('--spacing', nargs=3, type=float, default=[0.703, 0.703, 1.250], metavar=('X','Y','Z'))
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    data_dir = project/'data/LNDb/mgi_candidate_level_43'
    out = (args.out or project/'data/LNDb/mgi_spacing_harmonized_43').expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'REFUSING overwrite: {out}')
    metadata = pd.read_csv(data_dir/'metadata.csv').sort_values('row_index').reset_index(drop=True)
    assert len(metadata) == 265, f'Expected 265 findings; got {len(metadata)}'
    assert metadata['row_index'].to_numpy().tolist() == list(range(len(metadata))), 'row_index not sequential'
    xyz_spacing = np.asarray(args.spacing, dtype=float)
    if not np.all(np.isfinite(xyz_spacing)) or np.any(xyz_spacing<=0):
        raise SystemExit('Spacing must be finite and positive')
    # MGI crop_pad() uses center voxel [z=14,y=21,x=21] in a 28x42x42 patch.
    size_xyz=(42,42,28)
    center_index=np.array([21.,21.,14.])
    out.mkdir(parents=True)
    array=open_memmap(out/'inputs.npy', mode='w+', dtype=np.float32,
                      shape=(len(metadata),3,6,20,20))
    metadata['harmonized_spacing_x_mm']=xyz_spacing[0]
    metadata['harmonized_spacing_y_mm']=xyz_spacing[1]
    metadata['harmonized_spacing_z_mm']=xyz_spacing[2]
    metadata['preprocess_variant']='physical_spacing_harmonized_linear'
    n=0
    for name, group in metadata.groupby('source_mhd', sort=False):
        path=Path(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        img=sitk.ReadImage(str(path))
        direction=np.asarray(img.GetDirection(),dtype=float).reshape(3,3)
        for row in group.itertuples(index=False):
            phys=np.asarray([row.x_mm,row.y_mm,row.z_mm], dtype=float)
            ix=np.asarray(img.TransformPhysicalPointToContinuousIndex(tuple(map(float, phys))))
            size=np.asarray(img.GetSize())
            if np.any(ix < -0.5) or np.any(ix > size-0.5):
                raise ValueError(f'Out-of-bounds: {path} row {row.row_index}')
            # Output image has the SAME orientation as source CT, but fixed physical spacing.
            # Its index [21,21,14] is exactly the annotated physical center.
            output_origin=phys - direction @ (center_index*xyz_spacing)
            patch_img=sitk.Resample(
                img, size_xyz, sitk.Transform(3,sitk.sitkIdentity),
                sitk.sitkLinear, tuple(output_origin.tolist()),
                tuple(xyz_spacing.tolist()), img.GetDirection(), -1000.0,
                sitk.sitkFloat32)
            patch=norm_hu(sitk.GetArrayFromImage(patch_img))
            assert patch.shape==(28,42,42), patch.shape
            views=make_three_views(patch)
            if not np.isfinite(views).all():
                raise RuntimeError(f'Nonfinite result row={row.row_index}')
            array[int(row.row_index)] = views
            n += 1
        print(f'{path.stem}: {n}/{len(metadata)}',flush=True)
    array.flush()
    metadata.to_csv(out/'metadata.csv', index=False)
    print(f'FINISHED: {array.shape} | spacing XYZ={xyz_spacing.tolist()} mm')
    print('Inputs:', out/'inputs.npy')
    print('Metadata:',out/'metadata.csv')
    print('Uses GT-selected locations only; candidate-level classification, NOT full detection.')
    print('Warning: physical resampling introduces interpolation/centering changes; effect cannot be attributed to spacing alone.')

if __name__ == '__main__':
    main()
