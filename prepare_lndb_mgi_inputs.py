"""Prepare 43 LNDb annotated findings for MGI-CNN candidate-level evaluation.

This is a label-informed *finding classification* evaluation, NOT an
independent candidate-detector / FP-per-scan evaluation. No model fitting.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
from numpy.lib.format import open_memmap
from phase_02_source_model.prepare_mgi_inputs import crop_pad, make_three_views, norm_hu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path.home()/'master_thesis2/data/LNDb')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--max-outside', type=int, default=0)
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    out=(args.out or root/'mgi_candidate_level_43').expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'Output folder nonempty: {out} (will not overwrite)')
    scans=pd.read_csv(root/'lndb_eligible_scans.csv')
    gt=pd.read_csv(root/'lndb_eligible_ground_truth.csv')
    required={'LNDbID','FindingID','x','y','z','Nodule','AgrLevel'}
    if not required.issubset(gt.columns):
        raise SystemExit(f'Ground truth missing columns: {sorted(required-set(gt.columns))}')
    if gt['Nodule'].isna().any() or not gt['Nodule'].isin([0,1]).all():
        raise SystemExit('Unexpected missing or nonbinary Nodule labels')
    paths={int(r.LNDbID):Path(r.mhd_path) for r in scans.itertuples(index=False)}
    if not set(gt.LNDbID.astype(int)).issubset(paths):
        raise SystemExit('GT refers to a scan not in eligible scans')
    # Preflight *before* writing any output: physical coordinate system is
    # (x,y,z) in SimpleITK's physical frame (usually LPS for MHD images).
    preflight=[]
    for ident, subset in gt.groupby('LNDbID',sort=True):
        img=sitk.ReadImage(str(paths[int(ident)]))
        size=np.asarray(img.GetSize(),dtype=int)  # xyz
        for idx, r in subset.iterrows():
            ci=np.asarray(img.TransformPhysicalPointToContinuousIndex((float(r.x),float(r.y),float(r.z))))
            valid=bool(np.all(ci>=-0.5) and np.all(ci<size-0.5))
            preflight.append((idx, int(ident), *ci, valid))
        del img
    checks=pd.DataFrame(preflight,columns=['gt_index','LNDbID','ci_x','ci_y','ci_z','in_bounds'])
    outside=int((~checks.in_bounds).sum())
    print(f'Coordinate preflight: {len(checks)} findings, {outside} out of bounds')
    if outside>args.max_outside:
        print(checks[~checks.in_bounds].head(15).to_string(index=False))
        raise SystemExit('STOP: coordinates incompatible with CT geometry; do not create patches until resolved')
    if outside:
        raise SystemExit('STOP: any out-of-bounds finding prevents reliable evaluation')
    # Source preprocessing performs intensity clipping and three views with
    # no spatial resampling; preserve that for a like-for-like evaluation.
    out.mkdir(parents=True,exist_ok=True)
    gt=gt.reset_index(drop=True)
    mm=open_memmap(out/'inputs.npy',mode='w+',dtype='float32',shape=(len(gt),3,6,20,20))
    result=[]
    for si,(ident, subset) in enumerate(gt.groupby('LNDbID',sort=True),1):
        img=sitk.ReadImage(str(paths[int(ident)]))
        a=sitk.GetArrayFromImage(img)
        vol=norm_hu(a)
        del a
        size=np.asarray(img.GetSize(),dtype=int)
        for row_idx,r in subset.iterrows():
            ci=np.asarray(img.TransformPhysicalPointToContinuousIndex((float(r.x),float(r.y),float(r.z))))
            xyz=np.rint(ci).astype(int)
            if np.any(xyz<0) or np.any(xyz>=size):
                raise RuntimeError(f'Center out of bounds: LNDbID={ident}, row={row_idx}, voxel={xyz}')
            zyx=xyz[::-1]
            patch=crop_pad(vol,zyx)
            mm[row_idx]=make_three_views(patch)
            result.append(dict(row_index=row_idx,LNDbID=int(ident),FindingID=r.FindingID,
                 class_label=int(r.Nodule),AgrLevel=int(r.AgrLevel),
                 x_mm=float(r.x),y_mm=float(r.y),z_mm=float(r.z),
                 center_z=int(zyx[0]),center_y=int(zyx[1]),center_x=int(zyx[2]),
                 source_mhd=str(paths[int(ident)])))
        del vol,img
        print(f'Processed {si}/{len(paths)} CTs | {len(result)}/{len(gt)} findings',flush=True)
    mm.flush()
    metadata=pd.DataFrame(result).sort_values('row_index')
    metadata.to_csv(out/'metadata.csv',index=False)
    print('SUCCESS',mm.shape,'labels=',metadata.class_label.value_counts().to_dict())
    print('Inputs:',out/'inputs.npy')
    print('Metadata:',out/'metadata.csv')
    print('WARNING: GT-derived finding locations. Candidate-level classification ONLY; no FP/scan or CPM.')

if __name__=='__main__': main()
