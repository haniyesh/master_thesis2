#!/usr/bin/env python3
"""Independent, identical candidate proposal + GT audit for LUNA16 and LNDb.

Experimental classical 2D multi-scale LoG baseline; NOT a reproduction of LUNA16
candidates_V2 and NOT validated as a clinically meaningful candidate detector.
Never uses ground truth to generate proposals, only to audit matching afterwards.
Usage: python experiment26_common_candidates.py --dataset lndb --max-scans 3
       python experiment26_common_candidates.py --dataset luna --luna-root /path/to/subsets --max-scans 3
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def detect_ct(img, *, stride=2, max_candidates=350, min_distance_mm=5.0):
    """Annotation-free proposal generation (CT voxel geometry respected)."""
    v = sitk.GetArrayFromImage(img).astype(np.float32)
    spacing = np.array(img.GetSpacing(), dtype=float)  # XYZ
    if v.ndim != 3:
        raise ValueError(f'Expected 3D CT, got {v.shape}')
    # Candidate support mask: include lung parenchyma and peripheral soft-tissue
    # structures; crop to a generously dilated air-lung region per axial slice.
    # This is a crude baseline and may miss juxta-pleural / central nodules.
    all_candidates = []
    for z in range(0, v.shape[0], stride):
        sl = v[z]
        air = sl < -350
        air = ndi.binary_opening(air, iterations=2)
        # Ignore background connected to slice border, retain central air regions.
        labels, n = ndi.label(air)
        if n == 0: continue
        touches = np.unique(np.r_[labels[0,:],labels[-1,:],labels[:,0],labels[:,-1]])
        lung = air & ~np.isin(labels, touches)
        if lung.sum() < 100:
            # Fallback for fragmented parenchyma in unusual scans.
            h,w=sl.shape
            lung = air.copy()
            lung[:h//8] = False; lung[-h//8:] = False
            lung[:,:w//8] = False; lung[:,-w//8:] = False
        lung = ndi.binary_dilation(lung, iterations=10)
        if not lung.any(): continue
        # Bright approximate blob response. Scales are in mm, converted to pixels.
        smooth = ndi.gaussian_filter(np.clip(sl,-1000,400), sigma=0.8)
        responses=[]
        for radius_mm in (1.5, 2.5, 4.0):
            sig_y = max(.8, radius_mm / spacing[1]); sig_x=max(.8,radius_mm / spacing[0])
            resp = -ndi.gaussian_laplace(smooth, sigma=(sig_y,sig_x)) * (sig_x*sig_y)
            responses.append(resp)
        response=np.maximum.reduce(responses)
        mask = lung & (sl > -850) & (sl < 300) & (response > 4.0)
        maxima = ndi.maximum_filter(response, size=7, mode='nearest')
        ys,xs = np.nonzero(mask & (response >= maxima))
        if len(xs):
            scores=response[ys,xs]
            keep=np.argsort(scores)[-90:]
            for k in keep:
                all_candidates.append((float(scores[k]), int(xs[k]),int(ys[k]),int(z)))
    if not all_candidates:
        return pd.DataFrame(columns=['coordX','coordY','coordZ','proposal_score'])
    all_candidates.sort(reverse=True)
    kept_xyz=[]; kept_scores=[]
    # Spatial non-max suppression in world coordinates; points are proposals only.
    for score,x,y,z in all_candidates:
        phys=np.asarray(img.TransformIndexToPhysicalPoint((x,y,z)),dtype=float)
        if kept_xyz and min(np.linalg.norm(phys - q) for q in kept_xyz[-min(len(kept_xyz),500):]) < min_distance_mm:
            continue
        kept_xyz.append(phys); kept_scores.append(score)
        if len(kept_xyz)>=max_candidates: break
    return pd.DataFrame(np.array(kept_xyz),columns=['coordX','coordY','coordZ']).assign(proposal_score=kept_scores)


def scans_and_gt(args):
    root=Path(args.project_root)
    if args.dataset == 'lndb':
        scan_df=pd.read_csv(root/'data/LNDb/lndb_eligible_scans.csv')
        scan_df=scan_df[['LNDbID','mhd_path']].rename(columns={'LNDbID':'scan_id','mhd_path':'path'})
        gt=pd.read_csv(root/'data/LNDb/lndb_eligible_ground_truth.csv')
        gt=gt.rename(columns={'LNDbID':'scan_id','x':'coordX','y':'coordY','z':'coordZ'})
        gt=gt.loc[gt['Nodule'].eq(1)].copy()
        gt['diameter_mm']=np.cbrt(6*np.maximum(gt['Volume'].astype(float),0)/np.pi)
    else:
        if args.luna_root is None:
            raise SystemExit('For LUNA16 provide --luna-root /path/to/directory/containing/subset*/CTs')
        candidate_root=Path(args.luna_root).expanduser()
        paths={p.stem:str(p) for p in candidate_root.rglob('*.mhd')}
        manifest=pd.read_csv(root/'data/mgi_scan_subset_20pct_cv/fold0.csv')
        ids=sorted(set(manifest.seriesuid.astype(str)))
        missing=[uid for uid in ids if uid not in paths]
        if missing: print(f'NOTE: {len(missing)} LUNA scans missing in {candidate_root}; using available scans')
        scan_df=pd.DataFrame([{'scan_id':uid,'path':paths[uid]} for uid in ids if uid in paths])
        gt=pd.read_csv(root/'data/annotations/annotations.csv').rename(columns={'seriesuid':'scan_id'})
        gt=gt.loc[gt.scan_id.astype(str).isin(set(scan_df.scan_id.astype(str)))].copy()
    if args.max_scans:
        scan_df=scan_df.head(args.max_scans)
    return scan_df, gt


def audit_one(pred, gt, img, match_mm):
    if gt.empty:
        pred['matched_nodule']=0
        return pred, 0, 0
    pts=gt[['coordX','coordY','coordZ']].to_numpy(float)
    diam=np.maximum(gt['diameter_mm'].to_numpy(float),2.0)
    coords=pred[['coordX','coordY','coordZ']].to_numpy(float) if len(pred) else np.empty((0,3))
    matched=np.zeros(len(pred),dtype=int)
    covered=0
    if len(pred):
        diff=coords[:,None,:]-pts[None,:,:]
        dist=np.linalg.norm(diff,axis=-1)
        radius=np.maximum(diam/2,match_mm)
        hit=dist <= radius[None,:]
        matched=hit.any(axis=1).astype(int)
        covered=int(hit.any(axis=0).sum())
    pred['matched_nodule']=matched
    return pred,covered,len(gt)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['lndb','luna'],required=True)
    p.add_argument('--project-root',default='.')
    p.add_argument('--luna-root',default=None)
    p.add_argument('--out-root',default='runs/common_candidate_pilot')
    p.add_argument('--max-scans',type=int,default=3,help='Pilot: limit number of scans. Set 0 for all.')
    p.add_argument('--stride',type=int,default=2)
    p.add_argument('--max-candidates',type=int,default=350)
    p.add_argument('--match-mm',type=float,default=3.0)
    args=p.parse_args()
    if args.stride<1 or args.max_candidates<1: p.error('stride and max-candidates must be positive')
    scans,gt=scans_and_gt(args)
    if scans.empty: raise SystemExit('No CTs found for this dataset')
    out=Path(args.out_root)/args.dataset
    out.mkdir(parents=True,exist_ok=True)
    pred_parts=[]; scan_parts=[]
    for i,r in enumerate(scans.itertuples(index=False),start=1):
        sid=str(r.scan_id)
        img=sitk.ReadImage(str(r.path))
        candidates=detect_ct(img,stride=args.stride,max_candidates=args.max_candidates)
        sub=gt.loc[gt.scan_id.astype(str).eq(sid)]
        candidates,found,total=audit_one(candidates,sub,img,args.match_mm)
        candidates.insert(0,'scan_id',sid)
        pred_parts.append(candidates)
        scan_parts.append({'scan_id':sid,'proposals':len(candidates),'gt_nodules':total,
                           'covered_nodules':found,'nodule_coverage':found/total if total else np.nan,
                           'matched_proposals':int(candidates.matched_nodule.sum())})
        print(f'{args.dataset} {i}/{len(scans)} {sid}: candidates={len(candidates)}, nodule coverage={found}/{total}',flush=True)
    all_pred=pd.concat(pred_parts,ignore_index=True)
    audit=pd.DataFrame(scan_parts)
    all_pred.to_csv(out/'candidates.csv',index=False)
    audit.to_csv(out/'scan_audit.csv',index=False)
    total=audit.gt_nodules.sum(); found=audit.covered_nodules.sum()
    summary={'dataset':args.dataset,'n_scans':int(len(scans)),'proposals':int(len(all_pred)),
             'gt_nodules':int(total),'covered_nodules':int(found),
             'proposal_coverage':float(found/total) if total else None,
             'NOTE':'Independent common LoG candidate baseline; proposal matching GT used ONLY for evaluation; not equivalent to LUNA16 V2.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('SUMMARY:',json.dumps(summary,indent=2),flush=True)
    print('Saved:',out,flush=True)

if __name__=='__main__':main()
