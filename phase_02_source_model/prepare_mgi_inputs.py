"""Memory-bounded MGI-CNN input preparation, translated from authors' utils.py.

Writes float32 memmap [N,3,6,20,20] in bottom/middle/top order. Does not
materialize all raw crops or positive augmentations in RAM. Default processes
all candidates; --pilot-per-class is for smoke testing only, never final results.
"""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage


def norm_hu(a):
    return np.clip((a.astype(np.float32, copy=False) + 1000.0) / 1400.0, 0.0, 1.0)


def crop_pad(vol, center, half=(14,21,21)):
    z,y,x = [int(v) for v in center]
    hz,hy,hx=half
    starts=(z-hz,y-hy,x-hx); sizes=(2*hz,2*hy,2*hx)
    out=np.zeros(sizes,dtype=np.float32)
    src=[]; dst=[]
    for st,sz,dim in zip(starts,sizes,vol.shape):
        lo=max(st,0); hi=min(st+sz,dim)
        if hi<=lo: return out
        src.append(slice(lo,hi)); dst.append(slice(lo-st,hi-st))
    out[tuple(dst)] = vol[tuple(src)]
    return out


def make_three_views(patch):
    # Match authors' utils.py: trim borders, crop bottom/middle, cubic zoom.
    p=patch[1:-1,1:-1,1:-1]  # 26x40x40
    bottom=p[10:-10,10:-10,10:-10]  # 6x20x20
    middle=p[8:-8,5:-5,5:-5]  # 10x30x30
    top=p
    mid=ndimage.zoom(middle, zoom=(6/10,20/30,20/30), mode='nearest')
    top=ndimage.zoom(top, zoom=(6/26,20/40,20/40), mode='nearest')
    if bottom.shape!=(6,20,20) or mid.shape!=(6,20,20) or top.shape!=(6,20,20):
        raise RuntimeError(f'Unexpected view shapes: {bottom.shape}, {mid.shape}, {top.shape}')
    return np.stack((bottom,mid,top),axis=0).astype(np.float32,copy=False)


def release_file_cache(path):
    """Ask Linux to discard clean cached pages of a flushed memmap output."""
    if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
        fd=os.open(str(path),os.O_RDONLY)
        try: os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally: os.close(fd)


def read_image(path):
    # Use a zero-copy SimpleITK view and normalize into one float32 buffer in-place;
    # avoids simultaneously holding the image, an int16 copy, and several float copies.
    im=sitk.ReadImage(str(path))
    raw=sitk.GetArrayViewFromImage(im)
    origin=np.asarray(im.GetOrigin(),dtype=np.float64)[::-1]
    spacing=np.asarray(im.GetSpacing(),dtype=np.float64)[::-1]
    vol=np.empty(raw.shape,dtype=np.float32)
    np.subtract(raw,np.float32(-1000.0),out=vol,casting='unsafe')
    vol /= np.float32(1400.0)
    np.clip(vol,0.0,1.0,out=vol)
    del raw, im
    return vol, origin, spacing


def prepare(candidates, data_dir, out_dir, pilot_per_class=None, seed=42):
    data_dir=Path(data_dir).expanduser().resolve(); out_dir=Path(out_dir).expanduser().resolve()
    csv=Path(candidates).expanduser().resolve()
    df=pd.read_csv(csv)
    req={'seriesuid','coordX','coordY','coordZ','class'}
    if not req.issubset(df.columns): raise ValueError(f'Need columns {sorted(req)}')
    df['class']=pd.to_numeric(df['class'],errors='raise').astype(np.int64)
    if pilot_per_class is not None:
        df=pd.concat([df[df['class']==k].sample(n=min(pilot_per_class,int((df['class']==k).sum())),random_state=seed+k) for k in (0,1)]).sort_index()
        print(f'PILOT ONLY: {len(df)} candidates; not final training/evaluation')
    df=df.reset_index(drop=True)
    if out_dir.exists() and any(out_dir.iterdir()): raise FileExistsError(f'Output not empty: {out_dir}')
    out_dir.mkdir(parents=True,exist_ok=True)
    # Series UID lookup across the original subset0..subset9 layout.
    mhd={p.stem:p for p in data_dir.rglob('*.mhd')}
    if len(mhd)<888: print(f'Warning: found {len(mhd)} MHD scans (LUNA16 usually has 888)')
    missing=set(df.seriesuid.astype(str))-set(mhd)
    if missing: raise FileNotFoundError(f'{len(missing)} candidate scans lack MHD; e.g. {next(iter(missing))}')
    n=len(df)
    mm=np.lib.format.open_memmap(out_dir/'inputs.npy',mode='w+',dtype=np.float32,shape=(n,3,6,20,20))
    # Keep raw 28x42x42 crops for positives so paper's 3x3x3 shifts x 4 rotations
    # can be generated lazily during training, without the reference repo's >1TB tensor.
    npos=int((df['class']==1).sum())
    pos_raw=np.lib.format.open_memmap(out_dir/'positive_raw.npy',mode='w+',dtype=np.float32,shape=(npos,28,42,42))
    pos_map=np.full(n,-1,dtype=np.int64)
    pos_cursor=0
    # Preserve row order while loading each scan once.
    idx_by_series=df.groupby('seriesuid',sort=False).indices
    done=0
    for si,(uid, local_idx) in enumerate(idx_by_series.items(),1):
        vol,origin,spacing=read_image(mhd[str(uid)])
        rows=df.iloc[local_idx]
        # Original code converts xyz world coords to zyx using reversed origin/spacing,
        # absolute coordinate differences and nearest-voxel rounding.
        world=rows[['coordZ','coordY','coordX']].to_numpy(dtype=np.float64)
        vox=np.rint(np.abs(world-origin[None,:])/spacing[None,:]).astype(np.int64)
        for row_idx, center in zip(local_idx,vox):
            patch=crop_pad(vol,center)
            mm[row_idx]=make_three_views(patch)
            if int(df.iloc[row_idx]['class'])==1:
                pos_raw[pos_cursor]=patch
                pos_map[row_idx]=pos_cursor
                pos_cursor+=1
        done+=len(local_idx)
        if si%10==0 or si==len(idx_by_series):
            mm.flush(); pos_raw.flush()
            release_file_cache(out_dir/'inputs.npy')
            release_file_cache(out_dir/'positive_raw.npy')
            print(f'Scans {si}/{len(idx_by_series)}; candidates {done}/{n}', flush=True)
        del vol
        gc.collect()
    mm.flush(); pos_raw.flush()
    meta=df.reset_index(drop=True).copy()
    meta['positive_raw_index']=pos_map
    meta.to_csv(out_dir/'metadata.csv',index=False)
    print(f'Wrote {out_dir}/inputs.npy, positive_raw.npy and metadata.csv; inputs={mm.shape}; positive raw crops={pos_raw.shape}')
    print('Positive shifts/rotations are retained for lazy, training-fold-only augmentation.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--candidates',required=True); p.add_argument('--data-dir',required=True); p.add_argument('--out-dir',required=True)
    p.add_argument('--pilot-per-class',type=int,default=None); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); prepare(a.candidates,a.data_dir,a.out_dir,a.pilot_per_class,a.seed)

if __name__=='__main__': main()
