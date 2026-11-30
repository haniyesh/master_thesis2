"""Memory-conscious TF2/Keras trainer for the MGI-CNN paper baseline.
Short diagnostic defaults are deliberately small; use all rows and epoch 40
only after the pipeline works. V2 five-fold split follows authors' source order.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import ndimage
try:
    from .model_tf2 import build_mgi_cnn
except ImportError:
    from model_tf2 import build_mgi_cnn


def enable_gpu_growth():
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)


def views_aug(p):
    b=p[10:-10,10:-10,10:-10]
    m=p[8:-8,5:-5,5:-5]
    t=p
    m=ndimage.zoom(m,zoom=(6/10,20/30,20/30),mode='nearest')
    t=ndimage.zoom(t,zoom=(6/26,20/40,20/40),mode='nearest')
    # [3,6,20,20] -> three NHWC inputs [20,20,6]
    a=np.stack((b,m,t),axis=0).astype(np.float32,copy=False)
    return tuple(np.ascontiguousarray(a[i].transpose(1,2,0)) for i in range(3))


def folds(meta, fold):
    order=list(pd.unique(meta.seriesuid.astype(str)))
    if len(order)!=888: raise ValueError(f'Expected 888 scans, found {len(order)}')
    edges=np.linspace(0,888,6,dtype=np.int64)
    held=set(order[edges[fold]:edges[fold+1]])
    scan=meta.seriesuid.astype(str).to_numpy()
    val=np.flatnonzero(np.isin(scan,list(held)))
    train=np.flatnonzero(~np.isin(scan,list(held)))
    return train,val,order[edges[fold]:edges[fold+1]]


def choose_rows(rows, labels, per_class, seed):
    if per_class is None or per_class<=0: return np.asarray(rows,dtype=np.int64)
    rng=np.random.default_rng(seed); out=[]
    for c in (0,1):
        ids=np.asarray(rows)[labels[np.asarray(rows)]==c]
        n=min(per_class,len(ids)); out.extend(rng.choice(ids,n,replace=False).tolist())
    return np.asarray(out,dtype=np.int64)


def generator(inputs, raw, labels, raw_index, base_rows, aug_pos_rows, augment, seed):
    nbase=len(base_rows); naug=len(aug_pos_rows)*108 if augment else 0
    order=np.arange(nbase+naug); np.random.default_rng(seed).shuffle(order)
    for key in order:
        if key<nbase:
            row=int(base_rows[key]); x=np.asarray(inputs[row],dtype=np.float32)
            views=tuple(np.ascontiguousarray(x[i].transpose(1,2,0)) for i in range(3))
            y=np.float32(labels[row])
        else:
            j=int(key-nbase); row=int(aug_pos_rows[j//108]); aug=int(j%108)
            z,yoff,xoff,rot=np.unravel_index(aug,(3,3,3,4))
            crop=np.asarray(raw[int(raw_index[row])])
            crop=np.rot90(crop,k=int(rot),axes=(1,2))[z:z+26,yoff:yoff+40,xoff:xoff+40]
            views=views_aug(crop); y=np.float32(1)
        yield (views, np.asarray([y],dtype=np.float32))


def make_ds(inputs,raw,labels,raw_index,base_rows,aug_pos_rows,augment,batch,seed):
    sig=((tf.TensorSpec((20,20,6),tf.float32),)*3,tf.TensorSpec((1,),tf.float32))
    ds=tf.data.Dataset.from_generator(lambda: generator(inputs,raw,labels,raw_index,base_rows,aug_pos_rows,augment,seed),output_signature=sig)
    return ds.batch(batch,drop_remainder=False).prefetch(1)


def froc(y,s,nscans):
    order=np.argsort(-s,kind='mergesort'); yy=y[order]
    tp=np.cumsum(yy==1); fp=np.cumsum(yy==0)
    sens=np.r_[0,tp/max(1,int((y==1).sum()))].astype(float)
    fps=np.r_[0,fp/max(nscans,1)].astype(float)
    ux=np.unique(fps); uy=np.array([sens[fps==v].max() for v in ux])
    xp=np.log(np.where(ux>0,ux,max(ux[ux>0].min()*1e-3 if np.any(ux>0) else 1e-9,1e-12)))
    pts=np.array([.125,.25,.5,1,2,4,8]); vals=np.interp(np.log(pts),xp,uy,left=uy[0],right=uy[-1])
    return pts,vals,float(vals.mean())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset-dir',required=True); p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--out-dir',default='runs/mgi_tf2'); p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=4); p.add_argument('--workers',type=int,default=0)
    p.add_argument('--limit-train-per-class',type=int,default=8); p.add_argument('--limit-val-per-class',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); enable_gpu_growth()
    root=Path(a.dataset_dir); meta=pd.read_csv(root/'metadata.csv')
    if 'positive_raw_index' not in meta: raise ValueError('positive_raw_index missing; use updated preprocessing output')
    labels=meta['class'].to_numpy(dtype=np.int64); rawidx=meta['positive_raw_index'].to_numpy(dtype=np.int64)
    tr,va,held=folds(meta,a.fold)
    tr=choose_rows(tr,labels,a.limit_train_per_class,a.seed)
    va=choose_rows(va,labels,a.limit_val_per_class,a.seed+10)
    pos=tr[labels[tr]==1]
    print(f'QUICK DIAGNOSTIC only: fold={a.fold}/5; train base={len(tr)}, augmented positives={len(pos)*108}, val candidates={len(va)}; epochs={a.epochs}, batch={a.batch_size}')
    inputs=np.load(root/'inputs.npy',mmap_mode='r'); raw=np.load(root/'positive_raw.npy',mmap_mode='r')
    train_ds=make_ds(inputs,raw,labels,rawidx,tr,pos,True,a.batch_size,a.seed)
    val_ds=make_ds(inputs,raw,labels,rawidx,va,np.empty(0,dtype=np.int64),False,a.batch_size,a.seed+1)
    model=build_mgi_cnn()
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.003,beta_1=.5,beta_2=.999),
                  loss=tf.keras.losses.BinaryCrossentropy(from_logits=True))
    hist=model.fit(train_ds,epochs=a.epochs,verbose=2)
    out=Path(a.out_dir)/f'fold{a.fold}_diagnostic'; out.mkdir(parents=True,exist_ok=False)
    model.save_weights(out/'final.weights.h5')
    ys=[]; ss=[]
    for xx,yy in val_ds:
        lg=model(xx,training=False)
        ys.extend(yy.numpy().reshape(-1).astype(int)); ss.extend(tf.sigmoid(lg).numpy().reshape(-1))
    pts,vals,cpm=froc(np.asarray(ys),np.asarray(ss),len(set(meta.iloc[va].seriesuid.astype(str))))
    print('Diagnostic FROC; NOT official CPM:')
    for f,v in zip(pts,vals): print(f'{f:g} FP/scan sensitivity={v:.4f}')
    print('CPM (diagnostic, unbootstrapped)=',round(cpm,4))
    pd.DataFrame({'label':ys,'score':ss}).to_csv(out/'validation_scores.csv',index=False)
    (out/'summary.json').write_text(json.dumps({'fold':a.fold,'epochs':a.epochs,'batch_size':a.batch_size,'cpm_diagnostic':cpm,'train_loss':hist.history['loss']},indent=2))

if __name__=='__main__': main()
