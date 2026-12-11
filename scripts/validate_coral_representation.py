"""Matched covariance-alignment ablation on frozen target trajectory embeddings."""
import os,json
import torch
import numpy as np
import pandas as pd
import validate_full_features as full

NAME='v038_coral_representation_r2'
CACHE=full.ROOT/'data/processed/v037_frozen_target'

def coral(source,target):
    source=np.asarray(source,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    if not np.isfinite(source).all() or not np.isfinite(target).all():raise ValueError('Nonfinite representation')
    center=source.mean(0);scale=np.maximum(source.std(0),1e-3)
    xs=(source-center)/scale;xt=(target-center)/scale
    ms,mt=xs.mean(0),xt.mean(0)
    def power(x,p):
        cov=np.cov(x,rowvar=False);regular=.1*np.trace(cov)/len(cov)+1e-3
        eig,vec=np.linalg.eigh(cov+regular*np.eye(len(cov)))
        return np.einsum('ik,jk->ij',vec*np.power(np.maximum(eig,1e-6),p),vec,optimize=False)
    transform=np.einsum('ij,jk->ik',power(xs,-.5),power(xt,.5),optimize=False)
    aligned=(np.einsum('ij,jk->ik',xs-ms,transform,optimize=False)+mt)*scale+center
    if not np.isfinite(aligned).all():raise ValueError('Nonfinite aligned features')
    limit=5*np.maximum(target.std(0),1e-3)
    aligned=np.clip(aligned,target.mean(0)-limit,target.mean(0)+limit)
    return aligned.astype(np.float32)

if __name__=='__main__':
    if (full.ROOT/'reports/grouped'/NAME).exists():raise FileExistsError(NAME)
    tables={split:pd.read_parquet(CACHE/f'{split}.parquet',use_threads=False) for split in ['train','thin65']}
    old_motion,old_thin,old_prepare=full.add_motion,full.load_thin,full.prepare
    def motion(frame,split):return full.join_complete(old_motion(frame,split),tables[split])
    def thin(ids):return full.join_complete(old_thin(ids),tables['thin65'].loc[ids])
    def prepare(a,b,mode):
        a,b=old_prepare(a,b,mode)
        cols=[c for c in a if c.startswith('target_repr_')]
        if len(cols)!=192:raise ValueError('Representation schema changed')
        a.loc[:,cols]=coral(a[cols].to_numpy(),b[cols].to_numpy())
        print('Aligned frozen source covariance to evaluation covariates, no evaluation labels',flush=True)
        return a,b
    full.add_motion,full.load_thin,full.prepare=motion,thin,prepare
    full.run(NAME,['development_geographic','development_temporal','verification_geographic','verification_temporal'],os.cpu_count() or 1,107,
        {'n_estimators':500,'learning_rate':.035,'num_leaves':23,'min_child_samples':65,'reg_lambda':8})
