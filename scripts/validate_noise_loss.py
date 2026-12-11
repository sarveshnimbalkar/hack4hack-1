"""Matched CE/forward-noise loss comparison. No observed class reweighting."""
import os
os.environ.setdefault('OMP_NUM_THREADS','10')
import argparse,json
import torch
import numpy as np
import pandas as pd
from time import perf_counter
import validate_full_features as full
from robust_multiclass import SymmetricNoiseObjective,softmax_logits

EPSILON=0.

def fit(clean,thin,y,evaluations,columns,threads,seed,params,kind='lightgbm'):
    train=pd.concat([full.normalize(clean),full.normalize(thin)],ignore_index=True)
    val=pd.concat(evaluations,ignore_index=True)
    train,val=full.prepare(train,val,'invariant')
    cols=[c for c in columns if c in train]
    counts=np.bincount(y,minlength=18)
    objective=SymmetricNoiseObjective(epsilon=EPSILON,num_classes=18,observed_counts=counts)
    model=full.lgb.LGBMClassifier(objective=objective,num_class=18,n_estimators=350,learning_rate=.045,
        num_leaves=23,min_child_samples=65,reg_lambda=10,reg_alpha=.3,colsample_bytree=.55,
        subsample=.8,subsample_freq=1,max_bin=127,force_col_wise=True,verbosity=-1,n_jobs=threads,random_state=seed)
    start=perf_counter()
    model.fit(train[cols],np.tile(y,2),sample_weight=np.repeat([.65,.35],len(y)))
    p=softmax_logits(model.predict(val[cols],raw_score=True),18)
    # Fixed square-root prior correction uses this fold's training labels only.
    p=p/np.sqrt(counts/counts.sum())[None,:]
    p=p/p.sum(1,keepdims=True)
    print(f'epsilon={EPSILON} fit in {perf_counter()-start:.1f}s',flush=True)
    bounds=np.cumsum([len(f) for f in evaluations])[:-1]
    return np.split(p,bounds),cols

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epsilon',type=float,required=True);parser.add_argument('--name',required=True);args=parser.parse_args()
    EPSILON=args.epsilon
    if (full.ROOT/'reports/grouped'/args.name).exists():raise FileExistsError(args.name)
    full.fit=fit
    full.run(args.name,['development_geographic','development_temporal','verification_geographic','verification_temporal'],os.cpu_count() or 1,97,
        {'epsilon':EPSILON,'training_class_weight':'none','posterior_correction':'sqrt training fold prior','trees':350,'leaves':23,'min_child':65,'lambda':10,'seed':97})
