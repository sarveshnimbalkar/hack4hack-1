"""Frozen Extra Trees diversity experiment on existing geographic/time panels."""
import os
os.environ.setdefault('OMP_NUM_THREADS','10')
import torch
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from time import perf_counter
import validate_full_features as full

def fit(clean,thin,y,evaluations,columns,threads,seed,params,kind='lightgbm'):
    train=pd.concat([full.normalize(clean),full.normalize(thin)],ignore_index=True)
    val=pd.concat(evaluations,ignore_index=True)
    train,val=full.prepare(train,val,'invariant')
    cols=[c for c in columns if c in train]
    def encode(frame):
        rows=[]
        for c in cols:
            s=frame[c]
            rows.append(s.cat.codes.to_numpy(dtype=np.float32) if isinstance(s.dtype,pd.CategoricalDtype) else s.to_numpy(dtype=np.float32,na_value=np.nan))
        return np.nan_to_num(np.column_stack(rows),nan=-999,posinf=1e6,neginf=-1e6)
    model=ExtraTreesClassifier(n_estimators=240,max_depth=24,min_samples_leaf=12,max_features=.65,
                              class_weight='balanced',random_state=seed,n_jobs=threads)
    start=perf_counter()
    model.fit(encode(train),np.tile(y,2),sample_weight=np.repeat([.65,.35],len(y)))
    if not np.array_equal(model.classes_,np.arange(18)):raise ValueError('Class mismatch')
    print(f'Extra Trees fit {len(train)} rows, {len(cols)} columns in {perf_counter()-start:.1f}s',flush=True)
    bounds=np.cumsum([len(f) for f in evaluations])[:-1]
    return np.split(model.predict_proba(encode(val)),bounds),cols

if __name__=='__main__':
    name='v030_extra_trees_r1'
    if (full.ROOT/'reports/grouped'/name).exists():raise FileExistsError(name)
    full.fit=fit
    full.run(name,['development_geographic','development_temporal','verification_geographic','verification_temporal'],os.cpu_count() or 1,83,{'estimator':'ExtraTrees','trees':240,'depth':24,'min_leaf':12,'max_features':.65})
