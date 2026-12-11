"""Matched balanced CE/GCE: fold-only weights and explicit population probability link."""
import os,argparse
import torch
import numpy as np
import pandas as pd
import validate_full_features as full
from robust_multiclass import softmax_logits
from generalized_cross_entropy import GeneralizedCrossEntropy
Q=0.

def fit(clean,thin,y,evaluations,columns,threads,seed,params,kind='lightgbm'):
    train=pd.concat([full.normalize(clean),full.normalize(thin)],ignore_index=True);val=pd.concat(evaluations,ignore_index=True)
    train,val=full.prepare(train,val,'invariant');cols=[c for c in columns if c in train]
    counts=np.bincount(y,minlength=18);prior=counts/counts.sum()
    class_weight=1/(18*prior)
    weights=np.repeat([.65,.35],len(y))*np.tile(class_weight[y],2)
    model=full.lgb.LGBMClassifier(objective=GeneralizedCrossEntropy(Q),num_class=18,n_estimators=350,learning_rate=.045,
        num_leaves=23,min_child_samples=65,reg_lambda=10,reg_alpha=.3,colsample_bytree=.55,subsample=.8,subsample_freq=1,
        max_bin=127,force_col_wise=True,verbosity=-1,n_jobs=threads,random_state=seed)
    model.fit(train[cols],np.tile(y,2),sample_weight=weights)
    fit.last_model=model
    p=softmax_logits(model.predict(val[cols],raw_score=True),18)
    eta_weighted=np.power(np.maximum(p,1e-15),1-Q)
    # Balance is inverse prior; multiplying by sqrt(prior) leaves desired sqrt balancing.
    p=eta_weighted*np.sqrt(prior);p/=p.sum(1,keepdims=True)
    print(f'Finished balanced q={Q} fit, {len(train)} rows',flush=True)
    return np.split(p,np.cumsum([len(x) for x in evaluations])[:-1]),cols

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--q',type=float,required=True);parser.add_argument('--name',required=True);parser.add_argument('--seed',type=int,default=131);args=parser.parse_args();Q=args.q
    if (full.ROOT/'reports/grouped'/args.name).exists():raise FileExistsError(args.name)
    full.fit=fit
    full.run(args.name,['development_geographic','development_temporal','verification_geographic','verification_temporal'],os.cpu_count() or 1,args.seed,
        {'objective':'GCE','q':Q,'fold_class_balance':'inverse frequency','probability_link':'power 1-q then multiply sqrt(training_prior)','seed':args.seed,'trees':350,'learning_rate':.045,'leaves':23,'minchild':65,'lambda':10})
