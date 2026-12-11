"""Class-specific rejection thresholds calibrated within each held-out group fold."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from v024_archive import aligned, order

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'data/processed/v063_team_replay'


def calibrate(p,y,prior):
    # Affine probability scores approximate the marginal gain of assigning a ship to each class.
    # Fit one rejection cost per class jointly against a smoothed macro-F1 objective.
    denom=np.sqrt(prior)
    scores=p/denom
    temp=.13
    truth=np.eye(18)[y]
    def objective(cost):
        q=softmax((scores-cost)/temp,axis=1)
        tp=(q*truth).sum(0)
        den=q.sum(0)+truth.sum(0)+1e-8
        f=2*tp/den
        df=(2*truth-f)/den/len(den)
        grad=(q*(df-(df*q).sum(1,keepdims=True))).sum(0)/temp
        return -f.mean()+.12*np.mean(cost**2), grad+.24*cost/len(cost)
    return minimize(objective,np.zeros(18),jac=True,method='L-BFGS-B',bounds=[(-.8,.8)]*18).x


def main():
    out=ROOT/'reports/v066_confidence_decoder.json'
    if out.exists(): raise FileExistsError(out)
    with np.load(WORK/'split_ids.npz') as z, np.load(WORK/'probs/cat_d6_v3.npz') as a:
        meta=dict(z);cat=aligned(a,meta)
    ids=meta['ids_oof_clean'];classes=meta['classes']
    frames=[pd.read_parquet(WORK/'cache'/f'{n}.parquet').set_index('ship_id').loc[ids] for n in ('features_train','features_train_thin65')]
    y=pd.Index(classes).get_indexer(pd.read_csv(WORK/'train_labels.csv').set_index('ship_id').label.loc[ids])
    outputs=np.full((2,len(y)),-1)
    for fold in np.unique(meta['fold_id']):
        held=np.flatnonzero(meta['fold_id']==fold)
        prior=np.bincount(y[meta['fold_id']!=fold],minlength=18);prior=prior/prior.sum()
        with np.load(WORK/'v065_source_folds'/f'fold_{fold}.npz') as z:
            rows=order(z['ids'],ids[held]);cols=order(z['classes'],classes)
            probs=[]
            for k in ('clean','thin'):
                p=np.maximum(cat['oof_'+k][held],1e-12)**.65*np.maximum(z[k][rows][:,cols]*np.sqrt(prior),1e-12)**.35
                probs.append(p/p.sum(1,keepdims=True))
        groups=frames[0].group_id.to_numpy()[held]
        for fit,test in GroupKFold(4).split(held,groups=groups):
            cost=calibrate(np.concatenate([p[fit] for p in probs]),np.tile(y[held[fit]],2),prior)
            for j,p in enumerate(probs):
                outputs[j,held[test]]=(p[test]/np.sqrt(prior)-cost).argmax(1)
    config=json.loads((WORK/'v024_manifest.json').read_text())['validation_metrics']
    report={}
    for i,(name,ref) in enumerate([('clean','macro_f1_clean_5f'),('thin','macro_f1_thin65_5f')]):
        assert np.all(outputs[i]>=0)
        swap=frames[i].swap_reciprocal.eq(1)&frames[i].swap_exact_dim.eq(1)
        outputs[i,swap]=list(classes).index('identity_swap')
        f=f1_score(y,outputs[i],labels=np.arange(18),average='macro',zero_division=0)
        report[name]=dict(ships=len(y),challenger=f,published_v024=config[ref],delta=f-config[ref])
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__': main()
