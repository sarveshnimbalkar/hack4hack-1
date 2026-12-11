"""Evaluate fleet-owner adjustments to aligned CatBoost and LightGBM probabilities."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from v024_archive import aligned, order

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'data/processed/v063_team_replay'


def normalized(p):
    return p / p.sum(axis=1, keepdims=True)


def score(y, pred):
    return f1_score(y, pred, average='macro', labels=np.arange(18), zero_division=0)


def multipliers(p, y):
    # Fit only on calibration groups. Penalize large class adjustments.
    w = np.ones(18)
    for _ in range(2):
        for c in range(18):
            q = p*w
            q[:,c] = -1
            other = q.argmax(1)
            best = q[np.arange(len(y)),other]
            choices = np.exp(np.linspace(-1.5,1.5,25))
            values = [score(y,np.where(p[:,c]*v>best,c,other))-.0008*np.log(v)**2 for v in choices]
            w[c] = choices[np.argmax(values)]
    return w


def owner_adjustment(p,y,owner,fit,val):
    # Compare observed and predicted class totals inside each owner's calibration fleet.
    # An unseen owner gets exactly the base probabilities.
    obs = pd.DataFrame(np.eye(18)[y[fit]],index=owner[fit]).groupby(level=0).sum()
    exp = pd.DataFrame(p[fit],index=owner[fit]).groupby(level=0).sum()
    pseudo = 40 * p[fit].mean(axis=0)
    ratio = (obs+pseudo)/(exp+pseudo)
    global_ratio = (obs.sum()+pseudo)/(exp.sum()+pseudo)
    factor = (ratio/global_ratio).reindex(owner[val]).fillna(1).to_numpy()
    return normalized(p[val] * np.sqrt(factor.clip(.5,2)))


def main():
    dest = ROOT/'reports/v064_owner_residual.json'
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(WORK/'split_ids.npz') as z, np.load(WORK/'probs/cat_d6_v3.npz') as m:
        meta=dict(z)
        cat=aligned(m,meta)
    c=meta['classes']
    labels=pd.read_csv(WORK/'train_labels.csv').set_index('ship_id').label
    v=pd.read_csv(WORK/'vessels.csv').set_index('ship_id')
    features=pd.read_parquet(WORK/'cache/features_train.parquet').set_index('ship_id')
    report={}
    for panel in ['north','late']:
        key='probs_'+panel
        ids=meta['ids_'+key]
        with np.load(WORK/'partial_lgb_v3_et_clean'/f'{panel}.npz') as l:
            p=l['probabilities'][order(l['ids'],ids)][:,order(l['classes'],c)]
        cat_prob=cat[key]
        blend=normalized(np.maximum(cat_prob,1e-12)**.75*np.maximum(p,1e-12)**.25)
        y=pd.Index(c).get_indexer(labels.loc[ids])
        rows=features.loc[ids]
        owner=v.loc[ids,'owner_id'].to_numpy()
        mask=(rows.swap_reciprocal.eq(1)&rows.swap_exact_dim.eq(1)).to_numpy()
        preds={k:np.full(len(ids),-1) for k in ['cat','blend','owner']}
        for fit,val in StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=64).split(ids,y,rows.group_id):
            assert set(rows.group_id.iloc[fit]).isdisjoint(rows.group_id.iloc[val])
            wc=multipliers(cat_prob[fit],y[fit])
            wb=multipliers(blend[fit],y[fit])
            preds['cat'][val]=(cat_prob[val]*wc).argmax(1)
            preds['blend'][val]=(blend[val]*wb).argmax(1)
            preds['owner'][val]=(owner_adjustment(blend,y,owner,fit,val)*wb).argmax(1)
        for a in preds.values():
            assert (a>=0).all()
            a[mask]=list(c).index('identity_swap')
        report[panel]={k:score(y,a) for k,a in preds.items()}
        report[panel]['owner_changes']=int((preds['blend']!=preds['owner']).sum())
        print(panel,report[panel],flush=True)
    dest.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
