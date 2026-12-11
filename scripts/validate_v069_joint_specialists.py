"""Combine the gear/track and assistance specialists on their disjoint class sets."""
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from v024_archive import aligned
from validate_v067_gear_tracks import ROOT,WORK,FAMILY as FISHING
from validate_v068_assist_tracks import FAMILY as ASSIST


def main():
    report_file=ROOT/'reports/v069_joint_specialists.json'
    if report_file.exists():raise FileExistsError(report_file)
    with np.load(WORK/'split_ids.npz') as z,np.load(WORK/'probs/cat_d6_v3.npz') as a:
        meta=dict(z);base=aligned(a,meta)
    ids=meta['ids_oof_clean'];classes=meta['classes']
    y=pd.read_csv(WORK/'train_labels.csv').set_index('ship_id').label.loc[ids].to_numpy()
    conf=json.loads((WORK/'v024_manifest.json').read_text())
    weights=np.array([conf['frozen_multipliers_w_mean'][c] for c in classes])
    inputs=[];swaps=[]
    pred=[base['oof_clean'].copy(),base['oof_thin'].copy()]
    for k,n in [('clean','features_train'),('thin','features_train_thin65')]:
        raw=pd.read_parquet(WORK/'cache'/f'{n}.parquet').set_index('ship_id').loc[ids]
        swaps.append(raw.swap_reciprocal.eq(1)&raw.swap_exact_dim.eq(1))
        raw=raw.drop(columns=['group_id','_meta_lat_mean','_meta_lon_mean','_meta_ts_min'])
        for c in ('vessel_type','flag','firmware'):raw[c]=raw[c].astype('category')
        inputs.append(raw)
    assert set(FISHING).isdisjoint(ASSIST)
    for family,path in [(FISHING,'v067_gear_tracks'),(ASSIST,'v068_assist_tracks')]:
        idx=pd.Index(classes).get_indexer(sorted(family))
        frames=[raw.join(pd.read_parquet(WORK/path/f'{k}.parquet')) for raw,k in zip(inputs,['clean','thin'])]
        for fold in np.unique(meta['fold_id']):
            hold=meta['fold_id']==fold
            fit=~hold&np.isin(y,family)
            model=LGBMClassifier(n_estimators=180,num_leaves=23,min_child_samples=65,learning_rate=.04,
                reg_lambda=8,colsample_bytree=.8,random_state=670+int(fold),n_jobs=8,verbosity=-1)
            model.fit(pd.concat([f.loc[fit] for f in frames]),np.tile(y[fit],2),sample_weight=np.repeat([.55,.45],int(fit.sum())))
            assert np.array_equal(model.classes_,classes[idx])
            for j,p in enumerate(pred):
                rows=np.ix_(hold,idx);original=p[rows]
                p[rows]=.5*original+.5*original.sum(1,keepdims=True)*model.predict_proba(frames[j].loc[hold])
    result={}
    for j,k in enumerate(('clean','thin')):
        p=pred[j];assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
        label=(p*weights).argmax(1);label[swaps[j]]=list(classes).index('identity_swap')
        scores=f1_score(y,classes[label],labels=classes,average=None,zero_division=0)
        ref=conf['validation_metrics']['macro_f1_clean_5f' if k=='clean' else 'macro_f1_thin65_5f']
        result[k]=dict(macro=float(scores.mean()),v024=ref,delta=float(scores.mean()-ref),per_class=dict(zip(classes,scores)))
    archive=WORK/'v069_joint_oof.npz'
    with archive.open('xb') as f:np.savez_compressed(f,ids=ids,classes=classes,fold=meta['fold_id'],clean=pred[0],thin=pred[1])
    report_file.write_text(json.dumps(result,indent=2)+'\n')
    print({k:(v['macro'],v['delta']) for k,v in result.items()})


if __name__=='__main__':main()
