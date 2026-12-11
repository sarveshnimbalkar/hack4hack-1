"""Condition on the competing fishing and survey behaviors, preserving their total probability."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed'
WORK=ROOT/'reports/grouped/v049_strict_nested_rebuild'
FAMILY=['trawling','purse_seining','research_survey','unlicensed_fishing','mpa_fishing','longlining']


def features(thin):
    stem='thin65' if thin else 'train'
    side=DATA/'v049_complete_thin_features' if thin else DATA
    paths=[DATA/f'{stem}_motion_windows.parquet',side/'train_side_context_v2.parquet',
           side/'train_silence_physics.parquet',DATA/('train_thin65_context.parquet' if thin else 'train_context.parquet')]
    frame=pd.concat([pd.read_parquet(path) for path in paths],axis=1)
    vessels=pd.read_csv(ROOT/'data/raw/vessels.csv',index_col='ship_id')
    return frame.join(pd.get_dummies(vessels.vessel_type,prefix='type')).replace([np.inf,-np.inf],np.nan).fillna(-1)


def main():
    dest=ROOT/'reports/v062_fishing_specialist.json'
    if dest.exists():
        raise FileExistsError(dest)
    panels=['development_geographic','development_temporal','development_thinned','verification_geographic','verification_temporal']
    reserved=set(json.loads((WORK/'outer_reserved_ids.json').read_text()))
    for name in panels:
        with np.load(WORK/f'{name}_comparison.npz') as z:
            reserved.update(z['ids'])
    y=pd.read_csv(ROOT/'data/raw/train_labels.csv',index_col='ship_id').label
    ids=y.index[y.isin(FAMILY)&~y.index.isin(reserved)]
    clean,thin=features(False),features(True)
    assert clean.columns.equals(thin.columns) and clean.index.is_unique and thin.index.is_unique
    model=CatBoostClassifier(iterations=340,depth=5,learning_rate=.065,l2_leaf_reg=8,verbose=False,
                             thread_count=-1,random_seed=62,allow_writing_files=False)
    x=pd.concat([clean.loc[ids],thin.loc[ids]])
    model.fit(x,y.loc[x.index],sample_weight=np.repeat([.55,.45],len(ids)))
    priors=y.loc[ids].value_counts(normalize=True).loc[model.classes_].to_numpy()
    report={}
    selected=None
    for name in panels:
        if name==panels[3]:
            selected=max([0,.1,.25,.5],key=lambda w:min(report[k][w]['gain'] for k in panels[:3]))
        with np.load(WORK/f'{name}_comparison.npz') as z:
            source=thin if name.endswith('thinned') else clean
            cond=model.predict_proba(source.loc[z['ids']])/np.sqrt(priors)
            cond/=cond.sum(1,keepdims=True)
            columns=pd.Index(z['classes']).get_indexer(model.classes_)
            base=z['control']
            original=base[:,columns]
            report[name]={}
            for weight in ([0,.1,.25,.5] if selected is None else sorted({0,selected})):
                p=base.copy()
                p[:,columns]=(1-weight)*original+weight*original.sum(1,keepdims=True)*cond
                pred=p.argmax(1)
                pred[z['swap_mask']]=list(z['classes']).index('identity_swap')
                value=f1_score(z['truth'],pred,labels=np.arange(18),average='macro',zero_division=0)
                ref=report[name].get(0,{}).get('f1',value)
                report[name][weight]=dict(f1=value,gain=value-ref)
    dest.write_text(json.dumps(dict(training_ships=len(ids),weight=selected,panels=report),indent=2)+'\n')
    print(selected,report)


if __name__=='__main__':
    main()
