"""Apply the team's frozen v024 multipliers to the all-ship v065 blend."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from v024_archive import aligned, order

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'data/processed/v063_team_replay'


def main():
    target=ROOT/'reports/v065_frozen_decoder.json'
    if target.exists():
        raise FileExistsError(target)
    config=json.loads((WORK/'v024_manifest.json').read_text())
    with np.load(WORK/'split_ids.npz') as z, np.load(WORK/'probs/cat_d6_v3.npz') as a:
        meta=dict(z)
        cat=aligned(a,meta)
    ids=meta['ids_oof_clean']
    classes=meta['classes']
    labels=pd.read_csv(WORK/'train_labels.csv').set_index('ship_id').label
    y=pd.Index(classes).get_indexer(labels.loc[ids])
    weights=np.array([config['frozen_multipliers_w_mean'][name] for name in classes])
    out={}
    for name,file in [('clean','features_train'),('thin','features_train_thin65')]:
        cat_prob=cat['oof_'+name]
        pred=np.full(len(y),-1)
        for fold in np.unique(meta['fold_id']):
            held=meta['fold_id']==fold
            prior=np.bincount(y[~held],minlength=18)/(~held).sum()
            with np.load(WORK/'v065_source_folds'/f'fold_{fold}.npz') as p:
                probs=p[name][order(p['ids'],ids[held])][:,order(p['classes'],classes)]
            # Undo the class weight used to fit LightGBM before pooling.
            combined=np.maximum(cat_prob[held],1e-12)**.65 * np.maximum(probs*np.sqrt(prior),1e-12)**.35
            pred[held]=(combined*weights).argmax(1)
        frame=pd.read_parquet(WORK/'cache'/f'{file}.parquet').set_index('ship_id').loc[ids]
        swap=frame.swap_reciprocal.eq(1)&frame.swap_exact_dim.eq(1)
        pred[swap]=list(classes).index('identity_swap')
        value=f1_score(y,pred,average='macro',labels=np.arange(18),zero_division=0)
        ref=config['validation_metrics']['macro_f1_clean_5f' if name=='clean' else 'macro_f1_thin65_5f']
        out[name]=dict(ships=len(y),challenger=value,published_v024=ref,delta=value-ref)
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    main()
