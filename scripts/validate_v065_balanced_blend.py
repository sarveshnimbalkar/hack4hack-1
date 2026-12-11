"""Five-fold, ID-aligned score against the team's published all-ship v024 metrics."""
import json
import sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from v024_archive import aligned

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'data/processed/v063_team_replay'
sys.path.insert(0,str(WORK/'src'))
from eval_utils import load_data, get_splits, CLASSES, apply_strict_swap_rule


def main():
    dest=ROOT/'reports/v065_balanced_blend.json'
    if dest.exists():
        raise FileExistsError(dest)
    tr,th,_,_,y,groups,cols=load_data()
    folds,_,_=get_splits(tr,y,groups)
    with np.load(WORK/'split_ids.npz') as z,np.load(WORK/'probs/cat_d6_v3.npz') as p:
        meta=dict(z)
        cat=aligned(p,meta)
    if not np.array_equal(meta['ids_oof_clean'],tr.ship_id):
        raise ValueError('Invalid OOF order')
    result={}
    path=WORK/'v065_source_folds'
    path.mkdir(exist_ok=True)
    predicted={k:np.empty(len(y),dtype=int) for k in ('clean','thin')}
    for i,(fit,val) in enumerate(folds):
        assert (meta['fold_id'][val]==i).all() and not np.intersect1d(groups[fit],groups[val]).size
        prior=np.bincount(y[fit],minlength=18)/len(fit)
        # Balance the loss halfway to uniform. This is fixed before evaluating any fold.
        weights=prior[y[fit]]**-.5
        weights/=weights.mean()
        model=lgb.LGBMClassifier(n_estimators=220,objective='multiclass',learning_rate=.045,
            num_leaves=25,min_child_samples=75,reg_lambda=9,subsample=.85,subsample_freq=1,
            colsample_bytree=.65,random_state=650+i,n_jobs=8,verbosity=-1)
        out=path/f'fold_{i}.npz'
        if not out.exists():
            model.fit(pd.concat([tr.iloc[fit][cols],th.iloc[fit][cols]],ignore_index=True),
                      np.tile(y[fit],2),sample_weight=np.r_[.55*weights,.45*weights])
            assert np.array_equal(model.classes_,np.arange(18))
            clean=model.predict_proba(tr.iloc[val][cols]);thin=model.predict_proba(th.iloc[val][cols])
            np.savez_compressed(out,ids=meta['ids_oof_clean'][val],classes=meta['classes'],clean=clean,thin=thin)
        with np.load(out) as z:
            assert np.array_equal(z['ids'],meta['ids_oof_clean'][val]) and np.array_equal(z['classes'],meta['classes'])
            for k,frame in [('clean',tr),('thin',th)]:
                # Put both models onto the same square-root-balanced decision scale.
                q=np.maximum(cat['oof_'+k][val]/np.sqrt(prior),1e-12)**.65 * np.maximum(z[k],1e-12)**.35
                predicted[k][val]=apply_strict_swap_rule(q,frame.iloc[val]).argmax(1)
        print('Completed fold',i,flush=True)
    reference=json.loads((WORK/'v024_manifest.json').read_text())['validation_metrics']
    for k,v in predicted.items():
        score=f1_score(y,v,average='macro',labels=np.arange(18),zero_division=0)
        base=reference['macro_f1_clean_5f' if k=='clean' else 'macro_f1_thin65_5f']
        result[k]=dict(ships=len(y),challenger=score,published_v024=base,delta=score-base)
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main()
