"""Select additive class weights on development, then report frozen verification."""
import argparse
import json
from pathlib import Path
import torch
from build_round2_sequence_ensemble import ROOT, DEV, VERIFY, np, normalized, decode, macro_f1
from sklearn.metrics import classification_report

def uncertainty(ids, truth, before, after, classes):
    """Paired encounter-group bootstrap; conditional on saved fitted models."""
    import pandas as pd
    membership=pd.read_csv(ROOT/'reports/grouped/v005_grouped_reporting/fold_membership.csv',index_col='ship_id')
    groups=membership.loc[ids,'encounter_group'].to_numpy()
    _,code=np.unique(groups,return_inverse=True)
    count=code.max()+1
    matrices=[]
    for prediction in (before,after):
        cm=np.zeros((count,18,18),dtype=np.int32)
        # Decoder returns class strings; archived truth is integer encoded.
        lookup={c:i for i,c in enumerate(classes)}
        encoded=np.asarray([lookup[p] for p in prediction]) if prediction.dtype.kind in 'USO' else prediction
        np.add.at(cm,(code,truth.astype(int),encoded.astype(int)),1)
        matrices.append(cm)
    def f1(cm):
        denom=cm.sum(0)+cm.sum(1)
        return np.divide(2*np.diag(cm),denom,out=np.zeros(18),where=denom>0).mean()
    rng=np.random.default_rng(517)
    deltas=[]
    for _ in range(400):
        weights=rng.multinomial(count,np.repeat(1/count,count))
        deltas.append(f1(np.tensordot(weights,matrices[1],axes=1))-f1(np.tensordot(weights,matrices[0],axes=1)))
    return np.quantile(deltas,[.025,.975]).tolist()

def main(run):
    folder=ROOT/'reports/grouped'/run
    work=folder/'comparison'
    work.mkdir(exist_ok=False)
    panels={}
    for key in (*DEV,*VERIFY):
        with np.load(ROOT/f'reports/grouped/v021_sequence_claims_blend/{key}.npz',allow_pickle=False) as b:
            baseline={k:b[k] for k in b.files}
        src='development_temporal' if key=='development_thinned' else key
        prob=[]
        for path in sorted(folder.glob(f'seed*/{src}.npz')):
            with np.load(path,allow_pickle=False) as z:
                ids,p=(z['thin_ids'],z['thin_prob']) if key=='development_thinned' else (z['ids'],z['prob'])
                if not np.array_equal(ids,baseline['ids']): raise ValueError('ID mismatch')
                prob.append(p)
        if not prob: raise ValueError(f'Missing {key}')
        panels[key]=(baseline,np.mean(prob,axis=0))
    def prediction(key,w):
        b,p=panels[key]
        return normalized(np.clip(b['blend']+w*(p-b['v010']),1e-9,None))
    def score(key,w):
        b,p=panels[key]
        return macro_f1(b['truth'],decode(prediction(key,w),b['classes'],b['swap_mask']),len(b['classes']))
    weights=np.zeros(18)
    objective=lambda w:np.mean([score(k,w) for k in DEV])-.006*np.mean(w*w)
    best=objective(weights)
    classes=panels[DEV[0]][0]['classes']
    for _ in range(2):
        for j,c in enumerate(classes):
            if c=='identity_swap':continue
            for value in (0,.15,.30,.45):
                proposal=weights.copy();proposal[j]=value
                s=objective(proposal)
                if s>best+1e-7:weights,best=proposal,s
    report={'run':run,'selection':'Weights selected only on development','baseline':'v021','weights':dict(zip(classes,weights.tolist())),'scores':{}}
    w28=np.load(ROOT/'reports/grouped/v028_addon_full_lgbm/addon_weights.npy')
    for key in panels:
        before,after=score(key,np.zeros(18)),score(key,weights)
        report['scores'][key]={'v021':before,'candidate':after,'gain':after-before}
        b,_=panels[key]
        source='development_temporal' if key=='development_thinned' else key
        parts=[]
        for path in sorted((ROOT/'reports/grouped/v023_full_features').glob(f'seed*/{source}.npz')):
            with np.load(path,allow_pickle=False) as z:
                ids,p=(z['thin_ids'],z['thin_prob']) if key=='development_thinned' else (z['ids'],z['prob'])
                if not np.array_equal(ids,b['ids']): raise ValueError('v028 reference IDs differ')
                parts.append(p)
        reference=normalized(np.clip(b['blend']+w28*(np.mean(parts,axis=0)-b['v010']),1e-9,None))
        refscore=macro_f1(b['truth'],decode(reference,b['classes'],b['swap_mask']),len(b['classes']))
        report['scores'][key].update(v028=refscore,gain_vs_v028=after-refscore)
        p33=normalized(.5*b['blend']+.5*reference)
        score33=macro_f1(b['truth'],decode(p33,b['classes'],b['swap_mask']),len(b['classes']))
        report['scores'][key].update(v033=score33,gain_vs_v033=after-score33)
        predicted=decode(prediction(key,weights),b['classes'],b['swap_mask'])
        lookup={c:i for i,c in enumerate(b['classes'])}
        codes=np.asarray([lookup[p] for p in predicted]) if predicted.dtype.kind in 'USO' else predicted
        report['scores'][key]['classification']=classification_report(b['truth'],codes,labels=np.arange(18),target_names=b['classes'].tolist(),output_dict=True,zero_division=0)
        if key in VERIFY:
            report['scores'][key]['gain_vs_v028_group_bootstrap_95']=uncertainty(b['ids'],b['truth'],decode(reference,b['classes'],b['swap_mask']),predicted,b['classes'])
        np.savez_compressed(work/f'{key}.npz',**b,candidate=prediction(key,weights))
    report['passed']=all(min(report['scores'][k]['gain'],report['scores'][k]['gain_vs_v028'],report['scores'][k]['gain_vs_v033'])>0 for k in (*VERIFY,'development_thinned'))
    report['limitations']=['Repeated use of historical verification panels increases selection optimism.','Scores are source diagnostics, not hidden public-score estimates.','Augmented training reuses clean extra features for thinned copies.']
    (work/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    np.save(work/'addon_weights.npy',weights)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);main(p.parse_args().run)
