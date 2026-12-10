"""Grouped test of ambiguity-aware pair supervision against reconstructed v010."""
import os
for key in ['POLARS_MAX_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,argparse
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from noisy_pair_learning import fit_pair_model
from audit_physical_decoder import read_panel
from validate_pair_decoder import within,scored_edges,decode_pairs
from build_round2_candidate import decode
from refine_round2_decisions import macro_f1
from recover_v010 import save_json,save_npz
from validate_grouped import file_hash

THRESHOLDS=(.45,.6)

def run(name,control):
    metadata=json.loads((control/'summary.json').read_text())
    output=ROOT/'reports/grouped'/name;output.mkdir(parents=True,exist_ok=False)
    edge_path=ROOT/'data/processed/pair_events_train.parquet'
    edges=pd.read_parquet(edge_path)
    labels=pd.read_csv(ROOT/'data/raw/train_labels.csv',index_col='ship_id').label
    verify=pd.read_csv(control/'verification_membership.csv',index_col='ship_id')
    excluded=verify.index[verify[['geographic','temporal']].eq('validation').any(axis=1)]
    results={};selected=None
    for panel in ['development','verification']:
        roles=pd.read_csv(control/f'{panel}_membership.csv',index_col='ship_id')
        for split in ['geographic','temporal']:
            arrays,base,_=read_panel(control,panel,split,metadata)
            ids=pd.Index(arrays['ids'],name='ship_id');known=arrays['truth'];swaps=arrays['swap_mask']
            train_ids=roles.index[roles[split].eq('train')]
            if panel=='development':
                keep=~ids.isin(excluded);ids=ids[keep];known=known[keep];base=base[keep];swaps=swaps[keep]
                train_ids=train_ids[~train_ids.isin(excluded)]
            if len(train_ids.intersection(ids)):raise ValueError('Train/validation leakage')
            fit=within(edges,train_ids);valid=within(edges,ids)
            model=fit_pair_model(fit,labels,ambiguous_weight=.2,threads=1)
            scores=scored_edges(model,valid)
            key=f'{panel}_{split}'
            score={'control':macro_f1(known,decode(base,arrays['classes'],swaps),18),
                   'fit_pairs':len(fit),'validation_pairs':len(valid),'supervision':model.metadata_}
            archived=dict(ids=ids.to_numpy(dtype=str),truth=known,classes=arrays['classes'],control=base,swap_mask=swaps)
            for threshold in THRESHOLDS if selected is None else [selected]:
                prob,pairs,ships=decode_pairs(base,ids,arrays['classes'],scores,threshold)
                field=f'pair_{threshold}'
                score[field]={'macro_f1':macro_f1(known,decode(prob,arrays['classes'],swaps),18),
                              'matched_pairs':pairs,'affected_ships':ships}
                archived[field]=prob
            results[key]=score;save_npz(output/f'{key}.npz',**archived)
            print(key,{k:v for k,v in score.items() if k!='supervision'},flush=True)
        if panel=='development':
            selected=max(THRESHOLDS,key=lambda t:np.mean([v[f'pair_{t}']['macro_f1']-v['control']
                for k,v in results.items() if k.startswith('development')]))
    gains=[results[f'verification_{s}'][f'pair_{selected}']['macro_f1']-results[f'verification_{s}']['control']
           for s in ['geographic','temporal']]
    report={'run':name,'control':str(control.relative_to(ROOT)),'threshold':selected,'panels':results,
            'verification_gains':gains,'promoted':bool(min(gains)>=-.004 and np.mean(gains)>=.003),
            'source_edges_sha256':file_hash(edge_path),'ambiguous_weight':.2,
            'limitations':'Source labels remain noisy. Pair probabilities are cost-sensitive scores, not calibrated confidence. This is not a public score.'}
    save_json(output/'summary.json',report)
    print('Promotion passed:',report['promoted'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='v020_noise_aware_pairs')
    parser.add_argument('--control',type=Path,default=ROOT/'reports/grouped/v018_recovered_v010')
    args=parser.parse_args()
    if not args.name.isascii() or not args.name.replace('_','').replace('-','').isalnum():parser.error('Invalid run name')
    run(args.name,args.control.resolve())
