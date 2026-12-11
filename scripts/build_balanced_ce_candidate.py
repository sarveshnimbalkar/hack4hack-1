"""Refit the promoted balanced CE arm using its frozen development weights."""
import os,json
import torch
import numpy as np
import pandas as pd
from build_round2_candidate import ROOT,load_source,sample_ids,strict_swaps,write_candidate
from validate_full_features import add_extra
from validate_motion_candidate import add_motion,add_claims,load_thin,normalize
from build_addon_candidate import target
import validate_balanced_gce as balanced
from refine_round2_decisions import normalized

NAME='v045_balanced_ce_candidate'
if __name__=='__main__':
    report=json.loads((ROOT/'reports/grouped/v043_balanced_ce_link_r1/comparison/summary.json').read_text())
    if not report['passed']:raise ValueError('Validation gate failed')
    if (ROOT/'models'/NAME).exists() or (ROOT/'submissions'/f'{NAME}.csv').exists():raise FileExistsError(NAME)
    classes=np.asarray(list(report['weights']));weights=np.asarray(list(report['weights'].values()))
    source,labels=load_source();source=add_extra(add_claims(add_motion(source,'train'),'train'))
    thin=add_extra(add_claims(load_thin(source.index),'thin65'))
    if not np.array_equal(classes,np.asarray(sorted(labels.unique()))):raise ValueError('Class mismatch')
    y=pd.Categorical(labels,categories=classes).codes
    columns=[c for c in normalize(source.iloc[:50]) if not c.startswith('senc_')]
    ids=sample_ids();test=target('test',ids);peers=pd.concat([test,target('unlabelled')],verify_integrity=True)
    balanced.Q=0.
    pred,cols=balanced.fit(source,thin,y,[normalize(test,peers)],columns,os.cpu_count() or 1,131,{})
    bias=np.asarray(json.loads((ROOT/'reports/grouped/v010_verified_decoder/summary.json').read_text())['base_bias'])
    alternate=normalized(pred[0]*bias)
    with np.load(ROOT/'models/v021_sequence_claims_blend/predictions.npz') as a,np.load(ROOT/'models/v010_verified_decoder/predictions.npz') as b:
        for z in (a,b):
            if not np.array_equal(z['ids'],ids.to_numpy(dtype=str)) or not np.array_equal(z['classes'],classes):raise ValueError('Baseline schema differs')
        final=normalized(np.clip(a['prob']+weights*(alternate-b['prob']),1e-9,None))
    manifest={'run':NAME,'source_validation_run':'v043_balanced_ce_link_r1','comparison':report,'objective':'CE q0 custom positive diagonal curvature','seed':131,'features':cols,'note':'Source validation passed with small margins; hidden public/private score unknown.'}
    folder=write_candidate(NAME,ids,classes,final,strict_swaps('target',ids),manifest)
    balanced.fit.last_model.booster_.save_model(str(folder/'balanced_ce_model.txt'))
    np.save(folder/'alternate_prob.npy',alternate)
