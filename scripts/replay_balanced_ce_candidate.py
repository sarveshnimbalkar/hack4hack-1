"""Replay saved v045 booster through identical probability/decoder assembly; no fitting."""
import json
import torch
import lightgbm as lgb
import numpy as np
import pandas as pd
from build_round2_candidate import ROOT,sample_ids,strict_swaps,decode
from build_addon_candidate import target
from validate_motion_candidate import normalize
from robust_multiclass import softmax_logits
from refine_round2_decisions import normalized
from stress_reporting import prediction_frame

if __name__=='__main__':
    folder=ROOT/'models/v045_balanced_ce_candidate';meta=json.loads((folder/'manifest.json').read_text())
    model=lgb.Booster(model_file=str(folder/'balanced_ce_model.txt'))
    ids=sample_ids();test=target('test',ids);peers=pd.concat([test,target('unlabelled')],verify_integrity=True)
    frame=normalize(test,peers)[model.feature_name()].copy()
    for c in frame:
        if isinstance(frame[c].dtype,pd.CategoricalDtype) or pd.api.types.is_object_dtype(frame[c]) or pd.api.types.is_string_dtype(frame[c]):
            frame[c]=pd.Categorical(frame[c].astype('string').fillna('NA'))
        else:frame[c]=frame[c].replace([np.inf,-np.inf],np.nan)
    frame=prediction_frame(frame,model)
    prob=softmax_logits(model.predict(frame,raw_score=True,num_threads=10,validate_features=True),18)
    with np.load(folder/'predictions.npz') as saved:
        classes=saved['classes'];expected=saved['prob']
    labels=pd.read_csv(ROOT/'data/raw/train_labels.csv').label
    count=labels.value_counts().reindex(classes).to_numpy();prior=count/count.sum()
    alternate=normalized(prob*np.sqrt(prior))
    bias=np.asarray(json.loads((ROOT/'reports/grouped/v010_verified_decoder/summary.json').read_text())['base_bias'])
    alternate=normalized(alternate*bias)
    saved_alt=np.load(folder/'alternate_prob.npy');error=float(np.max(np.abs(alternate-saved_alt)))
    if not np.allclose(alternate,saved_alt,atol=1e-9,rtol=1e-7):raise ValueError(f'Alternate prediction replay mismatch {error}')
    weights=np.asarray(list(meta['comparison']['weights'].values()))
    with np.load(ROOT/'models/v021_sequence_claims_blend/predictions.npz') as a,np.load(ROOT/'models/v010_verified_decoder/predictions.npz') as b:
        replay=normalized(np.clip(a['prob']+weights*(alternate-b['prob']),1e-9,None))
    if not np.allclose(replay,expected,atol=1e-9,rtol=1e-7):raise ValueError('Final probability replay mismatch')
    labels=classes[decode(replay,classes,strict_swaps('target',ids))]
    csv=pd.read_csv(ROOT/'submissions/v045_balanced_ce_candidate.csv')
    if not np.array_equal(labels,csv.label.to_numpy()) or not np.array_equal(ids,csv.id.to_numpy()):raise ValueError('CSV replay mismatch')
    report={'booster_replay_passed':True,'alternate_max_absolute_error':error,'final_max_absolute_error':float(np.max(np.abs(replay-expected))),'csv_labels_match_exactly':True,'ships':len(ids),'fitting':False}
    (ROOT/'reports/v045_replay_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
