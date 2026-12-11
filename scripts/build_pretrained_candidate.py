"""Full refit of target-pretrained candidate, only after saved promotion gate passes."""
import json,os
import torch
from build_round2_candidate import ROOT,np,pd,load_source,load_features,sample_ids,strict_swaps,write_candidate
from validate_motion_candidate import add_motion,load_thin,normalize
from validate_sequence_candidate import Sequences,fit_model,predict
from refine_round2_decisions import normalized

if __name__=='__main__':
    reference=ROOT/'reports/grouped/v035_target_pretraining_r1'
    report=json.loads((reference/'comparison/summary.json').read_text())
    if not report['passed']:raise ValueError('Candidate failed validation gate; no refit permitted')
    name='v035_target_pretrained_candidate'
    if (ROOT/'models'/name).exists() or (ROOT/'submissions'/f'{name}.csv').exists():raise FileExistsError(name)
    classes=np.asarray(list(report['weights']),dtype=str)
    weights=np.asarray(list(report['weights'].values()))
    cfg=json.loads((reference/'config.json').read_text())
    state=torch.load(reference/'encoder.pt',map_location='cpu',weights_only=True)
    source,labels=load_source();source=add_motion(source,'train');thin=load_thin(source.index)
    if not np.array_equal(np.asarray(sorted(labels.unique())),classes):raise ValueError('Class mismatch')
    y=pd.Categorical(labels,categories=classes).codes
    model,encoder=fit_model(normalize(source),normalize(thin),Sequences('train'),Sequences('thin65'),y,classes,cfg['columns'],28,os.cpu_count() or 1,seed=917,pretrained_state=state)
    ids=sample_ids();test=add_motion(load_features('test').loc[ids],'test')
    peers=pd.concat([test,add_motion(load_features('unlabelled'),'unlabelled')],verify_integrity=True)
    bias=np.asarray(json.loads((ROOT/'reports/grouped/v010_verified_decoder/summary.json').read_text())['base_bias'])
    alternate=normalized(predict(model,encoder,normalize(test,peers),Sequences('test'))*bias)
    with np.load(ROOT/'models/v021_sequence_claims_blend/predictions.npz') as a,np.load(ROOT/'models/v010_verified_decoder/predictions.npz') as b:
        for z in (a,b):
            if not np.array_equal(z['ids'],ids.to_numpy(dtype=str)) or not np.array_equal(z['classes'],classes):raise ValueError('Prediction schema differs')
        final=normalized(np.clip(a['prob']+weights*(alternate-b['prob']),1e-9,None))
    folder=write_candidate(name,ids,classes,final,strict_swaps('target',ids),report)
    torch.save(model.state_dict(),folder/'sequence_model.pt')
    np.savez(folder/'tabular_encoder.npz',numeric=np.asarray(encoder.numeric),center=encoder.center,scale=encoder.scale,missing=encoder.missing,categorical=np.asarray(encoder.categorical),categories=encoder.categories.to_numpy(dtype=str))
