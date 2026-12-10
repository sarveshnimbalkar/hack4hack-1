"""Audit one frozen GPS discontinuity rule against reconstructed v010 panels.

No training, threshold search, test-label access or upload occurs. Optional
candidate export requires the prespecified northern/late verification gate.
"""
import argparse
import json
from pathlib import Path
import sys

from build_round2_candidate import ROOT,PROCESSED,decode,file_hash,np,pd,sample_ids,write_candidate
from refine_round2_decisions import macro_f1,proposals
from sklearn.metrics import classification_report

RULE='swap_event_count > 0 and swap_dim_changed == 0; strict identity-swap decisions take precedence'


def physical_decode(prob,classes,strict_swaps,features):
    """Apply exactly the frozen event predicate, preserving strict swap priority."""
    if not {'swap_event_count','swap_dim_changed'}.issubset(features.columns):
        raise ValueError('Missing physical discontinuity features')
    strict=np.asarray(strict_swaps,dtype=bool)
    if len(features)!=len(prob) or strict.shape!=(len(prob),):raise ValueError('Misaligned decoder inputs')
    gps=np.flatnonzero(classes=='gps_spoofing')
    if len(gps)!=1:raise ValueError('Expected one GPS spoofing class')
    baseline=decode(prob,classes,strict)
    eligible=(features.swap_event_count.gt(0)&features.swap_dim_changed.eq(0)).to_numpy()&~strict
    prediction=baseline.copy();prediction[eligible]=gps.item()
    return baseline,prediction,eligible


def panel_metrics(truth,baseline,prediction,eligible,classes):
    gps=np.flatnonzero(classes=='gps_spoofing').item()
    changed=baseline!=prediction
    before=baseline==truth;after=prediction==truth
    support=int(eligible.sum());correct=int((truth[eligible]==gps).sum())
    return {
        'ships':len(truth),'rule_support':support,'rule_labelled_gps_spoofing':correct,
        'rule_source_precision':correct/support if support else None,
        'baseline_macro_f1':macro_f1(truth,baseline,len(classes)),
        'decoded_macro_f1':macro_f1(truth,prediction,len(classes)),
        'changed_predictions':int(changed.sum()),
        'wrong_to_correct':int((changed&~before&after).sum()),
        'correct_to_wrong':int((changed&before&~after).sum()),
        'wrong_to_other_wrong':int((changed&~before&~after).sum()),
        'baseline_classification':classification_report(truth,baseline,labels=np.arange(len(classes)),
                                                       target_names=classes,output_dict=True,zero_division=0),
        'decoded_classification':classification_report(truth,prediction,labels=np.arange(len(classes)),
                                                      target_names=classes,output_dict=True,zero_division=0),
    }


def read_panel(control,panel,split,metadata):
    path=control/(f'development_{split}.npz' if panel=='development' else f'verification_{split}.npz')
    with np.load(path,allow_pickle=False) as z:arrays={key:z[key] for key in z.files}
    if panel=='development':
        selected=proposals(arrays['base'],arrays['specialist'],arrays['pair'],
                           np.asarray(metadata['base_bias']),np.asarray(metadata['specialist_bias']))[metadata['selected']]
    else:selected=arrays[metadata['selected']]
    return arrays,selected,path


def audit(name,control):
    metadata_path=control/'summary.json'
    metadata=json.loads(metadata_path.read_text())
    classes=np.asarray(metadata['classes'],dtype=str)
    if len(classes)!=18:raise ValueError('Expected all 18 competition classes')
    if metadata['selected'] not in ['v008','calibrated_v008','specialists','specialists_with_pair_evidence','calibrated_specialists']:
        raise ValueError('Unknown reconstructed control decoder')
    verification_path=control/'verification_membership.csv'
    verification=pd.read_csv(verification_path,index_col='ship_id')
    excluded=verification.index[verification[['geographic','temporal']].eq('validation').any(axis=1)]
    source_path=PROCESSED/'swaps_train.parquet'
    source=pd.read_parquet(source_path,use_threads=False)
    if not source.index.is_unique:raise ValueError('Duplicate source physical-feature IDs')
    output=ROOT/'reports/grouped'/name
    if output.exists():raise FileExistsError(output)
    # Verify inputs are complete before creating the immutable audit directory.
    loaded={}
    inputs=[metadata_path,verification_path,source_path]
    for panel in ['development','verification']:
        membership_path=control/f'{panel}_membership.csv'
        roles=pd.read_csv(membership_path,index_col='ship_id')
        inputs.append(membership_path)
        for split in ['geographic','temporal']:
            arrays,prob,path=read_panel(control,panel,split,metadata)
            ids=pd.Index(arrays['ids'],name='ship_id')
            expected=roles.index[roles[split].eq('validation')]
            if not ids.is_unique or not np.array_equal(ids,expected) or not np.array_equal(arrays['classes'],classes):
                raise ValueError('Panel IDs/classes do not match recovered memberships')
            if prob.shape!=(len(ids),len(classes)) or not np.isfinite(prob).all() or not np.allclose(prob.sum(1),1):
                raise ValueError('Invalid control probabilities')
            keep=~ids.isin(excluded) if panel=='development' else np.ones(len(ids),dtype=bool)
            loaded[f'{panel}_{split}']=(ids[keep],arrays['truth'][keep],prob[keep],arrays['swap_mask'][keep])
            inputs.append(path)
    output.mkdir(parents=True,exist_ok=False)
    scores={}
    for key,(ids,truth,prob,swaps) in loaded.items():
        baseline,prediction,eligible=physical_decode(prob,classes,swaps,source.loc[ids])
        result=panel_metrics(truth,baseline,prediction,eligible,classes)
        result['delta_macro_f1']=result['decoded_macro_f1']-result['baseline_macro_f1']
        scores[key]=result
        np.savez_compressed(output/f'{key}.npz',ids=ids.to_numpy(dtype=str),truth=truth,classes=classes,
                            prob=prob,baseline_pred=baseline,decoded_pred=prediction,
                            rule_mask=eligible,swap_mask=swaps)
        print(key,{k:result[k] for k in ['rule_support','rule_source_precision','baseline_macro_f1',
                                       'decoded_macro_f1','delta_macro_f1','changed_predictions']},flush=True)
    deltas=[scores[f'verification_{split}']['delta_macro_f1'] for split in ['geographic','temporal']]
    promoted=bool(np.mean(deltas)>=.003 and min(deltas)>=-.004)
    report={'run':name,'control_directory':str(control.relative_to(ROOT)),
            'control_selected':metadata['selected'],'classes':classes.tolist(),'rule':RULE,
            'source_only':True,'panels':scores,'promoted':promoted,
            'verification_mean_gain':float(np.mean(deltas)),
            'promotion_gate':{'minimum_mean_gain':.003,'maximum_panel_loss':.004},
            'input_sha256':{str(p.relative_to(ROOT)):file_hash(p) for p in set(inputs)},
            'limitations':['One frozen rule; no threshold optimization.',
                           'Source labels are noisy; diagnostic precision is not target precision.',
                           'Reconstruction and calibration share the control limitations; this is not a public score.']}
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Promotion gate:',promoted,flush=True)
    return report


def export(name,candidate_name,control_candidate=None):
    report=json.loads((ROOT/'reports/grouped'/name/'summary.json').read_text())
    if not report['promoted']:raise ValueError('Frozen rule did not pass its verification gate')
    for relative,digest in report['input_sha256'].items():
        if file_hash(ROOT/relative)!=digest:raise ValueError(f'Audited input changed: {relative}')
    control=ROOT/report['control_directory']
    control_candidate=control_candidate or control.name+'_control'
    full_manifest=ROOT/'models'/control_candidate/'manifest.json'
    full_metadata=json.loads(full_manifest.read_text())
    if (full_metadata.get('reconstructed_control')!=control.name
            or full_metadata.get('selected')!=report['control_selected']):
        raise ValueError('Full candidate was not built from the audited reconstructed control')
    path=ROOT/'models'/control_candidate/'predictions.npz'
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    ids=sample_ids();classes=np.asarray(report['classes'])
    if not np.array_equal(arrays['ids'],ids.to_numpy(dtype=str)) or not np.array_equal(arrays['classes'],classes):
        raise ValueError('Recovered full candidate IDs/classes differ')
    target_path=PROCESSED/'swaps_target.parquet'
    features=pd.read_parquet(target_path,use_threads=False)
    if not features.index.is_unique:raise ValueError('Duplicate target feature IDs')
    _,prediction,eligible=physical_decode(arrays['prob'],classes,arrays['swap_mask'],features.loc[ids])
    artifact=write_candidate(candidate_name,ids,classes,arrays['prob'],arrays['swap_mask'],
                              {'run':candidate_name,'physical_rule_audit':name,'rule':RULE,
                               'control_candidate':control_candidate,'target_rule_support':int(eligible.sum()),
                               'source_verification_mean_gain':report['verification_mean_gain'],
                               'input_sha256':{str(path.relative_to(ROOT)):file_hash(path),
                                               str(full_manifest.relative_to(ROOT)):file_hash(full_manifest),
                                               str(target_path.relative_to(ROOT)):file_hash(target_path)},
                               'public_score':None},decoded=prediction)
    print('Prepared local candidate:',artifact,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--control',type=Path,default=ROOT/'reports/grouped/v018_recovered_v010')
    parser.add_argument('--stage',choices=['audit','export'],default='audit')
    parser.add_argument('--candidate-name')
    parser.add_argument('--control-candidate')
    args=parser.parse_args()
    for value in [v for v in [args.name,args.candidate_name,args.control_candidate] if v]:
        if not value.isascii() or not value.replace('_','').replace('-','').isalnum():parser.error('Invalid run/candidate name')
    if args.stage=='audit':audit(args.name,args.control)
    if args.candidate_name:export(args.name,args.candidate_name,args.control_candidate)
    elif args.stage=='export':parser.error('--candidate-name is required for export')
