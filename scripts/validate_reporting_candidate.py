"""Test conditional cadence and burst augmentation against reconstructed v010.

New core models' development training excludes the union of verification ships. A fixed blend
is selected on development panels, then checked on clean and burst verification
panels. All holdouts are by ship; augmented copies never cross a fold boundary.
"""
import os
for key in ['POLARS_MAX_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,argparse
import numpy as np,pandas as pd,lightgbm as lgb
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from train import join_complete,prepare
from build_round2_candidate import load_source,load_features,decode,write_candidate,sample_ids
from recover_v010 import save_json,save_npz,full as fit_control
from refine_round2_decisions import macro_f1,normalized,pair_evidence,proposals
from validate_round2_specialists import normalize,observation_and_event_features
from stress_reporting import prediction_frame

ALPHA=.35
VARIANTS=['conditional_clean','conditional_burst']

def load_burst(directory):
    base=pd.read_parquet(directory/'train_features.parquet')
    base=join_complete(base,pd.read_parquet(directory/'train_context.parquet').add_prefix('exact_'))
    base=join_complete(base,pd.read_parquet(directory/'encounters_train.parquet'))
    full=base
    for name in ['train_silence_physics','train_side_context_v2','encounters_sync_train','swaps_train']:
        full=join_complete(full,pd.read_parquet(directory/f'{name}.parquet'))
    return base,full

def controls_on_shift(frame,ids,models,metadata,surroundings):
    manifest=json.loads((models/'manifest.json').read_text())
    domain_frame=normalize(frame.loc[ids])
    table,_=prepare(domain_frame,domain_frame,'invariant')
    def predict(filename,columns):
        booster=lgb.Booster(model_file=str(models/filename))
        return booster.predict(prediction_frame(table[columns],booster),num_threads=1)
    base=predict('base.txt',manifest['base_features'])
    expert=(1-manifest['specialist_fraction'])*base
    for spec in manifest['experts']:
        codes=np.asarray(spec['codes'])
        expert[:,codes]+=manifest['specialist_fraction']*base[:,codes].sum(1,keepdims=True)*predict(spec['file'],spec['features'])
    classes=np.asarray(metadata['classes'])
    vessels=pd.read_csv(ROOT/'data/raw/vessels.csv',index_col='ship_id').vessel_type
    pair=pair_evidence('train',ids,classes,vessels,surroundings=surroundings)
    prob=proposals(base,expert,pair,np.asarray(metadata['base_bias']),np.asarray(metadata['specialist_bias']))[metadata['selected']]
    swap=frame.loc[ids,'swap_reciprocal_dim_match'].gt(0)&frame.loc[ids,'swap_reciprocal_handoff_match'].gt(0)
    return prob,swap.to_numpy()

def fit_core(clean,burst,ids,truth,columns,params,variant,evaluations):
    frames=[clean.loc[ids]] if variant=='conditional_clean' else [clean.loc[ids],burst.loc[ids]]
    train=pd.concat(frames,ignore_index=True)
    val=pd.concat(evaluations,ignore_index=True)
    train,val=prepare(train,val,'invariant')
    y=np.tile(truth.loc[ids].to_numpy(),len(frames))
    weights=np.full(len(y),1/len(frames))
    model=lgb.LGBMClassifier(**params).fit(train[columns],y,sample_weight=weights)
    if not np.array_equal(model.classes_,np.arange(18)):raise ValueError('Class order differs')
    prob=model.predict_proba(val[columns])
    return model,np.split(prob,np.cumsum([len(f) for f in evaluations])[:-1])

def validate(name,control,cohort,threads):
    output=ROOT/'reports/grouped'/name;output.mkdir(parents=True,exist_ok=False)
    metadata=json.loads((control/'summary.json').read_text())
    basic,labels=load_source();classes=np.asarray(metadata['classes'])
    truth=pd.Series(pd.Categorical(labels,categories=classes).codes,index=labels.index)
    clean=join_complete(basic,pd.read_parquet(ROOT/'data/processed/train_reporting_normalization.parquet'))
    shifted,full_shift=load_burst(cohort)
    shifted=join_complete(shifted,pd.read_parquet(cohort/'train_reporting_normalization.parquet')).loc[clean.index]
    columns=[c for c in metadata['base_columns'] if c!='gap_ratio']+[c for c in clean if c.startswith('rnorm_')]
    params={**metadata['base_params'],'max_bin':95,'force_col_wise':True,'n_jobs':threads}
    verify=pd.read_csv(control/'verification_membership.csv',index_col='ship_id')
    excluded=verify.index[verify[['geographic','temporal']].eq('validation').any(axis=1)]
    surroundings=pd.read_parquet(cohort/'encounters_sync_train.parquet')
    panels={};selected=None
    for panel in ['development','verification']:
        roles=pd.read_csv(control/f'{panel}_membership.csv',index_col='ship_id')
        for split in ['geographic','temporal']:
            filename=f'{panel}_{split}'+('_raw' if panel=='verification' else '')+'.npz'
            with np.load(control/filename,allow_pickle=False) as archive:
                raw={k:archive[k] for k in archive.files}
            ids=pd.Index(raw['ids'],name='ship_id')
            if panel=='development':ids=ids[~ids.isin(excluded)]
            train_ids=roles.index[roles[split].eq('train')]
            if panel=='development':train_ids=train_ids[~train_ids.isin(excluded)]
            if len(train_ids.intersection(ids)):raise ValueError('Holdout leakage')
            positions=pd.Index(raw['ids']).get_indexer(ids)
            old=proposals(raw['base'],raw['specialist'],raw['pair'],np.asarray(metadata['base_bias']),
                          np.asarray(metadata['specialist_bias']))[metadata['selected']][positions]
            swap=raw['swap_mask'][positions];known=truth.loc[ids].to_numpy()
            stress,stress_swap=controls_on_shift(full_shift,ids,control/(Path(filename).stem+'_models'),metadata,surroundings)
            key=f'{panel}_{split}'
            metrics={'control_clean':macro_f1(known,decode(old,classes,swap),18),
                     'control_burst':macro_f1(known,decode(stress,classes,stress_swap),18)}
            arrays=dict(ids=ids.to_numpy(dtype=str),truth=known,classes=classes,control=old,
                        control_burst=stress,swap_mask=swap,burst_swap_mask=stress_swap)
            for variant in VARIANTS if panel=='development' else [selected]:
                print(key,variant,'training ships',len(train_ids),flush=True)
                model,pred=fit_core(clean,shifted,train_ids,truth,columns,params,variant,
                                    [clean.loc[ids],shifted.loc[ids]])
                for view,base,p,mask in [('clean',old,pred[0],swap),('burst',stress,pred[1],stress_swap)]:
                    mixed=(1-ALPHA)*base+ALPHA*normalized(p*np.asarray(metadata['base_bias']))
                    label=f'{variant}_{view}'
                    metrics[label]=macro_f1(known,decode(mixed,classes,mask),18);arrays[label]=mixed
                model.booster_.save_model(str(output/f'{key}_{variant}.txt'))
            panels[key]=metrics;save_npz(output/f'{key}.npz',**arrays)
            print(key,metrics,flush=True)
        if panel=='development':
            selected=max(VARIANTS,key=lambda v:np.mean([.5*(p[f'{v}_clean']-p['control_clean'])+
                        .5*(p[f'{v}_burst']-p['control_burst']) for k,p in panels.items() if k.startswith('development')]))
    checks=[p for k,p in panels.items() if k.startswith('verification')]
    clean_gain=[p[f'{selected}_clean']-p['control_clean'] for p in checks]
    burst_gain=[p[f'{selected}_burst']-p['control_burst'] for p in checks]
    passed=min(clean_gain)>=-.008 and np.mean(clean_gain)>=-.003 and min(burst_gain)>=-.005 and np.mean(burst_gain)>=.008
    report={'run':name,'control':str(control.relative_to(ROOT)),'cohort':str(cohort.relative_to(ROOT)),
            'selected':selected,'alpha':ALPHA,'params':params,'features':columns,'panels':panels,
            'verification_clean_gains':clean_gain,'verification_burst_gains':burst_gain,'promotion_passed':bool(passed),
            'new_core_training_excluded_verification_union':True,
            'limitations':'Noisy source labels; synthetic per-ship outages do not recreate weather or shared receiver failures. The reconstructed control retains its original non-nested calibration. Not a public score.'}
    save_json(output/'summary.json',report)
    print('Promotion passed:',bool(passed),flush=True)

def full(name,threads,candidate):
    from reporting_normalization import build_features
    out=ROOT/'reports/grouped'/name;report=json.loads((out/'summary.json').read_text())
    if not report['promotion_passed']:raise ValueError('Candidate did not pass verification')
    control=ROOT/report['control'];cohort=ROOT/report['cohort']
    control_name=control.name+'_full'
    archive=ROOT/'models'/control_name/'predictions.npz'
    if not archive.exists():fit_control(control.name,threads,control_name)
    cache=ROOT/'data/processed';target_path=cache/'target_reporting_normalization.parquet'
    if not target_path.exists():build_features([cache/'test_clean_pings.parquet',cache/'unlabelled_clean_pings.parquet'],
        target_path,cohort='target40k',model_dir=ROOT/'models/rnorm_target_v018')
    basic,labels=load_source();clean=join_complete(basic,pd.read_parquet(cache/'train_reporting_normalization.parquet'))
    shifted,_=load_burst(cohort);shifted=join_complete(shifted,pd.read_parquet(cohort/'train_reporting_normalization.parquet'))
    ids=sample_ids();test=join_complete(load_features('test').loc[ids],pd.read_parquet(target_path))
    classes=np.asarray(sorted(labels.unique()));truth=pd.Series(pd.Categorical(labels,categories=classes).codes,index=labels.index)
    model,prob=fit_core(clean,shifted,clean.index,truth,report['features'],{**report['params'],'n_jobs':threads},report['selected'],[test])
    control_meta=json.loads((control/'summary.json').read_text())
    with np.load(archive,allow_pickle=False) as z:
        if not np.array_equal(z['ids'],ids) or not np.array_equal(z['classes'],classes):raise ValueError('Control class/ID mismatch')
        mixed=(1-report['alpha'])*z['prob']+report['alpha']*normalized(prob[0]*np.asarray(control_meta['base_bias']))
        model_dir=write_candidate(candidate,ids,classes,mixed,z['swap_mask'],report.copy())
    model.booster_.save_model(str(model_dir/'reporting_core.txt'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='v019_conditional_burst')
    parser.add_argument('--control',type=Path,default=ROOT/'reports/grouped/v018_recovered_v010')
    parser.add_argument('--cohort',type=Path,default=ROOT/'data/processed/v018_burst')
    parser.add_argument('--threads',type=int,choices=[1,2,3],default=2)
    parser.add_argument('--full',action='store_true');parser.add_argument('--candidate',default='v019_conditional_burst')
    args=parser.parse_args()
    for value in [args.name,args.candidate]:
        if not value.isascii() or not value.replace('_','').replace('-','').isalnum():parser.error('Invalid run name')
    args.control=args.control.resolve();args.cohort=args.cohort.resolve()
    if args.full:full(args.name,args.threads,args.candidate)
    else:validate(args.name,args.control,args.cohort,args.threads)
