"""Reconstruct the v010 control algorithm without replaying rejected experiments.

Stages are explicit so memory-heavy feature extraction can run separately from
model comparisons. Results belong to a new run directory: nothing is presented
as an original Claude artifact or as a new public score. No network/upload code.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS'):
    os.environ[key]='1'

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from build_round2_candidate import (RAW,PROCESSED,decode,load_features,load_source,
                                    sample_ids,strict_swaps,write_candidate)
from refine_round2_decisions import NAMES,macro_f1,optimize_bias,pair_evidence,proposals
from train import prepare
from validate_grouped import PAIR_RULE,feature_variants,file_hash
from validate_round2_specialists import fit_specialists,mix,normalize,observation_and_event_features
from validation_groups import persistent_pairs,encounter_groups,blocked_roles


def save_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def save_npz(path,**values):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as handle:np.savez_compressed(handle,**values)
    tmp.replace(path)


def prepare_dependencies(splits):
    """Build only missing dependencies, sequentially and with bounded batches."""
    from silence_physics import extract as silence
    from side_context_v2 import extract as context
    from encounters_sync import extract_for_universe
    from swaps import detect_swaps
    for split in splits:
        clean=PROCESSED/f'{split}_clean_pings.parquet'
        if not clean.exists():raise FileNotFoundError(f'First build {clean.name} with src/ping_cache.py')
        for suffix,extractor in [('silence_physics',silence),('side_context_v2',context)]:
            path=PROCESSED/f'{split}_{suffix}.parquet'
            if not path.exists():extractor(split)
            else:print('Reusing',path.name,flush=True)
    for side,names in [('train',['train']),('target',['test','unlabelled'])]:
        if not set(names).issubset(splits):continue
        paths=[PROCESSED/f'{split}_clean_pings.parquet' for split in names]
        for prefix,extractor in [
            ('encounters_sync',lambda:extract_for_universe(paths,RAW/'vessels.csv')),
            ('swaps',lambda:detect_swaps(paths)),
        ]:
            path=PROCESSED/f'{prefix}_{side}.parquet'
            if path.exists():print('Reusing',path.name,flush=True)
            else:
                print('Building',path.name,flush=True)
                extractor().to_parquet(path)


def memberships(source,output):
    """Reproduce the v005/v006 graph and full-track blocked-role definitions."""
    pair_path=output/'encounter_pairs.csv'
    if pair_path.exists():pairs=pd.read_csv(pair_path,dtype=str)
    else:
        pings=pd.read_parquet(RAW/'train_pings.parquet',columns=['ship_id','ts','lat','lon'],use_threads=False)
        pairs=persistent_pairs(pings,**PAIR_RULE)
        pairs.to_csv(pair_path,index=False)
        del pings
    groups=encounter_groups(source.index,pairs)
    panels={}
    for panel in ['development','verification']:
        roles=groups.to_frame()
        for split,buffer in [('geographic',.25),('temporal',24*3600)]:
            options={'quantile':.78}
            if panel=='development':
                options=({'quantile':.22,'validate_lower':True} if split=='geographic'
                         else {'quantile':.52,'validation_end_quantile':.78})
            roles[split],_=blocked_roles(source,groups,split=split,buffer=buffer,**options)
        path=output/f'{panel}_membership.csv'
        if path.exists():
            saved=pd.read_csv(path,index_col='ship_id')
            pd.testing.assert_frame_equal(saved,roles,check_dtype=False)
        else:roles.to_csv(path)
        panels[panel]=roles
    for split in ['geographic','temporal']:
        if (panels['development'][split].eq('validation') & panels['verification'][split].eq('validation')).any():
            raise ValueError('Development and verification validation ships overlap')
    print('Encounter graph:',len(pairs),'pairs;',groups.nunique(),'groups',flush=True)
    return panels


def check_prob(prob,rows,classes):
    if prob.shape!=(rows,len(classes)) or not np.isfinite(prob).all() or not np.allclose(prob.sum(1),1):
        raise ValueError('Invalid or misordered probability matrix')


def fit_panel(source,truth,classes,roles,columns,base_params,expert_params,path):
    train_ids=roles.index[roles.eq('train')]
    ids=roles.index[roles.eq('validation')]
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        if not np.array_equal(arrays['ids'],ids.to_numpy(dtype=str)) or not np.array_equal(arrays['truth'],truth.loc[ids]):
            raise ValueError('Cached panel IDs or truth differ')
        if not np.array_equal(arrays['classes'],classes):raise ValueError('Cached panel classes differ')
        if not (path.parent/(path.stem+'_models')/'manifest.json').exists():
            raise ValueError('Cached panel lacks validation models; use a fresh recovery run')
        print('Reusing',path.name,flush=True)
        return arrays
    train,val=prepare(normalize(source.loc[train_ids]),normalize(source.loc[ids]),'invariant')
    codes=np.arange(len(classes))
    if not np.array_equal(np.unique(truth.loc[train_ids]),codes):raise ValueError('Training panel lacks classes')
    print(path.stem,': base',len(train),'ships x',len(columns),'features',flush=True)
    started=perf_counter()
    model=lgb.LGBMClassifier(**base_params).fit(train[columns],truth.loc[train_ids].to_numpy())
    if not np.array_equal(model.classes_,codes):raise ValueError('Base model class order changed')
    base=model.predict_proba(val[columns])
    experts=fit_specialists(train,truth.loc[train_ids].to_numpy(),classes,columns,expert_params)
    specialist=mix(base,experts,val)
    models=path.parent/(path.stem+'_models');models.mkdir(exist_ok=True)
    model.booster_.save_model(str(models/'base.txt'))
    expert_meta=[]
    for codes,expert,features in experts:
        filename=f'expert_{classes[codes[0]]}.txt'
        expert.booster_.save_model(str(models/filename))
        expert_meta.append({'file':filename,'codes':codes.tolist(),'features':features})
    save_json(models/'manifest.json',{'classes':classes.tolist(),'base_features':columns,
                                     'specialist_fraction':.5,'experts':expert_meta})
    vessel_type=pd.read_csv(RAW/'vessels.csv',index_col='ship_id').vessel_type
    arrays=dict(ids=ids.to_numpy(dtype=str),truth=truth.loc[ids].to_numpy(),classes=classes,
                base=base,specialist=specialist,swap_mask=strict_swaps('train',ids).to_numpy(),
                pair=pair_evidence('train',ids,classes,vessel_type))
    check_prob(base,len(ids),classes);check_prob(specialist,len(ids),classes)
    save_npz(path,**arrays)
    print(path.stem,'finished in',round(perf_counter()-started,1),'seconds',flush=True)
    return arrays


def calibrate(development,verification,classes):
    excluded=set()
    for roles in verification.values():excluded.update(roles.index[roles.eq('validation')])
    base_panels=[];expert_panels=[];counts=[]
    for arrays in development.values():
        keep=~pd.Index(arrays['ids']).isin(excluded)
        base_panels.append((arrays['truth'][keep],arrays['base'][keep],arrays['swap_mask'][keep]))
        expert_panels.append((arrays['truth'][keep],arrays['specialist'][keep]*arrays['pair'][keep],arrays['swap_mask'][keep]))
        counts.append(int(keep.sum()))
    return optimize_bias(base_panels,classes),optimize_bias(expert_panels,classes),counts


def validate(name,threads):
    output=ROOT/'reports/grouped'/name;output.mkdir(parents=True,exist_ok=True)
    basic,labels=load_source()
    source=observation_and_event_features(basic,'train')
    classes=np.asarray(sorted(labels.unique()),dtype=str)
    truth=pd.Series(pd.Categorical(labels,categories=classes).codes,index=labels.index)
    prepared,_=prepare(basic,basic,'invariant')
    columns=feature_variants(prepared.columns,factorial=True)['drop_reporting_only']
    frozen=json.loads((ROOT/'reports/v002_context_encounters.json').read_text())
    base_params={**frozen['params'],'n_estimators':frozen['best_iteration'],'n_jobs':threads}
    expert_params={**base_params,'n_estimators':180,'learning_rate':.055,'num_leaves':19,
                   'min_child_samples':30,'max_bin':63,'force_col_wise':True}
    paths=[RAW/'train_labels.csv',ROOT/'reports/train_order.json',ROOT/'reports/v002_context_encounters.json']
    paths += [PROCESSED/f'{s}.parquet' for s in [
        'train_features','train_context','encounters_train','train_silence_physics',
        'train_side_context_v2','encounters_sync_train','swaps_train']]
    config={'algorithm':'reconstructed_v010_v1','base_params':base_params,'expert_params':expert_params,
            'base_columns':columns,'classes':classes.tolist(),
            'input_sha256':{str(p.relative_to(ROOT)):file_hash(p) for p in paths}}
    config_path=output/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Recovery configuration or input hashes changed; use a new run name')
    save_json(config_path,config)
    folds=memberships(basic,output)
    development={split:fit_panel(source,truth,classes,folds['development'][split],columns,base_params,expert_params,
                                 output/f'development_{split}.npz') for split in ['geographic','temporal']}
    base_bias,expert_bias,counts=calibrate(development,
        {split:folds['verification'][split] for split in ['geographic','temporal']},classes)
    scores={}
    for split in ['geographic','temporal']:
        arrays=fit_panel(source,truth,classes,folds['verification'][split],columns,base_params,expert_params,
                         output/f'verification_{split}_raw.npz')
        candidates=proposals(arrays['base'],arrays['specialist'],arrays['pair'],base_bias,expert_bias)
        scores[split]={key:macro_f1(arrays['truth'],decode(p,classes,arrays['swap_mask']),len(classes))
                       for key,p in candidates.items()}
        save_npz(output/f'verification_{split}.npz',ids=arrays['ids'],truth=arrays['truth'],classes=classes,
                 swap_mask=arrays['swap_mask'],**candidates)
        print('Verification',split,scores[split],flush=True)
    deltas={variant:[s[variant]-s['v008'] for s in scores.values()] for variant in NAMES}
    eligible=[v for v,d in deltas.items() if min(d)>=-.006 and np.mean(d)>=.004]
    selected=max(eligible,key=lambda v:np.mean(deltas[v]),default='v008')
    reference={'geographic':.30974,'temporal':.36678}
    report={**config,'run':name,'selected':selected,'verification':scores,'base_bias':base_bias.tolist(),
            'specialist_bias':expert_bias.tolist(),'development_ships_per_panel':counts,
            'minimum_required_mean_gain':.004,'maximum_panel_loss':.006,'pair_multiplier':2.25,
            'documented_v010_reference':reference,
            'max_abs_difference_from_documented_calibrated_specialists':max(
                abs(scores[s]['calibrated_specialists']-reference[s]) for s in reference),
            'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','lightgbm','polars']},
            'artifact_sha256':{p.name:file_hash(p) for p in output.glob('*.npz')},
            'limitations':['Fresh reconstruction, not an original archived v010 artifact.',
                           'Local noisy-source diagnostics, not new public or private scores.',
                           'Source-wide unlabeled encounter features match the original control setup.',
                           'Direct calibration rows exclude verification IDs, but development model training '
                           'can include verification ships; this recreates v010 rather than fully nested validation.']}
    verification_union=folds['verification'].index[folds['verification'][['geographic','temporal']].eq('validation').any(axis=1)]
    report['development_training_overlap_with_verification_union']={split:int(
        (folds['development'][split].eq('train') & folds['development'].index.isin(verification_union)).sum())
        for split in ['geographic','temporal']}
    source_swap=strict_swaps('train',source.index)
    report['source_swap_rule']={'matches':int(source_swap.sum()),
                               'labelled_identity_swap':int(labels.loc[source_swap].eq('identity_swap').sum())}
    save_json(output/'summary.json',report)
    return report


def full(name,threads,candidate_name):
    output=ROOT/'reports/grouped'/name
    report=json.loads((output/'summary.json').read_text())
    prepare_dependencies(['test','unlabelled'])
    source,labels=load_source();source=observation_and_event_features(source,'train')
    ids=sample_ids();test_base=load_features('test').loc[ids]
    peers=pd.concat([test_base,load_features('unlabelled')],verify_integrity=True)
    train,test=prepare(normalize(source),normalize(observation_and_event_features(test_base,'test'),peers),'invariant')
    classes=np.asarray(report['classes']);truth=pd.Categorical(labels,categories=classes).codes
    columns=report['base_columns'];params={**report['base_params'],'n_jobs':threads}
    model=lgb.LGBMClassifier(**params).fit(train[columns],truth)
    if not np.array_equal(model.classes_,np.arange(len(classes))):raise ValueError('Full model class order changed')
    base=model.predict_proba(test[columns]);experts=[]
    if report['selected'] not in ['v008','calibrated_v008']:
        experts=fit_specialists(train,truth,classes,columns,{**report['expert_params'],'n_jobs':threads})
        expert=mix(base,experts,test)
    else:expert=base
    vessel_type=pd.read_csv(RAW/'vessels.csv',index_col='ship_id').vessel_type
    variants=proposals(base,expert,pair_evidence('target',ids,classes,vessel_type),
                       np.asarray(report['base_bias']),np.asarray(report['specialist_bias']))
    artifact=write_candidate(candidate_name,ids,classes,variants[report['selected']],strict_swaps('target',ids),
                             {'run':candidate_name,'reconstructed_control':name,'selected':report['selected'],
                              'source_validation':report['verification'],'public_score':None})
    model.booster_.save_model(str(artifact/'booster.txt'))
    for codes,expert,_ in experts:expert.booster_.save_model(str(artifact/f'expert_{classes[codes[0]]}.txt'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='v018_recovered_v010')
    parser.add_argument('--stage',choices=['prepare','validate','full'],required=True)
    parser.add_argument('--splits',nargs='+',default=['train'],choices=['train','test','unlabelled'])
    parser.add_argument('--threads',type=int,choices=[1,2,3],default=2)
    parser.add_argument('--candidate-name')
    args=parser.parse_args()
    for value in [args.name,args.candidate_name or args.name+'_control']:
        if not value.isascii() or not value.replace('_','').replace('-','').isalnum():parser.error('Invalid run name')
    if args.stage=='prepare':prepare_dependencies(args.splits)
    elif args.stage=='validate':validate(args.name,args.threads)
    else:full(args.name,args.threads,args.candidate_name or args.name+'_control')
