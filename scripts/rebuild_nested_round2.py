"""Strict development exclusion and frozen selection before outer verification.

Historical holdouts were previously inspected; this repairs structural leakage,
not the fact that experiment designers have seen historical aggregate metrics.
"""
import os,json,gc
os.environ["OMP_NUM_THREADS"]="3"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["POLARS_MAX_THREADS"]="3"
THREADS=3
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from build_round2_candidate import ROOT,RAW,PROCESSED,load_source,join_complete,prepare,lgb,file_hash,decode
from validate_pair_decoder import DEVELOPMENT,VERIFICATION
from validate_round2_specialists import observation_and_event_features,normalize,fit_specialists,mix
from validate_motion_candidate import add_motion,add_claims,load_thin,fit as fit_tree
from validate_sequence_candidate import Sequences,fit_model,predict
from refine_round2_decisions import normalized,macro_f1,optimize_bias,pair_evidence
import validate_full_features as full
import validate_balanced_gce as balanced
from nested_validation import outer_reserved_ids,guarded_partition,validate_selection_ids

WORK=ROOT/'reports/grouped/v049_strict_nested_rebuild'
THIN=PROCESSED/'v049_complete_thin_features'
DEV=('development_geographic','development_temporal','development_thinned')
VERIFY=('verification_geographic','verification_temporal')


def save_json(path,data):path.write_text(json.dumps(data,indent=2)+'\n')

def build_thin():
    from silence_physics import extract as silence
    from side_context_v2 import extract as side
    from encounters_sync import extract_for_universe
    from swaps import detect_swaps
    THIN.mkdir(exist_ok=True)
    pings=THIN/'train_clean_pings.parquet'
    if not pings.exists():pings.symlink_to(PROCESSED/'v2_stress65/source_thin65.parquet')
    for name,fn in [
        ('train_silence_physics',lambda dest:silence('train',processed_dir=THIN,output_path=dest)),
        ('train_side_context_v2',lambda dest:side('train',processed_dir=THIN,output_path=dest)),
        ('encounters_sync_train',lambda dest:extract_for_universe([pings],RAW/'vessels.csv').to_parquet(dest)),
        ('swaps_train',lambda dest:detect_swaps([pings]).to_parquet(dest))]:
        dest=THIN/f'{name}.parquet'
        if not dest.exists():print('Rebuilding complete thin feature family',name,flush=True);fn(dest)
        table=pd.read_parquet(dest,use_threads=False)
        if len(table)!=25000 or not table.index.is_unique:raise ValueError('Incomplete augmented features '+name)


def select_addon(panels,base,alternate,reference,penalty=.006):
    w=np.zeros(18);classes=next(iter(panels.values()))['classes']
    def objective(w):
        gains=[score(panels[k],normalized(np.clip(base[k]+w*(alternate[k]-reference[k]),1e-9,None)))-score(panels[k],base[k]) for k in DEV]
        return min(gains)+.5*np.mean(gains)-penalty*np.mean(w*w)
    best=objective(w)
    for _ in range(2):
        for j,c in enumerate(classes):
            if c=='identity_swap':continue
            for value in (0,.15,.3,.45):
                trial=w.copy();trial[j]=value;v=objective(trial)
                if v>best+1e-7:w,best=trial,v
    return w


def score(panel,p):return macro_f1(panel['truth'],decode(p,panel['classes'],panel['swap_mask']),18)

def calibrated(raw,settings):
    basebias=np.asarray(settings['base_bias']);expertbias=np.asarray(settings['expert_bias'])
    b010=normalized(raw['expert']*raw['pair']*expertbias)
    parts=np.stack([normalized(raw[c]*basebias) for c in ['sequence','claims','motion']])
    weights=np.asarray(settings['ensemble_weights'])
    b021=normalized(b010+np.sum(weights[:,None,:]*(parts-b010),axis=0))
    b028=normalized(np.clip(b021+np.asarray(settings['full_weights'])*(normalized(raw['full']*basebias)-b010),1e-9,None))
    control=normalized(.5*b021+.5*b028)
    alt=normalized(raw['balanced']*np.asarray(settings['candidate_bias']))
    candidate=normalized(np.clip(control+np.asarray(settings['candidate_weights'])*(alt-b010),1e-9,None))
    return control,candidate


def main():
    WORK.mkdir(exist_ok=True)
    protocol={'outer_selection_source':str(VERIFICATION),'inner_source':str(DEVELOPMENT),'policy':'Union of both outer holdouts excluded from every development fit and calibration row. Each outer model excludes its own entire holdout. All selection frozen before any outer fitting/scoring.','augmentation':'All selected thin feature families recomputed; no clean-feature copies in augmented rows.','historical_limitation':'Outer panels have been seen historically; this is structurally nested, not a new blind benchmark.','gate':{'minimum_each_outer_gain':.002,'minimum_mean_outer_gain':.005,'minimum_development_stress_gain':0},'threads':10}
    path=WORK/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:raise ValueError('Protocol changed')
    save_json(path,protocol)
    save_json(WORK/'runtime_resume.json',{'threads':THREADS,'reason':'Current user instructions cap parallelism at 3. Completed geographic development checkpoint retained; remaining fits use 3. Original protocol records initial 10-thread execution; selection and gates unchanged.'})
    dev=pd.read_csv(DEVELOPMENT/'fold_membership.csv',index_col='ship_id');outer=pd.read_csv(VERIFICATION/'fold_membership.csv',index_col='ship_id')
    excluded=outer_reserved_ids(outer)
    save_json(WORK/'outer_reserved_ids.json',excluded.tolist())
    build_thin()
    source,labels=load_source();source=add_claims(add_motion(observation_and_event_features(source,'train'),'train'),'train')
    thin=add_claims(load_thin(source.index),'thin65')
    for family in ['silence_physics','side_context_v2']:
        thin=join_complete(thin,pd.read_parquet(THIN/f'train_{family}.parquet',use_threads=False))
    for family in ['encounters_sync','swaps']:
        thin=join_complete(thin,pd.read_parquet(THIN/f'{family}_train.parquet',use_threads=False))
    classes=np.asarray(sorted(labels.unique()),dtype=str);y=pd.Series(pd.Categorical(labels,categories=classes).codes,index=labels.index)
    vtype=pd.read_csv(RAW/'vessels.csv',index_col='ship_id').vessel_type
    meta=json.loads((DEVELOPMENT/'summary.json').read_text());basecols=meta['splits']['temporal']['models']['drop_reporting_only']['features']
    specialparams=json.loads((ROOT/'reports/grouped/v009_conditional_specialists/summary.json').read_text())['params'];specialparams['n_jobs']=THREADS
    motionmeta=json.loads((ROOT/'reports/grouped/v012_motion_cadence/summary.json').read_text());seqcols=motionmeta['features']
    claimcols=json.loads((ROOT/'reports/grouped/v019_ais_claim_consistency/summary.json').read_text())['features']
    fullcols=[c for c in normalize(source.iloc[:50]) if not c.startswith(('senc_','swap_'))]
    cleanseq,thinseq=Sequences('train'),Sequences('thin65')

    def raw_fit(panel,split):
        key=f'{panel}_{split}';path=WORK/f'{key}_raw.npz'
        roles=dev if panel=='development' else outer
        expected_train,expected_eval=guarded_partition(roles,split,excluded,panel=='development')
        if path.exists():
            with np.load(path,allow_pickle=False) as z:out={k:z[k] for k in z.files}
            provenance=json.loads((WORK/f'{key}_membership.json').read_text())
            if provenance['train']!=expected_train.tolist() or not np.array_equal(out['ids'],expected_eval.to_numpy(dtype=str)):
                raise ValueError('Cached fit provenance differs from guarded partition')
            if panel=='development' and split=='temporal':
                with np.load(WORK/'development_thinned_raw.npz',allow_pickle=False) as z:extra={k:z[k] for k in z.files}
                return out,extra
            return out,None
        trainids,ids=expected_train,expected_eval
        if len(trainids.intersection(ids)):raise ValueError('Training/evaluation ID overlap')
        if panel=='development' and (len(trainids.intersection(excluded)) or len(ids.intersection(excluded))):raise ValueError('Outer-label contamination')
        if set(roles.loc[trainids,'encounter_group']) & set(roles.loc[ids,'encounter_group']):raise ValueError('Encounter group leakage')
        save_json(WORK/f'{key}_membership.json',{'train':trainids.tolist(),'evaluation':ids.tolist(),'outer_excluded_from_training':panel=='development'})
        truth=y.loc[ids].to_numpy();targets=[source.loc[ids]]
        if panel=='development' and split=='temporal':targets.append(thin.loc[ids])
        evaluations=[normalize(f) for f in targets]
        tr,val=prepare(normalize(source.loc[trainids]),pd.concat(evaluations,ignore_index=True),'invariant')
        print(key,len(trainids),'training ships;',len(ids),'evaluation ships; fitting core/specialists',flush=True)
        params={**meta['params'],'n_jobs':THREADS};core=lgb.LGBMClassifier(**params).fit(tr[basecols],y.loc[trainids].to_numpy())
        base=core.predict_proba(val[basecols]);experts=fit_specialists(tr,y.loc[trainids].to_numpy(),classes,basecols,specialparams)
        expert=mix(base,experts,val);del core,experts,tr,val;gc.collect()
        print(key,'sequence',flush=True)
        net,enc=fit_model(normalize(source.loc[trainids]),normalize(thin.loc[trainids]),cleanseq,thinseq,y.loc[trainids].to_numpy(),classes,seqcols,28,THREADS,seed=917)
        seqprob=np.concatenate([predict(net,enc,e,cleanseq if i==0 else thinseq) for i,e in enumerate(evaluations)]);del net,enc;gc.collect()
        print(key,'claims/motion',flush=True)
        _,claims=fit_tree('lightgbm',source.loc[trainids],thin.loc[trainids],y.loc[trainids].to_numpy(),evaluations,claimcols,classes,THREADS)
        _,motion=fit_tree('catboost',source.loc[trainids],thin.loc[trainids],y.loc[trainids].to_numpy(),evaluations,seqcols,classes,THREADS)
        print(key,'full-feature seed average / balanced CE',flush=True)
        parts=[full.fit(source.loc[trainids],thin.loc[trainids],y.loc[trainids].to_numpy(),evaluations,fullcols,THREADS,s,full.PARAMS)[0] for s in [7,8,9]]
        fullprob=[np.mean([p[i] for p in parts],axis=0) for i in range(len(evaluations))]
        balanced.Q=0.;ce,_=balanced.fit(source.loc[trainids],thin.loc[trainids],y.loc[trainids].to_numpy(),evaluations,fullcols,THREADS,131,{})
        del parts;gc.collect();outputs=[]
        for i,target in enumerate(targets):
            surrounding=target
            swaps=(surrounding.swap_reciprocal_dim_match.gt(0)&surrounding.swap_reciprocal_handoff_match.gt(0)).to_numpy()
            out={'ids':ids.to_numpy(dtype=str),'truth':truth,'classes':classes,'swap_mask':swaps,'pair':pair_evidence('train',ids,classes,vtype,surroundings=surrounding),'base':base[i*len(ids):(i+1)*len(ids)],'expert':expert[i*len(ids):(i+1)*len(ids)],'sequence':seqprob[i*len(ids):(i+1)*len(ids)],'claims':claims[i],'motion':motion[i],'full':fullprob[i],'balanced':ce[i]}
            filename=key if i==0 else 'development_thinned';np.savez_compressed(WORK/f'{filename}_raw.npz',**out);outputs.append(out)
        return outputs[0],outputs[1] if len(outputs)>1 else None

    panels={}
    for split in ['geographic','temporal']:
        p,stress=raw_fit('development',split);panels[f'development_{split}']=p
        if stress is not None:panels['development_thinned']=stress
    frozen=WORK/'frozen_selection.json'
    if frozen.exists():settings=json.loads(frozen.read_text())
    else:
        basebias=optimize_bias([(p['truth'],p['base'],p['swap_mask']) for p in panels.values()],classes)
        expertbias=optimize_bias([(p['truth'],p['expert']*p['pair'],p['swap_mask']) for p in panels.values()],classes)
        reference={k:normalized(p['expert']*p['pair']*expertbias) for k,p in panels.items()}
        from build_round2_sequence_ensemble import select_weights
        standard={k:(p['ids'],p['truth'],classes,p['swap_mask'],reference[k],np.stack([normalized(p[c]*basebias) for c in ['sequence','claims','motion']])) for k,p in panels.items()}
        ensemble=select_weights(standard)
        b021={k:normalized(reference[k]+np.sum(ensemble[:,None,:]*(standard[k][5]-reference[k]),axis=0)) for k in panels}
        wfull=select_addon(panels,b021,{k:normalized(p['full']*basebias) for k,p in panels.items()},reference)
        control={k:normalized(.5*b021[k]+.5*normalized(np.clip(b021[k]+wfull*(normalized(p['full']*basebias)-reference[k]),1e-9,None))) for k,p in panels.items()}
        cbias=optimize_bias([(p['truth'],p['balanced'],p['swap_mask']) for p in panels.values()],classes)
        weights=select_addon(panels,control,{k:normalized(p['balanced']*cbias) for k,p in panels.items()},reference)
        settings={'classes':classes.tolist(),'base_bias':basebias.tolist(),'expert_bias':expertbias.tolist(),'ensemble_weights':ensemble.tolist(),'full_weights':wfull.tolist(),'candidate_bias':cbias.tolist(),'candidate_weights':weights.tolist(),'fit_ids':{k:p['ids'].tolist() for k,p in panels.items()},'scope':'Development only; outer IDs absent from training and selection'}
        save_json(frozen,settings)
    validate_selection_ids(settings['fit_ids'],excluded)
    frozen_hash=file_hash(frozen);print('SELECTION FROZEN',frozen_hash,flush=True)
    for split in ['geographic','temporal']:
        p,_=raw_fit('verification',split);panels[f'verification_{split}']=p
        if file_hash(frozen)!=frozen_hash:raise ValueError('Selection changed during verification')
    scores={}
    from audit_addon_candidate import uncertainty
    for k,p in panels.items():
        control,candidate=calibrated(p,settings);a,b=score(p,control),score(p,candidate)
        scores[k]={'nested_v033_family_control':a,'candidate':b,'gain':b-a}
        if k in VERIFY:scores[k]['paired_group_bootstrap_95']=uncertainty(p['ids'],p['truth'],decode(control,classes,p['swap_mask']),decode(candidate,classes,p['swap_mask']),classes)
        np.savez_compressed(WORK/f'{k}_comparison.npz',ids=p['ids'],truth=p['truth'],classes=classes,swap_mask=p['swap_mask'],control=control,candidate=candidate)
        print(k,scores[k],flush=True)
    gains=[scores[k]['gain'] for k in VERIFY]
    passed=min(gains)>=.002 and np.mean(gains)>=.005 and scores['development_thinned']['gain']>=0
    save_json(WORK/'summary.json',{'run':WORK.name,'protocol':protocol,'scores':scores,'passed':bool(passed),'frozen_selection_sha256':frozen_hash,'artifact_sha256':{p.name:file_hash(p) for p in WORK.glob('*.npz')},'limitations':['Historical outer metrics were previously inspected; this is not a new blind test.','All peer features are label-free, source-wide transductive covariates.','Control rebuilds the v033 family with inner-only selection; it is not the exact historical v033 file.','No hidden public/private labels are available.']})

if __name__=='__main__':main()
