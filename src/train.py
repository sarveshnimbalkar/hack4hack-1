"""Reproducible LightGBM training, holdouts, and validated submissions."""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np,pandas as pd,lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,classification_report
ROOT=Path(__file__).resolve().parents[1]

def join_complete(base,extra):
    assert base.index.is_unique and extra.index.is_unique,'Duplicate feature IDs'
    missing=base.index.difference(extra.index)
    assert len(missing)==0,f'Missing feature rows for {len(missing)} ships'
    return base.join(extra,validate='one_to_one')

def write_candidate(x,xt,y,classes,test_index,params,name):
    final=lgb.LGBMClassifier(**params).fit(x,y)
    final.booster_.save_model(str(ROOT/'models'/f'{name}.txt'))
    prob=final.predict_proba(xt)
    np.savez_compressed(ROOT/'models'/f'{name}_test.npz',ids=test_index.values.astype(str),prob=prob,classes=classes)
    sub=pd.DataFrame({'id':test_index,'label':classes[prob.argmax(1)]})
    sample=pd.read_csv(ROOT/'data/raw/sample_submission.csv')
    sub=sample[['id']].merge(sub,on='id',validate='one_to_one')
    assert len(sub)==15000 and sub.id.is_unique and sub.label.notna().all() and set(sub.label)<=set(classes)
    path=ROOT/'submissions'/f'{name}.csv';sub.to_csv(path,index=False)
    manifest={'classes':classes.tolist(),'features':list(x.columns),'params':params,'submission_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT/'models'/f'{name}_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('VALIDATED SUBMISSION',path,'SHA256',manifest['submission_sha256'],flush=True)

def prepare(a,b,mode):
    # Absolute calendar and coordinates do not transfer across seas.
    drop=['ts_min','ts_max','owner_id','destination_mode']
    if mode=='invariant':
        drop += [c for c in a if c.startswith(('lat_','lon_')) and not c.endswith('std')]
        drop += ['firmware_mode','registry_flag']
    a=a.drop(columns=drop,errors='ignore').copy();b=b[a.columns].copy()
    for c in a:
        if a[c].dtype=='object' or isinstance(a[c].dtype,pd.CategoricalDtype):
            cats=sorted(set(a[c].fillna('NA').astype(str))|set(b[c].fillna('NA').astype(str)))
            a[c]=pd.Categorical(a[c].fillna('NA').astype(str),categories=cats)
            b[c]=pd.Categorical(b[c].fillna('NA').astype(str),categories=cats)
        else:
            a[c]=a[c].replace([np.inf,-np.inf],np.nan);b[c]=b[c].replace([np.inf,-np.inf],np.nan)
    return a,b

def main(args):
    if args.fit_only and args.validate_only:raise ValueError('--fit-only and --validate-only are mutually exclusive')
    for folder in ['reports','models','submissions']:(ROOT/folder).mkdir(parents=True,exist_ok=True)
    existing=None
    if args.fit_only:
        existing=json.loads((ROOT/'reports'/f'{args.name}.json').read_text())
        args.mode=existing['mode']
        for flag in ['context','encounters','temporal','fast_sequence']:setattr(args,flag,existing.get(flag,False))
    raw=ROOT/'data/raw'; processed=ROOT/'data/processed'
    f=pd.read_parquet(processed/'train_features.parquet');t=pd.read_parquet(processed/'test_features.parquet')
    order_path=ROOT/'reports/train_order.json'
    if order_path.exists():
        order=json.loads(order_path.read_text());assert len(order)==len(f) and set(order)==set(f.index)
        f=f.reindex(order)
    else:
        # Pin row order so rebuilding a parallel group-by cannot change the folds.
        order_path.write_text(json.dumps(f.index.tolist()))
    if args.context:
        f=join_complete(f,pd.read_parquet(processed/'train_context.parquet').add_prefix('exact_'))
        t=join_complete(t,pd.read_parquet(processed/'test_context.parquet').add_prefix('exact_'))
    if args.encounters:
        f=join_complete(f,pd.read_parquet(processed/'encounters_train.parquet'))
        t=join_complete(t,pd.read_parquet(processed/'encounters_target.parquet'))
    if args.temporal:
        f=join_complete(f,pd.read_parquet(processed/'train_temporal.parquet'))
        t=join_complete(t,pd.read_parquet(processed/'test_temporal.parquet'))
    if args.fast_sequence:
        f=join_complete(f,pd.read_parquet(processed/'train_fastsequence.parquet'))
        t=join_complete(t,pd.read_parquet(processed/'test_fastsequence.parquet'))
    labels=pd.read_csv(raw/'train_labels.csv').set_index('ship_id').label.reindex(f.index)
    classes=np.array(sorted(labels.unique()));y=pd.Categorical(labels,categories=classes).codes
    x,xt=prepare(f,t,args.mode)
    if existing is not None:
        expected=existing.get('features')
        if expected is None:
            # Older reports can recover their exact schema from the validation model.
            expected=lgb.Booster(model_file=str(ROOT/'models'/f'{args.name}_validation.txt')).feature_name()
        assert list(x.columns)==expected,'Ordered feature schema differs from validation run'
        params=existing['params'].copy();params['n_estimators']=max(1,existing['best_iteration']);params['n_jobs']=args.threads
        write_candidate(x,xt,y,classes,t.index,params,args.name)
        return
    if args.split=='random':
        tr,va=train_test_split(np.arange(len(y)),test_size=.22,stratify=y,random_state=args.seed)
    elif args.split=='geographic':
        # Contiguous spatial holdout; boundaries selected without labels.
        va=np.where(f.lat_mean>=f.lat_mean.quantile(.78))[0];tr=np.where(f.lat_mean<f.lat_mean.quantile(.78))[0]
    elif args.split=='temporal':
        va=np.where(f.ts_min>=f.ts_min.quantile(.78))[0];tr=np.where(f.ts_min<f.ts_min.quantile(.78))[0]
    params=dict(n_estimators=args.trees,learning_rate=args.learning_rate,num_leaves=23,max_depth=-1,min_child_samples=65,
        colsample_bytree=.85,subsample=.85,subsample_freq=1,reg_lambda=6,reg_alpha=.3,
        class_weight='balanced',verbosity=-1,n_jobs=args.threads,random_state=args.seed)
    if args.fast:params.update(max_bin=63,num_leaves=15,min_child_samples=80,force_col_wise=True)
    if args.min_child is not None:params['min_child_samples']=args.min_child
    if args.leaves is not None:params['num_leaves']=args.leaves
    if args.max_bin is not None:params['max_bin']=args.max_bin
    if args.f1_stopping:params['metric']='None'
    def macro_f1_metric(truth,prob):
        return 'macro_f1',f1_score(truth,np.argmax(prob,axis=1),labels=np.arange(len(classes)),average='macro',zero_division=0),True
    m=lgb.LGBMClassifier(**params)
    m.fit(x.iloc[tr],y[tr],eval_set=[(x.iloc[va],y[va])],eval_metric=macro_f1_metric if args.f1_stopping else None,callbacks=[lgb.early_stopping(80,first_metric_only=True,verbose=False),lgb.log_evaluation(100)])
    p=m.predict_proba(x.iloc[va]);pred=p.argmax(1)
    report={'run':args.name,'mode':args.mode,'split':args.split,'context':args.context,'encounters':args.encounters,'temporal':args.temporal,'fast_sequence':args.fast_sequence,'seed':args.seed,'macro_f1':f1_score(y[va],pred,average='macro',labels=np.arange(len(classes)),zero_division=0),
        'best_iteration':m.best_iteration_,'train_rows':len(tr),'valid_rows':len(va),'n_features':x.shape[1],'features':list(x.columns),
        'classification':classification_report(y[va],pred,labels=np.arange(len(classes)),target_names=classes,output_dict=True,zero_division=0),'params':params}
    print(json.dumps(report,indent=2),flush=True)
    (ROOT/'reports'/f'{args.name}.json').write_text(json.dumps(report,indent=2))
    m.booster_.save_model(str(ROOT/'models'/f'{args.name}_validation.txt'))
    pd.DataFrame({'feature':x.columns,'importance':m.feature_importances_}).sort_values('importance',ascending=False).to_csv(ROOT/'reports'/f'{args.name}_importance.csv',index=False)
    np.savez_compressed(ROOT/'reports'/f'{args.name}_validation.npz',ids=f.index.values[va].astype(str),truth=y[va],prob=p,classes=classes)
    if args.validate_only:return
    params['n_estimators']=max(1,m.best_iteration_)
    write_candidate(x,xt,y,classes,t.index,params,args.name)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='v001_invariant')
    p.add_argument('--mode',choices=['invariant','full'],default='invariant')
    p.add_argument('--split',choices=['random','geographic','temporal'],default='random')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--trees',type=int,default=400)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--min-child',type=int)
    p.add_argument('--leaves',type=int)
    p.add_argument('--max-bin',type=int)
    p.add_argument('--learning-rate',type=float,default=.04)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--fit-only',action='store_true')
    group.add_argument('--validate-only',action='store_true')
    for flag in ['context','encounters','temporal','fast-sequence','fast','f1-stopping']:p.add_argument('--'+flag,action='store_true')
    main(p.parse_args())
