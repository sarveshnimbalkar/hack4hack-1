"""Reproducible LightGBM training, holdouts, and validated submissions."""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np,pandas as pd,lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score,classification_report
ROOT=Path(__file__).resolve().parents[1]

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
    for folder in ['reports','models','submissions']:(ROOT/folder).mkdir(parents=True,exist_ok=True)
    raw=ROOT/'data/raw'; processed=ROOT/'data/processed'
    f=pd.read_parquet(processed/'train_features.parquet');t=pd.read_parquet(processed/'test_features.parquet')
    if args.context:
        f=f.join(pd.read_parquet(processed/'train_context.parquet').add_prefix('exact_'),validate='one_to_one')
        t=t.join(pd.read_parquet(processed/'test_context.parquet').add_prefix('exact_'),validate='one_to_one')
    if args.encounters:
        f=f.join(pd.read_parquet(processed/'encounters_train.parquet'),validate='one_to_one')
        t=t.join(pd.read_parquet(processed/'encounters_target.parquet'),validate='one_to_one')
    if args.temporal:
        f=f.join(pd.read_parquet(processed/'train_temporal.parquet'),validate='one_to_one')
        t=t.join(pd.read_parquet(processed/'test_temporal.parquet'),validate='one_to_one')
    labels=pd.read_csv(raw/'train_labels.csv').set_index('ship_id').label.reindex(f.index)
    classes=np.array(sorted(labels.unique()));y=pd.Categorical(labels,categories=classes).codes
    x,xt=prepare(f,t,args.mode)
    if args.split=='random':
        tr,va=train_test_split(np.arange(len(y)),test_size=.22,stratify=y,random_state=args.seed)
    elif args.split=='geographic':
        # Contiguous spatial holdout; boundaries selected without labels.
        va=np.where(f.lat_mean>=f.lat_mean.quantile(.78))[0];tr=np.where(f.lat_mean<f.lat_mean.quantile(.78))[0]
    elif args.split=='temporal':
        va=np.where(f.ts_min>=f.ts_min.quantile(.78))[0];tr=np.where(f.ts_min<f.ts_min.quantile(.78))[0]
    params=dict(n_estimators=args.trees,learning_rate=.04,num_leaves=23,max_depth=-1,min_child_samples=65,
        colsample_bytree=.85,subsample=.85,subsample_freq=1,reg_lambda=6,reg_alpha=.3,
        class_weight='balanced',verbosity=-1,n_jobs=args.threads,random_state=args.seed)
    if args.fast:params.update(max_bin=63,num_leaves=15,min_child_samples=80,force_col_wise=True)
    if args.f1_stopping:params['metric']='None'
    def macro_f1_metric(truth,prob):
        return 'macro_f1',f1_score(truth,np.argmax(prob,axis=1),labels=np.arange(len(classes)),average='macro',zero_division=0),True
    m=lgb.LGBMClassifier(**params)
    m.fit(x.iloc[tr],y[tr],eval_set=[(x.iloc[va],y[va])],eval_metric=macro_f1_metric if args.f1_stopping else None,callbacks=[lgb.early_stopping(80,first_metric_only=True,verbose=False),lgb.log_evaluation(100)])
    p=m.predict_proba(x.iloc[va]);pred=p.argmax(1)
    report={'run':args.name,'mode':args.mode,'split':args.split,'context':args.context,'encounters':args.encounters,'temporal':args.temporal,'seed':args.seed,'macro_f1':f1_score(y[va],pred,average='macro',labels=np.arange(len(classes)),zero_division=0),
        'best_iteration':m.best_iteration_,'train_rows':len(tr),'valid_rows':len(va),'n_features':x.shape[1],
        'classification':classification_report(y[va],pred,labels=np.arange(len(classes)),target_names=classes,output_dict=True,zero_division=0),'params':params}
    print(json.dumps(report,indent=2),flush=True)
    (ROOT/'reports'/f'{args.name}.json').write_text(json.dumps(report,indent=2))
    m.booster_.save_model(str(ROOT/'models'/f'{args.name}_validation.txt'))
    pd.DataFrame({'feature':x.columns,'importance':m.feature_importances_}).sort_values('importance',ascending=False).to_csv(ROOT/'reports'/f'{args.name}_importance.csv',index=False)
    np.savez_compressed(ROOT/'reports'/f'{args.name}_validation.npz',ids=f.index.values[va].astype(str),truth=y[va],prob=p,classes=classes)
    if args.validate_only:return
    params['n_estimators']=max(100,m.best_iteration_)
    final=lgb.LGBMClassifier(**params).fit(x,y)
    final.booster_.save_model(str(ROOT/'models'/f'{args.name}.txt'))
    prob=final.predict_proba(xt)
    np.savez_compressed(ROOT/'models'/f'{args.name}_test.npz',ids=t.index.values.astype(str),prob=prob,classes=classes)
    sub=pd.DataFrame({'id':t.index,'label':classes[prob.argmax(1)]})
    sample=pd.read_csv(raw/'sample_submission.csv')
    sub=sample[['id']].merge(sub,on='id',validate='one_to_one')
    assert len(sub)==15000 and sub.id.is_unique and sub.label.notna().all() and set(sub.label)<=set(classes)
    path=ROOT/'submissions'/f'{args.name}.csv';sub.to_csv(path,index=False)
    print('VALIDATED SUBMISSION',path,'SHA256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='v001_invariant');p.add_argument('--mode',choices=['invariant','full'],default='invariant');p.add_argument('--split',choices=['random','geographic','temporal'],default='random');p.add_argument('--seed',type=int,default=42);p.add_argument('--trees',type=int,default=800);p.add_argument('--threads',type=int,default=2);p.add_argument('--validate-only',action='store_true');p.add_argument('--context',action='store_true');p.add_argument('--encounters',action='store_true');p.add_argument('--temporal',action='store_true');p.add_argument('--fast',action='store_true');p.add_argument('--f1-stopping',action='store_true');main(p.parse_args())
