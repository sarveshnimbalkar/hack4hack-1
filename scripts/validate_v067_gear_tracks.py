"""Test gear licence validity during observed fishing effort and multiscale transect geometry."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from v024_archive import aligned

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'data/processed/v063_team_replay'
OUT=WORK/'v067_gear_tracks'
FAMILY=['trawling','purse_seining','longlining','unlicensed_fishing','mpa_fishing','research_survey']
GEARS=['trawl','longline','purse_seine']


def evidence(split):
    p=pl.read_parquet(WORK/'train_pings.parquet',columns=['ship_id','ts','lat','lon','sog','nav_status'])
    if split=='thin':
        p=p.filter(pl.Series(np.random.default_rng(42).random(p.height)<.65))
    p=p.unique(['ship_id','ts'],keep='first').sort(['ship_id','ts']).to_pandas()
    ships=p.ship_id.to_numpy()
    same=ships==np.roll(ships,1)
    same[0]=False
    t=p.ts.to_numpy()
    dt=t-np.roll(t,1)
    valid=same&(dt>0)&(dt<=7200)
    # Elapsed hours on observed intervals, excluding outages.
    hours=np.where(valid,dt/3600,0)
    sog=p.sog.to_numpy()
    work=np.isfinite(sog)&(sog>=1)&(sog<=6)
    effort=work*hours
    lat=p.lat.to_numpy()
    lon=p.lon.to_numpy()
    sec=pd.read_csv(WORK/'sectors.csv').query("region == 'AS'")
    la=np.floor((lat-sec.lat_min.min())/2)
    lo=np.floor((lon-sec.lon_min.min())/2)
    lookup={(int(round((r.lat_min-sec.lat_min.min())/2)),int(round((r.lon_min-sec.lon_min.min())/2))):r.sector_id for r in sec.itertuples()}
    sector=np.full(len(p),None,dtype=object)
    for (i,j),name in lookup.items():
        sector[(la==i)&(lo==j)]=name
    known=pd.notna(sector)
    day=t//86400
    lic=pd.read_csv(WORK/'licences.csv')
    for key in ['valid_from','valid_to']:
        lic[key]=lic[key].to_numpy(dtype='datetime64[D]').astype('int64')
    ref=p[['ship_id']].assign(sector_id=sector,row=np.arange(len(p)),day=day)
    joined=ref.merge(lic,on=['ship_id','sector_id'],how='inner')
    joined=joined.loc[joined.day.between(joined.valid_from,joined.valid_to)]
    valid_any=np.zeros(len(p),bool)
    features={}
    total_eff=np.maximum(np.add.reduceat(effort,np.flatnonzero(~same)),1e-6)
    starts=np.flatnonzero(~same)
    def total(values): return np.add.reduceat(values,starts)
    for gear in GEARS:
        mask=np.zeros(len(p),bool)
        mask[joined.loc[joined.gear.eq(gear),'row'].to_numpy()]=True
        valid_any|=mask
        features[gear+'_valid_effort']=total(effort*mask)/total_eff
        features[gear+'_declared_effort_hours']=total(effort*mask*(p.nav_status.to_numpy()==7))
    features['unlicensed_effort_hours']=total(effort*known*~valid_any)
    features['unknown_sector_effort']=total(effort*~known)/total_eff
    features['declared_unlicensed_hours']=total(hours*(p.nav_status.to_numpy()==7)*known*~valid_any)
    # Compare incoming and outgoing legs at fixed elapsed-time scales.
    # Cumulative outage count prevents any chord from crossing an unobserved interval.
    boundaries=np.cumsum(~valid)
    xpos=lon*111.195
    ypos=lat*111.195
    cuts=np.r_[starts,len(p)]
    geo=np.full((len(starts),15),np.nan)
    for n,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        ts=t[a:b]
        for j,minutes in enumerate((30,90,180)):
            left=np.searchsorted(ts,ts-minutes*60); right=np.searchsorted(ts,ts+minutes*60)
            right=right.clip(0,len(ts)-1)
            ix=np.arange(a,b)
            left+=a;right+=a
            ok=(boundaries[left]==boundaries[right])&(t[ix]-t[left]>=minutes*45)&(t[right]-t[ix]<=minutes*75)&(t[right]-t[ix]>=minutes*45)
            scale=np.cos(np.deg2rad(lat[ix]))
            u=(xpos[ix]-xpos[left])*scale+1j*(ypos[ix]-ypos[left])
            v=(xpos[right]-xpos[ix])*scale+1j*(ypos[right]-ypos[ix])
            ok &= (np.abs(u)>.3)&(np.abs(v)>.3)
            if not ok.any(): continue
            angle=np.angle(v[ok]*u[ok].conj())
            turn=np.cos(angle)
            ret=turn<-.75
            straight=turn>.9
            f=work[ix][ok]
            geo[n,5*j:5*j+5]=[ret.mean(),straight.mean(),np.mean(np.sin(angle)**2),
                np.mean(ret&f),np.mean(straight&f&~valid_any[ix][ok]&known[ix][ok])]
    result=pd.DataFrame(features,index=ships[starts])
    for i in range(geo.shape[1]):result[f'leg_{(30,90,180)[i//5]}m_{("reverse","straight","cross","reverse_work","straight_unlicensed")[i%5]}']=geo[:,i]
    return result


def evaluate(out_dir, report_file, family_names, build_features, feature_key):
    out_dir.mkdir(exist_ok=True)
    if report_file.exists():raise FileExistsError(report_file)
    with np.load(WORK/'split_ids.npz') as z,np.load(WORK/'probs/cat_d6_v3.npz') as a:
        meta=dict(z);cat=aligned(a,meta)
    ids=meta['ids_oof_clean'];classes=meta['classes']
    y=pd.read_csv(WORK/'train_labels.csv').set_index('ship_id').label.loc[ids].to_numpy()
    config=json.loads((WORK/'v024_manifest.json').read_text())
    weights=np.array([config['frozen_multipliers_w_mean'][c] for c in classes])
    views=[];base=[];swaps=[]
    for k,filename in [('clean','features_train'),('thin','features_train_thin65')]:
        path=out_dir/f'{k}.parquet'
        if not path.exists(): build_features(k).to_parquet(path)
        ev=pd.read_parquet(path)
        assert ev.index.is_unique and set(ev.index)==set(ids)
        raw=pd.read_parquet(WORK/'cache'/f'{filename}.parquet').set_index('ship_id').loc[ids]
        swap=raw.swap_reciprocal.eq(1)&raw.swap_exact_dim.eq(1)
        swaps.append(swap.to_numpy())
        raw=raw.drop(columns=['group_id','_meta_lat_mean','_meta_lon_mean','_meta_ts_min'])
        for c in ('vessel_type','flag','firmware'):raw[c]=raw[c].astype('category')
        base.append(raw)
        views.append(raw.join(ev))
    family=pd.Index(classes).get_indexer(sorted(family_names));family_mask=np.isin(y,family_names)
    outputs={}
    for name,tables in [('control',None),('existing_features',base),(feature_key,views)]:
        preds=[np.empty(len(ids),int),np.empty(len(ids),int)]
        for fold in np.unique(meta['fold_id']):
            fit=(meta['fold_id']!=fold)&family_mask
            val=meta['fold_id']==fold
            if tables is not None:
                model=LGBMClassifier(n_estimators=180,num_leaves=23,min_child_samples=65,learning_rate=.04,
                    reg_lambda=8,colsample_bytree=.8,random_state=670+int(fold),n_jobs=8,verbosity=-1)
                model.fit(pd.concat([t.loc[fit] for t in tables]),np.tile(y[fit],2),sample_weight=np.repeat([.55,.45],int(fit.sum())))
                assert np.array_equal(model.classes_,classes[family])
            for j,k in enumerate(('clean','thin')):
                p=cat['oof_'+k][val].copy()
                if tables is not None:
                    pp=model.predict_proba(tables[j].loc[val]); mass=p[:,family].sum(1,keepdims=True)
                    p[:,family]=.5*p[:,family]+.5*mass*pp
                pred=(p*weights).argmax(1)
                pred[swaps[j][val]]=list(classes).index('identity_swap')
                preds[j][val]=pred
        outputs[name]={}
        for k,pred in zip(('clean','thin'),preds):
            scores=f1_score(y,classes[pred],labels=classes,average=None,zero_division=0)
            outputs[name][k]=dict(macro=float(scores.mean()),family=dict(zip(classes[family],scores[family])))
        print(name,outputs[name],flush=True)
    outputs['v024_published']={k:config['validation_metrics'][s] for k,s in [('clean','macro_f1_clean_5f'),('thin','macro_f1_thin65_5f')]}
    report_file.write_text(json.dumps(outputs,indent=2)+'\n')


if __name__=='__main__':
    evaluate(OUT,ROOT/'reports/v067_gear_tracks.json',FAMILY,evidence,'gear_and_track_features')
