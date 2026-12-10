"""Domain-aware, label-free AIS feature extraction. No external data."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '3')
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]

def extract(split, retain=1.0, pings_path=None, output_path=None):
    raw = ROOT / 'data/raw'
    q = pl.scan_parquet(pings_path or raw / f'{split}_pings.parquet').unique(subset=['ship_id','ts'], keep='first', maintain_order=True)
    if retain < 1:
        # Deterministic timestamp hash; thinning never consults labels.
        q=q.filter(pl.col('ts').hash(seed=123)%10000 < int(retain*10000))
    q=q.sort(['ship_id','ts'])
    dt = pl.col('ts').diff().over('ship_id')
    dlat = (pl.col('lat')-pl.col('lat').shift().over('ship_id'))*111.195
    dlon = (pl.col('lon')-pl.col('lon').shift().over('ship_id'))*111.195*(pl.col('lat')*np.pi/180).cos()
    turn = ((pl.col('cog').diff().over('ship_id')+180)%360-180).abs()
    q=q.with_columns(dt.alias('dt'), (dlat*dlat+dlon*dlon).sqrt().alias('step_km'),turn.alias('turn'))
    q=q.with_columns((pl.col('step_km')/pl.col('dt')*3600/1.852).alias('implied_speed'),
        ((pl.col('heading')-pl.col('cog')+180)%360-180).abs().cast(pl.Float32).alias('heading_error'),
        ((pl.col('cog')-pl.col('current_dir')+180)%360-180).abs().alias('current_error'),
        (pl.col('dim_bow')+pl.col('dim_stern')).alias('ais_length'))
    numeric=['sog','draught','rssi','wind_speed','wave_height','current_speed','depth_m','dist_shore_km','dt','step_km','turn','implied_speed','ais_length','current_error']
    ag=[pl.len().alias('n_msgs'),pl.col('ts').min().alias('ts_min'),pl.col('ts').max().alias('ts_max')]
    for c in numeric:
        ag += [pl.col(c).mean().alias(c+'_mean'),pl.col(c).std().alias(c+'_std'),pl.col(c).min().alias(c+'_min'),pl.col(c).max().alias(c+'_max')]
        for x in [.1,.25,.5,.75,.9,.95,.99]: ag.append(pl.col(c).quantile(x).alias(c+'_q'+str(int(x*100))))
    for c in ['lat','lon']:
        ag += [getattr(pl.col(c),fn)().alias(c+'_'+fn) for fn in ['mean','std','min','max','first','last']]
    for c in ['nav_status','destination','firmware','ais_class','receiver','heading','dim_bow','dim_stern','draught']:
        ag.append(pl.col(c).n_unique().alias(c+'_nunique'))
    for c in ['firmware','ais_class','destination']:
        ag.append(pl.col(c).drop_nulls().mode().first().alias(c+'_mode'))
    for v in [0,1,2,5,7,8,15]: ag.append((pl.col('nav_status')==v).mean().alias(f'nav_{v}'))
    for v in [1,2,3,18]: ag.append((pl.col('msg_type')==v).mean().alias(f'msg_{v}'))
    for v in [.5,1,2,3,5,8,12,18,25]: ag.append((pl.col('sog')<v).mean().alias('speed_lt_'+str(v)))
    for v in [15,45,90,150]: ag.append((pl.col('turn')>v).mean().alias(f'turn_gt_{v}'))
    for v in [1800,3600,7200,14400]: ag.append((pl.col('dt')>v).mean().alias(f'gap_gt_{v}'))
    for v in [20,40,80,200]: ag.append((pl.col('implied_speed')>v).mean().alias(f'implied_gt_{v}'))
    ag += [(pl.col('receiver')=='T').mean().alias('terrestrial'),pl.col('is_night').mean().alias('night'),
        pl.col('heading_error').filter(pl.col('heading')!=511).mean().alias('heading_error_mean'),
        (pl.col('heading')==511).mean().alias('heading_missing'),(pl.col('rot')==-128).mean().alias('rot_missing'),
        pl.col('rot').filter(pl.col('rot')!=-128).abs().mean().alias('rot_abs'),
        pl.col('step_km').sum().alias('path_km'),
        ((pl.col('implied_speed')-pl.col('sog')).abs()).median().alias('speed_discrepancy'),
        (pl.col('cog')*np.pi/180).sin().mean().alias('cog_sin'),(pl.col('cog')*np.pi/180).cos().mean().alias('cog_cos')]
    print('Extracting',split,flush=True)
    f=q.group_by('ship_id').agg(ag).collect(engine='streaming').to_pandas().set_index('ship_id')
    f['hours']=(f.ts_max-f.ts_min)/3600
    f['displacement_km']=np.hypot((f.lat_last-f.lat_first)*111.195,(f.lon_last-f.lon_first)*111.195*np.cos(np.deg2rad(f.lat_mean)))
    f['straightness']=f.displacement_km/(f.path_km+1e-6)
    f['gap_ratio']=f.dt_max/(f.dt_q50+1)
    f['course_concentration']=np.hypot(f.cog_sin,f.cog_cos)
    f['message_rate']=f.n_msgs/(f.hours+1e-3)
    from side_features import enrich
    f=enrich(f,raw)
    suffix='' if retain==1 else f'_thin{int(retain*100)}'
    out=Path(output_path) if output_path is not None else ROOT/'data/processed'/f'{split}{suffix}_features.parquet'
    out.parent.mkdir(parents=True,exist_ok=True)
    f.to_parquet(out);print('Saved',out.name,f.shape,flush=True)
    return f

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--splits',nargs='+',default=['train','test','unlabelled']);p.add_argument('--retain',type=float,default=1.);args=p.parse_args()
    if not 0<args.retain<=1:p.error('--retain must be in (0,1]')
    for split in args.splits: extract(split,args.retain)
