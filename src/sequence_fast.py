"""Bounded-memory sequence features, with no per-ship Python loops.

The input parquet is ship-contiguous. Each Arrow batch retains its last ship
until the next batch, so deduplication and lag statistics cover whole tracks.
Phases are eight equally sized observation-index bins, not calendar bins.
"""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '2')
from pathlib import Path
import argparse
import math
import polars as pl
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
COLS=['ship_id','ts','lat','lon','sog','cog','heading','draught','dim_bow','dim_stern']
PREFIX='fastseq_'


def circular_difference(a,b):
    return (a-b+180)%360-180


def aggregate(q):
    """Build a lazy numeric aggregate plan; all tracks must be complete."""
    q=q.unique(subset=['ship_id','ts'],keep='first',maintain_order=True).sort(['ship_id','ts'])
    lag=lambda c,k=1:pl.col(c).shift(k).over('ship_id')
    q=q.with_columns(
        ((pl.col('ts').cum_count().over('ship_id')-1)*8/pl.len().over('ship_id')).floor().clip(0,7).cast(pl.Int8).alias('_phase'),
        (pl.col('ts')-lag('ts')).alias('_dt'),
        circular_difference(pl.col('cog'),lag('cog')).alias('_turn'),
        (pl.col('dim_bow')+pl.col('dim_stern')).alias('_length'),
        pl.when(pl.col('heading')!=511).then(pl.col('heading')).otherwise(None).alias('_heading'))
    dlat=(pl.col('lat')-lag('lat'))*111.195
    dlon=(pl.col('lon')-lag('lon'))*111.195*(pl.col('lat')*math.pi/180).cos()
    q=q.with_columns(
        ((dlat*dlat+dlon*dlon).sqrt()/pl.col('_dt')*3600/1.852).alias('_inferred'),
        (pl.col('sog')-lag('sog')).abs().alias('_sogjump'),
        (pl.col('draught')-lag('draught')).abs().alias('_draughtjump'),
        (pl.col('_length')-lag('_length')).abs().alias('_dimjump'),
        circular_difference(pl.col('_heading'),lag('_heading')).abs().alias('_headingjump'),
        lag('sog').alias('_previous_sog'),
        lag('sog',3).alias('_sog_lag3'),
        pl.col('sog').shift(-3).over('ship_id').alias('_sog_lead3'),
        lag('cog').alias('_previous_cog'))
    q=q.with_columns((pl.col('_inferred')-pl.col('sog')).abs().alias('_residual'))
    lag_expr=[]
    for k in [1,2,5,10]:
        lag_expr.extend([lag('sog',k).alias(f'_sog_lag{k}'),
            (circular_difference(pl.col('cog'),lag('cog',k))*math.pi/180).cos().alias(f'_cog_align{k}')])
    q=q.with_columns(lag_expr)
    ag=[]
    def add(expr,name):ag.append(expr.alias(PREFIX+name))
    for k in [1,2,5,10]:
        add(pl.corr('sog',f'_sog_lag{k}'),f'sog_autocorr{k}')
        add(pl.col(f'_cog_align{k}').mean(),f'cog_alignment{k}')
    add(pl.col('_turn').mean()/pl.col('_turn').abs().mean().clip(lower_bound=1e-8),'turn_signed_coherence')
    add(pl.col('_turn').sign().mean(),'turn_direction_bias')
    for c in ['sogjump','draughtjump','dimjump','headingjump']:
        for level in [.5,.95,1.]:
            expr=pl.col('_'+c).max() if level==1 else pl.col('_'+c).quantile(level)
            add(expr,f'{c}_q{int(level*100)}')
    add(((pl.col('_dimjump')>10)&(pl.col('_residual')>15)).mean(),'dim_residual_joint_share')
    add(((pl.col('_headingjump')>90)&(pl.col('_turn').abs()>90)).mean(),'heading_course_joint_share')
    add(((pl.col('_draughtjump')>.5)&(pl.col('_sogjump')>3)).mean(),'draught_speed_joint_share')
    add(((pl.col('_residual')>15)&(pl.col('_sogjump')>3)).mean(),'residual_speed_joint_share')
    for p in range(8):
        mask=pl.col('_phase')==p
        add(pl.col('sog').filter(mask).mean(),f'phase{p}_speed')
        add(pl.col('_turn').abs().filter(mask).mean(),f'phase{p}_turn')
        add((pl.col('sog')<2).filter(mask).mean(),f'phase{p}_slow')
    # Context at the largest reporting gap and largest kinematic discrepancy.
    # Sorting is local to each ship, with missing first-lag values first.
    for event,key in [('gap','_dt'),('residual','_residual')]:
        for c,name in [('sog','after_speed'),('_previous_sog','before_speed'),('_sog_lag3','before3_speed'),('_sog_lead3','after3_speed'),('_turn','turn'),('_dimjump','dimjump'),('_draughtjump','draughtjump'),('_phase','phase'),('_dt','dt'),('_residual','residual')]:
            add(pl.col(c).sort_by(key,nulls_last=False).last(),f'max_{event}_{name}')
    add(pl.col('_residual').quantile(.95),'residual_q95')
    add(pl.col('_residual').quantile(.99),'residual_q99')
    add((pl.col('_residual')>10).mean(),'residual_gt10')
    add((pl.col('_residual')>30).mean(),'residual_gt30')
    return q.group_by('ship_id').agg(ag)


def extract(split, pings_path=None, output_path=None):
    raw=Path(pings_path or ROOT/'data/raw'/f'{split}_pings.parquet')
    carry=None;parts=[]
    for n,b in enumerate(pq.ParquetFile(raw).iter_batches(batch_size=200000,columns=COLS)):
        p=pl.from_arrow(b)
        if carry is not None:p=pl.concat([carry,p])
        last=p['ship_id'][-1]
        carry=p.filter(pl.col('ship_id')==last)
        p=p.filter(pl.col('ship_id')!=last)
        if len(p):parts.append(aggregate(p.lazy()).collect(engine='streaming'))
        print(split,'fastsequence batch',n+1,flush=True)
    if carry is not None and len(carry):parts.append(aggregate(carry.lazy()).collect(engine='streaming'))
    f=pl.concat(parts)
    if f['ship_id'].n_unique()!=len(f):raise ValueError('Input ships must be contiguous')
    out=Path(output_path or ROOT/'data/processed'/f'{split}_fastsequence.parquet')
    out.parent.mkdir(parents=True,exist_ok=True)
    f.to_pandas().set_index('ship_id').to_parquet(out)
    print('Saved',out.name,f.shape,flush=True)
    return f


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--splits',nargs='+',default=['train','test','unlabelled'])
    args=parser.parse_args()
    for split in args.splits:extract(split)
