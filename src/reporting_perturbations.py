"""Label-free timestamp thinning with contiguous, ship-specific observation outages.

This changes reception only, preserving AIS values and both track endpoints.
It does not simulate weather, spatially shared receiver outages or hidden intent.
"""
import polars as pl


def perturb(q: pl.LazyFrame, *, retain=.8, burst_fraction=.03, bursts=2, seed=123):
    if not 0 < retain <= 1 or not 0 <= burst_fraction < .3 or not 0 <= bursts <= 4:
        raise ValueError('Invalid retention or bounded-outage configuration')
    start=pl.col('ts').min().over('ship_id')
    end=pl.col('ts').max().over('ship_id')
    phase=(pl.col('ts')-start)/(end-start).clip(lower_bound=1)
    keep=pl.col('ts').hash(seed=seed)%1000000 < round(retain*1000000)
    for k in range(bursts):
        center=.15+.7*(pl.col('ship_id').hash(seed=seed+1009*(k+1))%1000000)/1000000
        keep=keep & ((phase-center).abs()>burst_fraction/2)
    endpoints=(pl.col('ts')==start)|(pl.col('ts')==end)
    return q.filter(keep|endpoints)


def cadence_summary(q):
    q=q.select('ship_id','ts').unique().sort(['ship_id','ts'])
    q=q.with_columns(pl.col('ts').diff().over('ship_id').alias('_dt'))
    return q.group_by('ship_id').agg(
        pl.len().alias('n_msgs'),
        pl.col('_dt').quantile(.5).alias('dt_q50'),
        pl.col('_dt').quantile(.9).alias('dt_q90'),
        (pl.col('_dt').max()/(pl.col('_dt').quantile(.5)+1)).alias('gap_ratio'),
    ).collect(engine='streaming').to_pandas().set_index('ship_id')
