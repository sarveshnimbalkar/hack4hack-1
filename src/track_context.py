"""Exact ping-level polygon/sector/date checks; provided tables only.

Licence validity is measured for each named gear separately. It is evidence,
not a deterministic label: we cannot know a ship's real gear from AIS alone.
Polygons use ray casting in the supplied latitude/longitude coordinate system.
Sector boxes include lower bounds and exclude upper bounds; valid_to includes
the entire stated UTC date. Duplicate ship/timestamp messages count once.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def inside_polygon(lon, lat, vx, vy):
    inside = np.zeros(len(lon), dtype=bool)
    j = len(vx) - 1
    for i in range(len(vx)):
        cross = ((vy[i] > lat) != (vy[j] > lat)) & (
            lon < (vx[j] - vx[i]) * (lat - vy[i]) / (vy[j] - vy[i] + 1e-20) + vx[i]
        )
        inside ^= cross
        j = i
    return inside


def distance(lat, lon, lat2, lon2):
    a, b = np.radians(lat), np.radians(lat2)
    h = np.sin((b-a)/2)**2 + np.cos(a)*np.cos(b)*np.sin(np.radians(lon2-lon)/2)**2
    return 12742 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def load_context(raw):
    zones = [g.sort_values('vertex') for _, g in pd.read_csv(raw/'protected_zones.csv').groupby('zone_id')]
    sectors = pd.read_csv(raw/'sectors.csv')
    licences = pd.read_csv(raw/'licences.csv')
    licences['from_ts'] = pd.to_datetime(licences.valid_from).astype('int64')//10**9
    licences['to_ts'] = pd.to_datetime(licences.valid_to).astype('int64')//10**9 + 86400
    return zones, sectors, licences, pd.read_csv(raw/'ports.csv')


def process(p, context):
    zones, sectors, licences, ports = context
    p = p.drop_duplicates(['ship_id','ts']).reset_index(drop=True)
    lat, lon = p.lat.to_numpy(), p.lon.to_numpy()
    zone = np.zeros(len(p), dtype=bool)
    for z in zones:
        # Bounding boxes cut most polygon work and preserve exact membership.
        m = (lat>=z.lat.min()) & (lat<=z.lat.max()) & (lon>=z.lon.min()) & (lon<=z.lon.max())
        zone[m] |= inside_polygon(lon[m], lat[m], z.lon.to_numpy(), z.lat.to_numpy())
    sector = np.full(len(p), 'outside', dtype=object)
    for s in sectors.itertuples():
        m=(lat>=s.lat_min)&(lat<s.lat_max)&(lon>=s.lon_min)&(lon<s.lon_max)
        sector[m]=s.sector_id
    p['ping_sector'] = sector
    p['pid'] = np.arange(len(p))
    j = p[['ship_id','ts','ping_sector','pid']].merge(licences[['ship_id','sector_id','gear','from_ts','to_ts']],on='ship_id',how='left')
    date = (j.ts>=j.from_ts)&(j.ts<j.to_ts)
    spatial = j.ping_sector == j.sector_id
    good = date & spatial
    x = pd.DataFrame({'ship_id':p.ship_id})
    x['ctx_n_pings']=1
    x['ctx_zone_share']=zone.astype(float)
    x['ctx_zone_slow_share']=(zone & (p.sog>1) & (p.sog<6)).astype(float)
    fishing=((p.sog>1)&(p.sog<6)).to_numpy()
    x['ctx_fishing_speed_share']=fishing.astype(float)
    x['ctx_outside_sectors_share']=(sector=='outside').astype(float)
    for name, mask in [('any',good),('date',date),('sector',spatial)]+[(g,good&(j.gear==g)) for g in sorted(licences.gear.unique())]:
        valid=np.zeros(len(p),dtype=bool)
        valid[j.loc[mask,'pid'].to_numpy()]=True
        x[f'ctx_licence_{name}_valid_share']=valid.astype(float)
        x[f'ctx_fishing_without_{name}_licence_share']=(fishing & ~valid).astype(float)
    # Nearest distance across the entire track, more useful than its centroid.
    d=np.column_stack([distance(lat,lon,r.lat,r.lon) for r in ports.itertuples()])
    for kind in ['all']+sorted(ports.kind.unique()):
        cols=np.ones(len(ports),dtype=bool) if kind=='all' else (ports.kind==kind).to_numpy()
        x[f'ctx_port_{kind}_min_km']=d[:,cols].min(axis=1)
    grouped=x.groupby('ship_id',sort=False)
    agg={c:('sum' if c=='ctx_n_pings' else 'min' if '_min_km' in c else 'mean') for c in x if c!='ship_id'}
    f=grouped.agg(agg)
    # Normalize fishing exposure to condition on time actually spent at fishing speeds.
    for c in [c for c in f if c.startswith('ctx_fishing_without_')]:
        f[c.replace('_share','_conditional')]=f[c]/f.ctx_fishing_speed_share.replace(0,np.nan)
    f['ctx_zone_fishing_conditional']=f.ctx_zone_slow_share/f.ctx_fishing_speed_share.replace(0,np.nan)
    return f


def extract(split, raw=None, pings_path=None, output_path=None):
    raw=Path(raw or ROOT/'data/raw')
    context=load_context(raw)
    pf=pq.ParquetFile(pings_path or raw/f'{split}_pings.parquet')
    carry=None; parts=[]
    for n,batch in enumerate(pf.iter_batches(batch_size=250000,columns=['ship_id','ts','lat','lon','sog'])):
        p=batch.to_pandas()
        if carry is not None:p=pd.concat([carry,p],ignore_index=True)
        # Input is sorted by ship_id. Keep last ship to deduplicate boundaries.
        last=p.ship_id.iloc[-1]
        carry=p[p.ship_id==last].copy()
        p=p[p.ship_id!=last]
        if len(p):parts.append(process(p,context))
        print(split,n+1,'batches',flush=True)
    if carry is not None and len(carry):parts.append(process(carry,context))
    f=pd.concat(parts)
    if not f.index.is_unique:raise ValueError('Expected ship-contiguous input')
    out=Path(output_path or ROOT/'data/processed'/f'{split}_context.parquet')
    out.parent.mkdir(parents=True,exist_ok=True)
    f.to_parquet(out)
    print('Saved',out,f.shape,flush=True)
    return f


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--splits',nargs='+',default=['train','test','unlabelled'])
    args=parser.parse_args()
    for split in args.splits:extract(split)
