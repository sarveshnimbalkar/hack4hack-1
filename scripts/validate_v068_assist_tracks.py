"""Extract approach and post-meeting motion around the closest synchronized partner."""
import numpy as np
import pandas as pd
import polars as pl
from validate_v067_gear_tracks import ROOT,WORK,evaluate

FAMILY=['at_anchor','drifting_breakdown','rescue_assist','rendezvous_wait','fuel_transfer','catch_transshipment']


def evidence(split):
    cols=['ship_id','ts','lat','lon','sog','cog','current_speed','current_dir']
    p=pl.read_parquet(WORK/'train_pings.parquet',columns=cols)
    if split=='thin':p=p.filter(pl.Series(np.random.default_rng(42).random(p.height)<.65))
    df=p.unique(['ship_id','ts'],keep='first').sort(['ship_id','ts']).to_pandas()
    ship=df.ship_id.to_numpy()
    starts=np.r_[0,np.flatnonzero(ship[1:]!=ship[:-1])+1,len(ship)]
    names=ship[starts[:-1]]
    bounds=dict(zip(names,zip(starts[:-1],starts[1:])))
    t=df.ts.to_numpy()
    lat=df.lat.to_numpy();lon=df.lon.to_numpy()
    speed=df.sog.to_numpy()
    through_water=np.abs(speed*np.exp(1j*np.deg2rad(df.cog.to_numpy()))-
                         df.current_speed.to_numpy()*np.exp(1j*np.deg2rad(df.current_dir.to_numpy())))
    rows=pd.DataFrame(index=names)
    # Retain the longest contiguous drift interval, and motion immediately after it.
    summaries=[]
    for a,b in bounds.values():
        h=t[a:b];s=through_water[a:b]
        d=np.r_[0,np.diff(h)]
        observed=(d>0)&(d<=5400)
        drift=(s<1)&observed
        boundaries=np.flatnonzero(np.diff(np.r_[False,drift,False])).reshape(-1,2)
        if not len(boundaries):
            summaries.append((0,np.nan,np.nan));continue
        dur=np.array([d[l:r].sum() for l,r in boundaries])
        l,r=boundaries[dur.argmax()]
        after=(h>h[r-1])&(h<=h[r-1]+7200)&np.isfinite(s)
        summaries.append((dur.max()/3600, (h[r-1]-h[0])/max(h[-1]-h[0],1), s[after].mean() if after.any() else np.nan))
    for j,col in enumerate(['drift_hours','drift_end_fraction','post_drift_throughwater']):
        rows[col]=np.asarray(summaries)[:,j]
    edges=pd.read_parquet(WORK/'cache'/('edges_AS_train.parquet' if split=='clean' else 'edges_AS_thin65.parquet'))
    # Favor long close encounters. No endpoint labels used to choose a partner.
    edges['rank']=edges.n_bins_lt1km/(.25+edges.min_d_km)
    edges=edges.sort_values(['rank','n_bins'],ascending=False,kind='stable')
    partners={}
    for a,b in edges[['ship_id','ship_id_2']].itertuples(index=False,name=None):
        partners.setdefault(a,b);partners.setdefault(b,a)
    attrs=pd.read_csv(WORK/'vessels.csv').set_index('ship_id').vessel_type
    pairs={}
    for own,peer in partners.items():
        a,b=sorted((own,peer))
        if (a,b) in pairs:continue
        al,ar=bounds[a];bl,br=bounds[b]
        # Match actual pings to the nearest partner time, within eight minutes.
        ta=t[al:ar];tb=t[bl:br]
        j=np.searchsorted(tb,ta).clip(0,len(tb)-1)
        k=np.maximum(0,j-1);j=np.where(abs(tb[j]-ta)>abs(tb[k]-ta),k,j)
        ok=abs(tb[j]-ta)<=480
        distance=111.195*np.hypot(lat[al:ar]-lat[bl+j],(lon[al:ar]-lon[bl+j])*np.cos(np.deg2rad(lat[al:ar])))
        close=ok&(distance<2)
        if not close.any():continue
        first,last=ta[close][[0,-1]]
        def phases(l,r):
            h=t[l:r];sw=through_water[l:r]
            result=[]
            for mask in [(h>=first-7200)&(h<first),(h>=first)&(h<=last),(h>last)&(h<=last+7200)]:
                isok=mask&np.isfinite(sw)
                result.append(np.median(sw[isok]) if isok.any() else np.nan)
            return np.asarray(result)
        left,right=phases(al,ar),phases(bl,br)
        pairs[a,b]=(left,right)
        for focal,other,x,y in [(a,b,left,right),(b,a,right,left)]:
            if partners.get(focal)!=other:continue
            for i,phase in enumerate(['before','during','after']):
                rows.loc[focal,'self_'+phase]=x[i]
                rows.loc[focal,'peer_'+phase]=y[i]
            rows.loc[focal,'peer_tug']=float(attrs[other]=='tug')
            rows.loc[focal,'arrival_speed_drop']=y[0]-y[1]
            rows.loc[focal,'departure_mismatch']=abs(x[2]-y[2])
    return rows


if __name__=='__main__':
    evaluate(WORK/'v068_assist_tracks',ROOT/'reports/v068_assist_tracks.json',FAMILY,evidence,'drift_and_partner_features')
