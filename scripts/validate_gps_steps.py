"""A GPS spoofing specialist using the largest local dead reckoning errors."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed'
ARCHIVE = ROOT / 'reports/grouped/v049_strict_nested_rebuild'


def features(path):
    cols = ['ship_id','ts','lat','lon','sog','cog']
    p = pd.read_parquet(path, columns=cols)
    # Sorted ping caches contain one contiguous time-ordered track per vessel.
    ids = pd.factorize(p.ship_id, sort=False)[0]
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    assert len(starts) == len(np.unique(ids))
    seconds = p.ts.to_numpy(dtype='int64')
    dt = np.diff(seconds, prepend=seconds[0])
    valid = (dt > 0) & (dt <= 7200)
    valid[starts] = False
    assert valid.mean() > 0.5, 'Check timestamp units in the sorted ping cache'
    minutes = np.maximum(dt / 60, 1.)
    rad = np.deg2rad(p.cog.to_numpy())
    east = p.sog.to_numpy() * np.sin(rad) * 1.852 / 60
    north = p.sog.to_numpy() * np.cos(rad) * 1.852 / 60
    x = np.diff(p.lon, prepend=p.lon.iloc[0]) * 111.2 * np.cos(np.deg2rad(p.lat))
    y = np.diff(p.lat, prepend=p.lat.iloc[0]) * 111.2
    error_x = x - minutes * (east + np.roll(east,1)) / 2
    error_y = y - minutes * (north + np.roll(north,1)) / 2
    distance = np.asarray(np.hypot(error_x,error_y))
    signals = [distance, distance/minutes, distance/np.sqrt(minutes)]
    frame = pd.DataFrame(index=pd.Index(p.ship_id.iloc[starts],name='ship_id'))
    for i, signal in enumerate(signals):
        series = pd.Series(np.where(valid,signal,np.nan)).groupby(ids,sort=False)
        frame[f'max_{i}'] = series.max().to_numpy()
        for q in (0.8,0.95,0.99):
            frame[f'q{q}_{i}'] = series.quantile(q).to_numpy()
        for level in (0.25,1,4,16):
            frame[f'rate_{level}_{i}'] = np.add.reduceat(valid & (signal>level),starts) / np.maximum(1,np.add.reduceat(valid,starts))
    return frame.fillna(-1)


def main():
    dest=ROOT/'reports/v059_gps_steps_seconds.json'
    if dest.exists():
        raise FileExistsError(dest)
    clean=features(DATA/'train_clean_pings.parquet')
    thin=features(DATA/'v049_complete_thin_features/train_clean_pings.parquet')
    labels=pd.read_csv(ROOT/'data/raw/train_labels.csv').set_index('ship_id').label
    reserved=set(json.loads((ARCHIVE/'outer_reserved_ids.json').read_text()))
    fit_ids=clean.index[~clean.index.isin(reserved)]
    x=pd.concat([clean.loc[fit_ids],thin.loc[fit_ids]])
    model=ExtraTreesClassifier(n_estimators=200,min_samples_leaf=4,n_jobs=-1,random_state=580)
    model.fit(x,labels.loc[x.index].eq('gps_spoofing'))
    report={}
    for panel in ('geographic','temporal'):
        with np.load(ARCHIVE/f'verification_{panel}_comparison.npz') as z:
            gps=list(z['classes']).index('gps_spoofing')
            swap=list(z['classes']).index('identity_swap')
            before=z['control'].argmax(1)
            before[z['swap_mask']]=swap
            flag=(model.predict_proba(clean.loc[z['ids']])[:,1]>=.80) & ~z['swap_mask']
            after=np.where(flag,gps,before)
            metric=dict(average='macro',labels=np.arange(18),zero_division=0)
            report[panel]=dict(flagged=int(flag.sum()), correct_flags=int((z['truth'][flag]==gps).sum()),
                               control=f1_score(z['truth'],before,**metric),candidate=f1_score(z['truth'],after,**metric))
    target=features(DATA/'test_clean_pings.parquet')
    baseline=pd.read_csv(Path.home()/'Downloads/submission_v022_ensemble.csv').set_index('id').label
    flag=(model.predict_proba(target.loc[baseline.index])[:,1]>=.80) & ~baseline.isin(['gps_spoofing','identity_swap'])
    report['target_changes']=int(flag.sum())
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
