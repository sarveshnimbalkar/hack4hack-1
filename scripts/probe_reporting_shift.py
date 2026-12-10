"""Compare label-free reception perturbations with unlabelled target covariates."""
import os
os.environ.setdefault('POLARS_MAX_THREADS','2')
from pathlib import Path
import sys,json
import numpy as np,pandas as pd,polars as pl
from scipy.stats import wasserstein_distance
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reporting_perturbations import perturb,cadence_summary

def main():
    out=ROOT/'reports/grouped/v018_reporting_shift_probe';out.mkdir(parents=True,exist_ok=False)
    processed=ROOT/'data/processed'
    cols=['n_msgs','dt_q50','dt_q90','gap_ratio']
    target=pd.read_parquet(processed/'unlabelled_features.parquet')[cols]
    source=pd.read_parquet(processed/'train_features.parquet')[cols]
    raw=pl.scan_parquet(processed/'train_clean_pings.parquet').select('ship_id','ts')
    configs={'source_clean':None,'uniform65':dict(retain=.65,bursts=0),
        'burst80_2x03':dict(retain=.8,bursts=2,burst_fraction=.03),
        'burst80_2x05':dict(retain=.8,bursts=2,burst_fraction=.05),
        'burst75_2x03':dict(retain=.75,bursts=2,burst_fraction=.03),
        'burst75_2x05':dict(retain=.75,bursts=2,burst_fraction=.05)}
    results={}
    for name,config in configs.items():
        frame=source if config is None else cadence_summary(perturb(raw,**config))
        assert len(frame)==25000 and frame.index.is_unique
        distances={}
        for col in cols:
            ref=np.log1p(source[col].to_numpy());scale=max(np.nanquantile(ref,.75)-np.nanquantile(ref,.25),.05)
            a=np.log1p(frame[col].to_numpy());b=np.log1p(target[col].to_numpy())
            distances[col]=wasserstein_distance(a[np.isfinite(a)],b[np.isfinite(b)])/scale
        results[name]={'config':config,'median':frame.median().to_dict(),
                       'standardized_log_wasserstein':distances,'mean_distance':float(np.mean(list(distances.values())))}
        frame.to_parquet(out/f'{name}.parquet')
        print(name,json.dumps(results[name]),flush=True)
    report={'reference':'unlabelled target covariates only','target_medians':target.median().to_dict(),
        'scenarios':results,'closest':min(results,key=lambda n:results[n]['mean_distance']),
        'limitations':'Covariate agreement alone is not evidence of classification improvement; class-prior shifts confound reception statistics.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
