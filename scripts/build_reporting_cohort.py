"""Recompute source features after a label-free, target-informed reception stress.

All outputs are separate from original caches. No labels or test predictions
are changed. The chosen configuration came from unlabelled cadence matching.
"""
import os
for key in ['POLARS_MAX_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,argparse,hashlib
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from reporting_perturbations import perturb

CONFIG={'retain':.75,'burst_fraction':.03,'bursts':2,'seed':123}

def build(output):
    from features import extract as base
    from track_context import extract as context
    from encounters import load_bins,build_features
    from silence_physics import extract as silence
    from side_context_v2 import extract as side
    from encounters_sync import extract_for_universe
    from swaps import detect_swaps
    from reporting_normalization import build_features as reporting
    output.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/processed/train_clean_pings.parquet'
    config={'perturbation':CONFIG,'source_bytes':source.stat().st_size,
            'source_rows':pl.scan_parquet(source).select(pl.len()).collect().item(),
            'polars_version':pl.__version__,'endpoint_preservation':True}
    manifest=output/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError('Cohort configuration changed; use a fresh output directory')
    manifest.write_text(json.dumps(config,indent=2))
    pings=output/'train_clean_pings.parquet'
    if not pings.exists():
        temp=output/'building_pings.parquet'
        perturb(pl.scan_parquet(source),**CONFIG).sink_parquet(temp,maintain_order=True)
        temp.replace(pings)
    jobs=[
        ('train_features',lambda path:base('train',pings_path=pings,output_path=path)),
        ('train_context',lambda path:context('train',pings_path=pings,output_path=path)),
        ('encounters_train',lambda path:build_features(load_bins([pings])).to_parquet(path)),
        ('train_silence_physics',lambda path:silence('train',processed_dir=output,output_path=path)),
        ('train_side_context_v2',lambda path:side('train',processed_dir=output,output_path=path)),
        ('encounters_sync_train',lambda path:extract_for_universe([pings],ROOT/'data/raw/vessels.csv').to_parquet(path)),
        ('swaps_train',lambda path:detect_swaps([pings]).to_parquet(path)),
        ('train_reporting_normalization',lambda path:reporting([pings],path,cohort='burst75_2x03',
             model_dir=ROOT/'models/rnorm_burst_v018')),
    ]
    for name,fn in jobs:
        path=output/f'{name}.parquet'
        if path.exists():print('Reusing',name,flush=True)
        else:
            print('Building burst cohort:',name,flush=True)
            fn(path)
    import pandas as pd
    ids=pd.read_parquet(output/'train_features.parquet').index
    if len(ids)!=25000 or not ids.is_unique:raise ValueError('Missing source ships in burst cohort')
    for name,_ in jobs:
        frame=pd.read_parquet(output/f'{name}.parquet')
        if not frame.index.is_unique or set(frame.index)!=set(ids):raise ValueError(f'Bad IDs in {name}')
    a=pd.read_parquet(output/'train_features.parquet');b=pd.read_parquet(output/'train_context.parquet')
    if not a.n_msgs.eq(b.ctx_n_pings.reindex(a.index)).all():raise ValueError('Burst ping counts differ')
    (output/'COMPLETE.json').write_text(json.dumps({'ships':len(ids),'config':config},indent=2))
    print('Complete burst cohort:',output,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/processed/v018_burst')
    args=parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'data/processed').resolve()) or args.output.resolve()==(ROOT/'data/processed').resolve():
        parser.error('Use a dedicated directory under data/processed')
    build(args.output)
