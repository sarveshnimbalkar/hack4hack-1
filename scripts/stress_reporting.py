"""Source-holdout reporting-thinning stress test; never fits a model.

Deterministically retains timestamps using the exact features.py rule:
Polars ts.hash(seed=123) % 10000 < 6500. Recomputes every selected feature
family from thinned source tracks, including encounter peers. Predicts only
the previously held-out source ships with the stored validation booster.

This measures sensitivity to fewer AIS observations only. It does not simulate
Bay of Bengal weather, geography, fleet, class priors, or selective going-dark
mechanisms. Source validation labels remain noisy. Scores are not test scores.
"""
import os
os.environ['POLARS_MAX_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,argparse,json,hashlib
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import lightgbm as lgb
from sklearn.metrics import f1_score,classification_report

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from train import prepare,join_complete


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def export_thinned(source,destination,retain=.65,batch_size=150000):
    """Retain original Arrow schema/order and every duplicate of retained ts."""
    source,destination=Path(source),Path(destination)
    if source.resolve()==destination.resolve():raise ValueError('Stress output must differ from source')
    destination.parent.mkdir(parents=True,exist_ok=True)
    parquet=pq.ParquetFile(source)
    rows=0;writer=None
    try:
        for i,batch in enumerate(parquet.iter_batches(batch_size=batch_size)):
            keep=(pl.from_arrow(batch.column(batch.schema.get_field_index('ts'))).hash(seed=123)%10000 < int(retain*10000)).to_arrow()
            kept=batch.filter(keep)
            if writer is None:writer=pq.ParquetWriter(destination,parquet.schema_arrow,compression='snappy')
            writer.write_batch(kept)
            rows+=kept.num_rows
            print('stress export batch',i+1,'retained',rows,flush=True)
    finally:
        if writer is not None:writer.close()
    return {'source_rows':parquet.metadata.num_rows,'retained_rows':rows,'retain':retain,
            'hash_rule':'Polars ts.hash(seed=123) % 10000 < 6500','polars_version':pl.__version__}


def ensure_stress_raw(stress_dir):
    source=ROOT/'data/raw/train_pings.parquet'
    dest=stress_dir/'raw/train_pings.parquet';manifest=stress_dir/'export.json'
    config={'source_bytes':source.stat().st_size,'source_mtime_ns':source.stat().st_mtime_ns,
            'retain':.65,'seed':123,'modulus':10000,'polars_version':pl.__version__}
    if dest.exists():
        if not manifest.exists():raise ValueError('Stress raw exists without a completion manifest')
        saved=json.loads(manifest.read_text())
        if saved['config']!=config:raise ValueError('Stress export configuration differs; use a fresh stress directory')
        if pq.ParquetFile(dest).metadata.num_rows!=saved['export']['retained_rows']:raise ValueError('Stress raw row count changed')
        return dest,saved
    info=export_thinned(source,dest)
    saved={'config':config,'export':info}
    manifest.write_text(json.dumps(saved,indent=2))
    return dest,saved


def selected_features(base,metadata,directory,stress=False,pings=None):
    """Use every optional family chosen by the validation run, never hybridize."""
    x=base.copy()
    raw=ROOT/'data/raw'
    if metadata.get('context'):
        path=directory/'train_context.parquet'
        if stress and not path.exists():
            from track_context import extract
            extract('train',raw=raw,pings_path=pings,output_path=path)
        extra=pd.read_parquet(path)
        if stress:
            if set(base.index)!=set(extra.index):raise ValueError('Thinned context IDs differ from thinned base IDs')
            if not (base.n_msgs==extra.ctx_n_pings.reindex(base.index)).all():raise ValueError('Thinned base/context ping counts differ')
        x=join_complete(x,extra.add_prefix('exact_'))
    if metadata.get('encounters'):
        path=directory/'encounters_train.parquet'
        if stress and not path.exists():
            from encounters import load_bins,build_features
            bins=load_bins([pings],bin_seconds=1800)
            build_features(bins,bin_seconds=1800).to_parquet(path)
            del bins
        x=join_complete(x,pd.read_parquet(path))
    if metadata.get('temporal'):
        path=directory/'train_temporal.parquet'
        if stress and not path.exists():
            from temporal import extract
            extract(pings,checkpoint_dir=directory/'.temporal_parts',resume=True).to_parquet(path)
        x=join_complete(x,pd.read_parquet(path))
    if metadata.get('fast_sequence'):
        path=directory/'train_fastsequence.parquet'
        if stress and not path.exists():
            from sequence_fast import extract
            extract('train',pings_path=pings,output_path=path)
        x=join_complete(x,pd.read_parquet(path))
    return x


def prediction_frame(frame,booster):
    """Restore the exact categorical vocabulary saved with the booster."""
    if list(frame.columns)!=booster.feature_name():raise ValueError('Ordered inference features differ from validation model')
    frame=frame.copy()
    cat=[c for c in frame if isinstance(frame[c].dtype,pd.CategoricalDtype)]
    vocabulary=booster.pandas_categorical or []
    if len(cat)!=len(vocabulary):raise ValueError('Categorical feature count differs from validation model')
    for name,values in zip(cat,vocabulary):frame[name]=frame[name].cat.set_categories(values)
    return frame


def run(name,stress_dir):
    metadata=json.loads((ROOT/'reports'/f'{name}.json').read_text())
    model_path=ROOT/'models'/f'{name}_validation.txt'
    validation_path=ROOT/'reports'/f'{name}_validation.npz'
    archive=np.load(validation_path,allow_pickle=False)
    ids=pd.Index(archive['ids'],name='ship_id');truth=archive['truth'];classes=archive['classes']
    if not ids.is_unique:raise ValueError('Validation IDs duplicated')
    booster=lgb.Booster(model_file=str(model_path))
    if booster.num_model_per_iteration()!=len(classes):raise ValueError('Class count differs from validation archive')
    pings,export_info=ensure_stress_raw(stress_dir)
    processed=ROOT/'data/processed'
    base=pd.read_parquet(processed/'train_features.parquet')
    thin_base_path=processed/'train_thin65_features.parquet'
    if not thin_base_path.exists():raise FileNotFoundError('First run features.extract("train", retain=.65) to create the matching thinned base')
    thin=pd.read_parquet(thin_base_path)
    if not base.index.is_unique or not thin.index.is_unique or set(base.index)!=set(thin.index):raise ValueError('Original and thinned base ship IDs differ')
    source=selected_features(base,metadata,processed)
    stress=selected_features(thin,metadata,stress_dir,stress=True,pings=pings)
    original,thinned=prepare(source,stress,metadata['mode'])
    expected=metadata.get('features',booster.feature_name())
    if list(original.columns)!=expected:raise ValueError('Source feature schema differs from validation report')
    a=prediction_frame(original.loc[ids],booster)
    b=prediction_frame(thinned.loc[ids],booster)
    prob=booster.predict(a,num_threads=1,validate_features=True)
    stressed=booster.predict(b,num_threads=1,validate_features=True)
    if prob.shape!=archive['prob'].shape or not np.allclose(prob,archive['prob'],atol=1e-8,rtol=1e-7):
        raise ValueError('Reconstructed source predictions differ from archived validation predictions')
    labels=np.arange(len(classes))
    original_f1=f1_score(truth,prob.argmax(1),labels=labels,average='macro',zero_division=0)
    stress_f1=f1_score(truth,stressed.argmax(1),labels=labels,average='macro',zero_division=0)
    if not np.isclose(original_f1,metadata['macro_f1'],atol=1e-12):raise ValueError('Original F1 differs from validation report')
    report={'run':name,'stress':'source_reporting_thinning_65pct','heldout_ships':len(ids),
        'original_macro_f1':original_f1,'stress_macro_f1':stress_f1,'delta_macro_f1':stress_f1-original_f1,
        'prediction_change_share':float((prob.argmax(1)!=stressed.argmax(1)).mean()),
        'original_classification':classification_report(truth,prob.argmax(1),labels=labels,target_names=classes,output_dict=True,zero_division=0),
        'stress_classification':classification_report(truth,stressed.argmax(1),labels=labels,target_names=classes,output_dict=True,zero_division=0),
        'feature_families':{k:metadata.get(k,False) for k in ['context','encounters','temporal','fast_sequence']},
        'validation_model_sha256':sha256(model_path),'validation_archive_sha256':sha256(validation_path),
        'export':export_info,'limitations':'Reporting frequency only; does not simulate geography, weather, fleet composition, class priors or selective missingness. Source labels are noisy; this is not a test score.'}
    out=ROOT/'reports'/f'{name}_stress65.json'
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ['run','heldout_ships','original_macro_f1','stress_macro_f1','delta_macro_f1','prediction_change_share']},indent=2),flush=True)
    print('Wrote',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--stress-dir',type=Path,default=ROOT/'data/processed/stress65')
    args=parser.parse_args()
    # Fixed output containment keeps source features and original raw data intact.
    if args.stress_dir.resolve() in [(ROOT/'data/raw').resolve(),(ROOT/'data/processed').resolve()]:parser.error('Use a dedicated stress directory')
    args.stress_dir.mkdir(parents=True,exist_ok=True)
    run(args.run,args.stress_dir)
