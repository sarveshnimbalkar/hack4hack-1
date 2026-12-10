"""Verify ship universes and generated feature integrity without using test labels."""
from pathlib import Path
import json
import pandas as pd,numpy as np,pyarrow.parquet as pq
root=Path(__file__).resolve().parents[1];raw=root/'data/raw';processed=root/'data/processed'
labels=pd.read_csv(raw/'train_labels.csv');sample=pd.read_csv(raw/'sample_submission.csv');v=pd.read_csv(raw/'vessels.csv')
assert labels.ship_id.is_unique and sample.id.is_unique and v.ship_id.is_unique
assert len(labels)==25000 and len(sample)==15000 and labels.label.nunique()==18
universes={};summary={}
for split,n in [('train',25000),('test',15000),('unlabelled',25000)]:
    f=pd.read_parquet(processed/f'{split}_features.parquet')
    assert len(f)==n and f.index.is_unique and set(f.index)<=set(v.ship_id)
    assert (f.n_msgs>1).all() and (f.ts_max>=f.ts_min).all()
    universes[split]=set(f.index)
    summary[split]={'ships':len(f),'raw_messages':pq.ParquetFile(raw/f'{split}_pings.parquet').metadata.num_rows,'features':len(f.columns),'deduplicated_messages':int(f.n_msgs.sum())}
    for kind in ['context','temporal','fastsequence']:
        path=processed/f'{split}_{kind}.parquet'
        if path.exists():
            extra=pd.read_parquet(path)
            assert extra.index.is_unique and set(extra.index)==set(f.index)
            summary[split][kind+'_features']=len(extra.columns)
            if kind=='context':assert np.array_equal(extra.ctx_n_pings.reindex(f.index),f.n_msgs)
assert universes['train']==set(labels.ship_id)
assert universes['test']==set(sample.id)
assert not(universes['train']&universes['test'] or universes['train']&universes['unlabelled'] or universes['test']&universes['unlabelled'])
for split,ids in [('train',universes['train']),('target',universes['test']|universes['unlabelled'])]:
    path=processed/f'encounters_{split}.parquet'
    if path.exists():
        e=pd.read_parquet(path);assert e.index.is_unique and set(e.index)==ids
        assert (e.enc_partner_count>=0).all()
(root/'reports/data_audit.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2));print('PASS: all ship universes and available feature joins validated')
