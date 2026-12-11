"""Inventory verified v024 member archives and compare reconstructed split counts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss
from v024_archive import ARRAYS, aligned, order


def audit(work):
    config=json.loads((work/"v024_manifest.json").read_text())
    with np.load(work/"split_ids.npz",allow_pickle=False) as data:
        meta=dict(data)
    feat=pd.read_parquet(work/"cache/features_train.parquet")
    temporal=feat._meta_ts_min.ge(feat._meta_ts_min.quantile(.67))
    expanded=feat.group_id.isin(feat.loc[temporal,"group_id"])
    assert set(feat.loc[expanded,"ship_id"])==set(meta["ids_probs_late"])
    result=dict(temporal_by_date=int(temporal.sum()), temporal_added_by_group=int((expanded&~temporal).sum()),
                sizes={k:len(meta["ids_"+k]) for k in ARRAYS},
                id_hashes={k:hashlib.sha256("\n".join(meta["ids_"+k]).encode()).hexdigest() for k in ARRAYS},
                complete_members=[],missing_members=[],partial_panels={})
    for member in config["included_models_13"]:
        path=work/"probs"/f"{member}.npz"
        if not path.exists():
            result["missing_members"].append(member)
            continue
        with np.load(path,allow_pickle=False) as data:
            aligned(data,meta)
        result["complete_members"].append(member)
    truth=pd.read_csv(work/"train_labels.csv").set_index("ship_id").label
    for path in sorted((work/"partial_lgb_v3_et_clean").glob("*.npz")):
        with np.load(path,allow_pickle=False) as z:
            ids=meta["ids_probs_"+path.stem]
            rows=order(z["ids"],ids)
            cols=order(z["classes"],meta["classes"])
            p=z["probabilities"][rows][:,cols]
            y=pd.Index(meta["classes"]).get_indexer(truth.loc[ids])
            if np.intersect1d(ids,z["train_ids"]).size or not np.allclose(p.sum(1),1) or not np.isfinite(p).all() or (p<0).any():
                raise ValueError(f"Invalid partial panel {path}")
            result["partial_panels"][path.stem]=dict(ships=len(ids),raw_argmax_macro_f1=f1_score(y,p.argmax(1),average="macro",labels=np.arange(18),zero_division=0),log_loss=log_loss(y,p,labels=np.arange(18)))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    print(json.dumps(audit(parser.parse_args().work),indent=2))
