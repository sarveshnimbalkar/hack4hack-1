"""Test multi-scale movement contrasts as an independent probability expert."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
WORK = ROOT / "reports/grouped/v049_strict_nested_rebuild"


def phase_features(path):
    # Same fixed filters and random seed for every split. Ignore unsupported windows.
    with np.load(path) as z:
        ids, values, channels = z["ids"], z["values"], list(z["channels"])
    masks = values[:,0] > .5
    blocks = []
    for start in range(0,len(ids),256):
        rng = np.random.default_rng(610)
        v = values[start:start+256].astype(np.float32)
        m = masks[start:start+256]
        cols = []
        for _ in range(160):
            lag = int(rng.choice([1,2,4,8,12]))
            selected = rng.choice([channels.index(c) for c in (
                "pace_relative","relative_course_x","relative_course_y","turn_sine","turn_cosine",
                "kinematic_residual","current_alignment","current_relative_speed","course_heading_agreement",
                "turn_rate","terrestrial")], size=2,replace=False)
            coefficients = rng.normal(size=(2,3)).astype(np.float32)
            coefficients -= coefficients.mean(axis=1,keepdims=True)
            signal = sum(coefficients[j,k]*v[:,c,k*lag:k*lag+96-2*lag]
                         for j,c in enumerate(selected) for k in range(3))
            valid = m[:,:-2*lag] & m[:,lag:-lag] & m[:,2*lag:]
            n = np.maximum(valid.sum(1),1)
            cols.extend([(np.abs(signal)*valid).sum(1)/n, ((signal>.15)&valid).sum(1)/n,
                         np.where(valid,np.abs(signal),0).max(1)])
        blocks.append(np.column_stack(cols).astype(np.float32))
    return pd.DataFrame(np.concatenate(blocks),index=ids)


def main():
    dest=ROOT/"reports/v061_motion_phase.json"
    if dest.exists():
        raise FileExistsError(dest)
    clean=phase_features(DATA/"train_sequences.npz")
    thin=phase_features(DATA/"thin65_sequences.npz")
    y=pd.read_csv(ROOT/"data/raw/train_labels.csv",index_col="ship_id").label
    panels=["development_geographic","development_temporal","development_thinned",
            "verification_geographic","verification_temporal"]
    reserved=set(json.loads((WORK/"outer_reserved_ids.json").read_text()))
    for panel in panels:
        with np.load(WORK/f"{panel}_comparison.npz") as z:
            reserved.update(z["ids"])
    fit=clean.index[~clean.index.isin(reserved)]
    model=LGBMClassifier(n_estimators=140,num_leaves=19,min_child_samples=55,reg_lambda=12,
                         colsample_bytree=.7,n_jobs=-1,random_state=61,verbosity=-1)
    x=pd.concat([clean.loc[fit],thin.loc[fit]])
    model.fit(x,y.loc[x.index],sample_weight=np.repeat([.55,.45],len(fit)))
    report={}
    selected=None
    for panel in panels:
        if panel=="verification_geographic":
            selected=max([0,.1,.25,.4],key=lambda w:min(report[p][w]["gain"] for p in panels[:3]))
        with np.load(WORK/f"{panel}_comparison.npz") as z:
            assert np.array_equal(z["classes"],model.classes_)
            src = thin if panel.endswith("thinned") else clean
            prob=model.predict_proba(src.loc[z["ids"]])
            prior=y.loc[fit].value_counts(normalize=True).loc[model.classes_].to_numpy()
            corrected=prob / np.sqrt(prior)
            corrected/=corrected.sum(1,keepdims=True)
            report[panel]={}
            for w in ([0,.1,.25,.4] if selected is None else sorted({0,selected})):
                pred=((1-w)*z["control"]+w*corrected).argmax(1)
                pred[z["swap_mask"]]=list(model.classes_).index("identity_swap")
                score=f1_score(z["truth"],pred,average="macro",labels=np.arange(18),zero_division=0)
                base=report[panel].get(0,{}).get("f1",score)
                report[panel][w]=dict(f1=score,gain=score-base)
    dest.write_text(json.dumps(dict(fit_ships=len(fit),weight=selected,panels=report),indent=2)+"\n")
    print(selected,report)


if __name__=="__main__":
    main()
