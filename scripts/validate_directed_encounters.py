"""Fit directed encounter specialists. Partners can carry different labels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "reports/grouped/v049_strict_nested_rebuild"
DATA = ROOT / "data/processed"
TARGETS = ["fuel_transfer", "catch_transshipment", "rescue_assist"]
PANELS = ["geographic", "temporal"]


def design():
    events = pd.read_parquet(DATA / "pair_events_train.parquet")
    ships = pd.read_csv(ROOT / "data/raw/vessels.csv", index_col="ship_id")
    context = pd.read_parquet(DATA / "train_silence_physics.parquet")
    fields = ["drift_net_speed_kt", "kin_draught_net", "kin_draught_tv", "geom_speed_cv"]
    attrs = pd.get_dummies(ships.vessel_type, prefix="type").join(context[fields])
    sides = []
    for own, other in [("ship_a", "ship_b"), ("ship_b", "ship_a")]:
        frame = events.drop(columns=["ship_a", "ship_b"]).copy()
        frame = pd.concat([frame, attrs.loc[events[own]].reset_index(drop=True).add_prefix("own_"),
                           attrs.loc[events[other]].reset_index(drop=True).add_prefix("peer_")], axis=1)
        frame["own"], frame["peer"] = events[own], events[other]
        sides.append(frame)
    return pd.concat(sides, ignore_index=True)


def main():
    dest = ROOT / "reports/v060_directed_encounters.json"
    if dest.exists():
        raise FileExistsError(dest)
    edges = design()
    labels = pd.read_csv(ROOT / "data/raw/train_labels.csv", index_col="ship_id").label
    reserved = set(json.loads((WORK / "outer_reserved_ids.json").read_text()))
    # Exclude all evaluation ships and their incident edges from the specialist fit.
    for split in PANELS:
        with np.load(WORK / f"development_{split}_comparison.npz") as z:
            reserved.update(z["ids"])
    fit = ~edges.own.isin(reserved) & ~edges.peer.isin(reserved)
    x = edges.drop(columns=["own", "peer"]).fillna(-1)
    y = edges.own.map(labels)
    # A vessel with ten partners contributes the same total weight as a vessel with one.
    w = 1 / edges.loc[fit, "own"].map(edges.loc[fit, "own"].value_counts())
    model = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, max_features=.7,
                                 n_jobs=-1, random_state=600)
    model.fit(x[fit], y[fit].where(y[fit].isin(TARGETS), "other"), sample_weight=w)
    prob = pd.DataFrame(model.predict_proba(x), columns=model.classes_, index=edges.own)
    scores = prob[TARGETS].groupby(level=0).max()
    def evaluate(panel, threshold):
        with np.load(WORK / f"{panel}_comparison.npz") as z:
            before = z["control"].argmax(1)
            before[z["swap_mask"]] = list(z["classes"]).index("identity_swap")
            probabilities = scores.reindex(z["ids"]).fillna(0)
            changes = (probabilities.max(axis=1).to_numpy() >= threshold) & ~z["swap_mask"]
            after = before.copy()
            after[changes] = pd.Index(z["classes"]).get_indexer(probabilities.idxmax(axis=1)[changes])
            def metric(p):
                return f1_score(z["truth"], p, average="macro", labels=np.arange(18), zero_division=0)
            return dict(control=metric(before), candidate=metric(after), gain=metric(after)-metric(before),
                        changed=int((before!=after).sum()), correct_flips=int(((before!=after)&(after==z["truth"])).sum()))
    dev = {t:[evaluate("development_"+p,t) for p in PANELS] for t in [.4,.55,.7,.85]}
    threshold = max(dev,key=lambda t:min(r["gain"] for r in dev[t]))
    result = dict(training_directed_edges=int(fit.sum()), threshold=threshold, development=dev,
                  verification={p:evaluate("verification_"+p,threshold) for p in PANELS})
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
