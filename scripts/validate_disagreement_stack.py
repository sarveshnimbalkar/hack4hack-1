"""Learn a regularized correction from disagreement among held-out model predictions."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/grouped/v049_strict_nested_rebuild"
MEMBERS = ("full", "balanced", "expert", "claims", "motion", "sequence")
PANELS = ("geographic", "temporal")
CLASSES = np.arange(18)


def inputs(panel):
    with np.load(ARCHIVE / f"{panel}_raw.npz") as data:
        logs = [np.log(np.maximum(data[name], 1e-9)) for name in MEMBERS]
        centered = [matrix - matrix.mean(axis=1, keepdims=True) for matrix in logs]
        features = np.column_stack([centered[0]] + [m - centered[0] for m in centered[1:]])
        return features, data["truth"], data["ids"], data["swap_mask"], data["classes"]


def main():
    dest = ROOT / "reports/v056_disagreement_stack.json"
    if dest.exists():
        raise FileExistsError(dest)
    reserved = set(json.loads((ARCHIVE / "outer_reserved_ids.json").read_text()))
    dev = [inputs("development_" + p) for p in (*PANELS, "thinned")]
    x, y, ids = [np.concatenate([d[i] for d in dev]) for i in range(3)]
    assert reserved.isdisjoint(ids)
    # Each vessel carries the same total weight, including repeated stress-panel views.
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = LogisticRegression(C=0.01, max_iter=400)
    model.fit(scaler.transform(x), y, sample_weight=weights)
    assert np.array_equal(model.classes_, CLASSES)
    prior = np.bincount(y, weights=weights) / weights.sum()
    report = {}
    for panel in PANELS:
        xval, truth, val_ids, swaps, names = inputs("verification_" + panel)
        assert set(val_ids) <= reserved and np.array_equal(names, dev[0][4])
        # Partial prior correction increases recall of rare classes under macro F1.
        pred = (model.predict_log_proba(scaler.transform(xval)) - 0.5 * np.log(prior)).argmax(1)
        pred[swaps] = np.flatnonzero(names == "identity_swap").item()
        score = f1_score(truth, pred, labels=CLASSES, average="macro", zero_division=0)
        per_class = f1_score(truth, pred, labels=CLASSES, average=None, zero_division=0)
        report[panel] = dict(ships=len(truth), macro_f1=score, per_class=dict(zip(names, per_class)))
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print({p: report[p]["macro_f1"] for p in PANELS})


if __name__ == "__main__":
    main()
