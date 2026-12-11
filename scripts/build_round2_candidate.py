"""Fit the evaluated reporting-filtered baseline and apply a strict AIS swap rule."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import join_complete, prepare
from validate_grouped import file_hash

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
REFERENCE = ROOT / "reports/grouped/v006_blind_feature_audit"
STRESS_REFERENCE = ROOT / "reports/grouped/v007_sync_feature_benchmark_r1"


def load_source():
    order = pd.Index(json.loads((ROOT / "reports/train_order.json").read_text()), name="ship_id")
    labels = pd.read_csv(RAW / "train_labels.csv", index_col="ship_id").label
    if not labels.index.is_unique or not order.is_unique or set(labels.index) != set(order):
        raise ValueError("Labels and pinned source IDs must match exactly")
    features = load_features("train").loc[order]
    return features, labels.loc[order]


def load_features(split):
    base = pd.read_parquet(PROCESSED / f"{split}_features.parquet", use_threads=False)
    exact = pd.read_parquet(PROCESSED / f"{split}_context.parquet", use_threads=False)
    encounter_split = "train" if split == "train" else "target"
    encounters = pd.read_parquet(PROCESSED / f"encounters_{encounter_split}.parquet", use_threads=False)
    features = join_complete(join_complete(base, exact.add_prefix("exact_")), encounters)
    if not features.n_msgs.eq(features.exact_ctx_n_pings).all():
        raise ValueError(f"Base and context ping counts differ for {split}")
    return features


def strict_swaps(split, ids):
    frame = pd.read_parquet(PROCESSED / f"swaps_{split}.parquet", use_threads=False).loc[ids]
    if not frame.index.equals(ids):
        raise ValueError(f"Swap feature IDs are invalid for {split}")
    return frame.swap_reciprocal_dim_match.gt(0) & frame.swap_reciprocal_handoff_match.gt(0)


def decode(prob, classes, swaps):
    pred = prob.argmax(axis=1)
    swap_index = np.flatnonzero(classes == "identity_swap").item()
    pred[np.asarray(swaps, dtype=bool)] = swap_index
    return pred


def score_swap_rule(classes, source_swaps, source_labels):
    source_support = int(source_swaps.sum())
    source_correct = int(source_labels[source_swaps].eq("identity_swap").sum())
    if source_support < 8 or source_correct != source_support:
        raise ValueError("Strict swap rule failed its source label support check")
    all_codes = np.arange(len(classes))
    checks = {}
    for fold in ("geographic", "temporal"):
        archive = STRESS_REFERENCE / f"{fold}_drop_reporting_only.npz"
        with np.load(archive, allow_pickle=False) as z:
            if not np.array_equal(classes, z["classes"]):
                raise ValueError("Reference class order changed")
            mask = source_swaps.loc[z["ids"]].to_numpy()
            pred = decode(z["prob"], classes, mask)
            checks[fold] = {
                "base_macro_f1": f1_score(z["truth"], z["prob"].argmax(axis=1), labels=all_codes,
                                           average="macro", zero_division=0),
                "decoded_macro_f1": f1_score(z["truth"], pred, labels=all_codes,
                                              average="macro", zero_division=0),
                "swap_matches": int(mask.sum()),
                "swap_matches_labelled_identity_swap": int((z["truth"][mask] == pred[mask]).sum()),
            }
    return {"source_matches": source_support, "source_matches_labelled_identity_swap": source_correct,
            "folds": checks}


def sample_ids():
    ids = pd.Index(pd.read_csv(RAW / "sample_submission.csv", dtype={"id": str}).id, name="ship_id")
    if len(ids) != 15000 or not ids.is_unique or ids.hasnans:
        raise ValueError("Invalid official sample IDs")
    return ids


def write_candidate(name, ids, classes, prob, swap_mask, manifest, *, decoded=None):
    sample = sample_ids()
    if not ids.equals(sample) or prob.shape != (len(sample), len(classes)):
        raise ValueError("Predictions do not match the sample ID and label universe")
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1):
        raise ValueError("Invalid class probabilities")
    output = ROOT / "submissions" / f"{name}.csv"
    artifact_dir = ROOT / "models" / name
    if output.exists():
        raise FileExistsError(output)
    artifact_dir.mkdir(exist_ok=False)
    pred = decode(prob, classes, swap_mask) if decoded is None else np.asarray(decoded)
    if (pred.shape != (len(ids),) or not np.issubdtype(pred.dtype, np.integer)
            or not ((0 <= pred) & (pred < len(classes))).all()
            or not (classes[pred[np.asarray(swap_mask)]] == "identity_swap").all()):
        raise ValueError("Invalid final class assignments")
    np.savez_compressed(artifact_dir / "predictions.npz", ids=ids.to_numpy(dtype=str),
                        prob=prob, classes=classes, decoded=pred, swap_mask=np.asarray(swap_mask))
    with output.open("x", newline="", encoding="utf-8") as f:
        pd.DataFrame({"id": ids, "label": classes[pred]}).to_csv(f, index=False, lineterminator="\n")
    manifest["submission_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest["test_swap_matches"] = int(swap_mask.sum())
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Ready for manual upload: {output}", flush=True)
    return artifact_dir


def run(name, threads):
    report = json.loads((REFERENCE / "summary.json").read_text())
    columns = report["splits"]["temporal"]["models"]["drop_reporting_only"]["features"]
    source, labels = load_source()
    test = load_features("test")
    ids = sample_ids()
    if not test.index.is_unique or set(test.index) != set(ids):
        raise ValueError("Test feature IDs differ from the sample")
    test = test.loc[ids]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y = pd.Categorical(labels, categories=classes).codes
    source_swaps = strict_swaps("train", source.index)
    target_swaps = strict_swaps("target", ids)
    findings = score_swap_rule(classes, source_swaps, labels)
    train, test = prepare(source, test, "invariant")
    params = {**report["params"], "n_jobs": threads}
    print(f"Fitting {len(train):,} source ships x {len(columns)} features", flush=True)
    model = lgb.LGBMClassifier(**params).fit(train[columns], y)
    if not np.array_equal(model.classes_, np.arange(len(classes))):
        raise ValueError("Fitted class order changed")
    artifact = write_candidate(name, ids, classes, model.predict_proba(test[columns]), target_swaps, {
        "run": name, "baseline_reference": REFERENCE.name, "params": params, "features": columns,
        "swap_rule": {"require": ["swap_reciprocal_dim_match", "swap_reciprocal_handoff_match"],
                      **findings},
        "input_sha256": {path.name: file_hash(path) for path in (
            RAW / "sample_submission.csv", RAW / "train_labels.csv",
            PROCESSED / "test_features.parquet", PROCESSED / "encounters_target.parquet",
            PROCESSED / "swaps_train.parquet", PROCESSED / "swaps_target.parquet",
        )},
    })
    model.booster_.save_model(str(artifact / "booster.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if not args.name.isascii() or not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("Use letters, numbers, underscores or dashes in the name")
    run(args.name, args.threads)
