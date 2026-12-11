"""Compare frozen v002 feature sets on identical blocked source folds."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Keep native thread pools bounded before importing the scientific stack.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ[variable] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
from sklearn.metrics import accuracy_score, classification_report, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import join_complete, prepare
from validation_groups import blocked_roles, encounter_groups, persistent_pairs


PAIR_RULE = {"distance_km": 0.5, "max_lag_seconds": 300, "min_span_seconds": 900}
RAW_MEASUREMENT_PREFIXES = (
    "rssi_", "wind_speed_", "wave_height_", "current_speed_", "dt_", "gap_gt_",
    "step_km_", "turn_", "msg_",
)
RAW_MEASUREMENTS = {
    "n_msgs", "exact_ctx_n_pings", "message_rate", "hours", "terrestrial",
    "receiver_nunique", "firmware_nunique", "destination_nunique", "night",
    "heading_missing", "rot_missing", "heading_nunique", "ais_class_mode",
    "ais_class_nunique", "cog_sin", "cog_cos",
}


def feature_variants(columns, *, factorial):
    reporting = set(columns).difference(RAW_MEASUREMENTS)
    reporting = {name for name in reporting if not name.startswith(RAW_MEASUREMENT_PREFIXES)}
    no_encounters = {name for name in columns if not name.startswith("enc_")}
    variants = {"v002_frozen": set(columns)}
    if factorial:
        variants["drop_reporting_only"] = reporting
        variants["drop_encounters_only"] = no_encounters
    variants["reporting_robust"] = reporting & no_encounters
    return {name: [column for column in columns if column in keep] for name, keep in variants.items()}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def paired_group_intervals(truth, predictions, groups, class_count):
    """Paired percentile intervals conditional on the fitted models and source fold."""
    codes, unique_groups = pd.factorize(groups)
    rng = np.random.default_rng(502)
    variants = list(predictions)
    runs = np.empty((2000, len(variants)))
    for i in range(len(runs)):
        weights = np.bincount(rng.integers(len(unique_groups), size=len(unique_groups)),
                              minlength=len(unique_groups))[codes]
        actual = np.bincount(truth, weights, minlength=class_count)
        for j, pred in enumerate(predictions.values()):
            positive = np.bincount(pred, weights, minlength=class_count)
            correct = truth == pred
            tp = np.bincount(truth[correct], weights[correct], minlength=class_count)
            denominator = actual + positive
            runs[i, j] = np.divide(2 * tp, denominator, out=np.zeros(class_count),
                                   where=denominator > 0).mean()
    return {
        name: np.quantile(runs[:, j] - runs[:, 0], [0.025, 0.975]).tolist()
        for j, name in enumerate(variants) if j
    }


def score_fold(features, labels, classes, roles, baseline, params, output, split, *, factorial):
    train_ids = roles.index[roles == "train"]
    val_ids = roles.index[roles == "validation"]
    train_labels = labels.loc[train_ids]
    val_labels = labels.loc[val_ids]
    expected = np.arange(len(classes))
    missing_train = classes[np.setdiff1d(expected, train_labels.unique())]
    if len(missing_train):
        raise ValueError(f"{split} training fold is missing labels: {', '.join(missing_train)}")

    train, val = prepare(features.loc[train_ids], features.loc[val_ids], baseline["mode"])
    if list(train.columns) != baseline["features"]:
        raise ValueError("Ordered source features differ from the archived v002 schema")
    scores = {}
    predictions = {}
    for name, columns in feature_variants(train.columns, factorial=factorial).items():
        print(f"{split} {name}: fitting {len(train):,} ships x {len(columns)} features", flush=True)
        started = perf_counter()
        model = lgb.LGBMClassifier(**params).fit(train[columns], train_labels)
        fit_seconds = perf_counter() - started
        if not np.array_equal(model.classes_, expected):
            raise ValueError("Model class order differs from the source label vocabulary")
        prob = model.predict_proba(val[columns])
        if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1), 1):
            raise ValueError(f"Invalid validation probabilities for {split} {name}")
        pred = prob.argmax(axis=1)
        predictions[name] = pred
        classification = classification_report(
            val_labels, pred, labels=expected, target_names=classes,
            output_dict=True, zero_division=0,
        )
        score = classification["macro avg"]["f1-score"]
        scores[name] = {
            "macro_f1": score,
            "accuracy": accuracy_score(val_labels, pred),
            "log_loss": log_loss(val_labels, prob, labels=expected),
            "classification": classification,
            "features": columns,
            "iterations_trained": model.n_estimators_,
            "fit_seconds": round(fit_seconds, 3),
        }
        np.savez_compressed(
            output / f"{split}_{name}.npz", ids=val_ids.to_numpy(dtype=str),
            truth=val_labels.to_numpy(), prob=prob, classes=classes,
        )
        print(f"{split} {name}: macro-F1 {score:.5f}", flush=True)
    return scores, predictions


def run(args):
    pa.set_cpu_count(args.threads)
    raw, processed, reports = (ROOT / path for path in ("data/raw", "data/processed", "reports"))
    baseline_path = reports / "v002_context_encounters.json"
    baseline = json.loads(baseline_path.read_text())
    params = {**baseline["params"], "n_estimators": baseline["best_iteration"], "n_jobs": args.threads}
    train_paths = [
        processed / "train_features.parquet", processed / "train_context.parquet",
        processed / "encounters_train.parquet",
    ]
    labels_path = raw / "train_labels.csv"
    pings_path = raw / "train_pings.parquet"
    order_path = reports / "train_order.json"
    inputs = [baseline_path, order_path, labels_path, pings_path, *train_paths]
    reference = reports / "grouped" / args.audit_from if args.audit_from else None
    if reference:
        inputs.extend(reference / path for path in ("summary.json", "encounter_pairs.csv", "fold_membership.csv"))
    missing = [str(path.relative_to(ROOT)) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing comparison inputs: " + ", ".join(missing))
    input_hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in inputs}
    output = reports / "grouped" / args.name
    output.mkdir(parents=True, exist_ok=False)

    features = pd.read_parquet(train_paths[0], use_threads=False)
    context = pd.read_parquet(train_paths[1], use_threads=False).add_prefix("exact_")
    neighbors = pd.read_parquet(train_paths[2], use_threads=False)
    order = pd.Index(json.loads(order_path.read_text()), name="ship_id")
    actual_labels = pd.read_csv(labels_path, dtype={"ship_id": str}).set_index("ship_id").label
    for frame in (features, context, neighbors, actual_labels):
        if (not order.is_unique or not frame.index.is_unique
                or not order.difference(frame.index).empty or not frame.index.difference(order).empty):
            raise ValueError("Source feature and label ship IDs must match the archived order exactly")
    features = join_complete(join_complete(features.loc[order], context), neighbors)
    if not features.n_msgs.eq(features.exact_ctx_n_pings).all():
        raise ValueError("Base and context caches disagree on deduplicated ping counts")
    if actual_labels.isna().any() or actual_labels.nunique() != 18:
        raise ValueError("Expected 18 source labels without missing values")
    classes = np.asarray(sorted(actual_labels.unique()), dtype=str)
    labels = actual_labels.map({name: i for i, name in enumerate(classes)}).loc[order]

    if reference:
        original = json.loads((reference / "summary.json").read_text())
        if (original["pair_rule"] != PAIR_RULE or not np.isclose(original["cutoff_quantile"], 0.78)
                or any(input_hashes.get(name) != digest for name, digest in original["input_sha256"].items())):
            raise ValueError("Audit reference must be the matching standard 78th-percentile run")
        for filename in ("encounter_pairs.csv", "fold_membership.csv"):
            if input_hashes[str((reference / filename).relative_to(ROOT))] != original["artifact_sha256"][filename]:
                raise ValueError(f"Reference artifact checksum differs for {filename}")
        pairs = pd.read_csv(reference / "encounter_pairs.csv", dtype=str)
        previous_roles = pd.read_csv(reference / "fold_membership.csv", index_col="ship_id").loc[order]
        print("Reusing verified source encounter pairs from the reference run", flush=True)
    else:
        print("Building source encounter groups from timestamped pings", flush=True)
        pings = pd.read_parquet(pings_path, columns=["ship_id", "ts", "lat", "lon"], use_threads=False)
        if set(pings.ship_id) != set(order):
            raise ValueError("Source pings and training labels cover different ship IDs")
        pairs = persistent_pairs(pings, **PAIR_RULE)
        del pings
    groups = encounter_groups(order, pairs)
    pairs.to_csv(output / "encounter_pairs.csv", index=False)
    sizes = groups.value_counts()
    print(f"{len(pairs):,} pairs, {len(sizes):,} groups, largest group {sizes.max():,} ships", flush=True)

    membership = groups.to_frame()
    splits = {}
    for split, buffer in (("geographic", args.latitude_buffer), ("temporal", args.temporal_buffer_hours * 3600)):
        split_options = {"quantile": args.quantile}
        if reference:
            # Prespecified southern block and earlier forward-time validation window.
            split_options = (
                {"quantile": 0.22, "validate_lower": True} if split == "geographic"
                else {"quantile": 0.52, "validation_end_quantile": 0.78}
            )
        roles, cutoff = blocked_roles(features, groups, split=split, buffer=buffer, **split_options)
        if reference and (roles.eq("validation") & previous_roles[split].eq("validation")).any():
            raise ValueError(f"The new {split} and reference validation ships overlap")
        membership[split] = roles
        role_counts = {name: int(roles.eq(name).sum()) for name in ("train", "validation", "purged")}
        class_counts = pd.crosstab(roles, actual_labels.loc[order]).reindex(
            index=role_counts, columns=classes, fill_value=0,
        )
        print(f"{split}: {role_counts}", flush=True)
        splits[split] = {
            "cutoff": cutoff, "buffer": buffer, "roles": role_counts,
            "class_support": class_counts.to_dict(orient="index"),
            "split_options": split_options,
        }
    membership.to_csv(output / "fold_membership.csv")

    for split, details in splits.items():
        roles = membership[split]
        models, predictions = score_fold(
            features, labels, classes, roles, baseline, params, output, split, factorial=bool(reference),
        )
        validation_ids = roles.index[roles == "validation"]
        intervals = paired_group_intervals(
            labels.loc[validation_ids].to_numpy(), predictions, groups.loc[validation_ids], len(classes),
        )
        for name, interval in intervals.items():
            models[name]["macro_f1_delta_vs_frozen"] = models[name]["macro_f1"] - models["v002_frozen"]["macro_f1"]
            models[name]["paired_group_bootstrap_95pct_interval"] = interval
        details["models"] = models
        details["robust_minus_frozen_macro_f1"] = (
            models["reporting_robust"]["macro_f1"] - models["v002_frozen"]["macro_f1"]
        )
    report = {
        "run": args.name, "baseline": baseline["run"], "params": params,
        "source_only": True, "cutoff_quantile": args.quantile if not reference else None,
        "audit_from": args.audit_from, "pair_rule": PAIR_RULE,
        "groups": len(sizes), "largest_group_ships": int(sizes.max()), "pairs": len(pairs),
        "splits": splits, "input_sha256": input_hashes,
        "artifact_sha256": {p.name: file_hash(p) for p in sorted(output.iterdir())},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("lightgbm", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "polars")},
        "limitations": [
            "The 326-round budget was selected on the archived same-sea split; neither grouped holdout stops training.",
            "Legacy encounter features use unlabeled peers across the source sea, including across folds.",
            "Groups capture detected near-synchronous proximity, not hidden ground-truth partners.",
            "The reporting ablation still includes ping-based movement and context aggregates.",
            "Bootstrap intervals are paired by detected encounter group, conditional on each fitted model and fold.",
            "Scores use noisy source labels and do not measure Bay of Bengal performance.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Completed source comparison: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Unique directory name under reports/grouped/")
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--audit-from", metavar="REFERENCE_RUN",
                        help="Run a four-arm ablation on fresh blocks using verified reference-run groups")
    parser.add_argument("--quantile", type=float, default=0.78)
    parser.add_argument("--latitude-buffer", type=float, default=0.25, help="Degrees on either side")
    parser.add_argument("--temporal-buffer-hours", type=float, default=24, help="Hours on either side")
    options = parser.parse_args()
    for name in filter(None, (options.name, options.audit_from)):
        if not name.isascii() or not name.replace("_", "").replace("-", "").isalnum():
            parser.error("Run names must contain letters, numbers, dashes or underscores")
    try:
        run(options)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(1, f"{exc}\n")
