"""Benchmark the new AIS feature families on the saved v006 source folds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from encounters_sync import extract_for_universe
from swaps import detect_swaps
from train import join_complete, prepare
from validate_grouped import file_hash, paired_group_intervals

BASELINE = "drop_reporting_only"
REFERENCE_RUN = "v006_blind_feature_audit"


def feature_table(processed, ids, base_path):
    base = pd.read_parquet(base_path, use_threads=False).loc[ids]
    tables = [
        pd.read_parquet(processed / "train_context.parquet", use_threads=False).add_prefix("exact_"),
        pd.read_parquet(processed / "encounters_train.parquet", use_threads=False),
        pd.read_parquet(processed / "train_silence_physics.parquet", use_threads=False),
        pd.read_parquet(processed / "train_side_context_v2.parquet", use_threads=False),
    ]
    for table in tables:
        base = join_complete(base, table)
    if not base.n_msgs.eq(base.exact_ctx_n_pings).all():
        raise ValueError("Base and exact context caches disagree on ping counts")
    return base, list(tables[2].columns), list(tables[3].columns)


def pair_features(pings, vessels, ids):
    ship_filter = set(ids)
    enc = extract_for_universe([pings], vessels, ship_filter=ship_filter)
    swap = detect_swaps([pings], ship_filter=ship_filter)
    return join_complete(enc, swap).loc[ids]


def build_stress_cache(cache, raw, processed, pings, fold_path, val_ids):
    """Apply the original timestamp hash and rebuild caches on perturbed tracks."""
    import polars as pl
    from encounters import build_features, load_bins
    from features import extract as base_features
    from side_context_v2 import extract as side_context
    from silence_physics import extract as silence_features
    from track_context import extract as exact_context

    thin_base = processed / "train_thin65_features.parquet"
    if not thin_base.exists():
        base_features("train", retain=0.65)
    cache.mkdir(parents=True, exist_ok=False)
    source = cache / "source_thin65.parquet"
    heldout = cache / "train_clean_pings.parquet"
    query = pl.scan_parquet(pings).filter(pl.col("ts").hash(seed=123) % 10000 < 6500)
    query.sink_parquet(source, maintain_order=True)
    pl.scan_parquet(source).filter(pl.col("ship_id").is_in(val_ids.tolist())).sink_parquet(
        heldout, maintain_order=True,
    )
    exact_context("train", raw=raw, pings_path=heldout, output_path=cache / "train_context.parquet")
    silence_features("train", processed_dir=cache)
    side_context("train", raw_dir=raw, processed_dir=cache)
    build_features(load_bins([source])).to_parquet(cache / "encounters_train.parquet")
    manifest = {
        "source_clean_sha256": file_hash(pings), "source_base_thin_sha256": file_hash(thin_base),
        "rule": "Polars ts.hash(seed=123) % 10000 < 6500", "fold": "temporal",
        "membership_sha256": file_hash(fold_path),
    }
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def confidence_weights(features, truth, groups, params):
    """Use grouped OOF probabilities and retain every source example."""
    probabilities = np.full(len(truth), np.nan)
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train, val in folds.split(features, truth, groups):
        model = lgb.LGBMClassifier(**{**params, "n_estimators": 120})
        model.fit(features.iloc[train], truth[train])
        positions = pd.Index(model.classes_).get_indexer(truth[val])
        if np.any(positions < 0):
            raise ValueError("A grouped inner training fold is missing a class")
        probabilities[val] = model.predict_proba(features.iloc[val])[np.arange(len(val)), positions]
    if not np.isfinite(probabilities).all():
        raise ValueError("Incomplete grouped OOF probabilities")
    weights = np.ones(len(truth))
    for code, count in zip(*np.unique(truth, return_counts=True)):
        if count >= 100:
            rows = truth == code
            weights[rows & (probabilities < np.quantile(probabilities[rows], 0.12))] = 0.5
    return weights


def archived_baseline(reference, split, ids, truth, classes, metadata):
    name = f"{split}_{BASELINE}.npz"
    path = reference / name
    if file_hash(path) != metadata["artifact_sha256"][name]:
        raise ValueError(f"Archived baseline hash differs for {split}")
    with np.load(path, allow_pickle=False) as archive:
        if (not np.array_equal(archive["ids"], ids.to_numpy(dtype=str))
                or not np.array_equal(archive["truth"], truth)
                or not np.array_equal(archive["classes"], classes)):
            raise ValueError(f"Archived baseline labels or IDs differ for {split}")
        return archive["prob"]


def score(truth, prob, classes):
    pred = prob.argmax(axis=1)
    report = classification_report(
        truth, pred, labels=np.arange(len(classes)), target_names=classes,
        output_dict=True, zero_division=0,
    )
    return {"macro_f1": report["macro avg"]["f1-score"],
            "accuracy": accuracy_score(truth, pred), "classification": report}


def reuse_geographic(source, output, ids, truth, classes, reference_prob):
    scores = json.loads((source / "geographic.json").read_text())
    names = {BASELINE, "plus_silence_survey", "plus_side_context", "replace_legacy_with_sync_swaps"}
    if set(scores) != names:
        raise ValueError("The recovered geographic fold does not have the expected four arms")
    for name in names:
        path = source / f"geographic_{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            prob = archive["prob"]
            if (not np.array_equal(archive["ids"], ids.to_numpy(dtype=str))
                    or not np.array_equal(archive["truth"], truth)
                    or not np.array_equal(archive["classes"], classes)
                    or not np.isfinite(prob).all()
                    or not np.allclose(prob.sum(axis=1), 1)
                    or not np.isclose(score(truth, prob, classes)["macro_f1"], scores[name]["macro_f1"])):
                raise ValueError(f"Invalid saved geographic predictions for {name}")
            if name == BASELINE and not np.array_equal(prob, reference_prob):
                raise ValueError("The recovered geographic control differs from v006")
        shutil.copyfile(path, output / path.name)
    shutil.copyfile(source / "geographic.json", output / "geographic.json")
    return scores


def run(args):
    raw = ROOT / "data/raw"
    processed = ROOT / "data/processed"
    reference = ROOT / "reports/grouped" / REFERENCE_RUN
    past = json.loads((reference / "summary.json").read_text())
    fold_path = reference / "fold_membership.csv"
    if file_hash(fold_path) != past["artifact_sha256"][fold_path.name]:
        raise ValueError("Reference fold membership checksum differs")
    folds = pd.read_csv(fold_path, index_col="ship_id")
    if not folds.index.is_unique:
        raise ValueError("Duplicate ship IDs in the reference fold membership")
    labels = pd.read_csv(raw / "train_labels.csv", index_col="ship_id").label.loc[folds.index]
    classes = np.asarray(sorted(labels.unique()), dtype=str)
    y_all = pd.Series(pd.Categorical(labels, categories=classes).codes, index=folds.index)

    output = ROOT / "reports/grouped" / args.name
    output.mkdir(parents=True, exist_ok=False)
    full, sil_cols, ctx_cols = feature_table(processed, folds.index, processed / "train_features.parquet")
    params = {**past["params"], "n_jobs": args.threads}
    pings = processed / "train_clean_pings.parquet"
    vessels = raw / "vessels.csv"
    if args.stress_cache and not args.stress_cache.exists():
        val_ids = folds.index[folds.temporal.eq("validation")]
        build_stress_cache(args.stress_cache, raw, processed, pings, fold_path, val_ids)
    results = {"run": args.name, "reference": REFERENCE_RUN, "params": params,
               "limitations": [
                   "These are follow-up ablations on previously scored source folds.",
                   "New pair features use only peers within each training or validation cohort.",
                   "The legacy control uses source-wide unlabeled peers, as in the reference run.",
                   "Temporal stress uses actual 65% timestamp thinning, including feature recomputation.",
               ], "splits": {}}

    for split in ("geographic", "temporal"):
        train_ids = folds.index[folds[split].eq("train")]
        val_ids = folds.index[folds[split].eq("validation")]
        y_tr, y_va = y_all.loc[train_ids].to_numpy(), y_all.loc[val_ids].to_numpy()
        base_cols = past["splits"][split]["models"][BASELINE]["features"]
        reference_prob = archived_baseline(reference, split, val_ids, y_va, classes, past)
        if split == "geographic" and args.geographic_from:
            results["splits"][split] = reuse_geographic(
                args.geographic_from, output, val_ids, y_va, classes, reference_prob,
            )
            results["reused_geographic_from"] = str(args.geographic_from)
            print("Reused verified geographic predictions from the interrupted run", flush=True)
            continue
        print(f"{split}: rebuilding pair features for the two allowed peer cohorts", flush=True)
        pair_train = pair_features(pings, vessels, train_ids)
        pair_val = pair_features(pings, vessels, val_ids)
        train_raw = join_complete(full.loc[train_ids], pair_train)
        val_raw = join_complete(full.loc[val_ids], pair_val)
        train, val = prepare(train_raw, val_raw, "invariant")

        stressed = None
        if split == "temporal" and args.stress_cache:
            cache = args.stress_cache
            thin_base = processed / "train_thin65_features.parquet"
            manifest = json.loads((cache / "manifest.json").read_text())
            if (manifest["membership_sha256"] != file_hash(fold_path)
                    or manifest["source_clean_sha256"] != file_hash(pings)
                    or manifest["source_base_thin_sha256"] != file_hash(thin_base)):
                raise ValueError("Stress cache inputs differ from the recorded sources")
            thin, _, _ = feature_table(cache, val_ids, thin_base)
            thin = join_complete(thin, pair_features(cache / "train_clean_pings.parquet", vessels, val_ids))
            _, stressed = prepare(train_raw, thin, "invariant")
            for col in val.select_dtypes(include="category"):
                stressed[col] = stressed[col].cat.set_categories(val[col].cat.categories)

        context_cols = base_cols + sil_cols + ctx_cols
        arms = {
            BASELINE: base_cols,
            "plus_silence_survey": base_cols + sil_cols,
            "plus_side_context": context_cols,
            "replace_legacy_with_sync_swaps": [col for col in context_cols if not col.startswith("enc_")] + list(pair_train),
        }
        if args.noise_check and split == "temporal":
            arms["sync_swaps_soft_noise_weights"] = arms["replace_legacy_with_sync_swaps"]
        scores, predictions = {}, {}
        for name, cols in arms.items():
            start = perf_counter()
            stress_prob = None
            if name == BASELINE and stressed is None:
                prob = reference_prob
            else:
                weights = None
                if name == "sync_swaps_soft_noise_weights":
                    weights = confidence_weights(train[cols], y_tr, folds.loc[train_ids, "encounter_group"], params)
                print(f"{split} {name}: fitting {len(cols)} features", flush=True)
                model = lgb.LGBMClassifier(**params).fit(train[cols], y_tr, sample_weight=weights)
                if not np.array_equal(model.classes_, np.arange(len(classes))):
                    raise ValueError(f"Class order or support changed in {split}")
                prob = model.predict_proba(val[cols])
                if stressed is not None:
                    stress_prob = model.predict_proba(stressed[cols])
            scores[name] = {**score(y_va, prob, classes), "features": cols,
                            "seconds": round(perf_counter() - start, 2)}
            if name == BASELINE:
                scores[name]["max_probability_difference_from_archived"] = float(
                    np.abs(prob - reference_prob).max()
                )
            if stress_prob is not None:
                scores[name]["thinned"] = score(y_va, stress_prob, classes)
                scores[name]["thinned_macro_f1_delta"] = (
                    scores[name]["thinned"]["macro_f1"] - scores[name]["macro_f1"]
                )
            predictions[name] = prob.argmax(axis=1)
            arrays = {"ids": val_ids.to_numpy(dtype=str), "truth": y_va, "classes": classes, "prob": prob}
            if stress_prob is not None:
                arrays["thinned_prob"] = stress_prob
            np.savez_compressed(output / f"{split}_{name}.npz", **arrays)
            print(f"{split} {name}: F1={scores[name]['macro_f1']:.5f}"
                  + ("" if stress_prob is None else f" thinned={scores[name]['thinned']['macro_f1']:.5f}"), flush=True)

        for name, ci in paired_group_intervals(y_va, predictions, folds.loc[val_ids, "encounter_group"], len(classes)).items():
            scores[name]["paired_95pct_interval_vs_control"] = ci
        results["splits"][split] = scores
        (output / f"{split}.json").write_text(json.dumps(scores, indent=2) + "\n")

    results["artifact_sha256"] = {p.name: file_hash(p) for p in output.iterdir()}
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Completed {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--stress-cache", type=Path, help="Reuse or build a real 65%% thinning cache")
    parser.add_argument("--geographic-from", type=Path, help="Reuse verified score artifacts from an interrupted run")
    parser.add_argument("--noise-check", action="store_true", help="Evaluate soft grouped OOF weights on the temporal fold")
    options = parser.parse_args()
    if not options.name.isascii() or not options.name.replace("-", "").replace("_", "").isalnum():
        parser.error("--name must contain letters, digits, hyphens or underscores")
    run(options)
