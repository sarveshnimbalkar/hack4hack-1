"""Measure feature drift and decision-rule tradeoffs from a completed grouped run."""
import argparse
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OBSERVATION_FEATURES = (
    "n_msgs", "hours", "dt_q50", "dt_q90", "gap_ratio", "gap_gt_3600", "message_rate",
    "terrestrial", "rssi_mean", "heading_missing", "rot_missing", "wind_speed_mean",
    "wave_height_mean",
)
PAIRED_CLASSES = ("fuel_transfer", "catch_transshipment", "rescue_assist", "identity_swap")


def cdf_distance(left, right):
    """Two-sample KS distance without computing an unused p-value."""
    left, right = np.sort(left), np.sort(right)
    grid = np.concatenate((left, right))
    left_cdf = left.searchsorted(grid, side="right") / len(left)
    right_cdf = right.searchsorted(grid, side="right") / len(right)
    return float(np.abs(left_cdf - right_cdf).max())


def feature_drift(frames, retained_columns):
    observations = {}
    for name, frame in frames.items():
        columns = sorted(set(OBSERVATION_FEATURES).intersection(frame.columns))
        quantiles = frame[columns].quantile([0.1, 0.5, 0.9])
        observations[name] = {
            "ships": len(frame),
            "feature_quantiles_p10_p50_p90": {col: quantiles[col].to_list() for col in columns},
        }
    comparisons = {}
    source = frames["train"]
    for name in ("test", "unlabelled"):
        target = frames[name]
        retained = []
        for col in sorted(set(retained_columns).intersection(source, target)):
            if not pd.api.types.is_numeric_dtype(source[col]):
                continue
            left = source[col].to_numpy(dtype=float)
            right = target[col].to_numpy(dtype=float)
            a, b = np.isfinite(left), np.isfinite(right)
            retained.append({
                "feature": col,
                "ks_finite": cdf_distance(left[a], right[b]) if a.any() and b.any() else None,
                "source_missing_share": float(1 - a.mean()),
                "target_missing_share": float(1 - b.mean()),
            })
        comparisons[name] = sorted(
            retained, key=lambda row: row["ks_finite"] if row["ks_finite"] is not None else -1,
            reverse=True,
        )
    return {"observations": observations, "retained_numeric_drift_by_target": comparisons}


def prior_tilt(run_dir, summary, folds, labels):
    """Partially undo balanced training weights with a fixed square-root prior."""
    output = {}
    for split, details in summary["splits"].items():
        train_ids = folds.index[folds[split].eq("train")]
        validation_ids = folds.index[folds[split].eq("validation")]
        priors = labels.loc[train_ids].value_counts(normalize=True)
        output[split] = {}
        for variant in details["models"]:
            with np.load(run_dir / f"{split}_{variant}.npz", allow_pickle=False) as archive:
                classes = archive["classes"]
                truth, prob = archive["truth"], archive["prob"]
                if not np.array_equal(archive["ids"], validation_ids):
                    raise ValueError(f"Validation ID order changed for {split} {variant}")
            expected = np.arange(len(classes))
            adjusted = prob * np.sqrt(priors.loc[classes].to_numpy())
            base, tilted = prob.argmax(axis=1), adjusted.argmax(axis=1)
            output[split][variant] = {
                "accuracy_delta": float(accuracy_score(truth, tilted) - accuracy_score(truth, base)),
                "macro_f1_delta": float(
                    f1_score(truth, tilted, labels=expected, average="macro", zero_division=0)
                    - f1_score(truth, base, labels=expected, average="macro", zero_division=0)
                ),
                "changed_prediction_share": float((tilted != base).mean()),
            }
    return output


def run(run_dir):
    output = run_dir / "diagnostics.json"
    if output.exists():
        raise FileExistsError(output)
    summary = json.loads((run_dir / "summary.json").read_text())
    folds = pd.read_csv(run_dir / "fold_membership.csv", index_col="ship_id")
    labels = pd.read_csv(ROOT / "data/raw/train_labels.csv", index_col="ship_id").label
    pairs = pd.read_csv(run_dir / "encounter_pairs.csv", dtype=str)
    grouped = set(pairs.ship_a) | set(pairs.ship_b)
    pair_coverage = {
        name: {"labelled_ships": int(labels.eq(name).sum()),
               "detected_pair_ships": int(labels.loc[sorted(grouped)].eq(name).sum())}
        for name in PAIRED_CLASSES
    }
    processed = ROOT / "data/processed"
    frames = {
        name: pd.read_parquet(processed / f"{name}_features.parquet", use_threads=False)
        for name in ("train", "test", "unlabelled")
    }
    context = pd.read_parquet(processed / "train_context.parquet", use_threads=False)
    outside = context.ctx_outside_sectors_share.eq(1) & context.ctx_fishing_speed_share.gt(0)
    retained = next(iter(summary["splits"].values()))["models"]["reporting_robust"]["features"]
    result = {
        "feature_drift": feature_drift(frames, retained),
        "detected_pair_coverage_by_source_label": pair_coverage,
        "source_ships_entirely_outside_sectors_with_fishing_speed_pings": int(outside.sum()),
        "fixed_prior_tilt": prior_tilt(run_dir, summary, folds, labels),
    }
    with output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run(parser.parse_args().run_dir)
