"""Conditional, label-free reporting-cadence normalization for one cohort.

Fit separate calibration models for source, target (test + unlabelled), and
each stress cohort. No behavior labels, absolute dates, coordinates, vessel IDs
or class-prior estimates enter the quantile regressors. Previous-ping receiver,
signal, coastal distance, weather and motion predict the next reporting gap.

This is a transductive covariate calibration, not a classifier. A changed fleet
or behavior mixture can still change conditional gap distributions; unobserved
receiver coverage and intentional silence remain confounded. Uniform or burst
stress does not reproduce every target missingness mechanism. Never interpret
these features or a source validation gain as evidence of a target score.
"""
import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["ship_id", "ts", "receiver", "ais_class", "rssi", "dist_shore_km",
           "wind_speed", "wave_height", "current_speed", "sog", "is_night", "cog"]
MODEL_COLUMNS = ["receiver_T", "receiver_S", "receiver_unknown", "class_A", "class_B",
                 "class_unknown", "log_shore_km", "rssi", "wind_speed", "wave_height",
                 "current_speed", "sog", "night"]
FEATURE_COLUMNS = [
    "rnorm_surprise_mean", "rnorm_surprise_median", "rnorm_surprise_std",
    "rnorm_surprise_q90", "rnorm_surprise_q99", "rnorm_surprise_max",
    "rnorm_logratio_median", "rnorm_logratio_q90", "rnorm_logratio_max",
    "rnorm_above_q90_share", "rnorm_above_2x_q90_share", "rnorm_surprise_gt2_share",
    "rnorm_surprise_gt4_share", "rnorm_excess_elapsed_share",
    "rnorm_max_minus_q90", "rnorm_unexpected_nearshore_share",
    "rnorm_unexpected_terrestrial_share", "rnorm_unexpected_night_share",
    "rnorm_worst_expected_q90_ratio", "rnorm_worst_terrestrial", "rnorm_worst_night",
    "rnorm_worst_nearshore", "rnorm_worst_relative_speed_change", "rnorm_worst_turn_fraction",
]


def iter_complete_batches(paths, batch_size=200_000):
    """Yield deduplicated complete tracks, including tracks crossing Arrow batches."""
    seen = set()
    for path in map(Path, paths):
        carry = None
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=COLUMNS,
                                                      use_threads=False):
            frame = batch.to_pandas()
            if carry is not None:
                frame = pd.concat([carry, frame], ignore_index=True)
            if frame.empty:
                continue
            last = frame.ship_id.iloc[-1]
            carry = frame.loc[frame.ship_id.eq(last)].copy()
            complete = frame.loc[frame.ship_id.ne(last)]
            if len(complete):
                ids = set(complete.ship_id)
                if seen.intersection(ids):
                    raise ValueError("Expected ship-contiguous files with disjoint ship universes")
                seen.update(ids)
                yield complete.drop_duplicates(["ship_id", "ts"], keep="first").sort_values(
                    ["ship_id", "ts"], kind="stable").reset_index(drop=True)
        if carry is not None and len(carry):
            ids = set(carry.ship_id)
            if seen.intersection(ids):
                raise ValueError("A ship occurs in multiple non-contiguous input segments")
            seen.update(ids)
            yield carry.drop_duplicates(["ship_id", "ts"], keep="first").sort_values(
                ["ship_id", "ts"], kind="stable").reset_index(drop=True)


def interval_frame(frame):
    """Previous-ping covariates and positive chronological gaps; no future predictors."""
    frame = frame.drop_duplicates(["ship_id", "ts"], keep="first").sort_values(
        ["ship_id", "ts"], kind="stable").reset_index(drop=True)
    grouped = frame.groupby("ship_id", sort=False)
    previous = grouped[COLUMNS[2:]].shift(1)
    dt = grouped.ts.diff()
    keep = dt.gt(0) & np.isfinite(dt)
    previous = previous.loc[keep]
    out = pd.DataFrame(index=previous.index)
    out["ship_id"] = frame.loc[keep, "ship_id"]
    out["dt"] = dt.loc[keep].astype(float)
    out["log_dt"] = np.log(out.dt)
    for name, value in [("receiver_T", "T"), ("receiver_S", "S")]:
        out[name] = previous.receiver.eq(value).astype(float)
    out["receiver_unknown"] = (~previous.receiver.isin(["T", "S"])).astype(float)
    for name, value in [("class_A", "A"), ("class_B", "B")]:
        out[name] = previous.ais_class.eq(value).astype(float)
    out["class_unknown"] = (~previous.ais_class.isin(["A", "B"])).astype(float)
    out["log_shore_km"] = np.log1p(previous.dist_shore_km.clip(0, 3000))
    out["rssi"] = previous.rssi.clip(-150, -10)
    out["wind_speed"] = previous.wind_speed.clip(0, 100)
    out["wave_height"] = previous.wave_height.clip(0, 30)
    out["current_speed"] = previous.current_speed.clip(0, 30)
    out["sog"] = previous.sog.clip(0, 100)
    out["night"] = previous.is_night
    out["nearshore"] = previous.dist_shore_km.lt(50).astype(float)
    after_sog = frame.loc[keep, "sog"]
    out["relative_speed_change"] = (after_sog - previous.sog).abs() / (
        after_sog.abs() + previous.sog.abs() + .5)
    out["turn_fraction"] = ((frame.loc[keep, "cog"] - previous.cog + 180) % 360 - 180).abs() / 180
    out[MODEL_COLUMNS] = out[MODEL_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out.reset_index(drop=True)


def sample_calibration(paths, sample_size=150_000, seed=42, batch_size=200_000,
                       per_ship_cap=8):
    """Bounded priority sampling; cap dense-track influence and trim extreme outages."""
    if sample_size < 1 or per_ship_cap < 1:
        raise ValueError("sample_size and per_ship_cap must be positive")
    rng = np.random.default_rng(seed)
    retained = None
    interval_count = 0
    eligible_count = 0
    for frame in iter_complete_batches(paths, batch_size):
        intervals = interval_frame(frame)
        interval_count += len(intervals)
        if intervals.empty:
            continue
        typical = intervals.groupby("ship_id", sort=False).dt.transform("median")
        # Relative trimming preserves cohort scale; it does not assume an AIS clock.
        intervals = intervals.loc[intervals.dt.le(typical * 10)].copy()
        intervals["_priority"] = rng.random(len(intervals))
        rank = intervals.groupby("ship_id", sort=False)._priority.rank(method="first")
        intervals = intervals.loc[rank.le(per_ship_cap), MODEL_COLUMNS + ["log_dt", "_priority"]]
        eligible_count += len(intervals)
        retained = intervals if retained is None else pd.concat([retained, intervals], ignore_index=True)
        if len(retained) > sample_size:
            choice = np.argpartition(retained._priority.to_numpy(), sample_size - 1)[:sample_size]
            retained = retained.iloc[choice].reset_index(drop=True)
    if retained is None or retained.empty:
        raise ValueError("Cohort has no positive reporting intervals to calibrate")
    cutoff = float(retained.log_dt.quantile(.995))
    retained = retained.loc[retained.log_dt.le(cutoff)].drop(columns="_priority").reset_index(drop=True)
    return retained, {"intervals_observed": interval_count, "eligible_capped_intervals": eligible_count,
                      "calibration_rows": len(retained), "per_ship_cap": per_ship_cap,
                      "relative_outage_trim": 10, "upper_trim_quantile": .995,
                      "upper_trim_seconds": float(np.exp(cutoff))}


@dataclass
class CadenceCalibrator:
    median_model: object
    upper_model: object
    metadata: dict

    def predict(self, intervals):
        x = intervals[MODEL_COLUMNS]
        lower = np.clip(self.median_model.predict(x), np.log(1), np.log(7 * 86400))
        upper = np.clip(self.upper_model.predict(x), np.log(1), np.log(7 * 86400))
        # Prevent quantile crossing and unstable division in nearly deterministic cohorts.
        upper = np.maximum(upper, lower + .15)
        return lower, upper

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        for name, model in [("q50", self.median_model), ("q90", self.upper_model)]:
            model.booster_.save_model(str(directory / f"{name}.txt"))
        (directory / "manifest.json").write_text(json.dumps(self.metadata, indent=2) + "\n")


def fit_calibrator(sample, metadata=None, trees=100, min_child_samples=200, seed=42):
    if sample.empty or not np.isfinite(sample.log_dt).all():
        raise ValueError("Calibration requires finite positive-gap observations")
    params = dict(n_estimators=trees, learning_rate=.07, num_leaves=15, max_depth=6,
                  min_child_samples=min_child_samples, reg_lambda=3, reg_alpha=.1,
                  max_bin=63, force_col_wise=True, n_jobs=1, verbosity=-1, random_state=seed)
    models = []
    # At a tied maximum quantile all pinball-loss gradients can have the same
    # sign, preventing even a perfectly separable receiver split. Deterministic
    # sub-second tie breaking fixes that numerical edge case without changing
    # the reporting scale (1e-5 in log units is about 0.006s at a 600s cadence).
    response = sample.log_dt.to_numpy() + np.random.default_rng(seed).uniform(-1e-5, 1e-5, len(sample))
    for alpha in [.5, .9]:
        models.append(lgb.LGBMRegressor(objective="quantile", alpha=alpha, **params).fit(
            sample[MODEL_COLUMNS], response))
    info = dict(metadata or {})
    info.update({"model_features": MODEL_COLUMNS, "params": params, "quantiles": [.5, .9],
                 "label_free": True, "quantile_width_floor": .15, "log_target_tie_jitter": 1e-5,
                 "limitations": "Conditional class/behavior mixture, unobserved coverage and deliberate silence can still be confounded. Fit a separate label-free calibrator per deployment/stress cohort; do not pool seas."})
    return CadenceCalibrator(models[0], models[1], info)


def describe_batch(frame, calibrator):
    ids = pd.Index(frame.ship_id.unique(), name="ship_id")
    rows = interval_frame(frame)
    out = pd.DataFrame(index=ids, columns=FEATURE_COLUMNS, dtype=float)
    if rows.empty:
        return out.astype("float32")
    q50, q90 = calibrator.predict(rows)
    rows["_ratio"] = rows.log_dt - q50
    rows["_surprise"] = (rows.log_dt - q50) / (q90 - q50)
    rows["_above90"] = rows.log_dt.gt(q90).astype(float)
    rows["_above2x90"] = rows.log_dt.gt(q90 + np.log(2)).astype(float)
    rows["_above2"] = rows._surprise.gt(2).astype(float)
    rows["_above4"] = rows._surprise.gt(4).astype(float)
    rows["_excess"] = np.maximum(rows.dt - np.exp(q90), 0)
    rows["_near"] = rows._above90 * rows.nearshore
    rows["_terrestrial"] = rows._above90 * rows.receiver_T
    rows["_night"] = rows._above90 * rows.night
    rows["_upper_ratio"] = np.exp(rows.log_dt - q90)
    g = rows.groupby("ship_id", sort=False)
    for suffix, statistic in [("mean", "mean"), ("median", "median"), ("std", "std"), ("max", "max")]:
        out[f"rnorm_surprise_{suffix}"] = getattr(g._surprise, statistic)()
    out["rnorm_surprise_q90"] = g._surprise.quantile(.9)
    out["rnorm_surprise_q99"] = g._surprise.quantile(.99)
    out["rnorm_logratio_median"] = g._ratio.median()
    out["rnorm_logratio_q90"] = g._ratio.quantile(.9)
    out["rnorm_logratio_max"] = g._ratio.max()
    for column, suffix in [("_above90", "above_q90"), ("_above2x90", "above_2x_q90"),
                           ("_above2", "surprise_gt2"), ("_above4", "surprise_gt4"),
                           ("_near", "unexpected_nearshore"), ("_terrestrial", "unexpected_terrestrial"),
                           ("_night", "unexpected_night")]:
        out[f"rnorm_{suffix}_share"] = g[column].mean()
    out["rnorm_excess_elapsed_share"] = g._excess.sum() / g.dt.sum()
    out["rnorm_max_minus_q90"] = out.rnorm_surprise_max - out.rnorm_surprise_q90
    worst = rows.loc[g._surprise.idxmax()].set_index("ship_id")
    for column, suffix in [("_upper_ratio", "expected_q90_ratio"), ("receiver_T", "terrestrial"),
                           ("night", "night"), ("nearshore", "nearshore"),
                           ("relative_speed_change", "relative_speed_change"), ("turn_fraction", "turn_fraction")]:
        out[f"rnorm_worst_{suffix}"] = worst[column]
    return out[FEATURE_COLUMNS].astype("float32")


def build_features(paths, output_path, calibration_paths=None, model_dir=None, cohort="unnamed",
                   sample_size=150_000, trees=100, seed=42, batch_size=200_000):
    paths = list(map(Path, paths))
    calibration_paths = list(map(Path, calibration_paths or paths))
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    sample, metadata = sample_calibration(calibration_paths, sample_size, seed, batch_size)
    metadata.update({"cohort": cohort, "seed": seed, "batch_size": batch_size,
                     "inputs": [{"name": p.name, "bytes": p.stat().st_size,
                                 "rows": pq.ParquetFile(p).metadata.num_rows} for p in calibration_paths]})
    calibrator = fit_calibrator(sample, metadata, trees=trees, seed=seed)
    del sample
    parts = []
    for number, frame in enumerate(iter_complete_batches(paths, batch_size), start=1):
        parts.append(describe_batch(frame, calibrator))
        print(f"reporting normalization {cohort}: batch {number}, ships={sum(map(len, parts)):,}", flush=True)
    if not parts:
        raise ValueError("No ships in the feature cohort")
    result = pd.concat(parts).sort_index()
    if not result.index.is_unique:
        raise ValueError("Duplicate feature ship IDs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if model_dir is not None:
        calibrator.save(model_dir)
    with output_path.open("xb") as handle:
        result.to_parquet(handle)
    output_path.with_suffix(".json").write_text(json.dumps(calibrator.metadata, indent=2) + "\n")
    print(f"Saved {output_path.name}: {result.shape}", flush=True)
    return result, calibrator


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pings", nargs="+", type=Path, required=True)
    parser.add_argument("--calibration-pings", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--sample-size", type=int, default=150_000)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_features(args.pings, args.output, args.calibration_pings, args.model_dir,
                   args.cohort, args.sample_size, args.trees, args.seed)
