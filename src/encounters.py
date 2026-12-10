"""Label-free, bounded-neighborhood encounter features.

Approximation: round timestamps to 30-minute bins and retain the median position
and speed and circular mean course per ship/bin. Ships are compared only inside
the same bin, so encounters straddling a boundary can be missed. No interpolation
is performed. Bay of Bengal test and unlabelled covariates are processed jointly.
No labels are used. No existing feature files are modified.
"""
import os
os.environ.setdefault("POLARS_MAX_THREADS", "2")

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
EARTH_KM = 6371.0


def load_bins(paths, bin_seconds=1800):
    import polars as pl
    columns = ["ship_id", "ts", "lat", "lon", "sog", "cog"]
    q = pl.concat([pl.scan_parquet(p).select(columns) for p in paths])
    q = q.unique(subset=["ship_id", "ts"], keep="first")
    q = q.with_columns(((pl.col("ts") + bin_seconds // 2) // bin_seconds).alias("time_bin"))
    q = q.group_by(["ship_id", "time_bin"]).agg(
        pl.col("lat").median(), pl.col("lon").median(), pl.col("sog").median(),
        (pl.col("cog") * np.pi / 180).sin().mean().alias("course_sin"),
        (pl.col("cog") * np.pi / 180).cos().mean().alias("course_cos"),
    ).with_columns((pl.arctan2("course_sin", "course_cos") * 180 / np.pi).alias("cog"))
    return q.select(["ship_id", "time_bin", "lat", "lon", "sog", "cog"]).collect(engine="streaming").to_pandas()


def _xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return EARTH_KM * np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _arc(chord):
    return 2 * EARTH_KM * np.arcsin(np.clip(chord / (2 * EARTH_KM), 0, 1))


def _max_run(times):
    times = np.unique(times)
    if len(times) == 0:
        return 0
    starts = np.r_[0, np.flatnonzero(np.diff(times) > 1) + 1, len(times)]
    return np.diff(starts).max()


def build_features(bins, bin_seconds=1800):
    """Input has exactly one row per ship/time_bin; return one row per ship."""
    if bins.duplicated(["ship_id", "time_bin"]).any():
        raise ValueError("Expected one representative per ship/time_bin")
    ships = pd.Index(sorted(bins.ship_id.unique()), name="ship_id")
    x = pd.DataFrame(index=ships)
    x["enc_observed_bins"] = bins.groupby("ship_id").size().reindex(ships, fill_value=0)
    valid = np.isfinite(bins.lat) & np.isfinite(bins.lon)
    b = bins.loc[valid].sort_values("time_bin").copy()
    b["code"] = ships.get_indexer(b.ship_id)
    code = b.code.to_numpy()
    time = b.time_bin.to_numpy(dtype="int64")
    sog = b.sog.to_numpy(dtype="float32")
    cog = b.cog.to_numpy(dtype="float32")
    coords = _xyz(b.lat.to_numpy(), b.lon.to_numpy())
    boundaries = np.r_[0, np.flatnonzero(np.diff(time)) + 1, len(time)]
    nearest_rows, event_rows = [], []
    chord_max = 2 * EARTH_KM * np.sin(3 / (2 * EARTH_KM))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi - lo < 2:
            continue
        tree = cKDTree(coords[lo:hi])
        dist, near = tree.query(coords[lo:hi], k=2, workers=1)
        # One node per ship/bin guarantees that the second neighbor is another ship.
        # Ties at identical positions can put self second, so exclude explicitly.
        choose = (near[:, 0] == np.arange(hi - lo)).astype(int)
        near_idx = near[np.arange(hi - lo), choose]
        near_dist = dist[np.arange(hi - lo), choose]
        ni = near_idx + lo
        ix = np.arange(lo, hi)
        angle = np.abs((cog[ix] - cog[ni] + 180) % 360 - 180)
        nearest_rows.append(np.column_stack([code[ix], _arc(near_dist), np.abs(sog[ix] - sog[ni]), angle]))
        pairs = tree.query_pairs(chord_max, output_type="ndarray")
        if not len(pairs):
            continue
        a, z = pairs[:, 0] + lo, pairs[:, 1] + lo
        distance = _arc(np.linalg.norm(coords[a] - coords[z], axis=1))
        ds = np.abs(sog[a] - sog[z])
        angle = np.abs((cog[a] - cog[z] + 180) % 360 - 180)
        slow = (sog[a] < 2) & (sog[z] < 2)
        both_moving = (sog[a] > .5) & (sog[z] > .5)
        # Store both directions; partner summaries retain pair identities.
        for aa, zz in [(a, z), (z, a)]:
            event_rows.append(np.column_stack([code[aa], code[zz], time[aa], distance, ds, angle, slow, both_moving]))
    if nearest_rows:
        n = pd.DataFrame(np.concatenate(nearest_rows), columns=["code", "km", "speed_diff", "course_diff"])
        n["code"] = n.code.astype("int32")
        stats = n.groupby("code").agg(
            enc_nearest_km_min=("km", "min"), enc_nearest_km_median=("km", "median"),
            enc_nearest_km_q10=("km", lambda s: s.quantile(.1)),
            enc_nearest_speed_diff_mean=("speed_diff", "mean"), enc_nearest_course_diff_mean=("course_diff", "mean"),
        )
        stats.index = ships[stats.index]
        x = x.join(stats)
    # Fixed output schema also when a split has no encounters.
    defaults = ["enc_event_count", "enc_partner_count", "enc_best_partner_bins", "enc_best_partner_run_bins",
                "enc_best_partner_hours_approx", "enc_best_partner_share", "enc_pair_slow_bins", "enc_pair_moving_matched_bins"]
    for threshold in [.3, 1., 3.]:
        key = str(threshold).replace(".", "p")
        defaults += [f"enc_within_{key}km_bins", f"enc_within_{key}km_share", f"enc_within_{key}km_longest_bins"]
    for col in defaults:
        x[col] = 0.
    if event_rows:
        e = pd.DataFrame(np.concatenate(event_rows), columns=["code", "partner", "time_bin", "km", "speed_diff", "course_diff", "both_slow", "both_moving"])
        for col in ["code", "partner", "time_bin"]:
            e[col] = e[col].astype("int64")
        def assign(name, series):
            lookup = pd.Series(series.to_numpy(), index=ships[series.index.to_numpy(dtype=int)])
            x[name] = lookup.reindex(ships, fill_value=0)
        assign("enc_event_count", e.groupby("code").size())
        assign("enc_partner_count", e.groupby("code").partner.nunique())
        assign("enc_pair_slow_bins", e[e.both_slow == 1].groupby("code").time_bin.nunique())
        matched = e[(e.both_moving == 1) & (e.speed_diff < 1) & (e.course_diff < 20)]
        assign("enc_pair_moving_matched_bins", matched.groupby("code").time_bin.nunique())
        for threshold in [.3, 1., 3.]:
            key = str(threshold).replace(".", "p")
            sub = e[e.km <= threshold].drop_duplicates(["code", "time_bin"])
            assign(f"enc_within_{key}km_bins", sub.groupby("code").size())
            assign(f"enc_within_{key}km_longest_bins", sub.groupby("code").time_bin.agg(_max_run))
            x[f"enc_within_{key}km_share"] = x[f"enc_within_{key}km_bins"] / x.enc_observed_bins
        counts = e.groupby(["code", "partner"]).time_bin.nunique().rename("bins").reset_index()
        best = counts.sort_values("bins", ascending=False).drop_duplicates("code")
        assign("enc_best_partner_bins", best.set_index("code").bins)
        best_events = e.merge(best[["code", "partner"]], on=["code", "partner"])
        assign("enc_best_partner_run_bins", best_events.groupby("code").time_bin.agg(_max_run))
        x["enc_best_partner_hours_approx"] = x.enc_best_partner_bins * bin_seconds / 3600
        x["enc_best_partner_share"] = x.enc_best_partner_bins / x.enc_observed_bins
    return x.astype("float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features")
    parser.add_argument("--bin-minutes", type=int, default=30)
    parser.add_argument("--split", choices=["train", "target", "all"], default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seconds = args.bin_minutes * 60
    for split, filenames in [("train", ["train"]), ("target", ["test", "unlabelled"])]:
        if args.split not in ["all", split]:
            continue
        print(f"Loading {split} encounter representatives", flush=True)
        bins = load_bins([args.raw / f"{name}_pings.parquet" for name in filenames], seconds)
        print(f"Building {split}: {len(bins):,} ship/time bins", flush=True)
        features = build_features(bins, seconds)
        dest = args.output / f"encounters_{split}.parquet"
        features.to_parquet(dest)
        print(f"Wrote {dest}: {features.shape}", flush=True)


if __name__ == "__main__":
    main()
