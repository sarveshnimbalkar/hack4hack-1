"""Extract one label-free feature row per plausible synchronized encounter pair."""
import argparse
import os
from pathlib import Path

for variable in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from encounters_sync import EARTH_KM, GRID_SECONDS, _arc, _xyz, build_sync_grid

ROOT = Path(__file__).resolve().parents[1]
PAIR_KEYS = ["ship_a", "ship_b"]
TYPES = ("fishing", "cargo", "tanker", "research", "reefer", "bunker", "tug")


def encounter_ticks(grid, ports):
    """Retrieve close pairs on a common clock with symmetric tick-level features."""
    valid = np.isfinite(grid.lat) & np.isfinite(grid.lon)
    grid = grid.loc[valid].sort_values("time_bin", kind="stable")
    codes, ships = grid.ship_id.factorize(sort=True)
    coords = _xyz(grid.lat.to_numpy(), grid.lon.to_numpy())
    time = grid.time_bin.to_numpy()
    sog = grid.sog.to_numpy()
    cog = grid.cog.to_numpy()
    boundaries = np.r_[0, np.flatnonzero(np.diff(time)) + 1, len(time)]
    radius = 2 * EARTH_KM * np.sin(3 / (2 * EARTH_KM))
    port_tree = cKDTree(_xyz(ports.lat.to_numpy(), ports.lon.to_numpy()))
    batches = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi - lo < 2:
            continue
        pairs = cKDTree(coords[lo:hi]).query_pairs(radius, output_type="ndarray")
        if not len(pairs):
            continue
        a, b = (pairs + lo).T
        chord = np.linalg.norm(coords[a] - coords[b], axis=1)
        midpoint = (coords[a] + coords[b]) * 0.5
        midpoint *= (EARTH_KM / np.linalg.norm(midpoint, axis=1))[:, None]
        port_chord, _ = port_tree.query(midpoint, workers=1)
        speed_diff = np.abs(sog[a] - sog[b])
        course_diff = np.abs((cog[a] - cog[b] + 180) % 360 - 180)
        both_slow = (sog[a] < 2) & (sog[b] < 2)
        both_moving = (sog[a] > 0.5) & (sog[b] > 0.5)
        batches.append(pd.DataFrame({
            "a": np.minimum(codes[a], codes[b]), "b": np.maximum(codes[a], codes[b]),
            "tick": time[a], "km": _arc(chord), "port_km": _arc(port_chord),
            "low_speed": np.minimum(sog[a], sog[b]), "high_speed": np.maximum(sog[a], sog[b]),
            "speed_diff": speed_diff, "course_diff": course_diff,
            "both_slow": both_slow, "matched": both_moving & (speed_diff < 1) & (course_diff < 25),
        }))
    if not batches:
        return pd.DataFrame(), ships
    ticks = pd.concat(batches, ignore_index=True)
    ticks = ticks.loc[ticks.a.ne(ticks.b)].sort_values(["a", "b", "tick"], kind="stable")
    return ticks, ships


def summarize_episodes(ticks, ships):
    """Keep the longest contiguous encounter while recording repeat meetings."""
    if ticks.empty:
        return pd.DataFrame(columns=PAIR_KEYS)
    ticks = ticks.copy()
    ticks["episode"] = ticks.groupby(["a", "b"]).tick.diff().ne(1).cumsum()
    ticks["close_05"] = ticks.km.le(0.5)
    ticks["close_1"] = ticks.km.le(1)
    events = ticks.groupby(["a", "b", "episode"], sort=False).agg(
        ticks=("tick", "size"), min_km=("km", "min"), median_km=("km", "median"),
        max_km=("km", "max"), entry_km=("km", "first"), exit_km=("km", "last"),
        port_km=("port_km", "median"), low_speed=("low_speed", "median"),
        high_speed=("high_speed", "median"), speed_diff=("speed_diff", "median"),
        course_diff=("course_diff", "median"), slow_share=("both_slow", "mean"),
        matched_share=("matched", "mean"), close_05_ticks=("close_05", "sum"),
        close_1_ticks=("close_1", "sum"),
    ).reset_index()
    events = events.loc[events.ticks.ge(2) & events.min_km.le(2)].copy()
    events["episodes"] = events.groupby(["a", "b"]).episode.transform("size")
    events = events.sort_values(["ticks", "min_km"], ascending=[False, True], kind="stable")
    best = events.drop_duplicates(["a", "b"]).copy()
    best["ship_a"] = ships[best.pop("a").to_numpy(dtype=int)]
    best["ship_b"] = ships[best.pop("b").to_numpy(dtype=int)]
    return best.drop(columns="episode").reset_index(drop=True)


def extract_pair_features(paths, ports, vessels):
    grid, meta = build_sync_grid(paths, grid_seconds=GRID_SECONDS)
    ticks, ships = encounter_ticks(grid, ports)
    pairs = summarize_episodes(ticks, ships)
    del grid, ticks
    if pairs.empty:
        return pairs
    a, b = pairs.ship_a, pairs.ship_b
    for kind in TYPES:
        pairs[f"type_{kind}_count"] = (
            vessels.vessel_type.reindex(a).eq(kind).to_numpy(dtype=np.int8)
            + vessels.vessel_type.reindex(b).eq(kind).to_numpy(dtype=np.int8)
        )
    for name, lookup in (
        ("length", vessels.length_m), ("nav2", meta.has_nav2),
        ("draught_change", meta.draught_changed), ("track_speed", meta.sog_mean),
    ):
        left = lookup.reindex(a).to_numpy(dtype=float)
        right = lookup.reindex(b).to_numpy(dtype=float)
        pairs[f"{name}_low"] = np.minimum(left, right)
        pairs[f"{name}_high"] = np.maximum(left, right)
    pairs["slower_than_track"] = pairs.track_speed_high - pairs.high_speed
    return pairs[PAIR_KEYS + [col for col in pairs if col not in PAIR_KEYS]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "target", "all"), default="all")
    args = parser.parse_args()
    raw, processed = ROOT / "data/raw", ROOT / "data/processed"
    ports = pd.read_csv(raw / "ports.csv")
    vessels = pd.read_csv(raw / "vessels.csv", index_col="ship_id")
    for split, files in (("train", ("train",)), ("target", ("test", "unlabelled"))):
        if args.split not in (split, "all"):
            continue
        output = processed / f"pair_events_{split}.parquet"
        if output.exists():
            raise FileExistsError(output)
        print(f"Extracting synchronized {split} pair episodes", flush=True)
        frame = extract_pair_features([processed / f"{key}_clean_pings.parquet" for key in files], ports, vessels)
        with output.open("xb") as handle:
            frame.to_parquet(handle, index=False)
        print(f"Saved {len(frame):,} {split} pairs to {output.name}", flush=True)
