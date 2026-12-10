"""Build elapsed-time sequence tensors without interpolating through reporting outages."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TICKS = 96
MAX_BRACKET_SECONDS = 5400
AIS_STATES = (0, 1, 2, 5, 7, 15)
COLS = [
    "ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "rot", "nav_status",
    "draught", "dist_shore_km", "current_speed", "current_dir", "receiver",
]
CHANNELS = (
    "supported", "interval", "past_gap", "future_gap", "pace_relative", "pace_absolute",
    "relative_course_x", "relative_course_y", "turn_sine", "turn_cosine",
    "path_x", "path_y", "implied_relative_speed", "kinematic_residual", "bearing_agreement",
    "relative_shore_distance", "absolute_shore_distance", "current_alignment", "current_relative_speed",
    "course_heading_agreement", "turn_rate", "draught_change", "terrestrial",
    *(f"nav_{state}" for state in AIS_STATES),
)


def finite_median(values, default=0.0):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else default


def ship_tensor(track):
    times = track.ts.to_numpy(dtype=np.int64)
    if len(times) == 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected a nonempty track with strictly increasing timestamps")
    grid = np.linspace(times[0], times[-1], TICKS)
    right = np.searchsorted(times, grid, side="left")
    left = np.maximum(right - 1, 0)
    width = times[right] - times[left]
    exact = times[right] == grid
    supported = exact | ((width > 0) & (width <= MAX_BRACKET_SECONDS))
    frac = np.divide(grid - times[left], width, out=np.zeros(TICKS), where=width > 0)
    previous = np.where(exact, right, left)
    nearest = np.where(frac < 0.5, left, right)
    nearest[exact] = right[exact]
    typical = max(finite_median(np.diff(times), 900.0), 180.0)

    def interpolate(values):
        values = np.asarray(values, dtype=float)
        derived = values[left] + frac * (values[right] - values[left])
        return np.where(supported, np.where(exact, values[right], derived), np.nan)

    def angle(column):
        radians = np.radians(track[column].to_numpy(dtype=float))
        radians = np.where((radians >= 0) & (radians < 2 * np.pi), radians, np.nan)
        return np.angle(interpolate(np.cos(radians)) + 1j * interpolate(np.sin(radians)))

    speed = interpolate(track.sog)
    speed_scale = max(finite_median(track.sog[track.sog.gt(1)], 1.0), 1.0)
    cog, heading, current = (angle(column) for column in ("cog", "heading", "current_dir"))
    active = np.isfinite(cog) & (speed > 1)
    net_course = np.angle(np.exp(1j * cog[active]).sum()) if active.any() else 0.0
    relative_course = cog - net_course
    turn = np.r_[np.nan, np.diff(cog)]

    lat = track.lat.to_numpy(dtype=float)
    lon = track.lon.to_numpy(dtype=float)
    origin_lat, origin_lon = finite_median(lat), finite_median(lon)
    north = interpolate((lat - origin_lat) * 111.195)
    east = interpolate((lon - origin_lon) * 111.195 * np.cos(np.radians(origin_lat)))
    position = north + 1j * east
    rotation = np.exp(-1j * net_course)
    distance_scale = max(speed_scale * 1.852 * (times[-1] - times[0]) / 3600, 1.0)
    rotated = position * rotation / distance_scale
    step = np.r_[np.nan + 0j, np.diff(position)]
    step_hours = max((grid[-1] - grid[0]) / ((TICKS - 1) * 3600), 1 / 60)
    implied_speed = np.abs(step) / (step_hours * 1.852)
    shore = np.log1p(np.maximum(interpolate(track.dist_shore_km), 0))
    current_speed = interpolate(track.current_speed)
    rots = track.rot.to_numpy(dtype=float)
    rot = interpolate(np.where(rots != -128, rots, np.nan))
    draught = interpolate(track.draught)
    receiver = track.receiver.to_numpy()[nearest]
    states = track.nav_status.to_numpy()[nearest]

    channels = [
        supported, np.log1p(width / typical),
        np.log1p((grid - times[previous]) / typical), np.log1p((times[right] - grid) / typical),
        np.log1p(np.maximum(speed, 0) / speed_scale), np.log1p(np.maximum(speed, 0)) / 2,
        np.cos(relative_course), np.sin(relative_course), np.sin(turn), np.cos(turn),
        rotated.real, rotated.imag, np.log1p(implied_speed / speed_scale),
        np.log1p(implied_speed) - np.log1p(np.maximum(speed, 0)),
        np.cos(np.angle(step) - cog), shore - finite_median(shore), shore / 4,
        np.cos(cog - current), np.log1p(np.maximum(current_speed, 0) / speed_scale),
        np.cos(cog - heading), np.arcsinh(rot / 10), draught - finite_median(draught),
        (receiver == "T") & supported, *((states == state) & supported for state in AIS_STATES),
    ]
    # Missing interpolated values are identified by the explicit supported channel.
    tensor = np.nan_to_num(np.stack(channels, axis=0), nan=0.0, posinf=6.0, neginf=-6.0)
    return np.clip(tensor, -6, 6).astype(np.float16)


def extract(pings, destination):
    if destination.exists():
        raise FileExistsError(destination)
    parquet = pq.ParquetFile(pings)
    rows, ids = [], []
    carry = None
    for i in range(parquet.num_row_groups):
        frame = parquet.read_row_group(i, columns=COLS, use_threads=False).to_pandas()
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        if frame.empty:
            continue
        if i < parquet.num_row_groups - 1:
            last = frame.ship_id.iloc[-1]
            carry = frame.loc[frame.ship_id.eq(last)]
            frame = frame.loc[frame.ship_id.ne(last)]
        for ship, track in frame.groupby("ship_id", sort=False):
            rows.append(ship_tensor(track))
            ids.append(ship)
        print(f"{pings.name}: {i + 1}/{parquet.num_row_groups} row groups, {len(ids):,} ships", flush=True)
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Expected one complete sequence per ship")
    with destination.open("xb") as handle:
        np.savez(handle, ids=np.asarray(ids, dtype=str), values=np.stack(rows), channels=np.asarray(CHANNELS))
    print(f"Wrote {destination.name}: {len(ids):,} ships × {TICKS} ticks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "thin65", "test", "unlabelled"), required=True)
    args = parser.parse_args()
    processed = ROOT / "data/processed"
    for split in args.splits:
        pings = processed / ("v2_stress65/source_thin65.parquet" if split == "thin65" else f"{split}_clean_pings.parquet")
        extract(pings, processed / f"{split}_sequences.npz")
