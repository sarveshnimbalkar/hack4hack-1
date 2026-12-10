"""Elapsed-time vessel motion features with explicit missing-interval masks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
STEP_SECONDS = 900
MAX_INTERPOLATION_SECONDS = 3600
PING_COLUMNS = ["ship_id", "ts", "lat", "lon", "sog", "cog"]


def finite_values(values):
    return values[np.isfinite(values)]


def median(values):
    values = finite_values(np.asarray(values))
    return float(np.median(values)) if len(values) else np.nan


def proportion(condition, observed):
    return float(np.mean(condition[observed])) if observed.any() else np.nan


def run_lengths(mask):
    starts, ends = np.diff(np.r_[False, mask, False].astype(np.int8)).nonzero()[0].reshape(-1, 2).T
    return ends - starts


def sample_track(track):
    """Use observed pings and short interpolations without bridging long outages."""
    times = track.ts.to_numpy(dtype=np.int64)
    grid = np.arange(times[0], times[-1] + 1, STEP_SECONDS)
    right = np.searchsorted(times, grid)
    left = np.maximum(right - 1, 0)
    exact = times[right] == grid
    width = times[right] - times[left]
    supported = exact | ((width > 0) & (width <= MAX_INTERPOLATION_SECONDS))
    fraction = np.divide(grid - times[left], width, out=np.zeros(len(grid)), where=width > 0)

    def interpolate(values):
        estimate = values[left] + fraction * (values[right] - values[left])
        return np.where(supported, np.where(exact, values[right], estimate), np.nan)

    lat = track.lat.to_numpy(dtype=float)
    lon = track.lon.to_numpy(dtype=float)
    local_lat = median(lat)
    if not np.isfinite(local_lat):
        local_lat = 0.0
    east = lon * (111.195 * np.cos(np.radians(local_lat)))
    north = lat * 111.195
    position = interpolate(east) + 1j * interpolate(north)
    speed = interpolate(track.sog.to_numpy(dtype=float))
    course = np.radians(track.cog.to_numpy(dtype=float))
    heading = interpolate(np.cos(course)) + 1j * interpolate(np.sin(course))
    return position, speed, np.angle(heading)


def leg_features(step, measured):
    """Describe long straight runs and neighbouring antiparallel survey legs."""
    direction = np.angle(step)
    direction_change = np.abs(np.angle(np.exp(1j * np.diff(direction))))
    breaks = np.flatnonzero((direction_change > np.pi / 6) | ~measured[1:] | ~measured[:-1]) + 1
    boundaries = np.r_[0, breaks, len(step)]
    positions = np.r_[0j, np.cumsum(np.where(np.isfinite(step), step, 0j))]
    vectors, centers, leg_ticks = [], [], []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if b - a < 3 or not measured[a]:
            continue
        vec = positions[b] - positions[a]
        if abs(vec) >= 1.5:
            vectors.append(vec)
            centers.append((positions[a] + positions[b]) / 2)
            leg_ticks.append(b - a)
    vectors = np.asarray(vectors, dtype=complex)
    lengths = np.abs(vectors)
    stride = np.asarray(centers, dtype=complex)
    reverse = np.real(vectors[1:] * np.conj(vectors[:-1])) < -0.85 * lengths[1:] * lengths[:-1]
    lateral = np.abs(np.imag(np.diff(stride) * np.conj(vectors[:-1]) / lengths[:-1]))
    axes = np.angle(vectors)
    return {
        "leg_count": len(vectors), "leg_share": sum(leg_ticks) / max(int(measured.sum()), 1),
        "leg_median_km": median(lengths),
        "leg_cv": float(np.std(lengths) / np.mean(lengths)) if len(lengths) else np.nan,
        "leg_axis_concentration": float(np.abs(np.exp(2j * axes).mean())) if len(axes) else np.nan,
        "leg_reverse_count": int(reverse.sum()),
        "leg_reverse_share": float(reverse.mean()) if len(reverse) else np.nan,
        "leg_reverse_lateral_ratio": median((lateral / np.maximum(lengths[:-1], lengths[1:]))[reverse]),
    }


def describe(track):
    position, speed, course = sample_track(track)
    observed = np.isfinite(speed)
    speeds = finite_values(speed)
    scale = max(float(np.quantile(speeds, 0.9)), 1) if len(speeds) else 1.0
    result = {}
    for label, mask in (
        ("slow", speed < 1), ("working", (speed >= 1) & (speed < 6)),
        ("relative_fast", speed >= scale * 0.75),
    ):
        durations = run_lengths(mask & observed)
        result[f"{label}_share"] = proportion(mask, observed)
        result[f"{label}_longest_share"] = float(durations.max(initial=0)) / len(speed)
        result[f"{label}_runs_per_hour"] = len(durations) * 4 / len(speed)

    step = np.diff(position)
    distance = np.abs(step)
    implied_knots = distance * (3600 / STEP_SECONDS / 1.852)
    typical_speed = (speed[1:] + speed[:-1]) / 2
    valid_step = np.isfinite(step) & np.isfinite(typical_speed)
    result["displacement_error_q90"] = (
        float(np.quantile(np.abs(implied_knots[valid_step] - typical_speed[valid_step]), 0.9))
        if valid_step.any() else np.nan
    )
    result["impossible_step_share"] = proportion(implied_knots > 40, valid_step)
    measured = valid_step & (implied_knots >= 1) & (implied_knots <= 35)
    result.update(leg_features(step, measured))

    turning = np.angle(step[1:] * np.conj(step[:-1]))
    measured_turn = measured[1:] & measured[:-1]
    active_turn = turning[measured_turn & (np.abs(turning) >= np.pi / 5)]
    result["strong_turn_share"] = proportion(np.abs(turning) >= np.pi / 5, measured_turn)
    result["turn_signed_balance"] = float(np.sign(active_turn).mean()) if len(active_turn) else np.nan
    result["turn_alternation"] = float((active_turn[1:] * active_turn[:-1] < 0).mean()) if len(active_turn) > 1 else np.nan

    for lag in (2, 4, 8, 16, 32):
        usable = np.isfinite(speed[lag:]) & np.isfinite(speed[:-lag])
        v0, v1 = speed[:-lag][usable], speed[lag:][usable]
        result[f"speed_change_{lag}"] = median(np.abs(v0 - v1) / scale)
        result[f"speed_corr_{lag}"] = (
            float(np.corrcoef(v0, v1)[0, 1]) if len(v0) >= 3 and v0.std() > 0.01 and v1.std() > 0.01 else np.nan
        )
        course_lag = np.cos(course[lag:] - course[:-lag])
        moving = (speed[lag:] > 1) & (speed[:-lag] > 1)
        result[f"course_alignment_{lag}"] = median(course_lag[moving])
        path = np.convolve(np.where(measured, distance, 0), np.ones(lag), mode="valid") if len(step) >= lag else np.array([])
        complete = np.convolve(measured, np.ones(lag), mode="valid") == lag if len(step) >= lag else np.array([], dtype=bool)
        displacement = np.abs(position[lag:] - position[:-lag])
        straightness = displacement[complete] / np.maximum(path[complete], 1e-5)
        result[f"straightness_{lag}"] = median(straightness)
        result[f"closed_window_{lag}"] = float(np.mean(straightness < 0.25)) if len(straightness) else np.nan

    for phase, indices in enumerate(np.array_split(np.arange(len(speed)), 6)):
        part = speed[indices]
        valid = np.isfinite(part)
        active_course = finite_values(course[indices][part > 1])
        result[f"phase_{phase}_relative_speed"] = median(part) / scale
        result[f"phase_{phase}_slow"] = proportion(part < 1, valid)
        result[f"phase_{phase}_heading_concentration"] = (
            float(np.abs(np.exp(1j * active_course).mean())) if len(active_course) else np.nan
        )
    return {f"motion_{key}": value for key, value in result.items()}


def extract(pings, output):
    if output.exists():
        raise FileExistsError(output)
    parquet = pq.ParquetFile(pings)
    rows, ids = [], []
    carry = None
    for i in range(parquet.num_row_groups):
        frame = parquet.read_row_group(i, columns=PING_COLUMNS, use_threads=False).to_pandas()
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        if frame.empty:
            continue
        if i < parquet.num_row_groups - 1:
            last = frame.ship_id.iloc[-1]
            carry = frame.loc[frame.ship_id.eq(last)]
            frame = frame.loc[frame.ship_id.ne(last)]
        for ship, track in frame.groupby("ship_id", sort=False):
            rows.append(describe(track))
            ids.append(ship)
        print(f"{pings.name}: {i + 1}/{parquet.num_row_groups} row groups, {len(ids):,} ships", flush=True)
    index = pd.Index(ids, name="ship_id")
    if not index.is_unique or index.empty:
        raise ValueError("Expected nonempty ship-contiguous tracks")
    frame = pd.DataFrame(rows, index=index).astype("float32")
    with output.open("xb") as handle:
        frame.to_parquet(handle)
    print(f"Wrote {output.name}: {frame.shape}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "test", "unlabelled", "thin65"), required=True)
    options = parser.parse_args()
    processed = ROOT / "data/processed"
    for split in options.splits:
        pings = processed / ("v2_stress65/source_thin65.parquet" if split == "thin65" else f"{split}_clean_pings.parquet")
        extract(pings, processed / f"{split}_motion_windows.parquet")
