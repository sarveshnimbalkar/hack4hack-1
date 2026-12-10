"""Sequential AIS descriptors, streamed one Parquet row group at a time.

Tracks must be globally ship_id-sorted, as supplied. The final ship of each row
group is carried forward; each complete ship is sorted and timestamp-deduplicated.
No label, external data, or test-label heuristics are used.
"""
from pathlib import Path
import argparse
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "draught", "dim_bow", "dim_stern", "current_speed", "current_dir", "dist_shore_km", "receiver", "rssi", "is_night"]


def _avg(v):
    v = np.asarray(v)
    valid = v[np.isfinite(v)]
    return valid.mean() if len(valid) else np.nan


def _corr(v, lag=1):
    a, b = np.asarray(v[:-lag]), np.asarray(v[lag:])
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) < 1e-7 or np.std(b[ok]) < 1e-7:
        return np.nan
    a, b = a[ok], b[ok]
    a, b = a - a.mean(), b - b.mean()
    return np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b))


def _runs(mask, dt):
    mask = np.asarray(mask, dtype=bool)
    if not len(mask):
        return 0, 0, 0
    boundaries = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1]) + 1, len(mask)]
    selected = mask[boundaries[:-1]] if len(mask) else np.array([], dtype=bool)
    lengths = np.diff(boundaries)[selected]
    total = np.r_[0., np.cumsum(np.nan_to_num(dt))]
    seconds = np.diff(total[boundaries])[selected]
    return lengths.max(initial=0), seconds.max(initial=0), len(lengths)


def describe(track):
    p = track.sort_values("ts").drop_duplicates("ts")
    n = len(p)
    if not n:
        return {}
    numeric = [c for c in COLUMNS if c not in ["ship_id", "receiver"]]
    matrix = p[numeric].to_numpy(dtype=float)
    a = dict(zip(numeric, matrix.T))
    dt = np.r_[np.nan, np.diff(a["ts"])]
    dx = np.r_[np.nan, np.diff(a["lon"])] * 111.195 * np.cos(np.radians(a["lat"]))
    dy = np.r_[np.nan, np.diff(a["lat"])] * 111.195
    step = np.hypot(dx, dy)
    inferred = step / dt * 3600 / 1.852
    speed = a["sog"]
    speed_mid = (speed + np.r_[np.nan, speed[:-1]]) / 2
    residual = inferred - speed_mid
    signed_turn = np.r_[np.nan, (np.diff(a["cog"]) + 180) % 360 - 180]
    heading = a["heading"].copy()
    heading[heading == 511] = np.nan
    heading_jump = np.r_[np.nan, np.abs((np.diff(heading) + 180) % 360 - 180)]
    length = a["dim_bow"] + a["dim_stern"]
    dim_jump = np.r_[np.nan, np.abs(np.diff(length))]
    draught_jump = np.r_[np.nan, np.diff(a["draught"])]
    features = {}
    add = lambda key, val: features.__setitem__("seq_" + key, float(val))
    span = max(a["ts"][-1] - a["ts"][0], 1)
    typical = np.nanmedian(dt) if n > 1 else 1
    # Reported and actual motion can diverge around spoofing and identity events.
    for key, v in [("inferred_speed", inferred), ("speed_residual_abs", np.abs(residual)), ("dim_jump", dim_jump), ("draught_jump_abs", np.abs(draught_jump)), ("heading_jump", heading_jump)]:
        valid = v[np.isfinite(v)]
        quantiles = np.percentile(valid, [50, 90, 99, 100]) if len(valid) else [np.nan] * 4
        for q, value in zip([50, 90, 99, 100], quantiles):
            add(key + "_q" + str(q), value)
    for lag in [1, 2, 5, 10]:
        add("speed_autocorr_" + str(lag), _corr(speed, lag))
        add("course_alignment_lag_" + str(lag), _avg(np.cos(np.radians(a["cog"][lag:] - a["cog"][:-lag]))))
    add("signed_turn_bias", abs(_avg(signed_turn)) / (_avg(np.abs(signed_turn)) + 1e-5))
    add("turn_sign_persistence", _avg(np.sign(signed_turn[2:]) == np.sign(signed_turn[1:-1])))
    add("speed_accel_per_hour_abs", _avg(np.abs(np.r_[np.nan, np.diff(speed)]) / dt * 3600))
    add("moving_current_alignment", _avg(np.cos(np.radians(a["cog"] - a["current_dir"]))))
    add("slow_current_speed_difference", _avg(np.abs(speed[speed < 2] - a["current_speed"][speed < 2])))
    add("slow_current_direction_alignment", _avg(np.cos(np.radians(a["cog"][speed < 2] - a["current_dir"][speed < 2]))))
    # Durations cap gaps to avoid counting an unobserved interval as known behavior.
    capped_dt = np.minimum(np.nan_to_num(dt), 2 * typical)
    for key, mask in [("slow1", speed < 1), ("slow2", speed < 2), ("fishing_speed", (speed >= 1.5) & (speed < 5)), ("fast8", speed > 8), ("straight", np.abs(signed_turn) < 15), ("large_turn", np.abs(signed_turn) > 60), ("mismatch", np.abs(residual) > 10)]:
        longest, seconds, count = _runs(mask, capped_dt)
        add(key + "_longest_share", longest / n)
        add(key + "_longest_hours", seconds / 3600)
        add(key + "_runs_per_day", count / (span / 86400))
        add(key + "_time_share", np.nansum(capped_dt * mask) / (np.sum(capped_dt) + 1))
    for key, jump in [("dim", dim_jump > 5), ("draught", np.abs(draught_jump) > .5), ("heading", heading_jump > 90)]:
        add(key + "_jump_share", _avg(jump))
        add(key + "_jump_position_mismatch_share", _avg(jump & (np.abs(residual) > 10)))
    add("dim_change_total_variation", np.nansum(dim_jump))
    add("draught_change_net", a["draught"][-1] - a["draught"][0])
    add("draught_change_total_variation", np.nansum(np.abs(draught_jump)))
    # Eight coarse phases preserve set/soak/haul and approach/dwell/depart patterns.
    phases = np.minimum(((a["ts"] - a["ts"][0]) / span * 8).astype(int), 7)
    phase_speeds = []
    for phase in range(8):
        selected = phases == phase
        value = _avg(speed[selected])
        phase_speeds.append(value)
        add("phase" + str(phase) + "_speed", value)
        add("phase" + str(phase) + "_slow_share", _avg((speed[selected] < 2).astype(float)))
        add("phase" + str(phase) + "_turn", _avg(np.abs(signed_turn[selected])))
    add("phase_speed_range", np.nanmax(phase_speeds) - np.nanmin(phase_speeds))
    add("speed_first_last_difference", phase_speeds[-1] - phase_speeds[0])
    if n > 1:
        k = int(np.nanargmax(dt))
        add("maxgap_track_fraction", (a["ts"][k] - a["ts"][0]) / span)
        add("maxgap_before_speed", speed[k - 1])
        add("maxgap_after_speed", speed[k])
        add("maxgap_before_shore_km", a["dist_shore_km"][k - 1])
        add("maxgap_after_shore_km", a["dist_shore_km"][k])
        add("maxgap_before_night", a["is_night"][k - 1])
        add("maxgap_after_night", a["is_night"][k])
        add("maxgap_before_terrestrial", p.receiver.iloc[k - 1] == "T")
        add("maxgap_after_terrestrial", p.receiver.iloc[k] == "T")
        add("maxgap_before_rssi", a["rssi"][k - 1])
        add("maxgap_after_rssi", a["rssi"][k])
        add("maxgap_residual", residual[k])
        add("maxgap_distance", step[k])
        add("maxgap_draught_change", draught_jump[k])
        add("maxgap_dim_change", dim_jump[k])
        add("maxgap_course_change", signed_turn[k])
        k = int(np.nanargmax(np.nan_to_num(np.abs(residual), nan=-1)))
        add("maxmismatch_track_fraction", (a["ts"][k] - a["ts"][0]) / span)
        add("maxmismatch_dim_jump", dim_jump[k])
        add("maxmismatch_draught_jump", draught_jump[k])
        add("maxmismatch_heading_jump", heading_jump[k])
        add("maxmismatch_gap_ratio", dt[k] / (typical + 1))
    return features


def extract(path, limit_ships=None, checkpoint_dir=None, resume=False):
    parquet = pq.ParquetFile(path)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        source = Path(path)
        config = {"version": 2, "source": source.name, "bytes": source.stat().st_size,
                  "mtime_ns": source.stat().st_mtime_ns, "rows": parquet.metadata.num_rows,
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        manifest = checkpoint_dir / "manifest.json"
        if resume and manifest.exists() and json.loads(manifest.read_text()) != config:
            raise ValueError("Checkpoint configuration changed; run without --resume")
        manifest.write_text(json.dumps(config, indent=2))
    carry = None
    rows, ids = [], []
    for i in range(parquet.num_row_groups):
        chunk = parquet.read_row_group(i, columns=COLUMNS).to_pandas()
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        if not chunk.ship_id.is_monotonic_increasing:
            raise ValueError("Input must be globally sorted by ship_id")
        final_id = chunk.ship_id.iloc[-1]
        carry = chunk[chunk.ship_id == final_id]
        complete = chunk[chunk.ship_id != final_id]
        if i == parquet.num_row_groups - 1:
            complete = chunk
        part = checkpoint_dir / f"group_{i:03d}.parquet" if checkpoint_dir else None
        if resume and part is not None and part.exists():
            previous = pd.read_parquet(part)
            rows.extend(previous.to_dict("records")); ids.extend(previous.index.tolist())
            print(f"Resumed {Path(path).stem} row group {i + 1}", flush=True)
            continue
        before = len(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for ship, track in complete.groupby("ship_id", sort=False):
                rows.append(describe(track)); ids.append(ship)
                if limit_ships and len(ids) >= limit_ships:
                    return pd.DataFrame(rows, index=pd.Index(ids, name="ship_id")).astype("float32")
        if part is not None:
            pd.DataFrame(rows[before:], index=pd.Index(ids[before:], name="ship_id")).astype("float32").to_parquet(part)
        print(f"Temporal {Path(path).stem}: group {i + 1}/{parquet.num_row_groups}, {len(ids):,} ships", flush=True)
    return pd.DataFrame(rows, index=pd.Index(ids, name="ship_id")).astype("float32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["train", "test", "unlabelled"])
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--limit-ships", type=int)
    parser.add_argument("--resume", action="store_true", help="Resume matching row-group checkpoints")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        checkpoints = args.output / ".temporal_parts" / split
        x = extract(args.raw / f"{split}_pings.parquet", args.limit_ships, checkpoints, args.resume)
        out = args.output / f"{split}_temporal.parquet"
        x.to_parquet(out)
        print(f"Saved {out}: {x.shape}", flush=True)


if __name__ == "__main__":
    main()
