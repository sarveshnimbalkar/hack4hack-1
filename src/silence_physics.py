"""Unusual silence, spoofing kinematics, net drift, and elapsed-time geometry.

Reads pre-deduplicated, ship-sorted `*_clean_pings.parquet` row-group streams
so memory stays bounded and raw deduplication is never repeated.
"""
import os

for _var in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
COLS = [
    "ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "rot",
    "nav_status", "draught", "dim_bow", "dim_stern", "receiver",
    "current_speed", "current_dir", "depth_m", "dist_shore_km", "is_night",
]


def _circular_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b + 180.0) % 360.0 - 180.0


def _describe_ship(g: pd.DataFrame) -> dict[str, float]:
    n = len(g)
    ts = g["ts"].to_numpy(dtype=np.float64)
    lat = g["lat"].to_numpy(dtype=np.float64)
    lon = g["lon"].to_numpy(dtype=np.float64)
    sog = g["sog"].to_numpy(dtype=np.float64)
    cog = g["cog"].to_numpy(dtype=np.float64)
    heading = g["heading"].to_numpy(dtype=np.float64).copy()
    heading[heading == 511] = np.nan
    rot = g["rot"].to_numpy(dtype=np.float64).copy()
    rot[rot == -128] = np.nan
    draught = g["draught"].to_numpy(dtype=np.float64)
    length = g["dim_bow"].to_numpy(dtype=np.float64) + g["dim_stern"].to_numpy(dtype=np.float64)
    cur_spd = g["current_speed"].to_numpy(dtype=np.float64)
    cur_dir = g["current_dir"].to_numpy(dtype=np.float64)
    depth = g["depth_m"].to_numpy(dtype=np.float64)
    shore = g["dist_shore_km"].to_numpy(dtype=np.float64)
    is_night = g["is_night"].to_numpy(dtype=np.float64)
    is_t = (g["receiver"].to_numpy() == "T")

    out: dict[str, float] = {}
    span = max(float(ts[-1] - ts[0]), 1.0)
    cos_lat = np.cos(np.radians(np.nanmean(lat)))

    if n < 2:
        return out

    dt = np.diff(ts)
    dlat = np.diff(lat) * 111.195
    dlon = np.diff(lon) * 111.195 * np.cos(np.radians(lat[1:]))
    step_km = np.hypot(dlat, dlon)
    sog_mid = 0.5 * (sog[1:] + sog[:-1])
    imp = np.where(dt > 0, step_km / dt * 3600.0 / 1.852, np.nan)
    residual = np.abs(imp - sog_mid)
    speed_ratio = imp / (sog_mid + 0.5)

    # 1. Unusual silence relative to local non-gap cadence & coastal receiver range
    normal_dt = dt[(dt > 0) & (dt < 3600.0)]
    cadence = float(np.median(normal_dt)) if len(normal_dt) else float(np.nanpercentile(dt, 25))
    cadence = max(cadence, 1.0)

    dt_sorted = np.sort(dt)
    dt_max = float(dt_sorted[-1])
    dt_2nd = float(dt_sorted[-2]) if len(dt_sorted) >= 2 else 0.0
    k_max = int(np.argmax(dt))

    out["sil_max_gap_hours"] = dt_max / 3600.0
    out["sil_second_gap_hours"] = dt_2nd / 3600.0
    out["sil_excess_gap_hours"] = max(0.0, dt_max - cadence) / 3600.0
    out["sil_burst_ratio"] = dt_max / (cadence + 1.0)
    out["sil_top2_gap_share"] = (dt_max + dt_2nd) / span
    out["sil_gap_gt_2h_count"] = float(np.sum(dt > 7200.0))
    out["sil_gap_gt_4h_count"] = float(np.sum(dt > 14400.0))
    out["sil_gap_gt_6h_count"] = float(np.sum(dt > 21600.0))
    out["sil_gap_gt_12h_count"] = float(np.sum(dt > 43200.0))

    near_mask = (shore[:-1] < 50.0) & (dt > 0)
    t_mask = is_t[:-1] & (dt > 0)
    out["sil_near_shore_max_gap_hours"] = float(dt[near_mask].max() / 3600.0) if np.any(near_mask) else 0.0
    out["sil_near_shore_gap_gt_2h_count"] = float(np.sum(near_mask & (dt > 7200.0)))
    out["sil_terrestrial_max_gap_hours"] = float(dt[t_mask].max() / 3600.0) if np.any(t_mask) else 0.0
    long_gaps = dt > 7200.0
    out["sil_night_gap_gt_2h_share"] = float(np.mean(is_night[:-1][long_gaps])) if np.any(long_gaps) else 0.0
    out["sil_gap_speed_change"] = float(abs(sog[k_max + 1] - sog[k_max]))
    out["sil_gap_course_change"] = float(abs(_circular_diff(cog[k_max + 1], cog[k_max])))
    expected_km = sog_mid[k_max] * (dt_max / 3600.0) * 1.852
    out["sil_gap_step_vs_expected"] = float(step_km[k_max] / (expected_km + 0.5))

    # 2. Spoofing & kinematic consistency
    short_moving = (dt > 0) & (dt < 3600.0) & (step_km > 0.05) & np.isfinite(cog[1:])
    if np.any(short_moving):
        bearing = (np.degrees(np.arctan2(dlon[short_moving], dlat[short_moving])) + 360.0) % 360.0
        berr = np.abs(_circular_diff(bearing, cog[1:][short_moving]))
        out["kin_bearing_error_q50"] = float(np.percentile(berr, 50))
        out["kin_bearing_error_q90"] = float(np.percentile(berr, 90))
        out["kin_bearing_error_gt45_share"] = float(np.mean(berr > 45.0))
    else:
        out["kin_bearing_error_q50"] = np.nan
        out["kin_bearing_error_q90"] = np.nan
        out["kin_bearing_error_gt45_share"] = 0.0

    valid_sr = speed_ratio[np.isfinite(speed_ratio)]
    if len(valid_sr):
        q50, q95, q99 = np.percentile(valid_sr, [50, 95, 99])
        out["kin_speed_ratio_q50"] = float(q50)
        out["kin_speed_ratio_q95"] = float(q95)
        out["kin_speed_ratio_q99"] = float(q99)
        out["kin_speed_ratio_max"] = float(np.max(valid_sr))
    else:
        out["kin_speed_ratio_q50"] = out["kin_speed_ratio_q95"] = out["kin_speed_ratio_q99"] = out["kin_speed_ratio_max"] = np.nan

    short_steps = (dt > 0) & (dt < 3600.0) & np.isfinite(residual)
    out["kin_short_gap_mismatch_share"] = float(np.mean(residual[short_steps] > 15.0)) if np.any(short_steps) else 0.0
    out["kin_short_gap_mismatch_count"] = float(np.sum(residual[short_steps] > 15.0)) if np.any(short_steps) else 0.0
    out["kin_any_mismatch_gt25_count"] = float(np.sum(np.nan_to_num(residual, nan=0.0) > 25.0))

    d_depth = np.abs(np.diff(depth))
    d_shore = np.abs(np.diff(shore))
    out["kin_depth_jump_max"] = float(np.nanmax(d_depth))
    out["kin_shore_jump_max"] = float(np.nanmax(d_shore))
    out["kin_shore_step_ratio_max"] = float(np.nanmax(d_shore / (step_km + 0.5)))

    hdg_err = np.abs(_circular_diff(heading, cog))
    valid_hdg = hdg_err[np.isfinite(hdg_err)]
    out["kin_heading_cog_diff_q90"] = float(np.percentile(valid_hdg, 90)) if len(valid_hdg) else np.nan

    turn = np.abs(_circular_diff(cog[1:], cog[:-1]))
    signed_turn = _circular_diff(cog[1:], cog[:-1])
    rot_avail = np.isfinite(rot[1:]) & (turn > 15.0)
    out["kin_rot_zero_when_turning"] = float(np.mean(np.abs(rot[1:][rot_avail]) < 1e-3)) if np.any(rot_avail) else np.nan

    out["kin_dim_changed"] = float(np.nanstd(length) > 0 or len(np.unique(g["dim_bow"])) > 1 or len(np.unique(g["dim_stern"])) > 1)
    out["kin_draught_changed"] = float(len(np.unique(draught[np.isfinite(draught)])) > 1)
    out["kin_draught_net"] = float(draught[-1] - draught[0])
    out["kin_draught_tv"] = float(np.nansum(np.abs(np.diff(draught))))

    # 3. Net drift vector vs ocean current (suppresses GPS noise by sqrt(N))
    net_dy = (lat[-1] - lat[0]) * 111.195
    net_dx = (lon[-1] - lon[0]) * 111.195 * cos_lat
    net_km = float(np.hypot(net_dx, net_dy))
    net_spd_kt = net_km / (span / 3600.0) / 1.852
    net_bearing = (np.degrees(np.arctan2(net_dx, net_dy)) + 360.0) % 360.0

    cur_sin = np.nanmean(np.sin(np.radians(cur_dir)))
    cur_cos = np.nanmean(np.cos(np.radians(cur_dir)))
    mean_cur_dir = (np.degrees(np.arctan2(cur_sin, cur_cos)) + 360.0) % 360.0
    mean_cur_spd = float(np.nanmean(cur_spd))

    out["drift_net_speed_kt"] = float(net_spd_kt)
    out["drift_net_vs_current_speed_diff"] = float(abs(net_spd_kt - mean_cur_spd))
    out["drift_net_vs_current_speed_ratio"] = float(net_spd_kt / (mean_cur_spd + 0.1))
    out["drift_net_bearing_current_err"] = float(abs(_circular_diff(net_bearing, mean_cur_dir)))
    out["drift_heading_cog_diff_q50"] = float(np.percentile(valid_hdg, 50)) if len(valid_hdg) else np.nan

    # 4. Scale-invariant & elapsed-time geometry
    sog_mean = float(np.nanmean(sog))
    sog_q25, sog_q50, sog_q75, sog_q90 = np.nanpercentile(sog, [25, 50, 75, 90])
    out["geom_speed_cv"] = float(np.nanstd(sog) / (sog_mean + 0.1))
    out["geom_speed_iqr_norm"] = float((sog_q75 - sog_q25) / (sog_q50 + 0.1))

    turn_rate = turn / np.maximum(dt / 3600.0, 1e-3)
    out["geom_turn_per_hour_mean"] = float(np.nanmean(turn_rate))
    out["geom_turn_per_hour_q90"] = float(np.nanpercentile(turn_rate, 90))
    out["geom_signed_turn_coherence"] = float(abs(np.nanmean(signed_turn)) / (np.nanmean(turn) + 1e-5))
    if len(signed_turn) >= 2:
        out["geom_turn_sign_persistence"] = float(np.mean(np.sign(signed_turn[1:]) == np.sign(signed_turn[:-1])))
    else:
        out["geom_turn_sign_persistence"] = np.nan

    lat_span_km = float((np.max(lat) - np.min(lat)) * 111.195)
    lon_span_km = float((np.max(lon) - np.min(lon)) * 111.195 * cos_lat)
    bbox_diag = float(np.hypot(lat_span_km, lon_span_km))
    out["geom_bbox_area_km2"] = float(lat_span_km * lon_span_km)
    out["geom_path_over_bbox_diag"] = float(np.nansum(step_km) / (bbox_diag + 1e-3))

    # 4 equal elapsed-time quarters normalized by track q90 speed
    rel_t = (ts - ts[0]) / span
    q_speeds = []
    denom = max(float(sog_q90), 0.5)
    for qi in range(4):
        lo_t, hi_t = qi * 0.25, (qi + 1) * 0.25
        m = (rel_t >= lo_t) & (rel_t <= hi_t if qi == 3 else rel_t < hi_t)
        val = float(np.nanmean(sog[m])) / denom if np.any(m) else np.nan
        q_speeds.append(val)
        out[f"geom_qt{qi}_rel_sog"] = val
    valid_qs = [v for v in q_speeds if np.isfinite(v)]
    out["geom_qt_range_rel"] = float(max(valid_qs) - min(valid_qs)) if valid_qs else np.nan

    # Elapsed-time 30-min binned leg reversals (|turn| > 140 deg)
    t_bins = ((ts - ts[0]) // 1800.0).astype(np.int64)
    if len(np.unique(t_bins)) >= 3:
        b_df = pd.DataFrame({"b": t_bins, "lat": lat, "lon": lon}).groupby("b", sort=True).mean()
        b_dy = np.diff(b_df["lat"].to_numpy()) * 111.195
        b_dx = np.diff(b_df["lon"].to_numpy()) * 111.195 * cos_lat
        b_step = np.hypot(b_dx, b_dy)
        good_b = b_step > 0.2
        if np.sum(good_b) >= 2:
            b_ang = (np.degrees(np.arctan2(b_dx[good_b], b_dy[good_b])) + 360.0) % 360.0
            b_turn = np.abs(_circular_diff(b_ang[1:], b_ang[:-1]))
            out["geom_leg_reversals_140"] = float(np.sum(b_turn > 140.0))
        else:
            out["geom_leg_reversals_140"] = 0.0
    else:
        out["geom_leg_reversals_140"] = 0.0

    return out


def extract(split: str, processed_dir: Path | None = None, output_path: Path | None = None) -> pd.DataFrame:
    processed = Path(processed_dir or ROOT / "data/processed")
    src = processed / f"{split}_clean_pings.parquet"
    pf = pq.ParquetFile(src)
    carry = None
    rows, ids = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in range(pf.num_row_groups):
            chunk = pf.read_row_group(i, columns=COLS).to_pandas()
            if carry is not None:
                chunk = pd.concat([carry, chunk], ignore_index=True)
            final_id = chunk["ship_id"].iloc[-1]
            if i < pf.num_row_groups - 1:
                carry = chunk[chunk["ship_id"] == final_id]
                complete = chunk[chunk["ship_id"] != final_id]
            else:
                carry = None
                complete = chunk
            for ship_id, track in complete.groupby("ship_id", sort=False):
                rows.append(_describe_ship(track))
                ids.append(ship_id)
            print(f"silence_physics {split}: group {i + 1}/{pf.num_row_groups}, {len(ids):,} ships", flush=True)
    out_df = pd.DataFrame(rows, index=pd.Index(ids, name="ship_id")).astype("float32")
    dest = Path(output_path or processed / f"{split}_silence_physics.parquet")
    out_df.to_parquet(dest)
    print(f"Saved {dest.name}: {out_df.shape}", flush=True)
    return out_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["train", "test", "unlabelled"])
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    for split in args.splits:
        extract(split, processed_dir=args.processed)


if __name__ == "__main__":
    main()
