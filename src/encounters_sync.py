"""Synchronized pair encounters with exact time interpolation and partner attributes.

Reads pre-deduplicated `*_clean_pings.parquet`, interpolates ship tracks onto a
regular 15-minute time grid only across normal reporting intervals (dt <= 5400s),
retrieves spatial candidates within 3 km per slice via cKDTree, verifies true
synchronous overlap/dwell/relative motion, and summarizes label-free partner
vessel types and state transitions (reefer, bunker, tanker, tug, nav_status=2,
draught changes). Intentionally omits `enc_observed_bins` cadence proxies.
"""
import os

for _var in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
EARTH_KM = 6371.0
GRID_SECONDS = 900
MAX_INTERP_GAP = 5400


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    return EARTH_KM * np.column_stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
    ])


def _arc(chord: np.ndarray) -> np.ndarray:
    return 2.0 * EARTH_KM * np.arcsin(np.clip(chord / (2.0 * EARTH_KM), 0.0, 1.0))


def _max_run(times: np.ndarray) -> int:
    times = np.unique(times)
    if not len(times):
        return 0
    starts = np.r_[0, np.flatnonzero(np.diff(times) > 1) + 1, len(times)]
    return int(np.diff(starts).max())


def build_sync_grid(paths: list[Path], ship_filter: set[str] | None = None, grid_seconds: int = GRID_SECONDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Interpolate tracks onto regular synchronized timestamps across gaps <= MAX_INTERP_GAP."""
    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog", "nav_status", "draught"]
    q = pl.concat([pl.scan_parquet(p).select(cols) for p in paths])
    if ship_filter is not None:
        q = q.filter(pl.col("ship_id").is_in(list(ship_filter)))
    df = q.collect(engine="streaming").to_pandas()

    # Ship-level label-free flags needed for partner summaries
    ship_meta = df.groupby("ship_id", sort=False).agg(
        has_nav2=("nav_status", lambda s: bool((s == 2).any())),
        draught_changed=("draught", lambda s: s.nunique(dropna=True) > 1),
        sog_mean=("sog", "mean"),
    )

    # Vectorized segment interpolation onto grid_seconds ticks
    df = df.sort_values(["ship_id", "ts"], kind="stable").reset_index(drop=True)
    same_ship = df["ship_id"].to_numpy()[1:] == df["ship_id"].to_numpy()[:-1]
    t0 = df["ts"].to_numpy(dtype=np.int64)[:-1]
    t1 = df["ts"].to_numpy(dtype=np.int64)[1:]
    dt = t1 - t0
    valid_seg = same_ship & (dt > 0) & (dt <= MAX_INTERP_GAP)

    # Snap timestamps: for each valid segment [t0, t1], find grid ticks k * grid_seconds in [t0, t1)
    idx_seg = np.flatnonzero(valid_seg)
    s_ship = df["ship_id"].to_numpy()[idx_seg]
    s_t0 = t0[idx_seg]
    s_t1 = t1[idx_seg]
    s_dt = dt[idx_seg].astype(np.float64)

    g_start = (s_t0 + grid_seconds - 1) // grid_seconds
    g_end = (s_t1 - 1) // grid_seconds
    counts = np.maximum(0, g_end - g_start + 1)

    has_ticks = counts > 0
    idx_seg = idx_seg[has_ticks]
    s_ship = s_ship[has_ticks]
    s_t0 = s_t0[has_ticks]
    s_dt = s_dt[has_ticks]
    g_start = g_start[has_ticks]
    counts = counts[has_ticks]

    seg_rep = np.repeat(np.arange(len(idx_seg)), counts)
    # Offsets within each segment
    offsets = np.arange(len(seg_rep)) - np.repeat(np.cumsum(counts) - counts, counts)
    grid_bin = g_start[seg_rep] + offsets
    grid_ts = grid_bin * grid_seconds
    alpha = (grid_ts - s_t0[seg_rep]) / s_dt[seg_rep]

    i0 = idx_seg[seg_rep]
    i1 = i0 + 1
    lat = df["lat"].to_numpy()
    lon = df["lon"].to_numpy()
    sog = df["sog"].to_numpy()
    cog = df["cog"].to_numpy()

    g_lat = lat[i0] + alpha * (lat[i1] - lat[i0])
    g_lon = lon[i0] + alpha * (lon[i1] - lon[i0])
    g_sog = sog[i0] + alpha * (sog[i1] - sog[i0])
    # Nearest endpoint course avoids 0/360 wrap artifacts
    g_cog = np.where(alpha < 0.5, cog[i0], cog[i1])

    grid = pd.DataFrame({
        "ship_id": s_ship[seg_rep],
        "time_bin": grid_bin,
        "lat": g_lat.astype(np.float32),
        "lon": g_lon.astype(np.float32),
        "sog": g_sog.astype(np.float32),
        "cog": g_cog.astype(np.float32),
    })
    grid = grid.drop_duplicates(["ship_id", "time_bin"], keep="first")
    return grid, ship_meta


def compute_encounter_features(
    grid: pd.DataFrame,
    ship_meta: pd.DataFrame,
    vessels_path: Path,
    grid_seconds: int = GRID_SECONDS,
) -> pd.DataFrame:
    """Compute synchronized pair and partner-attribute encounter features."""
    ships = pd.Index(sorted(ship_meta.index.unique()), name="ship_id")
    vessels = pd.read_csv(vessels_path).set_index("ship_id").reindex(ships)
    vtype = vessels["vessel_type"].fillna("unknown").to_numpy()
    vlen = vessels["length_m"].fillna(np.nan).to_numpy(dtype=np.float32)
    has_nav2 = ship_meta.reindex(ships)["has_nav2"].fillna(False).to_numpy(dtype=bool)
    drg_chg = ship_meta.reindex(ships)["draught_changed"].fillna(False).to_numpy(dtype=bool)
    ship_sog_mean = ship_meta.reindex(ships)["sog_mean"].fillna(0.0).to_numpy(dtype=np.float32)

    valid = np.isfinite(grid["lat"]) & np.isfinite(grid["lon"])
    g = grid.loc[valid].sort_values("time_bin", kind="stable").copy()
    g["code"] = ships.get_indexer(g["ship_id"])
    g = g[g["code"] >= 0]

    code = g["code"].to_numpy(dtype=np.int32)
    tbin = g["time_bin"].to_numpy(dtype=np.int64)
    sog = g["sog"].to_numpy(dtype=np.float32)
    cog = g["cog"].to_numpy(dtype=np.float32)
    coords = _xyz(g["lat"].to_numpy(), g["lon"].to_numpy())

    boundaries = np.r_[0, np.flatnonzero(np.diff(tbin)) + 1, len(tbin)]
    chord_max = 2.0 * EARTH_KM * np.sin(3.0 / (2.0 * EARTH_KM))

    nearest_rows = []
    event_rows = []

    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi - lo < 2:
            continue
        tree = cKDTree(coords[lo:hi])
        dist, near = tree.query(coords[lo:hi], k=2, workers=1)
        choose = (near[:, 0] == np.arange(hi - lo)).astype(int)
        near_idx = near[np.arange(hi - lo), choose]
        near_dist = dist[np.arange(hi - lo), choose]
        ix = np.arange(lo, hi)
        ni = near_idx + lo
        nearest_rows.append(np.column_stack([code[ix], _arc(near_dist)]))

        pairs = tree.query_pairs(chord_max, output_type="ndarray")
        if not len(pairs):
            continue
        a, z = pairs[:, 0] + lo, pairs[:, 1] + lo
        distance = _arc(np.linalg.norm(coords[a] - coords[z], axis=1))
        ds = np.abs(sog[a] - sog[z])
        angle = np.abs((cog[a] - cog[z] + 180.0) % 360.0 - 180.0)
        both_slow = (sog[a] < 2.0) & (sog[z] < 2.0)
        both_moving_match = (sog[a] > 0.5) & (sog[z] > 0.5) & (ds < 1.0) & (angle < 20.0)
        for aa, zz in ((a, z), (z, a)):
            event_rows.append(np.column_stack([
                code[aa], code[zz], tbin[aa], distance, sog[aa], ds, angle, both_slow, both_moving_match
            ]))

    x = pd.DataFrame(index=ships)
    if nearest_rows:
        nr = pd.DataFrame(np.concatenate(nearest_rows), columns=["code", "km"])
        nr["code"] = nr["code"].astype(np.int32)
        nstats = nr.groupby("code")["km"].agg(
            senc_nearest_km_min="min",
            senc_nearest_km_q10=lambda s: float(np.quantile(s, 0.10)),
            senc_nearest_km_q50="median",
        )
        nstats.index = ships[nstats.index]
        x = x.join(nstats)
    else:
        for col in ("senc_nearest_km_min", "senc_nearest_km_q10", "senc_nearest_km_q50"):
            x[col] = np.nan

    zero_cols = [
        "senc_pair_count_3km", "senc_pair_count_1km", "senc_pair_count_0p5km",
        "senc_best_overlap_hours", "senc_best_contiguous_hours", "senc_best_min_km",
        "senc_best_median_km", "senc_best_slow_hours", "senc_best_moving_matched_hours",
        "senc_best_speed_drop", "senc_has_reefer_1km", "senc_has_reefer_3km",
        "senc_has_bunker_1km", "senc_has_bunker_or_tanker_1km", "senc_has_bunker_or_tanker_3km",
        "senc_has_tug_3km", "senc_has_nav2_partner_3km", "senc_partner_draught_changed_1km",
        "senc_best_partner_length_ratio",
    ]
    for col in zero_cols:
        x[col] = 0.0
    x["senc_best_min_km"] = 999.0
    x["senc_best_median_km"] = 999.0
    x["senc_best_partner_length_ratio"] = 1.0

    if not event_rows:
        return x.astype("float32")

    ev = pd.DataFrame(
        np.concatenate(event_rows),
        columns=["code", "partner", "time_bin", "km", "self_sog", "speed_diff", "course_diff", "both_slow", "both_moving_match"],
    )
    for col in ("code", "partner", "time_bin"):
        ev[col] = ev[col].astype(np.int64)

    def _assign(col_name: str, series: pd.Series, fill=0.0):
        mapped = pd.Series(series.to_numpy(), index=ships[series.index.to_numpy(dtype=np.int64)])
        x[col_name] = mapped.reindex(ships, fill_value=fill)

    # Require >= 2 synchronized bins (30+ min span or multiple ticks) for persistent pair counts
    pair_bins = ev.groupby(["code", "partner"]).agg(
        bins=("time_bin", "nunique"),
        min_km=("km", "min"),
        med_km=("km", "median"),
        slow_bins=("both_slow", "sum"),
        mov_bins=("both_moving_match", "sum"),
        enc_sog=("self_sog", "mean"),
    ).reset_index()

    p3 = pair_bins.loc[pair_bins["bins"] >= 2].copy()
    p1 = pair_bins[(pair_bins["min_km"] <= 1.0) & (pair_bins["bins"] >= 2)]
    p05 = pair_bins[(pair_bins["min_km"] <= 0.5) & (pair_bins["bins"] >= 2)]

    _assign("senc_pair_count_3km", p3.groupby("code").size())
    _assign("senc_pair_count_1km", p1.groupby("code").size())
    _assign("senc_pair_count_0p5km", p05.groupby("code").size())

    # Partner type & state features (on >=2-bin encounters so drive-by noise is filtered)
    p3["p_vtype"] = vtype[p3["partner"].to_numpy()]
    p3["p_nav2"] = has_nav2[p3["partner"].to_numpy()]
    p3["p_drg"] = drg_chg[p3["partner"].to_numpy()]

    p1_mask = p3["min_km"] <= 1.0
    _assign("senc_has_reefer_3km", p3[p3["p_vtype"] == "reefer"].groupby("code").size().clip(upper=1))
    _assign("senc_has_reefer_1km", p3[p1_mask & (p3["p_vtype"] == "reefer")].groupby("code").size().clip(upper=1))
    _assign("senc_has_bunker_1km", p3[p1_mask & (p3["p_vtype"] == "bunker")].groupby("code").size().clip(upper=1))
    _assign("senc_has_bunker_or_tanker_1km", p3[p1_mask & p3["p_vtype"].isin(["bunker", "tanker"])].groupby("code").size().clip(upper=1))
    _assign("senc_has_bunker_or_tanker_3km", p3[p3["p_vtype"].isin(["bunker", "tanker"])].groupby("code").size().clip(upper=1))
    _assign("senc_has_tug_3km", p3[p3["p_vtype"] == "tug"].groupby("code").size().clip(upper=1))
    _assign("senc_has_nav2_partner_3km", p3[p3["p_nav2"]].groupby("code").size().clip(upper=1))
    _assign("senc_partner_draught_changed_1km", p3[p1_mask & p3["p_drg"]].groupby("code").size().clip(upper=1))

    # Best partner summary (highest bin count, tie-broken by smallest min_km)
    best = pair_bins.sort_values(["bins", "min_km"], ascending=[False, True]).drop_duplicates("code")
    b_code = best["code"].to_numpy()
    b_part = best["partner"].to_numpy()
    best_ev = ev.merge(best[["code", "partner"]], on=["code", "partner"])
    best_runs = best_ev.groupby("code")["time_bin"].agg(_max_run)

    hours_per_bin = grid_seconds / 3600.0
    _assign("senc_best_overlap_hours", best.set_index("code")["bins"] * hours_per_bin)
    _assign("senc_best_contiguous_hours", best_runs * hours_per_bin)
    _assign("senc_best_min_km", best.set_index("code")["min_km"], fill=999.0)
    _assign("senc_best_median_km", best.set_index("code")["med_km"], fill=999.0)
    _assign("senc_best_slow_hours", best.set_index("code")["slow_bins"] * hours_per_bin)
    _assign("senc_best_moving_matched_hours", best.set_index("code")["mov_bins"] * hours_per_bin)
    _assign(
        "senc_best_speed_drop",
        pd.Series(ship_sog_mean[b_code] - best["enc_sog"].to_numpy(), index=b_code),
    )
    len_ratio = np.where(vlen[b_code] > 0, vlen[b_part] / np.maximum(vlen[b_code], 1.0), 1.0)
    _assign("senc_best_partner_length_ratio", pd.Series(len_ratio, index=b_code), fill=1.0)

    return x.astype("float32")


def extract_for_universe(
    paths: list[Path],
    vessels_path: Path,
    ship_filter: set[str] | None = None,
) -> pd.DataFrame:
    grid, ship_meta = build_sync_grid(paths, ship_filter=ship_filter)
    return compute_encounter_features(grid, ship_meta, vessels_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--split", choices=["train", "target", "all"], default="all")
    args = parser.parse_args()
    vessels_path = args.raw / "vessels.csv"
    for split, names in [("train", ["train"]), ("target", ["test", "unlabelled"])]:
        if args.split not in ("all", split):
            continue
        paths = [args.processed / f"{n}_clean_pings.parquet" for n in names]
        print(f"Building synchronized encounters for {split}...", flush=True)
        feat = extract_for_universe(paths, vessels_path)
        dest = args.processed / f"encounters_sync_{split}.parquet"
        feat.to_parquet(dest)
        print(f"Saved {dest.name}: {feat.shape}", flush=True)


if __name__ == "__main__":
    main()
