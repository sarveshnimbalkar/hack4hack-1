"""Upgraded label-free vessel, port, zone-boundary, and multi-gear licence context.

Reads pre-deduplicated `*_clean_pings.parquet` plus raw side tables.
No labels or test-label heuristics are read here.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FOC_FLAGS = {"KM", "PA", "TG", "MH", "VU", "PW"}


def _unix(values) -> np.ndarray:
    return (pd.to_datetime(values, format="mixed").astype("int64") // 10**9).to_numpy()


def _haversine_km(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((b - a) / 2.0) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _inside_polygon(lon, lat, vx, vy):
    inside = np.zeros(len(lon), dtype=bool)
    j = len(vx) - 1
    for i in range(len(vx)):
        cross = ((vy[i] > lat) != (vy[j] > lat)) & (
            lon < (vx[j] - vx[i]) * (lat - vy[i]) / (vy[j] - vy[i] + 1e-20) + vx[i]
        )
        inside ^= cross
        j = i
    return inside


def _load_tables(raw: Path):
    zones_df = pd.read_csv(raw / "protected_zones.csv")
    zones = [g.sort_values("vertex") for _, g in zones_df.groupby("zone_id")]
    sectors = pd.read_csv(raw / "sectors.csv")
    licences = pd.read_csv(raw / "licences.csv")
    licences["from_ts"] = _unix(licences["valid_from"])
    licences["to_ts"] = _unix(licences["valid_to"]) + 86400
    ports = pd.read_csv(raw / "ports.csv")
    calls = pd.read_csv(raw / "port_calls.csv").merge(ports[["port_id", "lat", "lon", "kind"]], on="port_id", how="left")
    calls["arrival_ts"] = _unix(calls["arrival"])
    calls["departure_ts"] = _unix(calls["departure"])
    history = pd.read_csv(raw / "registry_history.csv")
    history["event_ts"] = _unix(history["date"])
    return zones_df, zones, sectors, licences, ports, calls, history


def _process_batch(p: pd.DataFrame, zones_df, zones, sectors, licences):
    lat, lon = p["lat"].to_numpy(), p["lon"].to_numpy()
    zone = np.zeros(len(p), dtype=bool)
    for z in zones:
        m = (lat >= z.lat.min()) & (lat <= z.lat.max()) & (lon >= z.lon.min()) & (lon <= z.lon.max())
        if np.any(m):
            zone[m] |= _inside_polygon(lon[m], lat[m], z.lon.to_numpy(), z.lat.to_numpy())

    # Minimum distance to any protected-zone vertex across the track (zero if inside)
    z_lat = zones_df["lat"].to_numpy()[None, :]
    z_lon = zones_df["lon"].to_numpy()[None, :]
    d_zone_v = _haversine_km(lat[:, None], lon[:, None], z_lat, z_lon).min(axis=1)
    d_zone_v = np.where(zone, 0.0, d_zone_v)

    sector = np.full(len(p), "outside", dtype=object)
    for s in sectors.itertuples():
        m = (lat >= s.lat_min) & (lat < s.lat_max) & (lon >= s.lon_min) & (lon < s.lon_max)
        sector[m] = s.sector_id

    p = p.copy()
    p["ping_sector"] = sector
    p["pid"] = np.arange(len(p))
    j = p[["ship_id", "ts", "ping_sector", "pid"]].merge(
        licences[["ship_id", "sector_id", "gear", "from_ts", "to_ts"]], on="ship_id", how="left"
    )
    good = (j["ts"] >= j["from_ts"]) & (j["ts"] < j["to_ts"]) & (j["ping_sector"] == j["sector_id"])
    valid_any = np.zeros(len(p), dtype=bool)
    valid_any[j.loc[good, "pid"].to_numpy()] = True

    nav7 = (p["nav_status"] == 7).to_numpy()
    moving_2_10 = ((p["sog"] >= 2.0) & (p["sog"] <= 10.0)).to_numpy()

    x = pd.DataFrame({
        "ship_id": p["ship_id"].to_numpy(),
        "ts": p["ts"].to_numpy(),
        "lat": lat,
        "lon": lon,
        "ctx2_zone_min_boundary_km": d_zone_v,
        "ctx2_nav7_in_zone_share": (nav7 & zone).astype(float),
        "ctx2_nav7_without_any_licence_share": (nav7 & ~valid_any).astype(float),
        "ctx2_moving_2_10_without_any_licence_share": (moving_2_10 & ~valid_any).astype(float),
    })

    g = x.groupby("ship_id", sort=False)
    out = pd.DataFrame({
        "ctx2_zone_min_boundary_km": g["ctx2_zone_min_boundary_km"].min(),
        "ctx2_nav7_in_zone_share": g["ctx2_nav7_in_zone_share"].mean(),
        "ctx2_nav7_without_any_licence_share": g["ctx2_nav7_without_any_licence_share"].mean(),
        "ctx2_moving_2_10_without_any_licence_share": g["ctx2_moving_2_10_without_any_licence_share"].mean(),
        "_ts_min": g["ts"].min(),
        "_lat_first": g["lat"].first(),
        "_lon_first": g["lon"].first(),
    })
    return out


def extract(split: str, raw_dir: Path | None = None, processed_dir: Path | None = None, output_path: Path | None = None, batch_size: int = 50000) -> pd.DataFrame:
    raw = Path(raw_dir or ROOT / "data/raw")
    processed = Path(processed_dir or ROOT / "data/processed")
    zones_df, zones, sectors, licences, ports, calls, history = _load_tables(raw)

    pf = pq.ParquetFile(processed / f"{split}_clean_pings.parquet")
    carry = None
    parts = []
    cols = ["ship_id", "ts", "lat", "lon", "sog", "nav_status"]
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    # The nearest-zone calculation broadcasts against all zone vertices. Arrow
    # batches bound that temporary matrix independently of Parquet row-group size.
    for i, batch in enumerate(pf.iter_batches(batch_size=batch_size, columns=cols)):
        p = batch.to_pandas()
        if carry is not None:
            p = pd.concat([carry, p], ignore_index=True)
        last_id = p["ship_id"].iloc[-1]
        carry = p[p["ship_id"] == last_id].copy()
        complete = p[p["ship_id"] != last_id]
        if len(complete):
            parts.append(_process_batch(complete, zones_df, zones, sectors, licences))
        print(f"side_context_v2 {split}: batch {i + 1}", flush=True)
    if carry is not None and len(carry):
        parts.append(_process_batch(carry, zones_df, zones, sectors, licences))

    f = pd.concat(parts)
    if not f.index.is_unique:
        raise ValueError("Expected ship-contiguous clean pings")

    # Static + temporal side-table enrichments indexed strictly before track start
    ts_min = f["_ts_min"]
    lat_first = f["_lat_first"]
    lon_first = f["_lon_first"]

    # 1. Registry history: flag-of-convenience transitions before track start
    h = history.join(ts_min.rename("track_start"), on="ship_id")
    h = h[h["event_ts"] <= h["track_start"]].copy()
    h_flag = h[h["field"] == "flag"].copy()
    h_flag["to_foc"] = h_flag["new_value"].isin(FOC_FLAGS).astype(float)
    f["ctx2_hist_flag_to_foc_count"] = h_flag.groupby("ship_id")["to_foc"].sum().reindex(f.index, fill_value=0.0)
    f["ctx2_hist_flag_recent_30d"] = (
        h_flag[h_flag["track_start"] - h_flag["event_ts"] <= 30 * 86400]
        .groupby("ship_id").size().reindex(f.index, fill_value=0.0)
    )

    # 2. Port calls: last port before track start distance & implied speed to track start
    c = calls.join(ts_min.rename("track_start"), on="ship_id")
    c = c[c["departure_ts"] <= c["track_start"]].sort_values("departure_ts")
    last_c = c.groupby("ship_id").last().reindex(f.index)
    dist_last = _haversine_km(lat_first.to_numpy(), lon_first.to_numpy(), last_c["lat"].to_numpy(), last_c["lon"].to_numpy())
    hours_since = (ts_min.to_numpy() - last_c["departure_ts"].to_numpy()) / 3600.0
    f["ctx2_pc_last_dist_start_km"] = dist_last
    f["ctx2_pc_last_implied_kt"] = np.where(hours_since > 0.1, dist_last / hours_since / 1.852, np.nan)
    f["ctx2_pc_last_is_fishing"] = (last_c["kind"] == "fishing").astype(float)
    f["ctx2_pc_last_is_offshore"] = (last_c["kind"] == "offshore_anchorage").astype(float)

    # 3. Static gear indicators from licences
    for gear in sorted(licences["gear"].unique()):
        has_g = licences.loc[licences["gear"] == gear, "ship_id"].unique()
        f[f"ctx2_has_{gear}_licence"] = f.index.isin(has_g).astype(float)
    f["ctx2_has_any_licence"] = f.index.isin(licences["ship_id"].unique()).astype(float)

    f = f.drop(columns=["_ts_min", "_lat_first", "_lon_first"]).astype("float32")
    dest = Path(output_path or processed / f"{split}_side_context_v2.parquet")
    f.to_parquet(dest)
    print(f"Saved {dest.name}: {f.shape}", flush=True)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["train", "test", "unlabelled"])
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    for split in args.splits:
        extract(split, raw_dir=args.raw, processed_dir=args.processed)


if __name__ == "__main__":
    main()
