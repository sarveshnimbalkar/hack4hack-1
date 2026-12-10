"""Measure whether declared AIS destinations, status and dimensions agree with tracks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PING_COLUMNS = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "nav_status",
                "destination", "dim_bow", "dim_stern", "draught"]


def describe_batch(pings, ports, vessels):
    ship = pings.ship_id
    same_ship = ship.eq(ship.shift())
    lat = pings.lat.to_numpy(dtype=float)
    lon = pings.lon.to_numpy(dtype=float)
    scale = 111.195 * np.cos(np.radians(lat))
    dest_lat = pings.destination.map(ports.lat).to_numpy()
    dest_lon = pings.destination.map(ports.lon).to_numpy()
    dest_kind = pings.destination.map(ports.kind)
    dest_north = 111.195 * (dest_lat - lat)
    dest_east = scale * (dest_lon - lon)
    dest_distance = np.hypot(dest_north, dest_east)
    valid_destination = np.isfinite(dest_distance)
    to_port = np.arctan2(dest_east, dest_north)
    step_north = 111.195 * pings.lat.diff().to_numpy()
    step_east = scale * pings.lon.diff().to_numpy()
    step_km = np.hypot(step_north, step_east)
    dt_hours = pings.ts.diff().to_numpy() / 3600.0
    implied = np.divide(step_km, dt_hours * 1.852, out=np.full(len(pings), np.nan), where=dt_hours > 0)
    cog = np.radians(pings.cog.to_numpy())
    heading = np.radians(pings.heading.where(pings.heading.lt(360)).to_numpy())
    sog = pings.sog.to_numpy()
    state = pings.nav_status.to_numpy()
    plausible = same_ship.to_numpy() & (dt_hours <= 1.5) & (implied >= 1) & (implied <= 35)
    stable_destination = same_ship.to_numpy() & pings.destination.eq(pings.destination.shift()).to_numpy()
    towards_declared = np.cos(to_port - np.arctan2(step_east, step_north))
    progress = pd.Series(dest_distance).diff().to_numpy()

    dims = (pings.dim_bow + pings.dim_stern).to_numpy(dtype=float)
    registered = ship.map(vessels.length_m).to_numpy(dtype=float)
    length_ratio = np.divide(dims, registered, out=np.full(len(dims), np.nan), where=registered > 1)
    dim_changed = pings.dim_bow.diff().ne(0) | pings.dim_stern.diff().ne(0)
    draft_change = pings.draught.diff().abs().to_numpy()

    observations = pd.DataFrame({
        "ship_id": ship, "ts": pings.ts,
        "known_destination": valid_destination, "destination": pings.destination,
        "declared_commercial": dest_kind.eq("commercial"),
        "declared_fishing_port": dest_kind.eq("fishing"),
        "declared_anchorage": dest_kind.eq("offshore_anchorage"),
        "destination_switch": np.where(same_ship, ~stable_destination, np.nan),
        "destination_km": dest_distance,
        "course_to_destination": np.where(sog >= 2, np.cos(cog - to_port), np.nan),
        "going_towards_destination": np.where(plausible & valid_destination, towards_declared > 0.3, np.nan),
        "away_from_declared_destination": np.where(plausible & valid_destination, towards_declared < -0.3, np.nan),
        "progress_on_stable_destination": np.where(plausible & stable_destination, -progress / np.maximum(step_km, 0.01), np.nan),
        "course_vs_step": np.where(plausible, np.cos(cog - np.arctan2(step_east, step_north)), np.nan),
        "heading_vs_course_moving": np.where(sog >= 2, np.cos(cog - heading), np.nan),
        "status_anchor_with_speed": (state == 1) & (sog >= 2),
        "status_underway_still": (state == 0) & (sog <= 0.5),
        "status_fishing_fast": (state == 7) & (sog >= 7),
        "status_disabled_moving": (state == 2) & (sog >= 2),
        "length_ratio": length_ratio,
        "length_disagreement": np.abs(length_ratio - 1),
        "dim_change": np.where(same_ship, dim_changed, np.nan),
        "draft_change": np.where(same_ship, draft_change, np.nan),
    })
    group = observations.groupby("ship_id", sort=False)
    aggregates = {col: "mean" for col in observations if col not in ("ship_id", "ts", "destination")}
    features = group.agg(aggregates)
    features["destination_km_min"] = group.destination_km.min()
    features["destination_end_less_start_km"] = group.destination_km.last() - group.destination_km.first()
    features["declared_port_count"] = group.destination.nunique()
    features["draft_change_max"] = group.draft_change.max()
    features["start_time"] = group.ts.min()
    features["last_destination"] = group.destination.last()
    return features


def add_previous_port(features, calls, ports):
    starts = features.start_time.rename("start_time")
    prior = calls.join(starts, on="ship_id")
    prior = prior.loc[prior.departure_seconds.le(prior.start_time)].sort_values("departure_seconds")
    recent = prior.drop_duplicates("ship_id", keep="last").set_index("ship_id").port_id.reindex(features.index)
    last_kind = features.last_destination.map(ports.kind)
    known = recent.notna() & features.last_destination.notna()
    out = features.drop(columns=["start_time", "last_destination"])
    out["last_declared_equals_previous_port"] = features.last_destination.eq(recent).where(known).astype(float)
    out["last_declared_equals_previous_port_kind"] = last_kind.eq(recent.map(ports.kind)).where(known).astype(float)
    return out.add_prefix("ais_claim_").astype(np.float32)


def extract(pings, output, ports, vessels, calls):
    if output.exists():
        raise FileExistsError(output)
    parquet = pq.ParquetFile(pings)
    chunks, carry = [], None
    for i in range(parquet.num_row_groups):
        frame = parquet.read_row_group(i, columns=PING_COLUMNS, use_threads=False).to_pandas()
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        if frame.empty:
            continue
        if i < parquet.num_row_groups - 1:
            last = frame.ship_id.iloc[-1]
            carry = frame.loc[frame.ship_id.eq(last)]
            frame = frame.loc[frame.ship_id.ne(last)].reset_index(drop=True)
        if len(frame):
            chunks.append(describe_batch(frame, ports, vessels))
        print(f"{pings.name}: {i + 1}/{parquet.num_row_groups} row groups", flush=True)
    features = pd.concat(chunks)
    if not features.index.is_unique:
        raise ValueError("Expected complete ship-contiguous tracks")
    features = add_previous_port(features, calls, ports)
    with output.open("xb") as handle:
        features.to_parquet(handle)
    print(f"Wrote {output.name}: {features.shape}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "test", "thin65", "unlabelled"), required=True)
    args = parser.parse_args()
    raw, processed = ROOT / "data/raw", ROOT / "data/processed"
    ports = pd.read_csv(raw / "ports.csv", index_col="port_id")
    vessels = pd.read_csv(raw / "vessels.csv", index_col="ship_id")
    calls = pd.read_csv(raw / "port_calls.csv")
    times = pd.to_datetime(calls.departure, format="mixed", utc=True)
    calls["departure_seconds"] = times.astype("int64") / 1e9
    for split in args.splits:
        pings = processed / ("v2_stress65/source_thin65.parquet" if split == "thin65" else f"{split}_clean_pings.parquet")
        extract(pings, processed / f"{split}_ais_claims.parquet", ports, vessels, calls)
