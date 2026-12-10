"""Label-free vessel context; centroid licence/zone checks are approximations.

All temporal lookups are limited to information dated before the track begins.
No label or submission files are read here.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def _unix(values):
    return pd.to_datetime(values, format="mixed").astype("int64") / 1e9


def _distance(lat, lon, lat2, lon2):
    lat, lat2 = np.radians(lat), np.radians(lat2)
    dlat, dlon = lat2 - lat, np.radians(lon2 - lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _inside(x, y, vx, vy):
    inside = np.zeros(len(x), dtype=bool)
    j = len(vx) - 1
    for i in range(len(vx)):
        cross = ((vy[i] > y) != (vy[j] > y)) & (
            x < (vx[j] - vx[i]) * (y - vy[i]) / (vy[j] - vy[i] + 1e-20) + vx[i]
        )
        inside ^= cross
        j = i
    return inside


def enrich(features: pd.DataFrame, raw: Path) -> pd.DataFrame:
    """Join side tables onto ship-indexed features with lat/lon_mean, ts_min/max."""
    raw = Path(raw)
    x = features.copy()
    x.index.name = "ship_id"
    vessels = pd.read_csv(raw / "vessels.csv").set_index("ship_id")
    v = vessels.reindex(x.index)
    for col in ["vessel_type", "flag", "length_m", "gross_tonnage", "year_built", "has_imo"]:
        x["registry_" + col] = v[col]
    x["registry_age"] = 2026 - v.year_built
    x["registry_tonnage_per_length3"] = v.gross_tonnage / v.length_m.clip(lower=1) ** 3
    owner = vessels.groupby("owner_id")
    x["owner_fleet_size"] = v.owner_id.map(owner.size())
    for col in ["length_m", "gross_tonnage", "has_imo"]:
        x["owner_" + col + "_mean"] = v.owner_id.map(owner[col].mean())
    x["owner_type_count"] = v.owner_id.map(owner.vessel_type.nunique())
    x["owner_flag_count"] = v.owner_id.map(owner.flag.nunique())

    hist = pd.read_csv(raw / "registry_history.csv")
    hist["event_ts"] = _unix(hist.date)
    hist = hist.join(x.ts_min.rename("track_start"), on="ship_id")
    hist = hist[hist.event_ts <= hist.track_start]
    for field in ["flag", "name"]:
        h = hist[hist.field == field].groupby("ship_id")
        x["history_" + field + "_count"] = h.size().reindex(x.index, fill_value=0)
        x["history_" + field + "_last_days"] = (x.ts_min - h.event_ts.max().reindex(x.index)) / 86400
        recent = hist[(hist.field == field) & (hist.track_start - hist.event_ts <= 365 * 86400)]
        x["history_" + field + "_year_count"] = recent.groupby("ship_id").size().reindex(x.index, fill_value=0)

    ports = pd.read_csv(raw / "ports.csv")
    calls = pd.read_csv(raw / "port_calls.csv").merge(ports[["port_id", "kind"]], on="port_id", how="left")
    calls["arrival_ts"], calls["departure_ts"] = _unix(calls.arrival), _unix(calls.departure)
    calls = calls.join(x.ts_min.rename("track_start"), on="ship_id")
    calls = calls[calls.departure_ts <= calls.track_start].copy()
    calls["duration_hours"] = (calls.departure_ts - calls.arrival_ts) / 3600
    g = calls.groupby("ship_id")
    x["port_call_count"] = g.size().reindex(x.index, fill_value=0)
    x["port_unique_count"] = g.port_id.nunique().reindex(x.index, fill_value=0)
    x["port_stay_hours_mean"] = g.duration_hours.mean().reindex(x.index)
    x["port_stay_hours_max"] = g.duration_hours.max().reindex(x.index)
    x["port_days_since_last"] = (x.ts_min - g.departure_ts.max().reindex(x.index)) / 86400
    for kind in ports.kind.unique():
        x["port_call_" + kind + "_count"] = calls[calls.kind == kind].groupby("ship_id").size().reindex(x.index, fill_value=0)

    lat, lon = x.lat_mean.to_numpy(), x.lon_mean.to_numpy()
    for kind in ["all"] + list(ports.kind.unique()):
        pp = ports if kind == "all" else ports[ports.kind == kind]
        distances = np.column_stack([_distance(lat, lon, p.lat, p.lon) for p in pp.itertuples()])
        x["centroid_port_" + kind + "_min_km"] = distances.min(axis=1)
    zones = pd.read_csv(raw / "protected_zones.csv")
    inside = np.zeros(len(x), dtype=bool)
    distances = []
    for _, z in zones.groupby("zone_id"):
        z = z.sort_values("vertex")
        inside |= _inside(lon, lat, z.lon.to_numpy(), z.lat.to_numpy())
        distances.append(_distance(lat, lon, z.lat.mean(), z.lon.mean()))
    x["centroid_zone_inside_approx"] = inside.astype("int8")
    x["centroid_zone_center_min_km"] = np.column_stack(distances).min(axis=1)

    sectors = pd.read_csv(raw / "sectors.csv")
    centroid_sector = np.full(len(x), "unknown", dtype=object)
    for s in sectors.itertuples():
        mask = (lat >= s.lat_min) & (lat < s.lat_max) & (lon >= s.lon_min) & (lon < s.lon_max)
        centroid_sector[mask] = s.sector_id
    licences = pd.read_csv(raw / "licences.csv")
    licences["valid_from_ts"], licences["valid_to_ts"] = _unix(licences.valid_from), _unix(licences.valid_to) + 86400
    licences = licences.join(x[["ts_min", "ts_max"]], on="ship_id")
    licences["centroid_sector"] = licences.ship_id.map(pd.Series(centroid_sector, index=x.index))
    licences["date_valid_start"] = (licences.valid_from_ts <= licences.ts_min) & (licences.valid_to_ts >= licences.ts_min)
    licences["date_valid_whole"] = (licences.valid_from_ts <= licences.ts_min) & (licences.valid_to_ts >= licences.ts_max)
    licences["sector_valid_approx"] = licences.sector_id == licences.centroid_sector
    x["licence_count"] = licences.groupby("ship_id").size().reindex(x.index, fill_value=0)
    for name, mask in {
        "date_valid_start": licences.date_valid_start,
        "date_valid_whole": licences.date_valid_whole,
        "centroid_sector_approx": licences.sector_valid_approx,
        "centroid_date_sector_approx": licences.date_valid_start & licences.sector_valid_approx,
    }.items():
        x["licence_" + name + "_count"] = licences[mask].groupby("ship_id").size().reindex(x.index, fill_value=0)
    for gear in sorted(licences.gear.unique()):
        subset = licences[licences.gear == gear]
        x["licence_" + gear + "_count"] = subset.groupby("ship_id").size().reindex(x.index, fill_value=0)
        valid = subset[subset.date_valid_start & subset.sector_valid_approx]
        x["licence_" + gear + "_centroid_valid_approx"] = valid.groupby("ship_id").size().reindex(x.index, fill_value=0)
    return x
