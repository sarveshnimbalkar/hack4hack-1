"""Reciprocal track-discontinuity detector for AIS identity swaps.

Reads pre-deduplicated `*_clean_pings.parquet` within an allowed ship universe,
detects dimension/draught/kinematic discontinuity steps, and checks across ships
for simultaneous reversed `(dim_bow, dim_stern)` pairs or reciprocal trajectory
handoffs (Ship A's extrapolated pre-jump track matching Ship B's post-jump state).
"""
import os

for _var in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
COLS = ["ship_id", "ts", "lat", "lon", "sog", "cog", "draught", "dim_bow", "dim_stern"]


def _haversine_km(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    h = np.sin((b - a) / 2.0) ** 2 + np.cos(a) * np.cos(b) * np.sin(np.radians(lon2 - lon1) / 2.0) ** 2
    return 12742.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _extrapolate(lat, lon, sog_kt, cog_deg, dt_s):
    dist_km = sog_kt * (dt_s / 3600.0) * 1.852
    rad = np.radians(cog_deg)
    dlat = dist_km * np.cos(rad) / 111.195
    dlon = dist_km * np.sin(rad) / (111.195 * np.maximum(np.cos(np.radians(lat)), 0.1))
    return lat + dlat, lon + dlon


def detect_swaps(paths: list[Path], ship_filter: set[str] | None = None) -> pd.DataFrame:
    """Detect per-ship discontinuities and reciprocal cross-ship identity swaps."""
    q = pl.concat([pl.scan_parquet(p).select(COLS) for p in paths])
    if ship_filter is not None:
        q = q.filter(pl.col("ship_id").is_in(list(ship_filter)))
    df = q.collect(engine="streaming").to_pandas()
    df = df.sort_values(["ship_id", "ts"], kind="stable").reset_index(drop=True)

    ships = pd.Index(sorted(df["ship_id"].unique()), name="ship_id")
    out = pd.DataFrame(
        {
            "swap_event_count": np.zeros(len(ships), dtype=np.float32),
            "swap_dim_changed": np.zeros(len(ships), dtype=np.float32),
            "swap_reciprocal_dim_match": np.zeros(len(ships), dtype=np.float32),
            "swap_reciprocal_handoff_match": np.zeros(len(ships), dtype=np.float32),
            "swap_min_handoff_km": np.full(len(ships), 9999.0, dtype=np.float32),
        },
        index=ships,
    )

    same = df["ship_id"].to_numpy()[1:] == df["ship_id"].to_numpy()[:-1]
    t0 = df["ts"].to_numpy(dtype=np.float64)[:-1]
    t1 = df["ts"].to_numpy(dtype=np.float64)[1:]
    dt = t1 - t0
    lat0, lon0 = df["lat"].to_numpy()[:-1], df["lon"].to_numpy()[:-1]
    lat1, lon1 = df["lat"].to_numpy()[1:], df["lon"].to_numpy()[1:]
    sog0, sog1 = df["sog"].to_numpy()[:-1], df["sog"].to_numpy()[1:]
    cog0, cog1 = df["cog"].to_numpy()[:-1], df["cog"].to_numpy()[1:]
    bow0, bow1 = df["dim_bow"].to_numpy()[:-1], df["dim_bow"].to_numpy()[1:]
    st0, st1 = df["dim_stern"].to_numpy()[:-1], df["dim_stern"].to_numpy()[1:]
    drg0, drg1 = df["draught"].to_numpy()[:-1], df["draught"].to_numpy()[1:]

    step_km = _haversine_km(lat0, lon0, lat1, lon1)
    imp = np.where(dt > 0, step_km / dt * 3600.0 / 1.852, 0.0)
    sog_mid = 0.5 * (sog0 + sog1)

    dim_jump = same & ((bow0 != bow1) | (st0 != st1))
    kin_jump = same & (dt > 0) & (dt < 7200.0) & (np.abs(imp - sog_mid) > 25.0) & (step_km > 3.0)
    drg_jump = same & (np.abs(drg1 - drg0) > 0.4) & (np.abs(imp - sog_mid) > 10.0)
    is_event = dim_jump | kin_jump | drg_jump

    ev_idx = np.flatnonzero(is_event)
    if not len(ev_idx):
        return out

    ev_ships = df["ship_id"].to_numpy()[ev_idx]
    ev_counts = pd.Series(ev_ships).value_counts()
    out.loc[ev_counts.index, "swap_event_count"] = ev_counts.to_numpy(dtype=np.float32)

    dim_ships = df["ship_id"].to_numpy()[np.flatnonzero(dim_jump)]
    if len(dim_ships):
        out.loc[pd.Index(dim_ships).unique(), "swap_dim_changed"] = 1.0

    # Build event table and cross-match events whose jump windows overlap within +/- 3600s
    events = pd.DataFrame({
        "ship_id": ev_ships,
        "t0": t0[ev_idx], "t1": t1[ev_idx],
        "lat0": lat0[ev_idx], "lon0": lon0[ev_idx], "sog0": sog0[ev_idx], "cog0": cog0[ev_idx],
        "lat1": lat1[ev_idx], "lon1": lon1[ev_idx], "sog1": sog1[ev_idx], "cog1": cog1[ev_idx],
        "bow0": bow0[ev_idx], "bow1": bow1[ev_idx], "st0": st0[ev_idx], "st1": st1[ev_idx],
    }).sort_values("t0").reset_index(drop=True)

    n_ev = len(events)
    ev_t0 = events["t0"].to_numpy()
    ev_t1 = events["t1"].to_numpy()
    for i in range(n_ev):
        # Binary search window of candidate partners within +/- 3600s of t0
        hi = np.searchsorted(ev_t0, ev_t1[i] + 3600.0, side="right")
        for j in range(i + 1, hi):
            if events.loc[i, "ship_id"] == events.loc[j, "ship_id"]:
                continue
            if ev_t0[j] > ev_t1[i] + 3600.0 or ev_t0[i] > ev_t1[j] + 3600.0:
                continue
            # Check exact reversed dimensions
            rev_dim = (
                events.loc[i, "bow0"] == events.loc[j, "bow1"]
                and events.loc[i, "bow1"] == events.loc[j, "bow0"]
                and events.loc[i, "st0"] == events.loc[j, "st1"]
                and events.loc[i, "st1"] == events.loc[j, "st0"]
                and (events.loc[i, "bow0"] != events.loc[i, "bow1"] or events.loc[i, "st0"] != events.loc[i, "st1"])
            )
            # Reciprocal trajectory handoff distance
            p_lat_ij, p_lon_ij = _extrapolate(
                events.loc[i, "lat0"], events.loc[i, "lon0"],
                events.loc[i, "sog0"], events.loc[i, "cog0"],
                events.loc[j, "t1"] - events.loc[i, "t0"],
            )
            p_lat_ji, p_lon_ji = _extrapolate(
                events.loc[j, "lat0"], events.loc[j, "lon0"],
                events.loc[j, "sog0"], events.loc[j, "cog0"],
                events.loc[i, "t1"] - events.loc[j, "t0"],
            )
            d_ij = float(_haversine_km(p_lat_ij, p_lon_ij, events.loc[j, "lat1"], events.loc[j, "lon1"]))
            d_ji = float(_haversine_km(p_lat_ji, p_lon_ji, events.loc[i, "lat1"], events.loc[i, "lon1"]))
            handoff_km = max(d_ij, d_ji)

            for sid in (events.loc[i, "ship_id"], events.loc[j, "ship_id"]):
                if rev_dim:
                    out.loc[sid, "swap_reciprocal_dim_match"] = 1.0
                if handoff_km < out.loc[sid, "swap_min_handoff_km"]:
                    out.loc[sid, "swap_min_handoff_km"] = np.float32(handoff_km)
                if handoff_km <= 5.0:
                    out.loc[sid, "swap_reciprocal_handoff_match"] = 1.0

    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--split", choices=["train", "target", "all"], default="all")
    args = parser.parse_args()
    for split, names in [("train", ["train"]), ("target", ["test", "unlabelled"])]:
        if args.split not in ("all", split):
            continue
        paths = [args.processed / f"{n}_clean_pings.parquet" for n in names]
        feat = detect_swaps(paths)
        dest = args.processed / f"swaps_{split}.parquet"
        feat.to_parquet(dest)
        print(f"Saved {dest.name}: {feat.shape}, dim_chg={(feat.swap_dim_changed>0).sum()}, rec_dim={(feat.swap_reciprocal_dim_match>0).sum()}, rec_handoff={(feat.swap_reciprocal_handoff_match>0).sum()}", flush=True)


if __name__ == "__main__":
    main()
