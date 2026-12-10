"""Label-free encounter groups and blocked source validation folds."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from encounters import EARTH_KM, _xyz


def persistent_pairs(pings, *, distance_km=0.5, max_lag_seconds=300, min_span_seconds=900):
    """Return ship pairs with close, near-synchronous pings at separate times."""
    if distance_km <= 0 or not 0 < max_lag_seconds < min_span_seconds:
        raise ValueError("Require positive distance and a match span longer than the time tolerance")
    valid = pings.dropna(subset=["ship_id", "ts", "lat", "lon"])
    valid = valid[valid.lat.between(-90, 90) & valid.lon.between(-180, 180)]
    valid = valid.drop_duplicates(["ship_id", "ts"]).sort_values("ts", kind="stable")
    codes, ships = valid.ship_id.factorize(sort=True)
    times = valid.ts.to_numpy(dtype=np.int64)
    points = _xyz(valid.lat.to_numpy(), valid.lon.to_numpy())
    buckets = times // max_lag_seconds
    edges = np.r_[0, np.flatnonzero(np.diff(buckets)) + 1, len(times)]
    radius = 2 * EARTH_KM * np.sin(distance_km / (2 * EARTH_KM))
    match_bounds = {}
    persistent = set()
    for previous, start, end in zip(np.r_[0, edges[:-2]], edges[:-1], edges[1:]):
        # Search adjacent buckets too so near-synchronous pairs can straddle a boundary.
        if not start or buckets[start] - buckets[start - 1] > 1:
            previous = start
        near = cKDTree(points[previous:end]).query_pairs(radius, output_type="ndarray")
        left, right = (near + previous).T
        keep = (right >= start) & (times[right] - times[left] <= max_lag_seconds)
        keep &= codes[left] != codes[right]
        for a, b in zip(left[keep], right[keep]):
            pair = tuple(sorted((codes[a], codes[b])))
            if pair in persistent:
                continue
            time = times[b]
            first, last = match_bounds.get(pair, (time, time))
            first, last = min(first, time), max(last, time)
            if last - first >= min_span_seconds:
                persistent.add(pair)
                match_bounds.pop(pair, None)
            else:
                match_bounds[pair] = first, last
    return pd.DataFrame(
        [(ships[a], ships[b]) for a, b in sorted(persistent)],
        columns=["ship_a", "ship_b"],
    )


def encounter_groups(ship_ids, pairs):
    """Keep every connected component together, including transitive partners."""
    if not ship_ids.is_unique:
        raise ValueError("Source ship IDs must be unique")
    rows = ship_ids.get_indexer(pairs.ship_a)
    cols = ship_ids.get_indexer(pairs.ship_b)
    if np.any(rows < 0) or np.any(cols < 0):
        raise ValueError("Encounter graph contains unknown source ships")
    graph = coo_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(len(ship_ids), len(ship_ids))
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    return pd.Series(labels, index=ship_ids, name="encounter_group")


def blocked_roles(tracks, groups, *, split, quantile=0.78, buffer=0,
                  validate_lower=False, validation_end_quantile=None):
    """Use full track bounds and purge groups that overlap or cross the boundary."""
    if not 0 < quantile < 1 or not np.isfinite(buffer) or buffer < 0:
        raise ValueError("Expected a cutoff quantile in (0, 1) and a nonnegative buffer")
    if validation_end_quantile is not None and (
        validate_lower or not quantile < validation_end_quantile < 1
    ):
        raise ValueError("An upper validation cutoff must follow the lower cutoff")
    if split == "geographic":
        center, lower, upper = "lat_mean", "lat_min", "lat_max"
    elif split == "temporal":
        center, lower, upper = "ts_min", "ts_min", "ts_max"
    else:
        raise ValueError(f"Unknown blocked split {split}")
    if not tracks.index.equals(groups.index) or groups.isna().any():
        raise ValueError("Encounter groups must align with the source tracks")

    finite = np.isfinite(tracks[[center, lower, upper]]).all(axis=1)
    valid_bounds = finite & (tracks[lower] <= tracks[center]) & (tracks[center] <= tracks[upper])
    if not valid_bounds.any():
        raise ValueError(f"No valid track bounds for {split}")
    cutoff = float(tracks.loc[valid_bounds, center].quantile(quantile))
    entirely_train = valid_bounds & (tracks[upper] < cutoff - buffer)
    entirely_valid = valid_bounds & (tracks[lower] >= cutoff + buffer)
    if validate_lower:
        entirely_train, entirely_valid = entirely_valid, entirely_train
    if validation_end_quantile is not None:
        end = tracks.loc[valid_bounds, center].quantile(validation_end_quantile)
        entirely_valid &= tracks[upper] < end - buffer
    roles = pd.Series("purged", index=tracks.index, name=split)
    roles.loc[entirely_train.groupby(groups).transform("all")] = "train"
    roles.loc[entirely_valid.groupby(groups).transform("all")] = "validation"
    if not {"train", "validation"}.issubset(roles.unique()):
        raise ValueError(f"The {split} cutoff and buffer leave an empty train or validation fold")
    return roles, cutoff
