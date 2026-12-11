"""Make v024 predictions self-describing and join them by ship, class and fold."""
from pathlib import Path
import os
import tempfile
import numpy as np
import pandas as pd

ARRAYS = ("oof_clean", "oof_thin", "probs_north", "probs_late", "test_probs", "un_probs")


def manifest(tr, thin, test, unlabelled, folds, north, late, classes):
    def ids(df):
        index = pd.Index(df.ship_id)
        if index.has_duplicates or index.hasnans:
            raise ValueError("Missing or repeated ship ID")
        return index.to_numpy(dtype=str)
    source = ids(tr)
    if not np.array_equal(source, ids(thin)):
        raise ValueError("Clean and thin ship orders differ")
    fold_id = np.full(len(source), -1, dtype=int)
    groups = tr.group_id.to_numpy()
    if pd.isna(groups).any():
        raise ValueError("Missing group")
    for number, (fit, val) in enumerate(folds):
        if (fold_id[val] >= 0).any() or np.intersect1d(groups[fit], groups[val]).size:
            raise ValueError("Overlapping fold or group leakage")
        fold_id[val] = number
    if (fold_id < 0).any():
        raise ValueError("Incomplete OOF coverage")
    for fit, val in (north, late):
        if np.intersect1d(groups[fit], groups[val]).size:
            raise ValueError("Outer group leakage")
    return dict(ids_oof_clean=source, ids_oof_thin=source, ids_probs_north=source[north[1]],
                ids_probs_late=source[late[1]], ids_test_probs=ids(test), ids_un_probs=ids(unlabelled),
                classes=np.asarray(classes, dtype=str), fold_id=fold_id)


def order(actual, expected):
    index = pd.Index(actual)
    if index.has_duplicates or len(index) != len(expected) or pd.Index(expected).has_duplicates:
        raise ValueError("Duplicated or mismatched cohort")
    positions = index.get_indexer(expected)
    if np.any(positions < 0):
        raise ValueError("Different ships or classes")
    return positions


def aligned(archive, expected):
    cols = order(archive["classes"], expected["classes"])
    result = {}
    for name in ARRAYS:
        key = "ids_" + name
        rows = order(archive[key], expected[key])
        p = archive[name]
        if p.shape != (len(rows), len(cols)) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise ValueError(f"Invalid probabilities in {name}")
        result[name] = p[rows][:, cols]
        if name == "oof_clean" and not np.array_equal(archive["fold_id"][rows], expected["fold_id"]):
            raise ValueError("OOF fold assignments differ")
    return result


def save(path, meta, **arrays):
    aligned({**meta, **arrays}, meta)
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, suffix=".npz", delete=False) as file:
        tmp = file.name
    try:
        np.savez_compressed(tmp, **meta, **arrays)
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
