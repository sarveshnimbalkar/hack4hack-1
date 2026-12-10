"""Label-free unsupervised domain normalization across Arabian Sea and Bay of Bengal.

Bay of Bengal ships exhibit ~15-21% lower cruising speeds across cargo, tanker,
research, and trawl vessels while longline/purse-seine speeds remain unchanged.
This module aligns speed distributions within each domain (source vs target
test+unlabelled) using only vessel registry type, licence gear, and moving speed
quantiles (no labels used).
"""
from pathlib import Path

import numpy as np
import pandas as pd


def _gear_map(raw_dir: Path) -> pd.Series:
    lic = pd.read_csv(raw_dir / "licences.csv")
    return lic.groupby("ship_id")["gear"].agg(lambda s: ",".join(sorted(set(s))))


def compute_domain_features(
    features: pd.DataFrame,
    raw_dir: Path,
    ref_stats: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Normalize speed and vessel size relative to within-domain peer groups."""
    vessels = pd.read_csv(raw_dir / "vessels.csv").set_index("ship_id").reindex(features.index)
    gear = _gear_map(raw_dir).reindex(features.index, fill_value="none")
    vtype = vessels["vessel_type"].fillna("unknown")
    group_key = vtype + "|" + gear

    sog50 = features["sog_q50"].to_numpy(dtype=np.float64)
    moving = sog50 >= 2.0

    if ref_stats is None:
        global_mov_med = float(np.nanmedian(sog50[moving])) if np.any(moving) else 5.0
        vt_meds = {}
        for vt in vtype.unique():
            m = moving & (vtype == vt).to_numpy()
            if np.sum(m) >= 30:
                vt_meds[vt] = float(np.nanmedian(sog50[m]))
        grp_meds, grp_iqrs = {}, {}
        for gk in group_key.unique():
            m = moving & (group_key == gk).to_numpy()
            if np.sum(m) >= 30:
                q25, q50, q75 = np.nanpercentile(sog50[m], [25, 50, 75])
                grp_meds[gk] = float(q50)
                grp_iqrs[gk] = float(max(q75 - q25, 0.2))
        ref_stats = {
            "global_mov_med": global_mov_med,
            "vt_meds": vt_meds,
            "grp_meds": grp_meds,
            "grp_iqrs": grp_iqrs,
            "mov_sorted": np.sort(sog50[moving & np.isfinite(sog50)]),
            "all_sorted": np.sort(sog50[np.isfinite(sog50)]),
            "len_sorted": np.sort(vessels["length_m"].dropna().to_numpy(dtype=np.float64)),
        }

    meds = np.empty(len(features), dtype=np.float64)
    iqrs = np.empty(len(features), dtype=np.float64)
    for i, (gk, vt) in enumerate(zip(group_key.to_numpy(), vtype.to_numpy())):
        if gk in ref_stats["grp_meds"]:
            meds[i] = ref_stats["grp_meds"][gk]
            iqrs[i] = ref_stats["grp_iqrs"][gk]
        elif vt in ref_stats["vt_meds"]:
            meds[i] = ref_stats["vt_meds"][vt]
            iqrs[i] = 1.0
        else:
            meds[i] = ref_stats["global_mov_med"]
            iqrs[i] = 1.0

    meds = np.maximum(meds, 0.5)
    g_med = max(ref_stats["global_mov_med"], 0.5)

    out = pd.DataFrame(index=features.index)
    out["dom_sog_q50_grp_ratio"] = sog50 / meds
    out["dom_sog_q10_grp_ratio"] = features["sog_q10"].to_numpy(dtype=np.float64) / meds
    out["dom_sog_q90_grp_ratio"] = features["sog_q90"].to_numpy(dtype=np.float64) / meds
    out["dom_sog_mean_grp_ratio"] = features["sog_mean"].to_numpy(dtype=np.float64) / meds
    out["dom_sog_grp_z"] = (sog50 - meds) / (iqrs + 0.1)
    out["dom_sog_q50_global_ratio"] = sog50 / g_med
    out["dom_imp_q50_grp_ratio"] = features["implied_speed_q50"].to_numpy(dtype=np.float64) / meds

    all_s = ref_stats["all_sorted"]
    mov_s = ref_stats["mov_sorted"]
    len_s = ref_stats["len_sorted"]
    out["dom_sog_all_pct"] = np.searchsorted(all_s, sog50, side="right") / max(len(all_s), 1)
    out["dom_sog_mov_pct"] = np.where(
        moving, np.searchsorted(mov_s, sog50, side="right") / max(len(mov_s), 1), -0.1
    )
    out["dom_length_pct"] = np.searchsorted(len_s, vessels["length_m"].to_numpy(dtype=np.float64), side="right") / max(len(len_s), 1)

    return out.astype("float32"), ref_stats
