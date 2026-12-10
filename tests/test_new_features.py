"""Regression tests for cached pings, silence/physics, synchronized encounters, swaps, and domain adaptation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from domain_adapt import compute_domain_features
from encounters_sync import build_sync_grid, compute_encounter_features
from ping_cache import build_clean_pings
from silence_physics import _describe_ship
from swaps import detect_swaps


class NewFeatureTests(unittest.TestCase):
    def test_ping_cache_deduplicates_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.parquet"
            out = Path(tmp) / "clean.parquet"
            df = pd.DataFrame({
                "ship_id": ["S1", "S1", "S1", "S2", "S2"],
                "ts": [200, 100, 100, 300, 150],
                "lat": [10.0, 10.1, 99.0, 12.0, 12.1],
            })
            df.to_parquet(p, index=False)
            build_clean_pings("train", pings_path=p, output_path=out)
            res = pd.read_parquet(out)
            self.assertEqual(len(res), 4)
            s1 = res[res.ship_id == "S1"]
            self.assertEqual(s1.ts.tolist(), [100, 200])
            self.assertAlmostEqual(s1.lat.iloc[0], 10.1)

    def test_silence_burst_and_net_drift(self):
        # 10 pings every 600s, plus one 6h (21600s) burst outage near shore
        ts = np.array([0, 600, 1200, 1800, 2400, 24000, 24600, 25200, 25800, 26400], dtype=float)
        lat = 12.0 + 0.0001 * ts / 3600.0 * 1.852 * 1.0 / 111.195 * 3600.0 / 1.0
        # Move northward at ~1.0 kt (~1.852 km/h) with current_dir=0, current_speed=1.0
        lat = 12.0 + (ts / 3600.0) * (1.852 / 111.195)
        df = pd.DataFrame({
            "ship_id": "S1", "ts": ts, "lat": lat, "lon": np.full_like(ts, 72.0),
            "sog": np.full_like(ts, 1.0), "cog": np.zeros_like(ts), "heading": np.full_like(ts, 45.0),
            "rot": np.zeros_like(ts), "nav_status": np.full(len(ts), 2), "draught": np.full_like(ts, 5.0),
            "dim_bow": np.full_like(ts, 20.0), "dim_stern": np.full_like(ts, 10.0),
            "receiver": ["T"] * len(ts), "current_speed": np.full_like(ts, 1.0),
            "current_dir": np.zeros_like(ts), "depth_m": np.full_like(ts, 50.0),
            "dist_shore_km": np.full_like(ts, 20.0), "is_night": np.zeros_like(ts),
        })
        feat = _describe_ship(df)
        self.assertAlmostEqual(feat["sil_max_gap_hours"], 6.0, places=3)
        self.assertAlmostEqual(feat["sil_near_shore_max_gap_hours"], 6.0, places=3)
        self.assertAlmostEqual(feat["sil_burst_ratio"], 21600.0 / 601.0, places=2)
        self.assertLess(feat["drift_net_bearing_current_err"], 2.0)
        self.assertAlmostEqual(feat["drift_net_vs_current_speed_diff"], 0.0, places=1)

    def test_sync_encounters_catches_staggered_timestamps_and_partner_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "clean.parquet"
            v = Path(tmp) / "vessels.csv"
            # Ship A pings at 0, 1800, 3600; Ship B (reefer) pings at 900, 2700, 4500 at nearly same spot
            df = pd.DataFrame({
                "ship_id": ["A", "A", "A", "B", "B", "B"],
                "ts": [0, 1800, 3600, 900, 2700, 4500],
                "lat": [12.0, 12.0, 12.0, 12.002, 12.002, 12.002],
                "lon": [72.0, 72.0, 72.0, 72.0, 72.0, 72.0],
                "sog": [0.5] * 6, "cog": [90.0] * 6,
                "nav_status": [0] * 6, "draught": [5.0, 5.0, 5.0, 6.0, 6.0, 6.5],
            })
            df.to_parquet(p, index=False)
            pd.DataFrame({
                "ship_id": ["A", "B"], "vessel_type": ["fishing", "reefer"], "length_m": [30.0, 120.0]
            }).to_csv(v, index=False)
            grid, meta = build_sync_grid([p])
            enc = compute_encounter_features(grid, meta, v)
            self.assertEqual(enc.loc["A", "senc_has_reefer_1km"], 1.0)
            self.assertEqual(enc.loc["A", "senc_partner_draught_changed_1km"], 1.0)
            self.assertGreaterEqual(enc.loc["A", "senc_pair_count_1km"], 1.0)

    def test_reciprocal_identity_swap_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "clean.parquet"
            # Ship A moves North from (10.0, 70.0) at 12 kt; Ship B moves East from (15.0, 75.0) at 12 kt; swap at t=1200
            dlat = 12.0 * (600.0 / 3600.0) * 1.852 / 111.195
            dlon = 12.0 * (600.0 / 3600.0) * 1.852 / (111.195 * np.cos(np.radians(15.0)))
            df = pd.DataFrame({
                "ship_id": ["A", "A", "A", "A", "B", "B", "B", "B"],
                "ts": [0, 600, 1200, 1800, 0, 600, 1200, 1800],
                "lat": [10.0, 10.0 + dlat, 15.0, 15.0, 15.0, 15.0, 10.0 + 2 * dlat, 10.0 + 3 * dlat],
                "lon": [70.0, 70.0, 75.0 + 2 * dlon, 75.0 + 3 * dlon, 75.0, 75.0 + dlon, 70.0, 70.0],
                "sog": [12.0] * 8, "cog": [0.0, 0.0, 90.0, 90.0, 90.0, 90.0, 0.0, 0.0],
                "draught": [8.0, 8.0, 11.0, 11.0, 11.0, 11.0, 8.0, 8.0],
                "dim_bow": [100.0, 100.0, 180.0, 180.0, 180.0, 180.0, 100.0, 100.0],
                "dim_stern": [20.0, 20.0, 40.0, 40.0, 40.0, 40.0, 20.0, 20.0],
            })
            df.to_parquet(p, index=False)
            sw = detect_swaps([p])
            self.assertEqual(sw.loc["A", "swap_reciprocal_dim_match"], 1.0)
            self.assertEqual(sw.loc["B", "swap_reciprocal_dim_match"], 1.0)
            self.assertEqual(sw.loc["A", "swap_reciprocal_handoff_match"], 1.0)

    def test_domain_adapt_is_invariant_to_uniform_group_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            n = 40
            ids = [f"S{i}" for i in range(n)]
            pd.DataFrame({"ship_id": ids, "vessel_type": ["cargo"] * n, "length_m": np.linspace(150, 250, n)}).to_csv(raw / "vessels.csv", index=False)
            pd.DataFrame(columns=["ship_id", "gear"]).to_csv(raw / "licences.csv", index=False)
            sog = np.linspace(11.0, 15.0, n)
            f1 = pd.DataFrame({"sog_q50": sog, "sog_q10": sog * 0.9, "sog_q90": sog * 1.1, "sog_mean": sog, "implied_speed_q50": sog}, index=ids)
            f2 = f1.copy()
            for c in f2.columns:
                f2[c] *= 0.80
            d1, _ = compute_domain_features(f1, raw)
            d2, _ = compute_domain_features(f2, raw)
            np.testing.assert_allclose(d1["dom_sog_q50_grp_ratio"], d2["dom_sog_q50_grp_ratio"], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
