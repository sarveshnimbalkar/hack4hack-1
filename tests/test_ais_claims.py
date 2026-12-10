import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ais_claims import add_previous_port, describe_batch


class ClaimTests(unittest.TestCase):
    def test_progress_and_prior_port_use_only_the_right_ship_and_past_calls(self):
        ports = pd.DataFrame({"lat": [0, 0], "lon": [0.20, 0.30],
                              "kind": ["commercial", "fishing"]}, index=["P01", "P02"])
        vessels = pd.DataFrame({"length_m": [100, 100]}, index=["a", "b"])
        pings = pd.DataFrame({
            "ship_id": ["a", "a", "b", "b"], "ts": [1000, 2800, 1000, 2800],
            "lat": [0] * 4, "lon": [0, 0.05, 0.20, 0.15],
            "destination": ["P01", "P01", "P02", "P02"], "sog": [6] * 4, "cog": [90, 90, 270, 270],
            "heading": [90, 90, 270, 270], "nav_status": [0] * 4,
            "dim_bow": [60] * 4, "dim_stern": [40] * 4, "draught": [5] * 4,
        })
        calls = pd.DataFrame({
            "ship_id": ["a", "a", "b"], "departure_seconds": [900, 1500, 1000],
            "port_id": ["P01", "P02", "P01"],
        })
        result = add_previous_port(describe_batch(pings, ports, vessels), calls, ports)
        self.assertEqual(result.loc["a", "ais_claim_going_towards_destination"], 1)
        self.assertEqual(result.loc["b", "ais_claim_away_from_declared_destination"], 1)
        self.assertEqual(result.loc["a", "ais_claim_last_declared_equals_previous_port"], 1)
        self.assertEqual(result.loc["b", "ais_claim_last_declared_equals_previous_port"], 0)
