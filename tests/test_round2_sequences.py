import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from round2_sequences import CHANNELS, TICKS, ship_tensor


class SequenceTests(unittest.TestCase):
    def test_long_outage_preserves_explicit_mask_and_finite_tensor(self):
        track = pd.DataFrame({
            "ts": [0, 900, 9000], "lat": [10, 10, 10], "lon": [70, 70.01, 70.08],
            "sog": [4, 4, 5], "cog": [359, 1, 90], "heading": [0, 0, 511],
            "rot": [0, -128, 0], "nav_status": [0, 0, 7], "draught": [2, 2, 2],
            "dist_shore_km": [20, 20, 20], "current_speed": [0.2, 0.2, 0.2],
            "current_dir": [10, 10, 10], "receiver": ["T", "T", "S"],
        })
        result = ship_tensor(track)
        self.assertEqual(result.shape, (len(CHANNELS), TICKS))
        self.assertTrue(np.isfinite(result).all())
        middle = TICKS // 2
        self.assertEqual(result[CHANNELS.index("supported"), middle], 0)
        self.assertGreater(result[CHANNELS.index("interval"), middle], 0)
        self.assertEqual(result[CHANNELS.index("nav_0"), middle], 0)
        self.assertEqual(result[CHANNELS.index("nav_7"), -1], 1)

    def test_duplicate_times_are_rejected(self):
        with self.assertRaises(ValueError):
            ship_tensor(pd.DataFrame({"ts": [1, 1]}))
