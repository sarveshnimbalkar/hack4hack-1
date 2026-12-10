from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from motion_windows import describe, leg_features, sample_track


class MotionWindowTests(unittest.TestCase):
    @staticmethod
    def track():
        return pd.DataFrame({
            "ts": [0, 1800, 9000], "lat": [10.0, 10.0, 10.0],
            "lon": [70.0, 70.01, 70.02], "sog": [3.0, 5.0, 2.0],
            "cog": [359.0, 1.0, 90.0],
        })

    def test_resampling_respects_outages_and_wraps_course(self):
        position, speed, course = sample_track(self.track())
        self.assertEqual(speed[1], 4.0)
        self.assertAlmostEqual(course[1], 0.0, places=6)
        self.assertTrue(np.isnan(position[3:-1]).all())
        self.assertTrue(np.isnan(speed[3:-1]).all())
        self.assertEqual(speed[-1], 2.0)

    def test_antiparallel_legs_survive_a_short_cross_track_turn(self):
        path = np.asarray([1 + 0j] * 4 + [1j] * 2 + [-1 + 0j] * 4)
        features = leg_features(path, np.ones(len(path), dtype=bool))
        self.assertEqual(features["leg_count"], 2)
        self.assertEqual(features["leg_reverse_count"], 1)
        self.assertAlmostEqual(features["leg_reverse_lateral_ratio"], 0.5)

    def test_one_ping_has_the_same_feature_names_as_a_longer_track(self):
        self.assertEqual(set(describe(self.track().iloc[:1])), set(describe(self.track())))
