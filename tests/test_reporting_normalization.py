"""Conditional cadence calibration, cross-cohort scale and stream-boundary tests."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reporting_normalization import (MODEL_COLUMNS, describe_batch, fit_calibrator,
                                     interval_frame, iter_complete_batches, sample_calibration)


def cohort(scale=1):
    rows = []
    for ship in range(24):
        terrestrial = ship < 12
        gap = 600 if terrestrial else 1800
        gaps = np.full(39, gap)
        if ship == 0:
            gaps[-1] = gap * 12
        times = np.r_[0, np.cumsum(gaps)] * scale
        for timestamp in times:
            rows.append(dict(ship_id=f"S{ship:02}", ts=int(timestamp),
                             receiver="T" if terrestrial else "S", ais_class="A" if terrestrial else "B",
                             rssi=-65. if terrestrial else -100., dist_shore_km=10. if terrestrial else 200.,
                             wind_speed=8., wave_height=2., current_speed=1., sog=10., is_night=0, cog=90.))
    return pd.DataFrame(rows)


class ReportingNormalizationTests(unittest.TestCase):
    def test_receiver_conditioning_and_extreme_gap_preserved(self):
        data = cohort()
        intervals = interval_frame(data)
        typical = intervals.groupby("ship_id").dt.transform("median")
        sample = intervals.loc[intervals.dt.le(typical * 10)]
        model = fit_calibrator(sample, trees=60, min_child_samples=20)
        median, upper = model.predict(intervals)
        t = intervals.receiver_T.eq(1) & intervals.dt.eq(600)
        s = intervals.receiver_S.eq(1)
        self.assertLess(np.abs(np.median(np.exp(median[t])) / 600 - 1), .1)
        self.assertLess(np.abs(np.median(np.exp(median[s])) / 1800 - 1), .1)
        self.assertTrue(np.all(upper > median))
        features = describe_batch(data, model)
        self.assertGreater(features.loc["S00", "rnorm_surprise_max"], 10)
        self.assertLess(features.loc["S01", "rnorm_above_q90_share"], .1)
        self.assertGreater(features.loc["S00", "rnorm_excess_elapsed_share"], .1)
        self.assertNotIn("ship_id", MODEL_COLUMNS)
        self.assertNotIn("ts", MODEL_COLUMNS)

    def test_separate_cohort_calibration_absorbs_uniform_clock_change(self):
        features = []
        for scale in [1, 2]:
            data = cohort(scale)
            sample = interval_frame(data)
            typical = sample.groupby("ship_id").dt.transform("median")
            sample = sample.loc[sample.dt.le(typical * 10)]
            model = fit_calibrator(sample, trees=60, min_child_samples=20)
            features.append(describe_batch(data, model))
        np.testing.assert_allclose(features[0], features[1], rtol=1e-4, atol=1e-4, equal_nan=True)

    def test_arrow_boundary_and_duplicates_do_not_change_intervals(self):
        data = cohort().iloc[:80].copy()
        duplicated = pd.concat([data.iloc[:7], data.iloc[[6]], data.iloc[7:]], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pings.parquet"
            duplicated.to_parquet(path, index=False, row_group_size=9)
            batches = list(iter_complete_batches([path], batch_size=11))
            combined = pd.concat(batches).reset_index(drop=True)
            self.assertEqual(len(combined), len(data))
            self.assertEqual(interval_frame(combined).dt.tolist(), interval_frame(data).dt.tolist())
            sample, metadata = sample_calibration([path], sample_size=12, batch_size=11, per_ship_cap=8)
            self.assertLessEqual(len(sample), 12)
            self.assertEqual(metadata["intervals_observed"], 78)
            self.assertTrue(np.isfinite(sample.log_dt).all())


if __name__ == "__main__":
    unittest.main()
