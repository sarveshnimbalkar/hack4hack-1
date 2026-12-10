"""Small deterministic checks for sequence boundaries and row-group carry."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from temporal import describe, extract, _runs


def track(ship="a"):
    n = 12
    return pd.DataFrame({
        "ship_id": ship, "ts": np.arange(n) * 600 + 1700000000,
        "lat": 10., "lon": 70 + np.arange(n) * .001,
        "sog": [0., 0., 0., 6., 6., 6., 6., 0., 0., 0., 0., 0.],
        "cog": 90., "heading": 90., "draught": 3., "dim_bow": 20.,
        "dim_stern": 5., "current_speed": .5, "current_dir": 90.,
        "dist_shore_km": 100., "receiver": "S", "rssi": -100., "is_night": 0,
    })


class TemporalChecks(unittest.TestCase):
    def test_runs(self):
        self.assertEqual(_runs([True, True, False, True], [0, 10, 10, 10]), (2, 10, 2))

    def test_sequence_and_dedup(self):
        p = track()
        a = describe(p)
        b = describe(pd.concat([p.iloc[::-1], p.iloc[:3]]))
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["seq_slow1_longest_share"], 5 / 12)
        self.assertEqual(a["seq_dim_change_total_variation"], 0)
        self.assertAlmostEqual(a["seq_course_alignment_lag_1"], 1)

    def test_joint_jump(self):
        p = track()
        p.loc[6:, "dim_bow"] = 100
        p.loc[6:, "lon"] += 3
        a = describe(p)
        self.assertGreater(a["seq_maxmismatch_dim_jump"], 50)
        self.assertGreater(a["seq_dim_jump_position_mismatch_share"], 0)

    def test_parquet_carry(self):
        p = pd.concat([track("a"), track("b")])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tracks.parquet"
            pq.write_table(pa.Table.from_pandas(p), path, row_group_size=7)
            out = extract(path)
        self.assertEqual(out.index.tolist(), ["a", "b"])
        np.testing.assert_allclose(out.iloc[0], out.iloc[1], equal_nan=True)

    def test_checkpoint_resume(self):
        p = pd.concat([track("a"), track("b")])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tracks.parquet"
            pq.write_table(pa.Table.from_pandas(p), path, row_group_size=7)
            parts = Path(d) / "parts"
            first = extract(path, checkpoint_dir=parts)
            resumed = extract(path, checkpoint_dir=parts, resume=True)
            pd.testing.assert_frame_equal(first, resumed)


if __name__ == "__main__":
    unittest.main()
