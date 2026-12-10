from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from validation_groups import blocked_roles, encounter_groups, persistent_pairs


class GroupedValidationTests(unittest.TestCase):
    def test_pair_checks_actual_lag_across_bucket_boundary_and_requires_recurrence(self):
        pings = pd.DataFrame(
            [
                ("a", 299, 10, 75), ("b", 301, 10, 75.003),
                ("a", 1199, 10, 75), ("b", 1201, 10, 75.003),
                ("one_observation", 302, 10, 75),
                ("asynchronous", 612, 10, 75), ("asynchronous", 1512, 10, 75),
                ("spatially_distant", 301, 10, 75.02), ("spatially_distant", 1201, 10, 75.02),
            ],
            columns=["ship_id", "ts", "lat", "lon"],
        )
        pairs = persistent_pairs(pings.sample(frac=1, random_state=42))
        self.assertEqual(list(pairs.itertuples(index=False, name=None)), [("a", "b")])

    def test_temporal_purges_ongoing_track_and_transitive_partners(self):
        tracks = pd.DataFrame(
            {"ts_min": [0, 3, 5, 90, 95, 100], "ts_max": [1, 99, 6, 91, 100, 102]},
            index=list("abcdef"),
        )
        pairs = pd.DataFrame({"ship_a": ["b", "c"], "ship_b": ["c", "e"]})
        groups = encounter_groups(tracks.index, pairs)
        roles, cutoff = blocked_roles(tracks, groups, split="temporal", quantile=0.5, buffer=2)
        self.assertEqual(cutoff, 47.5)
        self.assertEqual(roles.to_dict(), dict(zip("abcdef", [
            "train", "purged", "purged", "validation", "purged", "validation",
        ])))
        self.assertEqual(groups.loc["b"], groups.loc["e"])
        self.assertNotEqual(groups.loc["a"], groups.loc["f"])

    def test_geographic_uses_full_extent_and_applies_buffer_to_both_sides(self):
        tracks = pd.DataFrame(
            {
                "lat_mean": [1, 2, 3, 5, 6, 7],
                "lat_min": [0, 1, 2, 4.2, 3.9, 7],
                "lat_max": [2, 4.1, 3.7, 6, 7, 8],
            },
            index=list("abcdef"),
        )
        pairs = pd.DataFrame(columns=["ship_a", "ship_b"])
        roles, cutoff = blocked_roles(
            tracks, encounter_groups(tracks.index, pairs), split="geographic", quantile=0.5, buffer=0.25,
        )
        self.assertEqual(cutoff, 4)
        self.assertEqual(roles.to_dict(), dict(zip("abcdef", [
            "train", "purged", "train", "purged", "purged", "validation",
        ])))

    def test_unknown_paired_ship_fails_instead_of_becoming_a_singleton(self):
        pairs = pd.DataFrame({"ship_a": ["a"], "ship_b": ["missing"]})
        with self.assertRaisesRegex(ValueError, "unknown source ships"):
            encounter_groups(pd.Index(["a"]), pairs)

    def test_reversed_geographic_block_keeps_southern_ships_for_validation(self):
        tracks = pd.DataFrame(
            {"lat_mean": [0, 1, 2, 3], "lat_min": [0, 1, 2, 3], "lat_max": [0, 1, 2, 3]},
            index=list("abcd"),
        )
        groups = pd.Series(range(len(tracks)), index=tracks.index)
        roles, _ = blocked_roles(tracks, groups, split="geographic", quantile=0.5, validate_lower=True)
        self.assertEqual(roles.to_list(), ["validation", "validation", "train", "train"])

    def test_earlier_time_window_excludes_tracks_crossing_its_end(self):
        tracks = pd.DataFrame(
            {"ts_min": [0, 10, 20, 30, 40, 50], "ts_max": [1, 11, 21, 42, 41, 51]},
            index=list("abcdef"),
        )
        groups = pd.Series(range(len(tracks)), index=tracks.index)
        roles, cutoff = blocked_roles(
            tracks, groups, split="temporal", quantile=0.3, buffer=1, validation_end_quantile=0.8,
        )
        self.assertEqual(cutoff, 15)
        self.assertEqual(roles.to_list(), ["train", "train", "validation", "purged", "purged", "purged"])


if __name__ == "__main__":
    unittest.main()
