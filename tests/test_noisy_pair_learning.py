"""Ambiguous-label masks, rare-class bounds and canonical inference checks."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from noisy_pair_learning import EVENTS, bounded_class_weights, classify_edges, fit_pair_model


class NoisyPairLearningTests(unittest.TestCase):
    def test_one_positive_and_conflicts_never_become_positive(self):
        edges = pd.DataFrame({"ship_a": list("ACEGI"), "ship_b": list("BDFHJ")})
        labels = pd.Series({"A": "fuel_transfer", "B": "fuel_transfer",
                            "C": "fuel_transfer", "D": "cargo_transit",
                            "E": "catch_transshipment", "F": "rescue_assist",
                            "G": "trawling", "H": "cargo_transit", "I": "rescue_assist"})
        supervision = classify_edges(edges, labels)
        np.testing.assert_array_equal(supervision.target, [2, -1, -1, 0, -1])
        np.testing.assert_array_equal(supervision.ambiguous, [False, True, True, False, True])
        self.assertEqual(supervision.status[2], "ambiguous_conflicting_events")
        self.assertEqual(supervision.status[4], "missing_label")

    def test_missing_rare_classes_preserve_canonical_probability_columns(self):
        n = 120
        edges = pd.DataFrame({"ship_a": [f"A{i}" for i in range(n)],
                              "ship_b": [f"B{i}" for i in range(n)],
                              "distance": np.r_[np.full(100, 10.), np.full(20, .1)],
                              "duration": np.r_[np.ones(100), np.full(20, 12.)]})
        labels = pd.Series({ship: ("cargo_transit" if i < 100 else "fuel_transfer")
                            for i, row in edges.iterrows() for ship in row[["ship_a", "ship_b"]]})
        model = fit_pair_model(edges, labels, params={"n_estimators": 60})
        probability = model.predict_proba(edges)
        self.assertEqual(probability.shape, (n, 4))
        np.testing.assert_array_equal(model.classes_, np.arange(len(EVENTS)))
        np.testing.assert_allclose(probability.sum(1), 1)
        self.assertTrue((probability[:, [1, 3]] > 0).all())
        self.assertTrue((probability[:, [1, 3]] <= .02).all())
        self.assertGreater(probability[-1, 2], probability[-1, 0])
        np.testing.assert_allclose(probability, model.predict_proba(edges[["duration", "distance"]]))
        self.assertEqual(model.predict_proba(edges.iloc[:0]).shape, (0, 4))

    def test_weight_bounds_ambiguity_omission_and_label_provenance(self):
        edges = pd.DataFrame({"ship_a": [f"A{i}" for i in range(104)],
                              "ship_b": [f"B{i}" for i in range(104)], "distance": np.arange(104)})
        labels = {ship: "cargo_transit" for row in edges[["ship_a", "ship_b"]].to_numpy() for ship in row}
        labels.update({"A100": "rescue_assist", "B100": "rescue_assist",
                       "A101": "fuel_transfer", "A102": "catch_transshipment"})
        del labels["B103"]
        weighted = fit_pair_model(edges, labels, params={"n_estimators": 3})
        self.assertLessEqual(max(weighted.metadata_["class_weights"]), 6.)
        self.assertEqual(weighted.sample_weight_[103], 0.)
        self.assertGreater(weighted.sample_weight_[101], 0.)
        self.assertLess(weighted.sample_weight_[101], weighted.sample_weight_[0])
        self.assertEqual(weighted.supervision_.target[101], -1)
        omitted = fit_pair_model(edges, labels, ambiguous_weight=0, params={"n_estimators": 3})
        np.testing.assert_array_equal(omitted.sample_weight_[101:], [0., 0., 0.])
        augmented_labels = dict(labels, NOT_USED="rescue_assist")
        same = fit_pair_model(edges, augmented_labels, params={"n_estimators": 3})
        self.assertEqual(weighted.metadata_["used_source_labels_sha256"], same.metadata_["used_source_labels_sha256"])

    def test_all_ambiguous_or_empty_uses_safe_none_prior(self):
        edges = pd.DataFrame({"ship_a": ["A"], "ship_b": ["B"], "distance": [.1]})
        model = fit_pair_model(edges, {"A": "rescue_assist", "B": "cargo_transit"}, ambiguous_weight=0)
        self.assertTrue(model.metadata_["prior_only"])
        self.assertEqual(model.metadata_["fitted_rows"], 0)
        probability = model.predict_proba(edges)
        self.assertGreaterEqual(probability[0, 0], .9)
        self.assertTrue((probability >= 0).all())
        np.testing.assert_allclose(probability.sum(1), 1.)
        empty = fit_pair_model(edges.iloc[:0], {})
        self.assertEqual(empty.predict_proba(edges.iloc[:0]).shape, (0, 4))

    def test_unbounded_or_double_class_weighting_is_rejected(self):
        with self.assertRaises(ValueError):
            bounded_class_weights(np.array([0, 0, 1]), upper=np.inf)
        edges = pd.DataFrame({"ship_a": ["A"], "ship_b": ["B"], "distance": [.1]})
        with self.assertRaises(ValueError):
            fit_pair_model(edges, {"A": "cargo_transit", "B": "cargo_transit"},
                           params={"class_weight": "balanced"})


if __name__ == "__main__":
    unittest.main()
