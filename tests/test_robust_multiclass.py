"""Independent gradient, numerical stability and real LightGBM API tests."""
from pathlib import Path
import sys
import unittest

import lightgbm as lgb
import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from robust_multiclass import (SymmetricNoiseObjective, empirical_noise_ceiling,
                                predict_noise_probabilities, prior_correction, softmax_logits)


class RobustMulticlassTests(unittest.TestCase):
    def test_exact_gradient_matches_finite_differences_with_weights(self):
        rng = np.random.default_rng(7)
        logits = rng.normal(size=(6, 4))
        labels = np.array([0, 1, 3, 2, 1, 0])
        weight = np.array([0., .5, 1., 2., .7, 1.3])
        loss = SymmetricNoiseObjective(.04, 4, curvature_floor=0)
        gradient, curvature = loss(labels, logits, weight)
        numeric = np.empty_like(logits)
        step = 1e-6
        for row in range(len(logits)):
            for col in range(logits.shape[1]):
                upper, lower = logits.copy(), logits.copy()
                upper[row, col] += step
                lower[row, col] -= step
                numeric[row, col] = (loss.loss(labels, upper, weight) - loss.loss(labels, lower, weight)) / (2 * step)
        np.testing.assert_allclose(gradient, numeric, atol=2e-9, rtol=2e-6)
        self.assertTrue((curvature >= 0).all())
        np.testing.assert_array_equal(gradient[0], np.zeros(4))
        np.testing.assert_array_equal(curvature[0], np.zeros(4))

    def test_zero_noise_is_cross_entropy(self):
        logits = np.array([[2., -1., .5], [-1000., 1000., 0.]])
        labels = np.array([2, 0])
        loss = SymmetricNoiseObjective(0, 3, curvature_floor=0)
        probability = np.exp(logits - logsumexp(logits, axis=1)[:, None])
        expected = probability.copy()
        expected[np.arange(2), labels] -= 1
        gradient, curvature = loss(labels, logits)
        np.testing.assert_allclose(gradient, expected, atol=1e-12)
        np.testing.assert_allclose(curvature, probability * (1 - probability), atol=1e-12)
        np.testing.assert_allclose(loss.loss(labels, logits, reduction="none"),
                                   logsumexp(logits, axis=1) - logits[np.arange(2), labels])
        self.assertTrue(np.isfinite(loss.loss(labels, logits)))

    def test_extreme_logits_are_finite_shift_invariant_and_shape_checked(self):
        logits = np.vstack([np.linspace(-1000, 1000, 18), np.full(18, -1000.)])
        labels = np.array([0, 17])
        objective = SymmetricNoiseObjective()
        gradient, curvature = objective(labels, logits)
        self.assertTrue(np.isfinite(gradient).all() and np.isfinite(curvature).all())
        self.assertTrue((curvature > 0).all())
        self.assertTrue(np.isfinite(objective.loss(labels, logits)))
        probability = softmax_logits(logits, 18)
        np.testing.assert_allclose(probability.sum(1), 1.)
        np.testing.assert_allclose(probability, softmax_logits(logits + 100_000), atol=1e-12)
        with self.assertRaises(ValueError):
            objective(labels, logits.ravel())
        with self.assertRaises(ValueError):
            objective(labels, logits, weight=[1, -1])

    def test_empirical_prior_bound_and_cost_floor_are_explicit(self):
        counts = np.r_[78., np.full(17, (25_000 - 78) / 17)]
        self.assertAlmostEqual(empirical_noise_ceiling(counts), .05304)
        objective = SymmetricNoiseObjective(.04, 18, observed_counts=counts)
        self.assertAlmostEqual(objective.metadata()["empirical_prior_noise_ceiling"], .05304)
        with self.assertRaises(ValueError):
            SymmetricNoiseObjective(.10, 18, observed_counts=counts)
        prob = np.full((2, 18), 1 / 18)
        adjusted, metadata = prior_correction(prob, counts, power=.5)
        np.testing.assert_allclose(adjusted.sum(1), 1.)
        self.assertEqual(metadata["floored_classes"], [0])
        self.assertEqual(metadata["effective_cost_denominators"][0], .001)
        self.assertIn("NOT calibrated", metadata["interpretation"])
        unchanged, _ = prior_correction(prob, counts, power=0)
        np.testing.assert_allclose(unchanged, prob)

    def test_tiny_unweighted_lightgbm_18_class_integration_and_raw_softmax(self):
        rng = np.random.default_rng(12)
        features = rng.normal(size=(360, 6))
        labels = np.tile(np.arange(18), 20)
        objective = SymmetricNoiseObjective(.04, 18)
        model = lgb.LGBMClassifier(objective=objective, n_estimators=3, num_leaves=3,
                                   min_child_samples=5, max_bin=31, n_jobs=1, verbosity=-1,
                                   random_state=42, class_weight=None).fit(features, labels)
        raw = model.predict(features[:12], raw_score=True)
        self.assertEqual(raw.shape, (12, 18))
        probability = predict_noise_probabilities(model, features[:12])
        np.testing.assert_allclose(probability, softmax_logits(raw))
        np.testing.assert_allclose(probability.sum(1), 1.)
        self.assertTrue(np.isfinite(probability).all())


if __name__ == "__main__":
    unittest.main()
