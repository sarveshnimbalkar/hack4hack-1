"""Exploratory symmetric forward-noise multiclass objective, not a model driver.

For K classes, observed label y, latent softmax probabilities p, and uniform
off-diagonal flip rate epsilon, q_y = a*p_y+b where
a=1-epsilon-epsilon/(K-1), b=epsilon/(K-1). The exact negative-log-likelihood
gradient is w*(p-onehot(y)), w=a*p_y/q_y. We return the POSITIVE APPROXIMATION
w*p*(1-p) to the diagonal curvature, not the exact Hessian of this loss.

The intended initial experiment is UNWEIGHTED with epsilon=.04. Do not combine
inverse observed-class weights with that experiment: they change the observed
label distribution and confound the assumed transition. Optional sample weights
are supported mechanically for API correctness, not recommended as that preset.

The challenge's smallest observed prior 78/25000 implies the empirical uniform-
noise feasibility ceiling (18-1)*78/25000=.05304. This does not estimate actual
noise; the real corruption may be asymmetric, instance-dependent, or clustered.
No score or noise-model validity is implied by this optional module.
"""
from dataclasses import dataclass

import numpy as np


def _matrix(values, num_classes=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("Expected a two-dimensional (rows, classes) matrix")
    if num_classes is not None and values.shape[1] != num_classes:
        raise ValueError("Raw score class count differs from the objective")
    if not np.isfinite(values).all():
        raise ValueError("Raw scores must be finite")
    return values


def softmax_logits(raw_scores, num_classes=None):
    """Convert genuine raw multiclass logits to probabilities without overflow."""
    scores = _matrix(raw_scores, num_classes)
    if not len(scores):
        return scores.copy()
    with np.errstate(over="ignore"):
        shifted = scores - scores.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _labels(y_true, n, k):
    values = np.asarray(y_true)
    if values.ndim != 1 or len(values) != n or not np.issubdtype(values.dtype, np.number):
        raise ValueError("Expected one integer-encoded label per row")
    if not np.isfinite(values).all():
        raise ValueError("Labels must be finite integer class codes")
    codes = values.astype(np.int64)
    if np.any(codes != values) or np.any(codes < 0) or np.any(codes >= k):
        raise ValueError("Labels must be integer codes between zero and K-1")
    return codes


def _weights(weight, n):
    if weight is None:
        return np.ones(n, dtype=np.float64)
    values = np.asarray(weight, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Weights must be a finite, nonnegative vector matching rows")
    return values


def empirical_noise_ceiling(observed_counts):
    """Feasibility bound from empirical priors under the uniform-noise assumption.

    It is not a confidence bound or an estimate of the unknown corruption rate.
    """
    counts = np.asarray(observed_counts, dtype=np.float64)
    if counts.ndim != 1 or len(counts) < 2 or not np.isfinite(counts).all():
        raise ValueError("Expected a finite class-count/prior vector")
    if np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("Observed counts must be nonnegative with positive total")
    return float((len(counts) - 1) * counts.min() / counts.sum())


def _transition(epsilon, num_classes):
    if not isinstance(num_classes, (int, np.integer)) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least two")
    if not np.isfinite(epsilon) or not 0 <= epsilon < (num_classes - 1) / num_classes:
        raise ValueError("epsilon must preserve a positive diagonal signal coefficient")
    b = float(epsilon) / (num_classes - 1)
    return 1 - float(epsilon) - b, b


@dataclass
class SymmetricNoiseObjective:
    epsilon: float = .04
    num_classes: int = 18
    curvature_floor: float = 1e-12
    observed_counts: object = None

    def __post_init__(self):
        self.a, self.b = _transition(self.epsilon, self.num_classes)
        if not np.isfinite(self.curvature_floor) or self.curvature_floor < 0:
            raise ValueError("curvature_floor must be finite and nonnegative")
        self.empirical_ceiling_ = None
        if self.observed_counts is not None:
            if len(self.observed_counts) != self.num_classes:
                raise ValueError("Observed counts differ from the configured class count")
            self.empirical_ceiling_ = empirical_noise_ceiling(self.observed_counts)
            if self.epsilon > self.empirical_ceiling_ + 1e-12:
                raise ValueError("epsilon exceeds empirical uniform-noise prior feasibility")

    def _terms(self, y_true, raw_predictions):
        scores = _matrix(raw_predictions, self.num_classes)
        labels = _labels(y_true, len(scores), self.num_classes)
        if not len(scores):
            return labels, scores.copy(), np.empty(0), np.empty(0)
        with np.errstate(over="ignore"):
            shifted = scores - scores.max(axis=1, keepdims=True)
        exponent = np.exp(shifted)
        denominator = exponent.sum(axis=1)
        probabilities = exponent / denominator[:, None]
        log_p_y = shifted[np.arange(len(labels)), labels] - np.log(denominator)
        if self.epsilon == 0:
            # Avoid 0/0 at underflowed p_y; this is exactly CE in log space.
            return labels, probabilities, -log_p_y, np.ones(len(labels))
        log_signal = np.log(self.a) + log_p_y
        log_q_y = np.logaddexp(log_signal, np.log(self.b))
        return labels, probabilities, -log_q_y, np.exp(log_signal - log_q_y)

    def __call__(self, y_true, raw_predictions, weight=None):
        """LightGBM sklearn objective: exact gradients, approximate curvature.

        Both returned arrays have shape (rows,K). The numerical curvature floor
        is applied before sample weights, so zero-weight rows remain excluded.
        """
        labels, prob, _, attenuation = self._terms(y_true, raw_predictions)
        sample_weight = _weights(weight, len(labels))
        gradient = prob.copy()
        gradient[np.arange(len(labels)), labels] -= 1
        gradient *= (attenuation * sample_weight)[:, None]
        curvature = attenuation[:, None] * prob * (1 - prob)
        curvature = np.maximum(curvature, self.curvature_floor) * sample_weight[:, None]
        return gradient, curvature

    def loss(self, y_true, raw_predictions, weight=None, reduction="sum"):
        """Actual forward-noise NLL; sum reduction matches the objective gradient."""
        labels, _, nll, _ = self._terms(y_true, raw_predictions)
        values = nll * _weights(weight, len(labels))
        if reduction == "none":
            return values
        if reduction == "sum":
            return float(values.sum())
        if reduction == "mean":
            return float(values.mean()) if len(values) else 0.
        raise ValueError("reduction must be none, sum or mean")

    def metadata(self):
        return {
            "noise_model": "symmetric forward uniform off-diagonal flips",
            "epsilon": self.epsilon, "num_classes": self.num_classes,
            "a": self.a, "b": self.b, "gradient": "exact forward-noise NLL gradient",
            "curvature": "positive diagonal Gauss-Newton-like approximation w*p*(1-p); NOT exact Hessian",
            "curvature_floor": self.curvature_floor,
            "empirical_prior_noise_ceiling": self.empirical_ceiling_,
            "recommended_initial_training": "UNWEIGHTED; no inverse observed-class balancing",
            "limitations": "Uniform independent label noise is an exploratory assumption, not an established property of these labels.",
        }


def predict_noise_probabilities(model, features, num_classes=18, **prediction_kwargs):
    """Explicit softmax inference; custom-objective predict_proba may return logits."""
    if "raw_score" in prediction_kwargs:
        raise ValueError("This helper always requests genuine raw scores")
    if hasattr(model, "classes_") and not np.array_equal(model.classes_, np.arange(num_classes)):
        raise ValueError("Model class encoding differs from canonical zero-based codes")
    raw = model.predict(features, raw_score=True, **prediction_kwargs)
    return softmax_logits(raw, num_classes)


def prior_correction(probabilities, observed_priors, power=.5, epsilon=.04, min_prior=.001):
    """Approximate macro decision costs p/prior**power, NOT posterior correction.

    Empirical observed priors are inverted through the assumed noise channel.
    Their resulting cost denominators are floored at min_prior and deliberately
    need not sum to one. Returned row-normalized scores are for decisions only.
    A verification panel must select any use of this optional adjustment.
    """
    prob = _matrix(probabilities)
    if np.any(prob < 0) or np.any(prob.sum(axis=1) <= 0):
        raise ValueError("Expected nonnegative probability rows with positive mass")
    priors = np.asarray(observed_priors, dtype=np.float64)
    if priors.shape != (prob.shape[1],):
        raise ValueError("Prior class order/size must match probabilities")
    ceiling = empirical_noise_ceiling(priors)
    if epsilon > ceiling + 1e-12:
        raise ValueError("epsilon exceeds empirical uniform-noise prior feasibility")
    if not np.isfinite(power) or power < 0 or not np.isfinite(min_prior) or not 0 < min_prior < 1:
        raise ValueError("Use a finite nonnegative power and a positive prior floor below one")
    a, b = _transition(epsilon, prob.shape[1])
    observed = priors / priors.sum()
    inverted = (observed - b) / a
    denominator = np.maximum(inverted, min_prior)
    prob = prob / prob.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        log_scores = np.log(prob) - power * np.log(denominator)[None, :]
    shifted = log_scores - log_scores.max(axis=1, keepdims=True)
    scores = np.exp(shifted)
    scores /= scores.sum(axis=1, keepdims=True)
    metadata = {
        "interpretation": "approximate class-dependent decision costs; NOT calibrated posterior probabilities",
        "power": power, "epsilon": epsilon, "min_prior": min_prior,
        "observed_priors": observed.tolist(), "inverted_priors_before_floor": inverted.tolist(),
        "effective_cost_denominators": denominator.tolist(),
        "floored_classes": np.flatnonzero(inverted < min_prior).tolist(),
        "empirical_prior_noise_ceiling": ceiling,
    }
    return scores, metadata
