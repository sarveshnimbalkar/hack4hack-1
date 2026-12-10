"""Noise-aware supervision for source encounter edges, independent of v011.

An event is positive only when BOTH provided endpoint labels agree on that
event. One-event and conflicting-event edges are ambiguous, never positives.
Known ambiguous edges may be omitted or weakly weighted as negatives; missing
endpoint labels are always omitted. Canonical four-column predictions remain
valid when a training partition lacks a rare event class.
"""
from dataclasses import dataclass
import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd

EVENTS = ("none", "catch_transshipment", "fuel_transfer", "rescue_assist")
PAIR_COLUMNS = ("ship_a", "ship_b")


@dataclass
class PairSupervision:
    target: np.ndarray
    ambiguous: np.ndarray
    missing_label: np.ndarray
    status: np.ndarray


def classify_edges(edges, labels):
    """Return -1 for ambiguous evidence; keep the original training-edge order."""
    if not all(name in edges for name in PAIR_COLUMNS):
        raise ValueError("Edges require ship_a and ship_b")
    if not isinstance(labels, pd.Series):
        labels = pd.Series(labels)
    if not labels.index.is_unique:
        raise ValueError("Expected one source label per ship")
    left = edges.ship_a.map(labels)
    right = edges.ship_b.map(labels)
    missing = left.isna() | right.isna() | left.eq("") | right.eq("")
    left_event, right_event = left.isin(EVENTS[1:]), right.isin(EVENTS[1:])
    any_event = left_event | right_event
    agreeing = left_event & right_event & left.eq(right) & ~missing
    ambiguous = (any_event & ~agreeing) | missing
    target = np.zeros(len(edges), dtype=np.int64)
    target[ambiguous.to_numpy()] = -1
    for code, name in enumerate(EVENTS[1:], start=1):
        target[(agreeing & left.eq(name)).to_numpy()] = code
    status = np.full(len(edges), "negative", dtype="U32")
    status[(agreeing).to_numpy()] = "agreed_event"
    status[(any_event & ~agreeing).to_numpy()] = "ambiguous_one_event"
    status[(left_event & right_event & ~agreeing).to_numpy()] = "ambiguous_conflicting_events"
    status[missing.to_numpy()] = "missing_label"
    return PairSupervision(target, ambiguous.to_numpy(), missing.to_numpy(), status)


def numeric_features(edges):
    result = edges.drop(columns=list(PAIR_COLUMNS), errors="ignore").copy()
    if not result.columns.is_unique:
        raise ValueError("Duplicate edge feature names")
    banned = {"label", "target", "ship_a_label", "ship_b_label", "event"}
    if banned.intersection(result.columns):
        raise ValueError("Label-derived columns cannot enter the edge predictor")
    for name in result:
        result[name] = pd.to_numeric(result[name], errors="raise")
    return result.replace([np.inf, -np.inf], np.nan)


def bounded_class_weights(target, lower=.25, upper=6.):
    """Square-root inverse frequency, normalized then bounded, from trusted rows."""
    if not np.isfinite([lower, upper]).all() or not 0 < lower <= 1 <= upper:
        raise ValueError("Class-weight bounds must contain 1 and be positive")
    trusted = np.asarray(target)[np.asarray(target) >= 0]
    counts = np.bincount(trusted, minlength=len(EVENTS))
    weights = np.ones(len(EVENTS))
    present = counts > 0
    if present.any():
        weights[present] = np.sqrt(len(trusted) / (present.sum() * counts[present]))
        mean = np.dot(weights, counts) / len(trusted)
        weights[present] /= mean
    return np.clip(weights, lower, upper), counts


def conservative_prior(counts, alpha=.5, missing_event_cap=.02):
    if not np.isfinite(alpha) or alpha <= 0 or not 0 < missing_event_cap < 1 / len(EVENTS):
        raise ValueError("Use positive smoothing and a small missing-event prior cap")
    counts = np.asarray(counts, dtype=float)
    prior = (counts + alpha) / (counts.sum() + len(EVENTS) * alpha)
    for code in range(1, len(EVENTS)):
        if counts[code] == 0:
            prior[code] = min(prior[code], missing_event_cap)
    # Without any negative examples there is no learned event-vs-none contrast.
    none_floor = .5 if counts[0] == 0 else 0.
    prior[0] = max(1 - prior[1:].sum(), none_floor)
    if prior.sum() > 1:
        prior[1:] *= (1 - prior[0]) / prior[1:].sum()
    return prior / prior.sum()


class CanonicalPairModel:
    classes_ = np.arange(len(EVENTS))

    def __init__(self, model, features, prior, supervision, sample_weight, metadata):
        self.raw_model_ = model
        self.feature_names_in_ = np.asarray(features, dtype=str)
        self.prior_ = prior
        self.supervision_ = supervision
        self.sample_weight_ = sample_weight
        self.metadata_ = metadata

    @property
    def booster_(self):
        if self.raw_model_ is None:
            raise AttributeError("A prior-only fallback has no fitted booster")
        return self.raw_model_.booster_

    def predict_proba(self, edges):
        frame = numeric_features(edges)
        expected = self.feature_names_in_.tolist()
        if set(frame.columns) != set(expected):
            raise ValueError("Edge inference feature names differ from training")
        frame = frame[expected]
        if self.raw_model_ is None:
            return np.tile(self.prior_, (len(frame), 1))
        if frame.empty:
            return np.empty((0, len(EVENTS)))
        present = np.asarray(self.raw_model_.classes_, dtype=int)
        missing = np.setdiff1d(self.classes_, present)
        result = np.zeros((len(frame), len(EVENTS)))
        result[:, missing] = self.prior_[missing]
        result[:, present] = self.raw_model_.predict_proba(frame) * (1 - self.prior_[missing].sum())
        result = np.maximum(result, 1e-12)
        return result / result.sum(axis=1, keepdims=True)


def fit_pair_model(edges, labels, ambiguous_weight=.2, max_class_weight=6.,
                   min_class_weight=.25, prior_alpha=.5, missing_event_cap=.02,
                   threads=1, params=None):
    """Fit a new arm; does not change the original v011 learner or its artifacts.

    ambiguous_weight=0 omits all ambiguous edges. A positive value weakly treats
    known ambiguous edges as none; missing-label edges always have zero weight.
    Weighted probabilities require development-only threshold selection.
    """
    if not 0 <= ambiguous_weight <= 1 or threads not in (1, 2, 3):
        raise ValueError("Use ambiguity weight in [0,1] and 1-3 model threads")
    if params and (params.get("class_weight") is not None or params.get("objective") is not None
                   or "num_class" in params):
        raise ValueError("This helper owns bounded class weights and the observed-class objective")
    labels = labels if isinstance(labels, pd.Series) else pd.Series(labels)
    supervision = classify_edges(edges, labels)
    features = numeric_features(edges)
    class_weight, counts = bounded_class_weights(
        supervision.target, min_class_weight, max_class_weight)
    fitted_target = np.maximum(supervision.target, 0)
    weights = class_weight[fitted_target]
    weights[supervision.ambiguous] *= ambiguous_weight
    weights[supervision.missing_label] = 0
    active = weights > 0
    fit_codes = np.unique(fitted_target[active])
    model_params = dict(n_estimators=125, learning_rate=.045, num_leaves=12,
                        min_child_samples=6, reg_lambda=5, max_bin=63,
                        colsample_bytree=.85, verbosity=-1, random_state=42,
                        force_col_wise=True)
    model_params.update(params or {})
    model_params["n_jobs"] = threads
    model = None
    if len(fit_codes) >= 2:
        if not len(features.columns):
            raise ValueError("A fitted edge model requires numeric features")
        model = lgb.LGBMClassifier(**model_params).fit(
            features.loc[active], fitted_target[active], sample_weight=weights[active])
    ids = pd.Index(pd.unique(edges[list(PAIR_COLUMNS)].to_numpy().ravel()))
    used_labels = labels.reindex(ids).fillna("<missing>").astype(str).sort_index()
    label_hash = hashlib.sha256(used_labels.to_csv(header=False).encode("utf-8")).hexdigest()
    edge_hash = hashlib.sha256(pd.util.hash_pandas_object(
        edges[list(PAIR_COLUMNS)], index=False).to_numpy().tobytes()).hexdigest()
    status_counts = dict(zip(*np.unique(supervision.status, return_counts=True)))
    metadata = {
        "events": list(EVENTS), "training_edges": len(edges), "fitted_rows": int(active.sum()),
        "trusted_counts": dict(zip(EVENTS, counts.tolist())),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "ambiguous_weight": ambiguous_weight, "class_weights": class_weight.tolist(),
        "weight_bounds": [min_class_weight, max_class_weight],
        "observed_row_weight_range": [float(weights[active].min()), float(weights[active].max())] if active.any() else [0., 0.],
        "underlying_classes": fit_codes.tolist(), "prior_only": model is None,
        "canonical_prior": conservative_prior(counts, prior_alpha, missing_event_cap).tolist(),
        "params": model_params, "ordered_features": features.columns.tolist(),
        "used_source_labels_sha256": label_hash, "training_pair_order_sha256": edge_hash,
        "supervision": "Only matching event labels at both endpoints are positive; ambiguous known edges are weak negatives or omitted; missing-label edges omitted.",
        "calibration_warning": "Class weighting changes probability priors; select decoder thresholds on source development data, never test labels.",
    }
    return CanonicalPairModel(model, features.columns,
                              conservative_prior(counts, prior_alpha, missing_event_cap),
                              supervision, weights, metadata)
