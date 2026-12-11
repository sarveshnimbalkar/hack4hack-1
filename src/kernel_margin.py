"""Fold-fitted robust preprocessing and a standalone nonlinear margin model."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.linear_model import SGDClassifier
from scipy.linalg import eigh
from scipy.linalg.blas import sgemm


def rbf_kernel(left, right, gamma):
    """Explicit SciPy BLAS path avoids this host's NumPy matmul FP warnings."""
    squared = np.square(left).sum(1)[:, None] + np.square(right).sum(1)[None, :]
    squared -= 2 * sgemm(1., left, right, trans_b=True)
    np.maximum(squared, 0, out=squared)
    return np.exp(-gamma * squared)


def family(column):
    if column.startswith(('exact_', 'ctx2_', 'licence_', 'history_', 'port_', 'owner_')):
        return 'context'
    if column.startswith(('enc_', 'senc_', 'swap_')):
        return 'encounters'
    if column.startswith(('sil_', 'rnorm_')):
        return 'reporting'
    if column.startswith(('motion_', 'kin_', 'drift_', 'geom_', 'sog_', 'cog_', 'rot_', 'lat_std', 'lon_std')):
        return 'motion'
    return 'general'


class KernelMargin:
    def __init__(self, width=1., landmarks=768, seed=231):
        self.width = width
        self.landmarks = landmarks
        self.seed = seed

    def _categories(self, frame):
        return frame[self.categorical_].astype('object').fillna('__MISSING__').astype(str)

    def _transform(self, frame):
        if list(frame) != self.columns_:
            raise ValueError('Kernel model feature schema/order differs from training')
        numeric = frame[self.numeric_].replace([np.inf, -np.inf], np.nan)
        x = np.clip(self.scaler_.transform(self.imputer_.transform(numeric)), -6, 6)
        x = np.asarray(x, dtype=np.float32) * self.numeric_weights_
        if self.categorical_:
            cat = self.encoder_.transform(self._categories(frame)) / np.sqrt(max(1, len(self.categorical_)))
            x = np.concatenate([x, cat], axis=1)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite kernel input')
        return x

    def fit(self, frame, y, sample_weight):
        self.columns_ = list(frame)
        self.categorical_ = list(frame.select_dtypes(include=['object', 'category', 'string']))
        self.numeric_ = [c for c in frame if c not in self.categorical_]
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, np.arange(len(self.classes_))) or len(self.classes_) < 2:
            raise ValueError('Training classes must be contiguous integer codes')
        numeric = frame[self.numeric_].replace([np.inf, -np.inf], np.nan)
        self.imputer_ = SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)
        filled = self.imputer_.fit_transform(numeric)
        self.scaler_ = RobustScaler(quantile_range=(10, 90)).fit(filled)
        groups = [family(c) for c in self.numeric_]
        groups += [groups[i] for i in self.imputer_.indicator_.features_]
        self.numeric_weights_ = np.asarray([1 / np.sqrt(groups.count(g)) for g in groups], dtype=np.float32)
        if self.categorical_:
            self.encoder_ = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32).fit(self._categories(frame))
        x = self._transform(frame)
        rng = np.random.default_rng(self.seed)
        a, b = rng.integers(0, len(x), size=(2, 4096))
        median_distance = float(np.median(np.square(x[a] - x[b]).sum(axis=1)))
        gamma = self.width / max(median_distance, 1e-6)
        count = min(self.landmarks, len(x))
        # Reserve representation capacity for rare source classes; all rows are training-only.
        chosen = []
        for code in self.classes_:
            candidates = np.flatnonzero(y == code)
            n = min(16, len(candidates), count // len(self.classes_))
            chosen.extend(rng.choice(candidates, n, replace=False).tolist())
        available = np.setdiff1d(np.arange(len(x)), chosen)
        chosen.extend(rng.choice(available, count-len(chosen), replace=False).tolist())
        self.landmark_rows_ = np.asarray(chosen)
        self.landmark_values_ = x[self.landmark_rows_]
        self.gamma_ = gamma
        kernel = rbf_kernel(self.landmark_values_, self.landmark_values_, gamma)
        eigenvalues, vectors = eigh((kernel+kernel.T)*.5)
        inverse_root = 1 / np.sqrt(np.maximum(eigenvalues, 1e-6))
        self.kernel_normalization_ = sgemm(1., vectors*inverse_root, vectors, trans_b=True)
        mapped = self._map(x)
        self.classifier_ = SGDClassifier(loss='modified_huber', penalty='l2', alpha=.0001,
                                         max_iter=300, tol=.0001, n_iter_no_change=8,
                                         average=True, random_state=self.seed, n_jobs=3)
        self.classifier_.fit(mapped, y, sample_weight=np.asarray(sample_weight, dtype=np.float32))
        self.metadata_ = {'width_multiplier': self.width, 'gamma': gamma,
                          'median_training_squared_distance': median_distance,
                          'landmarks': count, 'seed': self.seed,
                          'n_features': x.shape[1], 'iterations': int(self.classifier_.n_iter_),
                          'kernel_eigenvalue_floor': 1e-6,
                          'classifier': self.classifier_.get_params(),
                          'preprocessing': 'Training-only median imputation, missingness indicators, 10/90 robust scale, clip6, equal feature-family scale; training-only one-hot vocabulary.'}
        return self

    def _map(self, x):
        mapped = sgemm(1., rbf_kernel(x, self.landmark_values_, self.gamma_), self.kernel_normalization_)
        if not np.isfinite(mapped).all():
            raise ValueError('Nonfinite Nyström features')
        return mapped

    def predict_proba(self, frame):
        mapped = self._map(self._transform(frame))
        logits = np.einsum('ij,kj->ik', mapped, self.classifier_.coef_, optimize=False) + self.classifier_.intercept_
        if len(self.classes_) == 2:
            logits = logits[:, 0]
        if logits.ndim == 1:
            logits = np.column_stack([-logits, logits])
        # Fixed monotone conversion preserves margin ranking; no held-out calibration.
        logits = logits / 2
        logits -= logits.max(axis=1, keepdims=True)
        probability = np.exp(logits)
        probability /= probability.sum(axis=1, keepdims=True)
        if not np.isfinite(probability).all():
            raise ValueError('Nonfinite kernel probabilities')
        return probability
