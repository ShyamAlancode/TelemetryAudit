"""Trivial baselines. They are short on purpose: they are what make the study meaningful."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .base import Detector

EPS = 1e-8


class RandomScorer(Detector):
    """Uniform random scores. Any metric that rewards this is broken."""

    name = "random"

    def score(self, X, context=None):
        # Include series name hash so channels of identical length get independent streams.
        name = getattr(self, "_series_name", "")
        name_hash = zlib.crc32(name.encode("utf-8"))
        rng = np.random.default_rng((self.seed * 1_000_003 + len(X)) ^ name_hash)
        return rng.random(len(X))


class PositionalBaseline(Detector):
    """Benchmark diagnostic (label-informed): random alarms in the second half only."""

    name = "positional"

    def __init__(self, frac_start: float = 0.5, **kw):
        super().__init__(**kw)
        self.frac_start = frac_start

    def score(self, X, context=None):
        name = getattr(self, "_series_name", "")
        name_hash = zlib.crc32(name.encode("utf-8"))
        rng = np.random.default_rng((self.seed * 1_000_003 + len(X)) ^ name_hash ^ 0x5A5A5A5A)
        scores = np.zeros(len(X), dtype=np.float64)
        start = int(len(X) * self.frac_start)
        if len(X) > start:
            scores[start:] = rng.random(len(X) - start)
        return scores


class AlwaysOnDetector(Detector):
    """Degenerate constant-alarm baseline: flags every time step."""

    name = "always_on"

    def score(self, X, context=None):
        return np.ones(len(X), dtype=np.float64)

    def predict(self, series, test_scores):
        return np.ones(len(test_scores), dtype=np.int8)


class LateOnlyDetector(Detector):
    """Benchmark diagnostic (label-informed): flags every step in the second half."""

    name = "late_only"

    def __init__(self, frac_start: float = 0.5, **kw):
        super().__init__(**kw)
        self.frac_start = frac_start

    def score(self, X, context=None):
        scores = np.zeros(len(X), dtype=np.float64)
        start = int(len(X) * self.frac_start)
        if len(X) > start:
            scores[start:] = 1.0
        return scores

    def predict(self, series, test_scores):
        return (test_scores > 0.5).astype(np.int8)


class LastValuePersistence(Detector):
    """Score = |x_t - x_{t-1}|, scaled by the training std of the differences."""

    name = "persistence"

    def _fit(self, train):
        d = np.abs(np.diff(self._targets(train), axis=0))
        self._scale = np.maximum(d.std(axis=0), EPS)

    def score(self, X, context=None):
        Xe, off = self._extend(X, context, 1)
        T = self._targets(Xe)
        d = np.zeros_like(T)
        d[1:] = np.abs(np.diff(T, axis=0))
        return (d / self._scale).max(axis=1)[off:]


class RollingZScore(Detector):
    """Score = |x_t - rolling mean| / rolling std, using only past points."""

    name = "zscore"

    def __init__(self, window: int = 100, **kw):
        super().__init__(**kw)
        self.window = window

    def _fit(self, train):
        self._train_std = np.maximum(self._targets(train).std(axis=0), EPS)

    def score(self, X, context=None):
        Xe, off = self._extend(X, context, self.window)
        T = self._targets(Xe)
        cols = []
        for j in range(T.shape[1]):
            s = pd.Series(T[:, j])
            m = s.rolling(self.window, min_periods=5).mean().shift(1)
            sd = s.rolling(self.window, min_periods=5).std().shift(1)
            sd = np.maximum(sd.to_numpy(), 0.1 * self._train_std[j])  # floor flat windows
            z = (s - m).abs().to_numpy() / sd
            cols.append(np.nan_to_num(z))
        return np.max(cols, axis=0)[off:]


class EWMAResidual(Detector):
    """Score = |x_t - EWMA_{t-1}| scaled by the training std of that residual."""

    name = "ewma"

    def __init__(self, span: int = 20, **kw):
        super().__init__(**kw)
        self.span = span

    def _resid(self, T: np.ndarray) -> np.ndarray:
        out = np.zeros_like(T)
        for j in range(T.shape[1]):
            s = pd.Series(T[:, j])
            prev = s.ewm(span=self.span, adjust=False).mean().shift(1)
            out[:, j] = np.nan_to_num((s - prev).abs().to_numpy())
        return out

    def _fit(self, train):
        self._scale = np.maximum(self._resid(self._targets(train)).std(axis=0), EPS)

    def score(self, X, context=None):
        Xe, off = self._extend(X, context, 5 * self.span)
        r = self._resid(self._targets(Xe))
        return (r / self._scale).max(axis=1)[off:]


class IsolationForestDetector(Detector):
    """Isolation Forest on sliding windows of the target channel(s)."""

    name = "iforest"
    needs_heldout_calib = True

    def __init__(self, window: int = 10, n_estimators: int = 100, max_train: int = 20000, **kw):
        super().__init__(**kw)
        self.window = window
        self.n_estimators = n_estimators
        self.max_train = max_train

    def _windows(self, T: np.ndarray) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view

        w = self.window
        if len(T) < w:
            T = np.vstack([np.repeat(T[:1], w - len(T), axis=0), T])
        win = sliding_window_view(T, w, axis=0)  # (N-w+1, D, w)
        return win.reshape(win.shape[0], -1)

    def _fit(self, train):
        T = self._targets(train)
        self._mu, self._sd = T.mean(axis=0), np.maximum(T.std(axis=0), EPS)
        W = self._windows((T - self._mu) / self._sd)
        rng = np.random.default_rng(self.seed)
        if len(W) > self.max_train:
            W = W[rng.choice(len(W), self.max_train, replace=False)]
        self._if = IsolationForest(
            n_estimators=self.n_estimators, random_state=self.seed, n_jobs=1
        ).fit(W)

    def score(self, X, context=None):
        Xe, off = self._extend(X, context, self.window - 1)
        T = (self._targets(Xe) - self._mu) / self._sd
        s = -self._if.score_samples(self._windows(T))
        # windows end at index w-1.. ; pad the head with the first value
        s = np.concatenate([np.full(len(T) - len(s), s[0]), s])
        return s[off:]
