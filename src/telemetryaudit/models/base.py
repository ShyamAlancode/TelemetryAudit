from __future__ import annotations

import numpy as np

from ..data.base import Series


class Detector:
    """Common interface.

    ``score`` returns one anomaly score per time step (higher = more anomalous).
    ``predict`` turns scores into 0/1 alarms. By default every model shares the same
    label-free threshold rule: the ``alert_quantile`` of its own scores on the training
    data. Telemanom overrides ``predict`` with its dynamic thresholding.
    """

    name = "base"
    uses_quantile_threshold = True

    def __init__(self, alert_quantile: float = 0.995, seed: int = 0):
        self.alert_quantile = alert_quantile
        self.seed = seed
        self.target_cols: list[int] = [0]
        self.threshold_: float = float("inf")

    # -- public API -------------------------------------------------------------------
    def fit(self, series: Series) -> "Detector":
        self.target_cols = list(series.target_cols)
        self._fit(series.train)
        if self.uses_quantile_threshold:
            train_scores = self.score(series.train)
            self.threshold_ = float(np.quantile(train_scores, self.alert_quantile))
        return self

    def score(self, X: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def predict(self, series: Series, test_scores: np.ndarray) -> np.ndarray:
        return (test_scores > self.threshold_).astype(np.int8)

    # -- hooks ------------------------------------------------------------------------
    def _fit(self, train: np.ndarray) -> None:
        pass

    # -- helpers ----------------------------------------------------------------------
    def _targets(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)[:, self.target_cols]

    @staticmethod
    def _extend(X: np.ndarray, context: np.ndarray | None, n_ctx: int):
        """Prepend up to ``n_ctx`` context rows; return (extended, offset)."""
        if context is None or n_ctx <= 0:
            return X, 0
        ctx = context[-n_ctx:]
        return np.vstack([ctx, X]), len(ctx)
