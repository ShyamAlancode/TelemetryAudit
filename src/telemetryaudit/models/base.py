from __future__ import annotations

import numpy as np

from ..data.base import Series
from .thresholding import dynamic_threshold


class Detector:
    """Common interface.

    ``score`` returns one anomaly score per time step (higher = more anomalous).
    ``predict`` turns scores into 0/1 alarms using either the label-free training
    ``alert_quantile`` rule (default for baselines) or Telemanom's ``dynamic_threshold``
    (default for TelemanomLSTM).
    """

    name = "base"
    default_threshold_mode = "quantile"
    needs_heldout_calib = False

    def __init__(
        self,
        alert_quantile: float = 0.995,
        seed: int = 0,
        threshold_mode: str = "auto",
        calib_frac: float = 0.2,
    ):
        mode = self.default_threshold_mode if threshold_mode == "auto" else threshold_mode
        if mode not in {"quantile", "dynamic"}:
            raise ValueError(f"unknown threshold_mode '{mode}'")
        self.alert_quantile = alert_quantile
        self.seed = seed
        self.threshold_mode = mode
        self.calib_frac = calib_frac
        self.target_cols: list[int] = [0]
        self.threshold_: float = float("inf")

    # -- public API -------------------------------------------------------------------
    def fit(self, series: Series) -> Detector:
        self.target_cols = list(series.target_cols)
        self._series_name = series.name
        n_cal = (
            int(len(series.train) * self.calib_frac)
            if self.threshold_mode == "quantile" and self.needs_heldout_calib
            else 0
        )
        # Hold out a trailing slice of train for threshold calibration only when the model
        # fits parameters on train (e.g., iForest, LSTM) so it does not calibrate in-sample.
        if n_cal >= 50 and len(series.train) - n_cal >= 100:
            fit_data, cal_data = series.train[:-n_cal], series.train[-n_cal:]
            self._fit(fit_data)
            cal_scores = self.score(cal_data, context=fit_data)
            self.threshold_ = float(np.quantile(cal_scores, self.alert_quantile))
        else:
            self._fit(series.train)
            if self.threshold_mode == "quantile":
                train_scores = self.score(series.train)
                self.threshold_ = float(np.quantile(train_scores, self.alert_quantile))
        return self

    def score(self, X: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def predict(self, series: Series, test_scores: np.ndarray) -> np.ndarray:
        if self.threshold_mode == "dynamic":
            return dynamic_threshold(
                test_scores,
                p=getattr(self, "prune_p", 0.13),
                merge_gap=getattr(self, "merge_gap", 10),
                window=getattr(self, "threshold_window", None),
            )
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
