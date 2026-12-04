from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Series:
    """One telemetry channel (or one multi-channel telemetry stream).

    train:        (T_train, D) assumed (mostly) nominal data used to fit models
    test:         (T_test, D)  data to be scored
    labels:       (T_test,)    1 where the test point belongs to an annotated anomaly
    target_cols:  columns that are actual telemetry values to be monitored. For SMAP/MSL
                  this is column 0; the remaining columns are encoded commands.
    """

    name: str
    train: np.ndarray
    test: np.ndarray
    labels: np.ndarray
    target_cols: tuple[int, ...] = (0,)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.train = np.asarray(self.train, dtype=np.float32)
        self.test = np.asarray(self.test, dtype=np.float32)
        if self.train.ndim == 1:
            self.train = self.train[:, None]
        if self.test.ndim == 1:
            self.test = self.test[:, None]
        self.labels = (np.asarray(self.labels) > 0).astype(np.int8)
        if len(self.labels) != len(self.test):
            raise ValueError(
                f"{self.name}: labels length {len(self.labels)} != test length {len(self.test)}"
            )
        if self.train.shape[1] != self.test.shape[1]:
            raise ValueError(f"{self.name}: train/test feature dimension mismatch")
        self.target_cols = tuple(int(c) for c in self.target_cols)
