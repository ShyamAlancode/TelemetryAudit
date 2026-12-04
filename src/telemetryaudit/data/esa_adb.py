"""Generic loaders for multi-channel telemetry tables (intended for an ESA-ADB subset).

IMPORTANT: ESA-ADB (Zenodo, CC BY 3.0 IGO) ships its own file layout, label files and an
official evaluation pipeline. This module deliberately does NOT hard-code that layout,
because it has not been verified against the real files. Instead it offers:

* ``load_table_series``: read any CSV/Parquet with a time column, feature columns and a
  0/1 anomaly label column (e.g. one you prepared from an ESA-ADB mission-1 channel
  subset) into a :class:`Series`.
* ``events_to_labels``: turn (start, end) timestamp events into a 0/1 label vector
  aligned to a timestamp index.

Use ESA-ADB's official pipeline for official numbers; use this harness for the
"inflated vs honest metric" comparison on the same data.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Series


def events_to_labels(
    timestamps: pd.Series | pd.DatetimeIndex,
    events: pd.DataFrame,
    start_col: str = "start",
    end_col: str = "end",
) -> np.ndarray:
    """0/1 labels: 1 where a timestamp falls inside any [start, end] event (inclusive)."""
    ts = pd.to_datetime(pd.Series(timestamps)).reset_index(drop=True)
    labels = np.zeros(len(ts), dtype=np.int8)
    for _, ev in events.iterrows():
        mask = (ts >= pd.to_datetime(ev[start_col])) & (ts <= pd.to_datetime(ev[end_col]))
        labels[mask.to_numpy()] = 1
    return labels


def load_table_series(
    path: str | Path,
    label_col: str,
    time_col: str | None = None,
    feature_cols: list[str] | None = None,
    target_cols: list[str] | None = None,
    train_frac: float = 0.3,
    name: str | None = None,
) -> Series:
    """Read a CSV/Parquet table and split chronologically into train/test.

    The first ``train_frac`` of rows becomes the training part (assumed mostly nominal;
    a warning is raised if it contains labeled anomalies). Everything after is the test
    part, which is scored and evaluated.
    """
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix in {".parquet", ".pq"} else pd.read_csv(path)
    if time_col is not None:
        df = df.sort_values(time_col).reset_index(drop=True)
    if label_col not in df.columns:
        raise KeyError(f"label column '{label_col}' not in {list(df.columns)[:10]}...")

    if feature_cols is None:
        drop = {label_col} | ({time_col} if time_col else set())
        feature_cols = [
            c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])
        ]
    if not feature_cols:
        raise ValueError("No numeric feature columns found.")
    target_cols = target_cols or feature_cols
    tgt_idx = tuple(feature_cols.index(c) for c in target_cols)

    X = df[feature_cols].astype(np.float32).ffill().bfill().fillna(0.0).to_numpy()
    y = (df[label_col].to_numpy() > 0).astype(np.int8)
    cut = int(len(df) * train_frac)
    if cut < 10 or len(df) - cut < 10:
        raise ValueError("Table too short for the requested train_frac.")
    if y[:cut].any():
        warnings.warn(
            "Training part contains labeled anomalies; consider a different train_frac "
            "or removing them.",
            stacklevel=2,
        )
    return Series(
        name=name or path.stem,
        train=X[:cut],
        test=X[cut:],
        labels=y[cut:],
        target_cols=tgt_idx,
        meta={"source": str(path), "feature_cols": feature_cols},
    )
