"""Synthetic telemetry with injected anomalies of different lengths.

Long anomalies (level shifts, frequency changes, flatlines) are deliberate: they are
exactly where point-adjust over-credits detectors.
"""

from __future__ import annotations

import numpy as np

from .base import Series

ANOMALY_KINDS = ("spike", "level", "freq", "flat")


def make_series(
    n_train: int = 2000,
    n_test: int = 3000,
    n_anomalies: int = 3,
    seed: int = 0,
    name: str | None = None,
    noise: float = 0.05,
    kinds: tuple[str, ...] = ANOMALY_KINDS,
) -> Series:
    """Sine-based signal; anomalies are injected only in the test part."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    t = np.arange(n)
    period = rng.uniform(40, 120)
    x = (
        np.sin(2 * np.pi * t / period)
        + 0.3 * np.sin(2 * np.pi * t / (period * 3.7))
        + noise * rng.standard_normal(n)
    )
    labels = np.zeros(n_test, dtype=np.int8)

    slot = n_test // max(n_anomalies, 1)
    for i in range(n_anomalies):
        kind = kinds[(i + seed) % len(kinds)]
        length = {
            "spike": int(rng.integers(5, 16)),
            "level": int(rng.integers(60, 201)),
            "freq": int(rng.integers(100, 251)),
            "flat": int(rng.integers(80, 201)),
        }[kind]
        length = min(length, max(slot // 2, 5))
        lo = i * slot + slot // 4
        hi = max(lo + 1, (i + 1) * slot - length - slot // 8)
        s = int(rng.integers(lo, hi))
        e = s + length
        g0, g1 = n_train + s, n_train + e
        if kind == "spike":
            x[g0:g1] += rng.choice([-1, 1]) * rng.uniform(2.0, 4.0)
        elif kind == "level":
            x[g0:g1] += 1.5 * rng.choice([-1, 1])
        elif kind == "freq":
            x[g0:g1] = np.sin(2 * np.pi * t[g0:g1] / (period / 3.0))
        elif kind == "flat":
            x[g0:g1] = x[g0]
        labels[s:e] = 1

    return Series(
        name=name or f"synthetic-{seed}",
        train=x[:n_train],
        test=x[n_train:],
        labels=labels,
        target_cols=(0,),
        meta={"source": "synthetic"},
    )


def make_synthetic_dataset(n_channels: int = 6, seed: int = 0, **kwargs) -> list[Series]:
    return [make_series(seed=seed * 1000 + i, **kwargs) for i in range(n_channels)]
