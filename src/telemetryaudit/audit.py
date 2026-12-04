"""Null-model audit via circularly shifted alarms.

Circularly shifting each series' predicted alarms by a random offset preserves the
exact alarm count and (modulo wrap-around) alarm fragmentation while breaking any
temporal alignment with the true anomaly labels.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .metrics import evaluate_predictions

AUDIT_METRICS = ("pw_f1", "pa_f1", "ev_f1", "ev_precision", "ev_recall")


def circular_shift(y_pred: Sequence[int] | np.ndarray, offset: int) -> np.ndarray:
    """Circularly shift a 1-D binary alarm vector by ``offset`` steps."""
    p = (np.asarray(y_pred) > 0).astype(np.int8)
    if p.size == 0:
        return p
    return np.roll(p, int(offset) % p.size)


def null_audit(
    y_true_list: Sequence[np.ndarray],
    y_pred_list: Sequence[np.ndarray],
    n_shifts: int = 1000,
    seed: int = 0,
    metrics: Sequence[str] = ("pw_f1", "pa_f1", "ev_f1"),
) -> dict[str, dict[str, float]]:
    """Compare observed metrics against ``n_shifts`` random circular shifts of ``y_pred_list``."""
    if n_shifts < 1:
        raise ValueError("n_shifts must be >= 1")
    if len(y_true_list) != len(y_pred_list):
        raise ValueError("y_true_list and y_pred_list must have the same length")

    y_trues = [(np.asarray(y) > 0).astype(np.int8) for y in y_true_list]
    y_preds = [(np.asarray(p) > 0).astype(np.int8) for p in y_pred_list]
    observed = evaluate_predictions(y_trues, y_preds)

    rng = np.random.default_rng(seed)
    null_samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_shifts):
        shifted = [
            circular_shift(p, int(rng.integers(0, len(p)))) if len(p) > 0 else p
            for p in y_preds
        ]
        res = evaluate_predictions(y_trues, shifted)
        for m in metrics:
            null_samples[m].append(res[m])

    out: dict[str, dict[str, float]] = {}
    for m in metrics:
        arr = np.asarray(null_samples[m], dtype=np.float64)
        obs = float(observed[m])
        out[m] = {
            "observed": obs,
            "null_mean": float(arr.mean()),
            "null_std": float(arr.std()),
            "percentile": float(100.0 * np.mean(arr <= obs)),
            "p_value": float((np.sum(arr >= obs) + 1) / (n_shifts + 1)),
        }
    return out


def audit_to_markdown(results: dict[str, dict[str, float]], title: str = "") -> str:
    lines = []
    if title:
        lines.append(f"### {title}\n")
    lines.append("| Metric | Observed | Null (mean ± std) | Percentile | p-value |")
    lines.append("|---|---:|---:|---:|---:|")
    for m, stats in results.items():
        lines.append(
            f"| {m} | {stats['observed']:.3f} | "
            f"{stats['null_mean']:.3f} ± {stats['null_std']:.3f} | "
            f"{stats['percentile']:.1f}% | {stats['p_value']:.4f} |"
        )
    return "\n".join(lines) + "\n"
