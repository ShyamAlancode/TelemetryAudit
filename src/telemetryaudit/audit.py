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
    max_shift: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compare observed metrics against ``n_shifts`` random circular shifts of ``y_pred_list``.

    If ``max_shift`` is given, offsets are drawn from ``[-max_shift, max_shift]`` (local
    circular shifts) rather than ``[0, len(p))`` to test sensitivity to positional
    concentration of anomalies. Note that the minimum achievable ``p_value`` is
    ``1 / (n_shifts + 1)`` (e.g., ``0.0010`` when ``n_shifts=1000``).
    """
    if n_shifts < 1:
        raise ValueError("n_shifts must be >= 1")
    if len(y_true_list) != len(y_pred_list):
        raise ValueError("y_true_list and y_pred_list must have the same length")

    y_trues = [(np.asarray(y) > 0).astype(np.int8) for y in y_true_list]
    y_preds = [(np.asarray(p) > 0).astype(np.int8) for p in y_pred_list]
    need_pak = any(m in {"pa20_f1", "pa50_f1"} for m in metrics)
    observed = evaluate_predictions(y_trues, y_preds, include_pak=need_pak)

    rng = np.random.default_rng(seed)
    null_samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_shifts):
        shifted = []
        for p in y_preds:
            if len(p) == 0:
                shifted.append(p)
            elif max_shift is not None:
                bound = min(int(max_shift), len(p) - 1)
                off = int(rng.integers(-bound, bound + 1)) if bound > 0 else 0
                shifted.append(circular_shift(p, off))
            else:
                shifted.append(circular_shift(p, int(rng.integers(0, len(p)))))
        res = evaluate_predictions(y_trues, shifted, include_pak=need_pak)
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


def positional_baseline(
    y_true_list: Sequence[np.ndarray],
    alarm_rate: float = 0.005,
    frac_start: float = 0.5,
    seed: int = 0,
) -> dict[str, float]:
    """Evaluate a positional-prior random baseline that only alarms after ``frac_start``.

    Tests whether concentrating random alarms in the late portion of each test series
    inflates metrics or beats uniform circular-shift nulls without any signal modeling.
    """
    rng = np.random.default_rng(seed)
    preds = []
    for y in y_true_list:
        n = len(y)
        p = np.zeros(n, dtype=np.int8)
        start = int(n * frac_start)
        if n > start:
            # Concentrate the same total expected alarm budget into [start, n)
            eff_rate = min(1.0, alarm_rate / max(1.0 - frac_start, 1e-6))
            p[start:] = (rng.random(n - start) < eff_rate).astype(np.int8)
        preds.append(p)
    return evaluate_predictions(y_true_list, preds)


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
