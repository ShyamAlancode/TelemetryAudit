"""Evaluation metrics: inflated (point-adjust) and honest (point-wise, event-wise, false alarms).

Conventions
-----------
* ``y_true`` / ``y_pred`` are 1-D 0/1 arrays over the *test* portion of a series.
* A *segment* is a maximal run of consecutive 1s.
* Counts are computed per series and then summed (micro-averaged) across series,
  so long channels weigh more than short ones.

Metrics
-------
point-wise F1      Standard F1 over individual time steps.
point-adjusted F1  If *any* point inside a true anomaly segment is flagged, the whole
                   segment counts as detected (all its points become true positives).
                   This is the "point-adjust" protocol criticised in the literature
                   because it rewards even scattered random alarms.
event-wise P/R/F1  Recall   = true segments with >= 1 flagged point / true segments.
                   Precision = predicted segments overlapping a true segment / predicted
                   segments.
false alarms /1k   Predicted segments that overlap no true segment, per 1,000 test steps.
AUC-PR             Threshold-free average precision of the raw scores (per series,
                   then averaged over series that contain anomalies).
oracle F1          Best F1 over a grid of score thresholds *using the labels* (an upper
                   bound that shows how much of a score is threshold luck).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score

COUNT_KEYS = (
    "pw_tp", "pw_fp", "pw_fn",
    "pa_tp", "pa_fp", "pa_fn",
    "pa20_tp", "pa20_fp", "pa20_fn",
    "pa50_tp", "pa50_fp", "pa50_fn",
    "ev_true_total", "ev_true_hit", "ev_true_weighted_hit",
    "ev_pred_total", "ev_pred_hit",
    "ev_pred_weighted_hit",
    "n_steps",
)


def segments(labels: Sequence[int] | np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) index pairs, end inclusive, for each run of 1s."""
    y = (np.asarray(labels) > 0).astype(np.int8)
    if y.size == 0:
        return []
    d = np.diff(np.concatenate(([0], y, [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def point_adjust(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Point-adjust protocol: one hit inside a true segment credits the whole segment."""
    p = (np.asarray(y_pred) > 0).copy()
    for s, e in segments(y_true):
        if p[s : e + 1].any():
            p[s : e + 1] = True
    return p.astype(np.int8)


def point_adjust_k(y_true: np.ndarray, y_pred: np.ndarray, k: float = 0.2) -> np.ndarray:
    """PA%K protocol (Kim et al., AAAI 2022): credit segment only if >= k fraction is flagged.

    ``k`` in (0, 1]: ``k=1.0`` recovers point-wise evaluation; small ``k`` approaches
    standard point-adjust while requiring non-trivial coverage within each anomaly.
    """
    if not 0.0 < k <= 1.0:
        raise ValueError(f"k must be in (0, 1], got {k}")
    p = (np.asarray(y_pred) > 0).copy()
    for s, e in segments(y_true):
        seg = p[s : e + 1]
        if seg.mean() >= k:
            p[s : e + 1] = True
    return p.astype(np.int8)


def pa_k_f1(
    y_true_list: Sequence[np.ndarray],
    y_pred_list: Sequence[np.ndarray],
    k: float = 0.2,
) -> float:
    """Micro-averaged PA%K F1 across a sequence of series."""
    tp = fp = fn = 0
    for y, p in zip(y_true_list, y_pred_list):
        ya = (np.asarray(y) > 0).astype(np.int8)
        pa = point_adjust_k(ya, p, k=k)
        c_tp, c_fp, c_fn = _point_counts(ya, pa)
        tp += c_tp
        fp += c_fp
        fn += c_fn
    return _prf(tp, fp, fn)[2]


def pa_k_auc(
    y_true_list: Sequence[np.ndarray],
    y_pred_list: Sequence[np.ndarray],
    ks: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> float:
    """Area under the PA%K F1 curve (Kim et al., AAAI 2022) across K in [0, 1]."""
    ys = [(np.asarray(y) > 0).astype(np.int8) for y in y_true_list]
    ps = [(np.asarray(p) > 0).astype(np.int8) for p in y_pred_list]
    f1s = []
    for k in ks:
        tp = fp = fn = 0
        for y, p in zip(ys, ps):
            adj = point_adjust(y, p) if k == 0.0 else point_adjust_k(y, p, k=k)
            c_tp, c_fp, c_fn = _point_counts(y, adj)
            tp += c_tp
            fp += c_fp
            fn += c_fn
        f1s.append(_prf(tp, fp, fn)[2])
    # Manual trapezoidal rule for NumPy 1.x / 2.x compatibility
    area = 0.0
    for i in range(len(ks) - 1):
        area += 0.5 * (f1s[i] + f1s[i + 1]) * (ks[i + 1] - ks[i])
    return float(area)


def f1_from_pr(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, f1_from_pr(p, r)


def _point_counts(y: np.ndarray, p: np.ndarray) -> tuple[int, int, int]:
    y = y > 0
    p = p > 0
    return int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum())


def series_counts(
    y_true: np.ndarray, y_pred: np.ndarray, include_pak: bool = True
) -> dict[str, int | float]:
    """Raw confusion-style counts for one series (so they can be summed across series)."""
    y = np.asarray(y_true).astype(np.int8)
    p = np.asarray(y_pred).astype(np.int8)
    if y.shape != p.shape:
        raise ValueError(f"shape mismatch: y_true {y.shape} vs y_pred {p.shape}")

    pw_tp, pw_fp, pw_fn = _point_counts(y, p)
    pa_tp, pa_fp, pa_fn = _point_counts(y, point_adjust(y, p))
    if include_pak:
        pa20_tp, pa20_fp, pa20_fn = _point_counts(y, point_adjust_k(y, p, k=0.2))
        pa50_tp, pa50_fp, pa50_fn = _point_counts(y, point_adjust_k(y, p, k=0.5))
    else:
        pa20_tp = pa20_fp = pa20_fn = 0
        pa50_tp = pa50_fp = pa50_fn = 0

    true_segs = segments(y)
    pred_segs = segments(p)
    true_hit = sum(1 for s, e in true_segs if p[s : e + 1].any())
    true_w_hit = float(sum(float(p[s : e + 1].mean()) for s, e in true_segs))
    pred_hit = sum(1 for s, e in pred_segs if y[s : e + 1].any())
    pred_w_hit = float(sum(float(y[s : e + 1].mean()) for s, e in pred_segs))

    return {
        "pw_tp": pw_tp, "pw_fp": pw_fp, "pw_fn": pw_fn,
        "pa_tp": pa_tp, "pa_fp": pa_fp, "pa_fn": pa_fn,
        "pa20_tp": pa20_tp, "pa20_fp": pa20_fp, "pa20_fn": pa20_fn,
        "pa50_tp": pa50_tp, "pa50_fp": pa50_fp, "pa50_fn": pa50_fn,
        "ev_true_total": len(true_segs), "ev_true_hit": true_hit,
        "ev_true_weighted_hit": true_w_hit,
        "ev_pred_total": len(pred_segs), "ev_pred_hit": pred_hit,
        "ev_pred_weighted_hit": pred_w_hit,
        "n_steps": int(y.size),
    }


def merge_counts(counts: Iterable[dict[str, int | float]]) -> dict[str, int | float]:
    total: dict[str, int | float] = {k: 0 for k in COUNT_KEYS}
    total["ev_true_weighted_hit"] = 0.0
    total["ev_pred_weighted_hit"] = 0.0
    for c in counts:
        for k in COUNT_KEYS:
            total[k] += c.get(k, 0)
    return total


def summarize_counts(c: dict[str, int | float]) -> dict[str, float]:
    pw_p, pw_r, pw_f = _prf(int(c["pw_tp"]), int(c["pw_fp"]), int(c["pw_fn"]))
    pa_p, pa_r, pa_f = _prf(int(c["pa_tp"]), int(c["pa_fp"]), int(c["pa_fn"]))
    _, _, pa20_f = _prf(int(c.get("pa20_tp", 0)), int(c.get("pa20_fp", 0)), int(c.get("pa20_fn", 0)))
    _, _, pa50_f = _prf(int(c.get("pa50_tp", 0)), int(c.get("pa50_fp", 0)), int(c.get("pa50_fn", 0)))
    ev_r = c["ev_true_hit"] / c["ev_true_total"] if c["ev_true_total"] else 0.0
    ev_p = c["ev_pred_hit"] / c["ev_pred_total"] if c["ev_pred_total"] else 0.0
    w_ev_r = (
        float(c.get("ev_true_weighted_hit", 0.0)) / c["ev_true_total"]
        if c["ev_true_total"]
        else 0.0
    )
    w_ev_p = (
        float(c.get("ev_pred_weighted_hit", 0.0)) / c["ev_pred_total"]
        if c["ev_pred_total"]
        else 0.0
    )
    false_segs = c["ev_pred_total"] - c["ev_pred_hit"]
    fa = 1000.0 * false_segs / c["n_steps"] if c["n_steps"] else 0.0
    return {
        "pw_precision": pw_p, "pw_recall": pw_r, "pw_f1": pw_f,
        "pa_precision": pa_p, "pa_recall": pa_r, "pa_f1": pa_f,
        "pa20_f1": pa20_f, "pa50_f1": pa50_f,
        "ev_precision": ev_p, "ev_recall": ev_r, "ev_f1": f1_from_pr(ev_p, ev_r),
        "w_ev_precision": w_ev_p, "w_ev_recall": w_ev_r,
        "w_ev_f1": f1_from_pr(w_ev_p, w_ev_r),
        "fa_per_1k": fa,
        "pa_inflation": pa_f - pw_f,
    }


def skill_score(score: float, ref: float) -> float:
    """Normalized skill over a reference baseline: (score - ref) / (1 - ref)."""
    if np.isnan(score) or np.isnan(ref) or ref >= 1.0:
        return float("nan")
    return float((score - ref) / (1.0 - ref))


def evaluate_predictions(
    y_true_list: Sequence[np.ndarray],
    y_pred_list: Sequence[np.ndarray],
    include_pak: bool = True,
) -> dict[str, float]:
    """Convenience: micro-aggregate metrics over a list of series."""
    return summarize_counts(
        merge_counts(
            series_counts(y, p, include_pak=include_pak)
            for y, p in zip(y_true_list, y_pred_list)
        )
    )


def bootstrap_channel_ci(
    counts: Sequence[dict[str, int]],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Bootstrap confidence intervals by resampling channels with replacement."""
    if not counts:
        return {}
    rng = np.random.default_rng(seed)
    n = len(counts)
    keys = (
        "pw_f1", "pa_f1", "pa20_f1", "pa50_f1", "pa_inflation",
        "ev_precision", "ev_recall", "ev_f1",
        "w_ev_precision", "w_ev_recall", "w_ev_f1", "fa_per_1k",
    )
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        res = summarize_counts(merge_counts(counts[i] for i in idx))
        for k in keys:
            samples[k].append(res[k])
    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = 100.0 * alpha, 100.0 * (1.0 - alpha)
    return {
        k: (float(np.percentile(v, lo_q)), float(np.percentile(v, hi_q)))
        for k, v in samples.items()
    }


def paired_bootstrap_diff(
    counts_a: Sequence[dict[str, int]],
    counts_b: Sequence[dict[str, int]],
    metric: str = "ev_f1",
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired channel-level bootstrap CI for ``metric(A) - metric(B)``."""
    if len(counts_a) != len(counts_b) or not counts_a:
        raise ValueError("counts_a and counts_b must be non-empty and have the same length")
    obs_diff = summarize_counts(merge_counts(counts_a))[metric] - summarize_counts(merge_counts(counts_b))[metric]
    rng = np.random.default_rng(seed)
    n = len(counts_a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a_val = summarize_counts(merge_counts(counts_a[i] for i in idx))[metric]
        b_val = summarize_counts(merge_counts(counts_b[i] for i in idx))[metric]
        diffs.append(a_val - b_val)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(diffs, 100.0 * alpha))
    hi = float(np.percentile(diffs, 100.0 * (1.0 - alpha)))
    return float(obs_diff), lo, hi


# --------------------------------------------------------------------------- threshold-free
def auc_pr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision of raw scores; NaN if the series has no anomalies."""
    y = (np.asarray(y_true) > 0).astype(int)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, np.nan_to_num(scores)))


def oracle_f1(
    y_true: np.ndarray, scores: np.ndarray, n_thresholds: int = 60
) -> tuple[float, float]:
    """Best (point-wise F1, point-adjusted F1) over a grid of thresholds.

    Uses labels to pick the threshold, so it is an optimistic upper bound, not a
    deployable detector. Useful to separate "bad score" from "bad threshold".
    """
    y = (np.asarray(y_true) > 0).astype(np.int8)
    s = np.nan_to_num(np.asarray(scores, dtype=float))
    if y.sum() == 0 or np.ptp(s) == 0:
        return 0.0, 0.0
    thresholds = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, n_thresholds)))
    best_pw = best_pa = 0.0
    for t in thresholds:
        p = (s >= t).astype(np.int8)
        best_pw = max(best_pw, _prf(*_point_counts(y, p))[2])
        best_pa = max(best_pa, _prf(*_point_counts(y, point_adjust(y, p)))[2])
    return best_pw, best_pa
