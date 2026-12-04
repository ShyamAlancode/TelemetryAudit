"""Nonparametric dynamic thresholding, re-implemented from the description in
Hundman et al., KDD 2018 (Telemanom, arXiv:1802.04431).

This is a *re-implementation from the paper*, not a port of the reference code. Details
the paper leaves open (merge distance, windowing, z range) are explicit parameters.

Idea
----
1. For candidate thresholds eps = mu + z*sigma (z in ``z_range``), compute how much the
   mean and std of the errors would drop if the points above eps were removed, and
   penalise by the number of flagged points and the number of flagged sequences:

       s(eps) = (dmu/mu + dsigma/sigma) / (|e_a| + |E_seq|^2)

   Pick the eps with the best score.
2. Anomaly pruning: sort the max error of each flagged sequence in descending order and
   append the largest normal error. If the relative drop between consecutive maxima
   never exceeds ``p`` after some point, the sequences from there on are reclassified
   as normal.
"""

from __future__ import annotations

import numpy as np

DEFAULT_Z = np.arange(2.5, 12.01, 0.5)


def _groups(idx: np.ndarray, gap: int) -> list[np.ndarray]:
    """Split sorted indices into groups where consecutive points are <= ``gap`` apart."""
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > gap) + 1
    return np.split(idx, breaks)


def find_epsilon(
    e: np.ndarray, z_range: np.ndarray = DEFAULT_Z, merge_gap: int = 10
) -> float | None:
    """Best threshold per the paper's criterion, or None if nothing qualifies."""
    mu, sd = float(e.mean()), float(e.std())
    if sd <= 0:
        return None
    best_eps, best_score = None, -np.inf
    for z in z_range:
        eps = mu + z * sd
        above = np.flatnonzero(e > eps)
        if above.size == 0:
            break  # larger z can only flag fewer points
        below = e[e <= eps]
        if below.size < 2:
            continue
        d_mu = (mu - float(below.mean())) / mu if mu > 0 else 0.0
        d_sd = (sd - float(below.std())) / sd
        n_seq = len(_groups(above, merge_gap))
        score = (d_mu + d_sd) / (above.size + n_seq**2)
        if score > best_score:
            best_eps, best_score = eps, score
    return best_eps


def dynamic_threshold(
    errors: np.ndarray,
    p: float = 0.13,
    z_range: np.ndarray = DEFAULT_Z,
    merge_gap: int = 10,
    window: int | None = None,
) -> np.ndarray:
    """Return a 0/1 alarm vector from a (smoothed) error series.

    ``window``: if given, thresholds are computed independently on consecutive
    non-overlapping windows of that length (the original method works per batch);
    otherwise on the whole series.
    """
    e_all = np.nan_to_num(np.asarray(errors, dtype=np.float64))
    pred = np.zeros(len(e_all), dtype=np.int8)
    bounds = (
        [(0, len(e_all))]
        if window is None or window >= len(e_all)
        else [(i, min(i + window, len(e_all))) for i in range(0, len(e_all), window)]
    )
    for lo, hi in bounds:
        e = e_all[lo:hi]
        if len(e) < 10:
            continue
        eps = find_epsilon(e, z_range, merge_gap)
        if eps is None:
            continue
        groups = _groups(np.flatnonzero(e > eps), merge_gap)
        if not groups:
            continue
        spans = [(int(g[0]), int(g[-1])) for g in groups]
        maxes = np.array([e[a : b + 1].max() for a, b in spans])
        normal = e[e <= eps]
        normal_max = float(normal.max()) if normal.size else 0.0

        order = np.argsort(-maxes)
        sorted_max = np.concatenate([maxes[order], [normal_max]])
        with np.errstate(divide="ignore", invalid="ignore"):
            drops = np.where(sorted_max[:-1] > 0, (sorted_max[:-1] - sorted_max[1:]) / sorted_max[:-1], 0.0)
        big = np.flatnonzero(drops > p)
        if big.size == 0:
            continue  # no clear separation: reclassify everything as normal
        for k in order[: big[-1] + 1]:
            a, b = spans[k]
            pred[lo + a : lo + b + 1] = 1
    return pred
