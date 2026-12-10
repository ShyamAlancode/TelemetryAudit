"""Run every model under every metric and build the inflation table."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from .data.base import Series
from .metrics import auc_pr, merge_counts, oracle_f1, series_counts, summarize_counts
from .models.base import Detector

ModelFactory = Callable[[int], Detector]  # seed -> fresh detector

METRIC_COLS = [
    "pw_f1", "pa_f1", "pa_inflation", "ev_precision", "ev_recall", "ev_f1",
    "fa_per_1k", "auc_pr", "oracle_pw_f1", "oracle_pa_f1",
]


def evaluate_model(
    factory: ModelFactory,
    series_list: Sequence[Series],
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, float]:
    """Fit one fresh detector per series (as Telemanom does), score, threshold, evaluate."""
    counts, aps, o_pw, o_pa = [], [], [], []
    for i, s in enumerate(series_list):
        det = factory(seed)
        det.fit(s)
        scores = det.score(s.test, context=s.train)
        pred = det.predict(s, scores)
        counts.append(series_counts(s.labels, pred))
        ap = auc_pr(s.labels, scores)
        if not np.isnan(ap):
            aps.append(ap)
            pw, pa = oracle_f1(s.labels, scores)
            o_pw.append(pw)
            o_pa.append(pa)
        if progress:
            progress(f"    [{i + 1}/{len(series_list)}] {s.name}")
    out = summarize_counts(merge_counts(counts))
    out["auc_pr"] = float(np.mean(aps)) if aps else float("nan")
    out["oracle_pw_f1"] = float(np.mean(o_pw)) if o_pw else float("nan")
    out["oracle_pa_f1"] = float(np.mean(o_pa)) if o_pa else float("nan")
    return out


def run_experiment(
    series_list: Sequence[Series],
    factories: dict[str, ModelFactory],
    seeds: Sequence[int] = (0,),
    verbose: bool = True,
) -> pd.DataFrame:
    """Returns one row per (model, seed)."""
    rows = []
    for name, factory in factories.items():
        for seed in seeds:
            t0 = time.time()
            if verbose:
                print(f"== {name} (seed {seed})")
            res = evaluate_model(factory, series_list, seed, print if verbose else None)
            res.update(model=name, seed=seed, seconds=round(time.time() - t0, 1))
            rows.append(res)
    cols = ["model", "seed", *METRIC_COLS, "pw_precision", "pw_recall",
            "pa_precision", "pa_recall", "seconds"]
    return pd.DataFrame(rows)[cols]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample std (ddof=1) over seeds, one row per model (order preserved)."""
    g = df.groupby("model", sort=False)[METRIC_COLS]
    mean = g.mean()
    std = g.std(ddof=1).fillna(0.0)
    out = mean.copy()
    for c in METRIC_COLS:
        out[c + "_std"] = std[c]
    return out.reset_index()
