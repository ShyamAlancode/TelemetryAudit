"""Run every model under every metric and build the inflation table."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .data.base import Series
from .metrics import (
    auc_pr,
    merge_counts,
    oracle_f1,
    pa_k_auc,
    series_counts,
    summarize_counts,
)
from .models.base import Detector

ModelFactory = Callable[[int], Detector]  # seed -> fresh detector

METRIC_COLS = [
    "pw_f1", "pa_f1", "pa20_f1", "pa50_f1", "pa_k_auc", "pa_inflation",
    "ev_precision", "ev_recall", "ev_f1",
    "w_ev_precision", "w_ev_recall", "w_ev_f1",
    "fa_per_1k", "auc_pr", "oracle_pw_f1", "oracle_pa_f1",
]


def evaluate_model(
    factory: ModelFactory,
    series_list: Sequence[Series],
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
    save_preds_dir: str | Path | None = None,
) -> dict[str, float]:
    """Fit one fresh detector per series (as Telemanom does), score, threshold, evaluate."""
    counts, aps, o_pw, o_pa, preds_all = [], [], [], [], []
    pdir = Path(save_preds_dir) if save_preds_dir is not None else None
    if pdir is not None:
        pdir.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(series_list):
        det = factory(seed)
        det.fit(s)
        scores = det.score(s.test, context=s.train)
        pred = det.predict(s, scores)
        preds_all.append(pred)
        if pdir is not None:
            np.save(pdir / f"{s.name}.npy", pred)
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
    out["pa_k_auc"] = pa_k_auc([s.labels for s in series_list], preds_all)
    out["auc_pr"] = float(np.mean(aps)) if aps else float("nan")
    out["oracle_pw_f1"] = float(np.mean(o_pw)) if o_pw else float("nan")
    out["oracle_pa_f1"] = float(np.mean(o_pa)) if o_pa else float("nan")
    return out


def run_experiment(
    series_list: Sequence[Series],
    factories: dict[str, ModelFactory],
    seeds: Sequence[int] = (0,),
    verbose: bool = True,
    save_preds_root: str | Path | None = None,
) -> pd.DataFrame:
    """Returns one row per (model, seed)."""
    rows = []
    if save_preds_root is not None:
        ldir = Path(save_preds_root) / "labels"
        ldir.mkdir(parents=True, exist_ok=True)
        for s in series_list:
            np.save(ldir / f"{s.name}.npy", s.labels)
    for name, factory in factories.items():
        for seed in seeds:
            t0 = time.time()
            if verbose:
                print(f"== {name} (seed {seed})")
            pdir = Path(save_preds_root) / "preds" / f"{name}_seed{seed}" if save_preds_root else None
            res = evaluate_model(
                factory, series_list, seed, print if verbose else None, save_preds_dir=pdir
            )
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
