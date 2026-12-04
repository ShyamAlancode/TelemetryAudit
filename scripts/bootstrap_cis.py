"""Compute 95% channel-level bootstrap CIs and raw segment counts for SMAP/MSL."""

from __future__ import annotations

import argparse

from telemetryaudit.data import load_smap_msl
from telemetryaudit.metrics import (
    bootstrap_channel_ci,
    merge_counts,
    series_counts,
    summarize_counts,
)
from telemetryaudit.models import MODEL_REGISTRY, torch_available


def run_dataset(data_root: str, spacecraft: str, threshold_mode: str = "auto", seed: int = 0):
    series = load_smap_msl(data_root, spacecraft=spacecraft)
    models = ["random", "persistence", "zscore", "ewma", "iforest"]
    if torch_available():
        models.append("telemanom")
    print(f"\n### {spacecraft} ({len(series)} series, threshold={threshold_mode})")
    print("| Model | PW F1 (95% CI) | PA F1 (95% CI) | Ev F1 (95% CI) | True hits | Pred hits |")
    print("|---|---|---|---|---:|---:|")
    for name in models:
        cls = MODEL_REGISTRY[name]
        counts = []
        for s in series:
            det = cls(seed=seed, threshold_mode=threshold_mode).fit(s)
            sc = det.score(s.test, context=s.train)
            pred = det.predict(s, sc)
            counts.append(series_counts(s.labels, pred))
        tot = merge_counts(counts)
        obs = summarize_counts(tot)
        ci = bootstrap_channel_ci(counts, n_boot=1000, seed=seed)

        def fmt(k):
            lo, hi = ci[k]
            return f"{obs[k]:.3f} [{lo:.3f}, {hi:.3f}]"

        print(
            f"| {name} | {fmt('pw_f1')} | {fmt('pa_f1')} | {fmt('ev_f1')} | "
            f"{tot['ev_true_hit']}/{tot['ev_true_total']} | "
            f"{tot['ev_pred_hit']}/{tot['ev_pred_total']} |"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="archive")
    ap.add_argument("--threshold", default="auto", choices=["auto", "quantile", "dynamic"])
    args = ap.parse_args()
    for sc in ("SMAP", "MSL"):
        run_dataset(args.data_root, sc, threshold_mode=args.threshold)


if __name__ == "__main__":
    main()
