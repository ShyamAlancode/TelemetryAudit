"""Plot Point-adjusted F1 vs. Point-wise F1 vs. Event F1 across random alarm rates."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from telemetryaudit.data import load_smap_msl
from telemetryaudit.metrics import evaluate_predictions

RATES = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def sweep(series_list, rates=RATES, seeds=(0, 1, 2, 3, 4)):
    labels_list = [s.labels for s in series_list]
    rows = {k: [] for k in ("pa_f1", "pw_f1", "ev_f1")}
    stds = {k: [] for k in ("pa_f1", "pw_f1", "ev_f1")}
    for p in rates:
        per_seed = {k: [] for k in ("pa_f1", "pw_f1", "ev_f1")}
        for sd in seeds:
            rng = np.random.default_rng(sd)
            preds = [(rng.random(len(y)) < p).astype(np.int8) for y in labels_list]
            m = evaluate_predictions(labels_list, preds)
            for k in per_seed:
                per_seed[k].append(m[k])
        for k in rows:
            rows[k].append(float(np.mean(per_seed[k])))
            stds[k].append(float(np.std(per_seed[k])))
    return rows, stds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="archive")
    ap.add_argument("--out", default="docs/random_rate_curve.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, sc, title in [
        (axes[0], "SMAP", "SMAP (55 rows, 54 unique)"),
        (axes[1], "MSL", "MSL (27 series)"),
    ]:
        series = load_smap_msl(args.data_root, spacecraft=sc)
        rows, stds = sweep(series)
        x = np.array(RATES) * 100.0
        for key, label, color in [
            ("pa_f1", "Point-adjusted F1", "#e45756"),
            ("ev_f1", "Event-wise F1", "#54a24b"),
            ("pw_f1", "Point-wise F1", "#4c78a8"),
        ]:
            y = np.array(rows[key])
            sd = np.array(stds[key])
            ax.plot(x, y, marker="o", lw=2, label=label, color=color)
            ax.fill_between(x, np.clip(y - sd, 0, 1), np.clip(y + sd, 0, 1), color=color, alpha=0.18)
        ax.axvline(0.5, color="#666", ls="--", lw=1, label="0.5% (q=0.995)")
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r:g}%" for r in x], fontsize=8)
        ax.set_xlabel("Random alarm rate")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("F1 score (mean ± std, 5 seeds)")
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("Random Detector Score vs. Alarm Rate (No Learning)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
