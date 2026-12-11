"""Markdown tables and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data.base import Series
from .metrics import segments, skill_score

TABLE_COLS = [
    ("pw_f1", "Point F1"),
    ("pa_f1", "Point-adj F1"),
    ("pa20_f1", "PA%20 F1"),
    ("pa50_f1", "PA%50 F1"),
    ("pa_k_auc", "PA%K AUC"),
    ("pa_inflation", "Inflation (PA - PW)"),
    ("ev_precision", "Event P"),
    ("ev_recall", "Event R"),
    ("ev_f1", "Event F1"),
    ("w_ev_precision", "wEvent P"),
    ("w_ev_recall", "wEvent R"),
    ("w_ev_f1", "wEvent F1"),
    ("fa_per_1k", "False alarms /1k"),
    ("auc_pr", "AUC-PR"),
]


def _fmt(mean: float, std: float, digits: int = 3) -> str:
    if np.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f}" if std < 5e-4 else f"{mean:.{digits}f} ± {std:.{digits}f}"


def to_markdown(agg: pd.DataFrame, title: str = "") -> str:
    head = ["Model"] + [label for _, label in TABLE_COLS]
    refs = {
        ref: agg.loc[agg["model"] == ref].iloc[0]
        for ref in ("always_on", "late_only")
        if ref in agg["model"].values
    }
    for ref in refs:
        head.extend([f"wEv Skill({ref})", f"AUC-PR Skill({ref})"])
    lines = []
    if title:
        lines.append(f"### {title}\n")
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join(["---"] * len(head)) + "|")
    for _, r in agg.iterrows():
        cells = [r["model"]] + [
            _fmt(r[c], r.get(c + "_std", 0.0), 2 if c == "fa_per_1k" else 3)
            for c, _ in TABLE_COLS
        ]
        for ref_row in refs.values():
            wev_s = skill_score(float(r["w_ev_f1"]), float(ref_row["w_ev_f1"]))
            apr_s = skill_score(float(r["auc_pr"]), float(ref_row["auc_pr"]))
            cells.extend([
                "n/a" if np.isnan(wev_s) else f"{wev_s:+.3f}",
                "n/a" if np.isnan(apr_s) else f"{apr_s:+.3f}",
            ])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot_inflation(agg: pd.DataFrame, path: str | Path, title: str = "") -> None:
    """Grouped bars: point-wise vs point-adjusted vs event-wise F1 for every model."""
    models = agg["model"].tolist()
    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(models) + 2), 4.2))
    for off, col, label, color in [
        (-w, "pw_f1", "Point-wise F1", "#4c78a8"),
        (0, "pa_f1", "Point-adjusted F1", "#e45756"),
        (w, "ev_f1", "Event-wise F1", "#54a24b"),
    ]:
        ax.bar(x + off, agg[col], w, yerr=agg.get(col + "_std"), label=label, color=color,
               capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(title or "Same detections, different metric")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_replay(series: Series, scores: np.ndarray, pred: np.ndarray, path: str | Path) -> None:
    """Signal with true anomalies (shaded red) and alarms (black ticks), plus scores."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    sig = series.test[:, series.target_cols[0]]
    a1.plot(sig, lw=0.8, color="#333")
    for s, e in segments(series.labels):
        a1.axvspan(s, e + 1, color="#e45756", alpha=0.25, lw=0)
    for s, e in segments(pred):
        a1.plot([s, e], [sig.min(), sig.min()], color="black", lw=3)
    a1.set_title(f"{series.name}: red = true anomaly, black bar = alarm")
    a2.plot(scores, lw=0.8, color="#4c78a8")
    a2.set_ylabel("score")
    a2.set_xlabel("test time step")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
