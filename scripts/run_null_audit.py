"""Run circular-shift null audit (global & max_shift, Seed 0) on SMAP & MSL and plot chart."""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from telemetryaudit.audit import null_audit
from telemetryaudit.data import load_smap_msl
from telemetryaudit.models import MODEL_REGISTRY, torch_available


def audit_dataset(
    data_root: str,
    spacecraft: str,
    n_shifts: int = 1000,
    seed: int = 0,
    max_shift: int | None = None,
):
    series = load_smap_msl(data_root, spacecraft=spacecraft)
    models = [
        "random", "positional", "always_on", "late_only",
        "persistence", "zscore", "ewma", "iforest",
    ]
    if torch_available():
        models.append("telemanom")
    y_trues = [s.labels for s in series]
    results = {}
    for name in models:
        cls = MODEL_REGISTRY[name]
        preds = []
        for s in series:
            det = cls(seed=seed).fit(s)
            sc = det.score(s.test, context=s.train)
            preds.append(det.predict(s, sc))
        results[name] = null_audit(
            y_trues,
            preds,
            n_shifts=n_shifts,
            seed=seed,
            metrics=("pw_f1", "pa_f1", "ev_f1", "w_ev_f1"),
            max_shift=max_shift,
        )
    return models, results


def _print_table(title: str, smap_models, smap_res, msl_models, msl_res):
    print(f"\n### {title}")
    print(
        "| Dataset | Model | PW F1 (Obs / Null / p) | PA F1 (Obs / Null / p) "
        "| wEvent F1 (Obs / Null / p) |"
    )
    print("|---|---|---|---|---|")
    for sc, models, res in [("SMAP", smap_models, smap_res), ("MSL", msl_models, msl_res)]:
        for m in models:
            r = res[m]
            cells = [
                f"{r[k]['observed']:.3f} / {r[k]['null_mean']:.3f} ± {r[k]['null_std']:.3f} "
                f"/ {r[k]['p_value']:.3f}"
                for k in ("pw_f1", "pa_f1", "w_ev_f1")
            ]
            print(f"| {sc} | {m} | {' | '.join(cells)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="archive")
    ap.add_argument("--n-shifts", type=int, default=1000)
    ap.add_argument("--max-shift", type=int, default=500, help="local shift bound for second audit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/null_audit_chart.png")
    args = ap.parse_args()

    smap_models, smap_res = audit_dataset(args.data_root, "SMAP", args.n_shifts, args.seed)
    msl_models, msl_res = audit_dataset(args.data_root, "MSL", args.n_shifts, args.seed)
    _print_table(
        f"Global Circular-Shift Null Audit ({args.n_shifts} shifts, Seed {args.seed} only)",
        smap_models, smap_res, msl_models, msl_res,
    )

    smap_loc_m, smap_loc_r = audit_dataset(
        args.data_root, "SMAP", args.n_shifts, args.seed, max_shift=args.max_shift
    )
    msl_loc_m, msl_loc_r = audit_dataset(
        args.data_root, "MSL", args.n_shifts, args.seed, max_shift=args.max_shift
    )
    _print_table(
        f"Local Circular-Shift Null Audit (max_shift={args.max_shift}, {args.n_shifts} shifts, Seed {args.seed})",
        smap_loc_m, smap_loc_r, msl_loc_m, msl_loc_r,
    )

    panels = [
        ("SMAP PA-F1", smap_models, smap_res, "pa_f1"),
        ("SMAP wEvent-F1", smap_models, smap_res, "w_ev_f1"),
        ("MSL PA-F1", msl_models, msl_res, "pa_f1"),
        ("MSL wEvent-F1", msl_models, msl_res, "w_ev_f1"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0), sharex=True, sharey=True)
    w = 0.35
    for ax, (title, models, res, metric) in zip(axes.ravel(), panels):
        x = np.arange(len(models))
        obs = [res[m][metric]["observed"] for m in models]
        null = [res[m][metric]["null_mean"] for m in models]
        std = [res[m][metric]["null_std"] for m in models]
        ps = [res[m][metric]["p_value"] for m in models]
        ax.bar(x - w / 2, obs, w, label="Observed", color="#4c78a8")
        ax.bar(x + w / 2, null, w, yerr=std, capsize=2, label=f"Null ({args.n_shifts} shifts)", color="#bab0ac")
        for i, (o, p) in enumerate(zip(obs, ps)):
            tag = "n.s." if p > 0.05 else f"p={p:.3f}"
            color = "#e45756" if p > 0.05 else "#333"
            ax.text(x[i] - w / 2, o + 0.03, tag, ha="center", va="bottom",
                    fontsize=7, color=color, fontweight="bold" if p > 0.05 else "normal")
        ax.set_title(title)
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xticks(np.arange(len(smap_models)))
        ax.set_xticklabels(smap_models, rotation=25)
    axes[0, 0].set_ylabel("F1 score")
    axes[1, 0].set_ylabel("F1 score")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Observed vs. Circular-Shift Null (Seed {args.seed}; n.s. = p > 0.05)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
