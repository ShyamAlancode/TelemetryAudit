"""Plot observed vs. circular-shift null (1,000 shifts) PA-F1 and Event-F1 on SMAP & MSL."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["random", "persistence", "zscore", "ewma", "iforest", "telemanom"]

# Observed and 1,000-shift null (mean, std) from Colab Cell 4
DATA = {
    "SMAP PA-F1": {
        "obs": [0.958, 0.855, 0.864, 0.577, 0.628, 0.069],
        "null": [0.958, 0.758, 0.716, 0.467, 0.456, 0.004],
        "std": [0.005, 0.040, 0.056, 0.047, 0.061, 0.006],
        "p": [0.588, 0.001, 0.001, 0.004, 0.001, 0.001],
    },
    "SMAP Event-F1": {
        "obs": [0.232, 0.480, 0.298, 0.399, 0.329, 0.350],
        "null": [0.233, 0.294, 0.193, 0.148, 0.163, 0.010],
        "std": [0.010, 0.026, 0.023, 0.052, 0.028, 0.015],
        "p": [0.562, 0.001, 0.001, 0.001, 0.001, 0.001],
    },
    "MSL PA-F1": {
        "obs": [0.845, 0.623, 0.551, 0.530, 0.410, 0.363],
        "null": [0.843, 0.472, 0.572, 0.398, 0.317, 0.087],
        "std": [0.040, 0.058, 0.075, 0.045, 0.036, 0.076],
        "p": [0.520, 0.001, 0.660, 0.001, 0.001, 0.001],
    },
    "MSL Event-F1": {
        "obs": [0.195, 0.239, 0.401, 0.195, 0.444, 0.375],
        "null": [0.191, 0.124, 0.207, 0.130, 0.257, 0.052],
        "std": [0.022, 0.027, 0.075, 0.026, 0.053, 0.041],
        "p": [0.436, 0.001, 0.002, 0.003, 0.001, 0.001],
    },
}


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True, sharey=True)
    x = np.arange(len(MODELS))
    w = 0.35
    for ax, (title, d) in zip(axes.ravel(), DATA.items()):
        ax.bar(x - w / 2, d["obs"], w, label="Observed", color="#4c78a8")
        ax.bar(x + w / 2, d["null"], w, yerr=d["std"], capsize=2,
               label="Null (1,000 shifts)", color="#bab0ac")
        for i, (obs, p) in enumerate(zip(d["obs"], d["p"])):
            tag = "n.s." if p > 0.05 else f"p={p:.3f}"
            color = "#e45756" if p > 0.05 else "#333"
            ax.text(x[i] - w / 2, obs + 0.03, tag, ha="center", va="bottom",
                    fontsize=7, color=color, fontweight="bold" if p > 0.05 else "normal")
        ax.set_title(title)
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=20)
    axes[0, 0].set_ylabel("F1 score")
    axes[1, 0].set_ylabel("F1 score")
    axes[0, 1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Observed vs. Circular-Shift Null (n.s. = p > 0.05)", fontsize=11)
    fig.tight_layout()
    fig.savefig("docs/null_audit_chart.png", dpi=160)
    plt.close(fig)
    print("Saved docs/null_audit_chart.png")


if __name__ == "__main__":
    main()
