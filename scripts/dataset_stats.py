"""Print SMAP and MSL dataset statistics (channels, steps, segments, positional skew)."""

from __future__ import annotations

import argparse

from telemetryaudit.data import load_smap_msl
from telemetryaudit.metrics import segments


def summarize(data_root: str, spacecraft: str, dedup: bool = True) -> None:
    series = load_smap_msl(data_root, spacecraft=spacecraft, dedup_channels=dedup)
    n_steps = sum(len(s.test) for s in series)
    n_anom = sum(int(s.labels.sum()) for s in series)
    n_segs = sum(len(segments(s.labels)) for s in series)
    late_anom = sum(int(s.labels[len(s.labels) // 2 :].sum()) for s in series)
    print(
        f"{spacecraft} (dedup={dedup}): {len(series)} series ({len({s.name for s in series})} unique), "
        f"{n_steps:,} test steps, {n_anom:,} anomalous ({100 * n_anom / n_steps:.2f}%), "
        f"{n_segs} segments, {100 * late_anom / n_anom:.1f}% anomalous steps in second half"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="archive")
    args = ap.parse_args()
    summarize(args.data_root, "SMAP", dedup=True)
    summarize(args.data_root, "SMAP", dedup=False)
    summarize(args.data_root, "MSL", dedup=True)


if __name__ == "__main__":
    main()
