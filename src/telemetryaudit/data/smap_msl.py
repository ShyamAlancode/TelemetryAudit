"""Loader for the NASA SMAP / MSL telemetry data released with Telemanom.

Expected directory layout (as in the archive linked from the Telemanom repository)::

    <root>/
      labeled_anomalies.csv
      train/<chan_id>.npy      shape (T_train, D)
      test/<chan_id>.npy       shape (T_test,  D)

Column 0 is the telemetry value; the rest are encoded commands. ``anomaly_sequences`` in
the CSV is a Python-style list of ``[start, end]`` index pairs into the test array
(end inclusive).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Series


def _find_paths(root: str | Path) -> tuple[Path, Path]:
    """Return (csv_path, arrays_root) supporting both Telemanom and Kaggle layouts."""
    root = Path(root)
    cands = (root, root / "data", root / "data" / "data")
    csv_path = next((c / "labeled_anomalies.csv" for c in cands if (c / "labeled_anomalies.csv").exists()), None)
    arrays_root = next((c for c in cands if (c / "train").is_dir() and (c / "test").is_dir()), None)
    if csv_path is None or arrays_root is None:
        raise FileNotFoundError(
            f"Could not find labeled_anomalies.csv and train/test dirs under '{root}'. "
            "Download and unzip the SMAP/MSL archive (see scripts/download_smap_msl.sh) "
            "and pass its folder."
        )
    return csv_path, arrays_root


def load_smap_msl(
    root: str | Path,
    spacecraft: str | None = None,
    channels: list[str] | None = None,
    limit: int | None = None,
    dedup_channels: bool = False,
) -> list[Series]:
    """Load channels. ``spacecraft`` in {"SMAP", "MSL", None(both)}."""
    csv_path, arrays_root = _find_paths(root)
    df = pd.read_csv(csv_path)
    if spacecraft is not None:
        df = df[df["spacecraft"].str.upper() == spacecraft.upper()]
    if channels is not None:
        df = df[df["chan_id"].isin(channels)]
    if dedup_channels:
        # Merge anomaly_sequences across duplicate chan_id rows (e.g. P-2) into a union.
        grouped = []
        for cid, grp in df.groupby("chan_id", sort=False):
            first = grp.iloc[0].copy()
            seqs = []
            for raw in grp["anomaly_sequences"]:
                seqs.extend(ast.literal_eval(raw))
            first["anomaly_sequences"] = repr(seqs)
            grouped.append(first)
        df = pd.DataFrame(grouped).reset_index(drop=True)
    if limit is not None:
        df = df.head(limit)
    if df.empty:
        raise ValueError("No channels matched the requested filters.")

    out: list[Series] = []
    for _, row in df.iterrows():
        cid = row["chan_id"]
        train = np.load(arrays_root / "train" / f"{cid}.npy")
        test = np.load(arrays_root / "test" / f"{cid}.npy")
        labels = np.zeros(len(test), dtype=np.int8)
        for a, b in ast.literal_eval(row["anomaly_sequences"]):
            labels[int(a) : int(b) + 1] = 1
        out.append(
            Series(
                name=str(cid),
                train=train,
                test=test,
                labels=labels,
                target_cols=(0,),
                meta={"spacecraft": row["spacecraft"], "class": row.get("class", "")},
            )
        )
    return out
