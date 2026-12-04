"""TelemetryAudit: honest re-evaluation of spacecraft telemetry anomaly detection."""

from .data.base import Series
from .metrics import (
    evaluate_predictions,
    point_adjust,
    segments,
    series_counts,
    summarize_counts,
)

__version__ = "0.1.0"
__all__ = [
    "Series",
    "evaluate_predictions",
    "point_adjust",
    "segments",
    "series_counts",
    "summarize_counts",
]
