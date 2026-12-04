"""Replay demo: stream a channel point by point and print alert start/clear events.

Note: for threshold-based detectors the alarm decision is causal, so this is equivalent
to online operation. Telemanom's dynamic thresholding is computed over the whole series
(as in offline evaluation), so replaying it shows the *offline* alarms in order.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from .data.base import Series
from .models.base import Detector


def replay(
    series: Series,
    detector: Detector,
    delay: float = 0.0,
    out: Callable[[str], None] = print,
    max_events: int | None = None,
) -> dict[str, int]:
    scores = detector.score(series.test, context=series.train)
    pred = detector.predict(series, scores)
    in_alert, alerts, printed = False, 0, 0
    for t in range(len(series.test)):
        if delay:
            time.sleep(delay)
        if pred[t] and not in_alert:
            in_alert, alerts = True, alerts + 1
            real = bool(series.labels[t : t + 50].any())
            out(f"[t={t:6d}] ALERT  score={scores[t]:.3f}  (true anomaly nearby: {real})")
            printed += 1
        elif not pred[t] and in_alert:
            in_alert = False
            out(f"[t={t:6d}] clear")
        if max_events is not None and printed >= max_events:
            break
    n_true = int(np.sum(np.diff(np.concatenate(([0], series.labels, [0]))) == 1))
    out(f"-- {series.name}: {alerts} alert(s), {n_true} annotated anomaly segment(s)")
    return {"alerts": alerts, "true_segments": n_true}
