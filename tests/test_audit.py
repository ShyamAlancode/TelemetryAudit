import numpy as np

from telemetryaudit.audit import circular_shift, null_audit, positional_baseline
from telemetryaudit.metrics import evaluate_predictions


def _long_anomaly_series(n=20_000, length=400):
    y = np.zeros(n, dtype=np.int8)
    for s in (500, 2100, 5400, 8900, 11200, 14700, 17800):
        y[s : s + length] = 1
    return y


def test_circular_shift_preserves_alarm_count():
    rng = np.random.default_rng(0)
    p = (rng.random(5000) < 0.02).astype(np.int8)
    for off in (0, 1, 137, 4999, 5000, 12345):
        s = circular_shift(p, off)
        assert s.shape == p.shape
        assert int(s.sum()) == int(p.sum())


def test_random_predictions_high_pa_f1_but_nonsignificant_p():
    y = _long_anomaly_series()
    rng = np.random.default_rng(42)
    p = (rng.random(len(y)) < 0.01).astype(np.int8)
    obs = evaluate_predictions([y], [p])
    assert obs["pa_f1"] > 0.5
    res = null_audit([y], [p], n_shifts=200, seed=0)
    assert res["pa_f1"]["p_value"] > 0.05
    assert res["pw_f1"]["p_value"] > 0.05


def test_perfect_predictions_get_significant_p():
    y = _long_anomaly_series(n=20_000, length=20)
    res = null_audit([y], [y.copy()], n_shifts=200, seed=0)
    for m in ("pw_f1", "pa_f1", "ev_f1"):
        assert res[m]["p_value"] < 0.01
        assert res[m]["percentile"] == 100.0


def test_local_shift_and_positional_baseline():
    y = np.zeros(10_000, dtype=np.int8)
    y[7000:7400] = 1
    res = null_audit([y], [y.copy()], n_shifts=100, seed=0, max_shift=500)
    assert res["pw_f1"]["p_value"] < 0.05
    pos = positional_baseline([y], alarm_rate=0.01, frac_start=0.5, seed=0)
    assert pos["pa_f1"] > pos["pw_f1"]
