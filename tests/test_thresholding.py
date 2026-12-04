import numpy as np

from telemetryaudit.metrics import segments
from telemetryaudit.models.thresholding import dynamic_threshold, find_epsilon


def _errors(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    e = np.abs(rng.normal(0.1, 0.03, n))
    e[1000:1060] += 1.0
    e[2500:2540] += 1.1
    return e


def test_find_epsilon_between_noise_and_anomalies():
    e = _errors()
    eps = find_epsilon(e)
    assert eps is not None
    assert 0.2 < eps < 1.2


def test_dynamic_threshold_finds_both_bursts_and_nothing_else():
    e = _errors()
    pred = dynamic_threshold(e)
    segs = segments(pred)
    assert len(segs) == 2, segs
    assert segs[0][0] >= 990 and segs[0][1] <= 1070
    assert segs[1][0] >= 2490 and segs[1][1] <= 2550


def test_pure_noise_gives_few_or_no_alarms():
    rng = np.random.default_rng(1)
    e = np.abs(rng.normal(0.1, 0.03, 5000))
    pred = dynamic_threshold(e)
    assert pred.sum() < 50  # pruning step should reclassify weak 'anomalies'


def test_constant_errors_and_tiny_input():
    assert dynamic_threshold(np.ones(100)).sum() == 0
    assert dynamic_threshold(np.ones(3)).sum() == 0


def test_windowed_thresholding_runs():
    e = _errors()
    pred = dynamic_threshold(e, window=1000)
    assert pred.shape == e.shape
    assert pred[1000:1060].sum() > 0
