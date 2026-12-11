import numpy as np

from telemetryaudit.metrics import (
    auc_pr,
    bootstrap_channel_ci,
    evaluate_predictions,
    oracle_f1,
    pa_k_auc,
    pa_k_f1,
    point_adjust,
    point_adjust_k,
    segments,
    series_counts,
    skill_score,
    summarize_counts,
)


def _long_anomaly_series(n=10_000, n_anoms=5, length=300, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.int8)
    starts = np.linspace(500, n - 1000, n_anoms).astype(int)
    for s in starts:
        y[s : s + length] = 1
    return y, rng


def test_segments_basic():
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1])
    assert segments(y) == [(1, 2), (5, 5), (7, 9)]
    assert segments(np.zeros(5)) == []
    assert segments(np.ones(3)) == [(0, 2)]
    assert segments([]) == []


def test_point_adjust_expands_whole_segment():
    y = np.array([0, 1, 1, 1, 0, 1, 1, 0])
    p = np.array([0, 0, 1, 0, 0, 0, 0, 1])
    adj = point_adjust(y, p)
    assert adj.tolist() == [0, 1, 1, 1, 0, 0, 0, 1]  # seg 1 credited, seg 2 missed, FP kept


def test_perfect_prediction_scores_one_everywhere():
    y, _ = _long_anomaly_series()
    m = evaluate_predictions([y], [y.copy()])
    for k in ("pw_f1", "pa_f1", "ev_f1", "ev_precision", "ev_recall"):
        assert abs(m[k] - 1.0) < 1e-12
    assert m["fa_per_1k"] == 0.0


def test_all_zero_prediction():
    y, _ = _long_anomaly_series()
    m = evaluate_predictions([y], [np.zeros_like(y)])
    assert m["pw_f1"] == 0 and m["pa_f1"] == 0 and m["ev_f1"] == 0 and m["ev_recall"] == 0


def test_event_wise_counts_and_false_alarms():
    y = np.zeros(2000, dtype=np.int8)
    y[100:200] = 1
    y[1000:1100] = 1
    p = np.zeros_like(y)
    p[150] = 1  # hit on event 1
    p[500] = 1  # false alarm
    p[1700:1710] = 1  # false alarm (one segment)
    c = series_counts(y, p)
    assert (c["ev_true_total"], c["ev_true_hit"]) == (2, 1)
    assert (c["ev_pred_total"], c["ev_pred_hit"]) == (3, 1)
    m = summarize_counts(c)
    assert abs(m["ev_recall"] - 0.5) < 1e-12
    assert abs(m["ev_precision"] - 1 / 3) < 1e-12
    assert abs(m["fa_per_1k"] - 1000 * 2 / 2000) < 1e-12


def test_random_scorer_inflates_under_point_adjust():
    """The project's headline test: random alarms look good ONLY under point-adjust."""
    y, rng = _long_anomaly_series(n=20_000, n_anoms=8, length=400)
    # Random alarms at 1% rate, completely independent of the labels.
    p = (rng.random(len(y)) < 0.01).astype(np.int8)
    m = evaluate_predictions([y], [p])
    assert m["pa_f1"] > 0.5, m            # inflated: looks respectable
    assert m["pw_f1"] < 0.1, m            # honest point-wise: terrible
    # honest event precision is just the base rate of anomalous time (~16% here)
    assert m["ev_precision"] < 0.25, m
    assert m["ev_f1"] < 0.5 * m["pa_f1"], m
    assert m["fa_per_1k"] > 5, m          # and it fires constantly
    assert m["pa_inflation"] > 0.4, m


def test_sparser_random_alarms_still_inflate():
    y, rng = _long_anomaly_series(n=20_000, n_anoms=8, length=400)
    p = (rng.random(len(y)) < 0.003).astype(np.int8)
    m = evaluate_predictions([y], [p])
    assert m["pa_f1"] > 3 * m["pw_f1"]


def test_micro_aggregation_sums_counts():
    y1 = np.zeros(100, dtype=np.int8)
    y1[10:20] = 1
    y2 = np.zeros(300, dtype=np.int8)
    y2[100:150] = 1
    p1, p2 = y1.copy(), np.zeros_like(y2)
    m = evaluate_predictions([y1, y2], [p1, p2])
    assert abs(m["ev_recall"] - 0.5) < 1e-12
    assert abs(m["pw_recall"] - 10 / 60) < 1e-12


def test_auc_pr_and_oracle():
    rng = np.random.default_rng(0)
    y = np.zeros(5000, dtype=np.int8)
    y[2000:2200] = 1
    good = rng.random(5000) * 0.3 + y * 0.7
    rand = rng.random(5000)
    assert auc_pr(y, good) > 0.9
    assert auc_pr(y, rand) < 0.2
    assert np.isnan(auc_pr(np.zeros(10), rng.random(10)))
    pw_g, _pa_g = oracle_f1(y, good)
    pw_r, pa_r = oracle_f1(y, rand)
    assert pw_g > 0.9 and pw_r < 0.2
    assert pa_r >= pw_r  # point-adjust never lowers the oracle score


def test_bootstrap_channel_ci_brackets_observed():
    y1 = np.zeros(500, dtype=np.int8)
    y1[100:150] = 1
    y2 = np.zeros(500, dtype=np.int8)
    y2[200:260] = 1
    p1 = y1.copy()
    p2 = np.zeros_like(y2)
    counts = [series_counts(y1, p1), series_counts(y2, p2)]
    obs = summarize_counts(series_counts(np.concatenate([y1, y2]), np.concatenate([p1, p2])))
    cis = bootstrap_channel_ci(counts, n_boot=200, seed=0)
    for k in ("pw_f1", "pa_f1", "ev_f1"):
        lo, hi = cis[k]
        assert 0.0 <= lo <= obs[k] <= hi <= 1.0


def test_pa_k_bridges_point_adjust_and_pointwise():
    y = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0])
    p = np.array([0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0])  # seg1: 25%, seg2: 50%
    assert point_adjust_k(y, p, k=0.5).tolist() == [0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
    assert point_adjust_k(y, p, k=1.0).tolist() == p.tolist()
    assert pa_k_f1([y], [p], k=0.2) >= pa_k_f1([y], [p], k=0.5) >= pa_k_f1([y], [p], k=1.0)
    assert 0.0 < pa_k_auc([y], [p]) < 1.0


def test_always_on_games_event_f1_but_not_weighted_event_f1():
    y = np.zeros(1000, dtype=np.int8)
    y[400:500] = 1
    always = np.ones_like(y)
    m = evaluate_predictions([y], [always])
    assert m["ev_f1"] == 1.0
    assert abs(m["w_ev_precision"] - 0.1) < 1e-12
    assert abs(m["w_ev_recall"] - 1.0) < 1e-12
    assert m["w_ev_f1"] < 0.25

    # Single-point hit inside a 100-point anomaly has low w_ev_recall
    sparse = np.zeros_like(y)
    sparse[450] = 1
    ms = evaluate_predictions([y], [sparse])
    assert ms["ev_recall"] == 1.0
    assert abs(ms["w_ev_recall"] - 0.01) < 1e-12
    assert ms["w_ev_f1"] < 0.05
    assert abs(skill_score(0.6, 0.2) - 0.5) < 1e-12
