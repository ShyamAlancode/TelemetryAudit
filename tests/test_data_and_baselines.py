import numpy as np
import pandas as pd

from telemetryaudit.data import (
    events_to_labels,
    load_smap_msl,
    load_table_series,
    make_series,
    make_synthetic_dataset,
)
from telemetryaudit.evaluate import evaluate_model, run_experiment
from telemetryaudit.metrics import segments
from telemetryaudit.models import (
    EWMAResidual,
    IsolationForestDetector,
    LastValuePersistence,
    RandomScorer,
    RollingZScore,
)

ALL = [RandomScorer, LastValuePersistence, RollingZScore, EWMAResidual, IsolationForestDetector]


def test_synthetic_series_shapes_and_labels():
    s = make_series(seed=3)
    assert s.train.shape == (2000, 1) and s.test.shape == (3000, 1)
    assert s.labels.sum() > 0
    assert len(segments(s.labels)) == 3
    s2 = make_series(seed=3)
    assert np.allclose(s.test, s2.test)  # deterministic


def test_every_baseline_scores_correct_length_and_is_finite():
    s = make_series(seed=1)
    for cls in ALL:
        det = cls(seed=0).fit(s)
        sc = det.score(s.test, context=s.train)
        assert sc.shape == (len(s.test),), cls
        assert np.isfinite(sc).all(), cls
        sc_nc = det.score(s.test)  # works without context too
        assert sc_nc.shape == sc.shape
        pred = det.predict(s, sc)
        assert set(np.unique(pred)) <= {0, 1}


def test_real_baselines_beat_random_on_synthetic():
    data = make_synthetic_dataset(n_channels=6, seed=0)
    rand = evaluate_model(lambda sd: RandomScorer(seed=sd), data)["auc_pr"]
    e = evaluate_model(lambda sd: EWMAResidual(seed=sd), data)["auc_pr"]
    f = evaluate_model(lambda sd: IsolationForestDetector(seed=sd), data)["auc_pr"]
    # (a trailing-window z-score adapts to sustained shifts, so it is NOT asserted here)
    assert e > rand + 0.05 and f > rand + 0.05


def test_random_scorer_shows_inflation_in_pipeline():
    data = make_synthetic_dataset(n_channels=8, seed=1)
    m = evaluate_model(lambda sd: RandomScorer(seed=sd), data)
    assert m["pa_f1"] > m["pw_f1"]
    assert m["ev_f1"] < m["pa_f1"]


def test_run_experiment_table_structure():
    data = make_synthetic_dataset(n_channels=3, seed=2)
    df = run_experiment(data, {"random": lambda sd: RandomScorer(seed=sd)}, seeds=[0, 1],
                        verbose=False)
    assert len(df) == 2 and {"pw_f1", "pa_f1", "ev_f1", "fa_per_1k"} <= set(df.columns)


def test_multichannel_targets():
    rng = np.random.default_rng(0)
    from telemetryaudit import Series

    X = rng.standard_normal((1500, 3)).astype(np.float32)
    y = np.zeros(800, dtype=np.int8)
    y[300:400] = 1
    Xt = rng.standard_normal((800, 3)).astype(np.float32)
    Xt[300:400, 1] += 6
    s = Series("mc", X, Xt, y, target_cols=(0, 1, 2))
    det = RollingZScore().fit(s)
    sc = det.score(s.test, context=s.train)
    assert sc[300:310].mean() > 2 * sc[:300].mean()  # onset of the anomaly stands out


def test_table_loader_and_events(tmp_path):
    n = 1000
    ts = pd.date_range("2020-01-01", periods=n, freq="min")
    df = pd.DataFrame({"timestamp": ts, "a": np.random.randn(n), "b": np.random.randn(n)})
    ev = pd.DataFrame({"start": [ts[600]], "end": [ts[650]]})
    df["label"] = events_to_labels(df["timestamp"], ev)
    assert df["label"].sum() == 51
    p = tmp_path / "chan.csv"
    df.to_csv(p, index=False)
    s = load_table_series(p, label_col="label", time_col="timestamp", train_frac=0.4)
    assert s.train.shape == (400, 2) and s.test.shape == (600, 2)
    assert s.labels.sum() == 51 and s.target_cols == (0, 1)


def test_smap_msl_loader_on_fake_layout(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    np.save(tmp_path / "train" / "A-1.npy", np.random.randn(300, 5))
    np.save(tmp_path / "test" / "A-1.npy", np.random.randn(400, 5))
    pd.DataFrame({
        "chan_id": ["A-1"], "spacecraft": ["SMAP"], "anomaly_sequences": ["[[100, 149], [300, 310]]"],
        "class": ["[point]"], "num_values": [400],
    }).to_csv(tmp_path / "labeled_anomalies.csv", index=False)
    out = load_smap_msl(tmp_path, spacecraft="SMAP")
    assert len(out) == 1 and out[0].labels.sum() == 50 + 11
    assert out[0].target_cols == (0,) and out[0].train.shape == (300, 5)


def test_smap_msl_loader_on_kaggle_nested_layout(tmp_path):
    (tmp_path / "data" / "data" / "train").mkdir(parents=True)
    (tmp_path / "data" / "data" / "test").mkdir(parents=True)
    np.save(tmp_path / "data" / "data" / "train" / "A-1.npy", np.random.randn(200, 5))
    np.save(tmp_path / "data" / "data" / "test" / "A-1.npy", np.random.randn(300, 5))
    pd.DataFrame({
        "chan_id": ["A-1"], "spacecraft": ["SMAP"], "anomaly_sequences": ["[[50, 99]]"],
        "class": ["[point]"], "num_values": [300],
    }).to_csv(tmp_path / "labeled_anomalies.csv", index=False)
    out = load_smap_msl(tmp_path, spacecraft="SMAP")
    assert len(out) == 1 and out[0].labels.sum() == 50
    assert out[0].train.shape == (200, 5) and out[0].test.shape == (300, 5)


def test_baseline_dynamic_threshold_mode():
    s = make_series(seed=1)
    det = EWMAResidual(threshold_mode="dynamic").fit(s)
    sc = det.score(s.test, context=s.train)
    pred = det.predict(s, sc)
    assert pred.shape == (len(s.test),) and set(np.unique(pred)) <= {0, 1}


def test_smap_msl_dedup_channels(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "test").mkdir()
    np.save(tmp_path / "train" / "P-2.npy", np.random.randn(100, 3))
    np.save(tmp_path / "test" / "P-2.npy", np.random.randn(200, 3))
    pd.DataFrame({
        "chan_id": ["P-2", "P-2"], "spacecraft": ["SMAP", "SMAP"],
        "anomaly_sequences": ["[[10, 20]]", "[[30, 40]]"],
        "class": ["[point]", "[point]"], "num_values": [200, 200],
    }).to_csv(tmp_path / "labeled_anomalies.csv", index=False)
    assert len(load_smap_msl(tmp_path, spacecraft="SMAP", dedup_channels=False)) == 2
    dedup = load_smap_msl(tmp_path, spacecraft="SMAP")
    # Union of [10..20] (11 pts) and [30..40] (11 pts) = 22 pts
    assert len(dedup) == 1 and dedup[0].labels.sum() == 22


def test_random_scorer_distinct_streams_for_equal_length_channels():
    from telemetryaudit import Series

    X = np.zeros((200, 1), dtype=np.float32)
    Xt = np.zeros((300, 1), dtype=np.float32)
    y = np.zeros(300, dtype=np.int8)
    s1 = Series("chan-A", X, Xt, y)
    s2 = Series("chan-B", X, Xt, y)
    d1 = RandomScorer(seed=0).fit(s1)
    d2 = RandomScorer(seed=0).fit(s2)
    assert not np.allclose(d1.score(s1.test), d2.score(s2.test))
