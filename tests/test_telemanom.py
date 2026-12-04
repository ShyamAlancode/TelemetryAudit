import numpy as np
import pytest

from telemetryaudit.data import make_series
from telemetryaudit.metrics import evaluate_predictions
from telemetryaudit.models import TelemanomLSTM, torch_available

pytestmark = pytest.mark.skipif(not torch_available(), reason="PyTorch unavailable")


def test_lstm_trains_scores_and_detects_on_synthetic():
    s = make_series(seed=0, n_train=1500, n_test=2000, n_anomalies=2, kinds=("level", "spike"))
    det = TelemanomLSTM(window=50, hidden=24, layers=1, epochs=6, batch_size=64, seed=0)
    det.fit(s)
    sc = det.score(s.test, context=s.train)
    assert sc.shape == (len(s.test),) and np.isfinite(sc).all()
    # anomalous region should have clearly higher prediction error than normal region
    assert sc[s.labels == 1].mean() > sc[s.labels == 0].mean()
    pred = det.predict(s, sc)
    m = evaluate_predictions([s.labels], [pred])
    assert m["ev_recall"] > 0  # finds at least one anomaly


def test_lstm_is_seed_reproducible():
    s = make_series(seed=2, n_train=800, n_test=600, n_anomalies=1)
    a = TelemanomLSTM(window=30, hidden=8, layers=1, epochs=2, seed=5, device="cpu").fit(s)
    b = TelemanomLSTM(window=30, hidden=8, layers=1, epochs=2, seed=5, device="cpu").fit(s)
    assert np.allclose(a.score(s.test, s.train), b.score(s.test, s.train), atol=1e-5)


def test_lstm_quantile_threshold_mode():
    s = make_series(seed=0, n_train=800, n_test=600, n_anomalies=1)
    det = TelemanomLSTM(
        window=30, hidden=8, layers=1, epochs=2, seed=0, device="cpu", threshold_mode="quantile"
    ).fit(s)
    assert np.isfinite(det.threshold_)
    sc = det.score(s.test, context=s.train)
    pred = det.predict(s, sc)
    assert pred.shape == (len(s.test),) and set(np.unique(pred)) <= {0, 1}
