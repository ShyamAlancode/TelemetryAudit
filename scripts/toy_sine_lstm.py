"""Quick check of the TelemanomLSTM pipeline on a toy sine wave with injected anomalies.

Needs PyTorch (CPU or GPU).
"""

from telemetryaudit.data import make_series
from telemetryaudit.metrics import evaluate_predictions
from telemetryaudit.models import TelemanomLSTM
from telemetryaudit.report import plot_replay

s = make_series(seed=0, n_train=3000, n_test=3000, n_anomalies=4)
det = TelemanomLSTM(window=60, hidden=32, layers=2, epochs=15, verbose=True).fit(s)
scores = det.score(s.test, context=s.train)
pred = det.predict(s, scores)
print(evaluate_predictions([s.labels], [pred]))
plot_replay(s, scores, pred, "toy_sine_lstm.png")
print("saved toy_sine_lstm.png")
