"""Step 1 of the roadmap: check the LSTM pipeline on a toy sine wave with injected anomalies.

Needs PyTorch. (Written alongside the package but not executed in the environment that
generated this repo, which had no PyTorch: run it first and fix anything you hit.)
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
