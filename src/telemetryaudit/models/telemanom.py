"""Telemanom-style LSTM predictor (re-implementation, PyTorch).

Pipeline (after Hundman et al., KDD 2018):
  1. Standardise with training statistics.
  2. Train an LSTM to predict the next value of the target channel(s) from a window of
     all input features.
  3. Error = |y - y_hat| (mean over target channels), smoothed with an EWMA.
  4. Nonparametric dynamic thresholding + anomaly pruning on the smoothed errors.

Simplifications versus the reference implementation (state them when you report
results, and say "re-implemented"):
  * one-step-ahead prediction (the reference predicts a short horizon),
  * smaller default training budget and window,
  * thresholding on the whole test series by default instead of per batch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.base import Series
from .base import Detector
from .thresholding import dynamic_threshold

_TORCH_CACHE = None


def _import_torch():
    """Lazily import torch and torch.nn, returning (None, None) if unavailable or broken."""
    global _TORCH_CACHE
    if _TORCH_CACHE is None:
        try:  # pragma: no cover
            import torch
            from torch import nn

            _TORCH_CACHE = (torch, nn)
        except (ImportError, OSError):  # pragma: no cover
            _TORCH_CACHE = (None, None)
    return _TORCH_CACHE


def torch_available() -> bool:
    return _import_torch()[0] is not None


def _build_lstm(n_in: int, n_out: int, hidden: int, layers: int, dropout: float):
    _, nn = _import_torch()

    class _LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                n_in,
                hidden,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden, n_out)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return _LSTMNet()


class TelemanomLSTM(Detector):
    name = "telemanom"
    uses_quantile_threshold = False

    def __init__(
        self,
        window: int = 100,
        hidden: int = 80,
        layers: int = 2,
        dropout: float = 0.3,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 1e-3,
        patience: int = 3,
        val_frac: float = 0.2,
        smooth_span: int = 30,
        prune_p: float = 0.13,
        merge_gap: int = 10,
        threshold_window: int | None = None,
        max_train_windows: int = 30000,
        device: str = "auto",
        verbose: bool = False,
        **kw,
    ):
        torch, _ = _import_torch()
        if torch is None:
            raise ImportError("TelemanomLSTM needs PyTorch: pip install torch")
        super().__init__(**kw)
        self.window, self.hidden, self.layers, self.dropout = window, hidden, layers, dropout
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.patience, self.val_frac = patience, val_frac
        self.smooth_span, self.prune_p, self.merge_gap = smooth_span, prune_p, merge_gap
        self.threshold_window = threshold_window
        self.max_train_windows = max_train_windows
        self.verbose = verbose
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto" else torch.device(device)
        )

    # ------------------------------------------------------------------ data helpers
    def _scale(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float32) - self._mu) / self._sd).astype(np.float32)

    def _make_windows(self, Xs: np.ndarray):
        """Return (windows view (N, w, D), targets (N, n_targets)) for next-step prediction."""
        torch, _ = _import_torch()
        w = self.window
        data = torch.from_numpy(Xs)
        win = data.unfold(0, w, 1)[: len(Xs) - w]  # (N, D, w)
        tgt = data[w:, self.target_cols]
        return win, tgt

    # ------------------------------------------------------------------------- fit
    def _fit(self, train: np.ndarray) -> None:
        torch, nn = _import_torch()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        train = np.asarray(train, dtype=np.float32)
        self._mu = train.mean(axis=0, keepdims=True)
        self._sd = np.maximum(train.std(axis=0, keepdims=True), 1e-6)
        Xs = self._scale(train)
        if len(Xs) <= self.window + 10:
            raise ValueError(f"Training series too short ({len(Xs)}) for window {self.window}")

        n_win = len(Xs) - self.window
        n_val = max(int(n_win * self.val_frac), 1)
        n_tr = n_win - n_val
        win, tgt = self._make_windows(Xs)
        tr_idx = np.arange(n_tr)
        if n_tr > self.max_train_windows:
            tr_idx = np.sort(rng.choice(n_tr, self.max_train_windows, replace=False))
        va_idx = np.arange(n_tr, n_win)

        self.net = _build_lstm(
            Xs.shape[1], len(self.target_cols), self.hidden, self.layers, self.dropout
        ).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        def batch(idx):
            x = win[idx].transpose(1, 2).contiguous().to(self.device)  # (B, w, D)
            return x, tgt[idx].to(self.device)

        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            self.net.train()
            perm = rng.permutation(tr_idx)
            for i in range(0, len(perm), self.batch_size):
                x, y = batch(perm[i : i + self.batch_size])
                opt.zero_grad()
                loss = loss_fn(self.net(x), y)
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = np.mean([
                    loss_fn(self.net(x), y).item()
                    for x, y in (batch(va_idx[i : i + 512]) for i in range(0, len(va_idx), 512))
                ])
            if self.verbose:
                print(f"    epoch {epoch + 1:02d} val_mse={v:.5f}")
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.detach().clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()

    # ----------------------------------------------------------------------- scoring
    def score(self, X: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        torch, _ = _import_torch()
        Xe, off = self._extend(np.asarray(X, dtype=np.float32), context, self.window)
        Xs = self._scale(Xe)
        err = np.zeros(len(Xs), dtype=np.float64)
        if len(Xs) > self.window:
            win, tgt = self._make_windows(Xs)
            preds = []
            with torch.no_grad():
                for i in range(0, len(win), 1024):
                    x = win[i : i + 1024].transpose(1, 2).contiguous().to(self.device)
                    preds.append(self.net(x).cpu())
            pred = torch.cat(preds).numpy()
            e = np.abs(tgt.numpy() - pred).mean(axis=1)
            err[self.window :] = e  # first `window` points have no prediction -> 0
        smoothed = pd.Series(err).ewm(span=self.smooth_span, adjust=False).mean().to_numpy()
        return smoothed[off:]

    def predict(self, series: Series, test_scores: np.ndarray) -> np.ndarray:
        return dynamic_threshold(
            test_scores, p=self.prune_p, merge_gap=self.merge_gap, window=self.threshold_window
        )
