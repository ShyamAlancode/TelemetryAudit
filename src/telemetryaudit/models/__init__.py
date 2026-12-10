from .base import Detector
from .baselines import (
    AlwaysOnDetector,
    EWMAResidual,
    IsolationForestDetector,
    LastValuePersistence,
    LateOnlyDetector,
    PositionalBaseline,
    RandomScorer,
    RollingZScore,
)
from .telemanom import TelemanomLSTM, torch_available
from .thresholding import dynamic_threshold, find_epsilon

MODEL_REGISTRY = {
    "random": RandomScorer,
    "positional": PositionalBaseline,
    "always_on": AlwaysOnDetector,
    "late_only": LateOnlyDetector,
    "persistence": LastValuePersistence,
    "zscore": RollingZScore,
    "ewma": EWMAResidual,
    "iforest": IsolationForestDetector,
    "telemanom": TelemanomLSTM,
}

__all__ = [
    "MODEL_REGISTRY",
    "AlwaysOnDetector",
    "Detector",
    "EWMAResidual",
    "IsolationForestDetector",
    "LastValuePersistence",
    "LateOnlyDetector",
    "PositionalBaseline",
    "RandomScorer",
    "RollingZScore",
    "TelemanomLSTM",
    "dynamic_threshold",
    "find_epsilon",
    "torch_available",
]
