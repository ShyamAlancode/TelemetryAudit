from .base import Detector
from .baselines import (
    EWMAResidual,
    IsolationForestDetector,
    LastValuePersistence,
    RandomScorer,
    RollingZScore,
)
from .telemanom import TelemanomLSTM, torch_available
from .thresholding import dynamic_threshold, find_epsilon

MODEL_REGISTRY = {
    "random": RandomScorer,
    "persistence": LastValuePersistence,
    "zscore": RollingZScore,
    "ewma": EWMAResidual,
    "iforest": IsolationForestDetector,
    "telemanom": TelemanomLSTM,
}

__all__ = [
    "MODEL_REGISTRY",
    "Detector",
    "EWMAResidual",
    "IsolationForestDetector",
    "LastValuePersistence",
    "RandomScorer",
    "RollingZScore",
    "TelemanomLSTM",
    "dynamic_threshold",
    "find_epsilon",
    "torch_available",
]
