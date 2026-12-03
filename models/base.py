"""
Base abstract interface for anomaly detection models in CryptoGuard.
Enforces consistent fitting, score normalization (0 to 1 range), artifact persistence,
and feature contribution explainability across unsupervised and supervised models.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class BaseAnomalyDetector(ABC):
    """Abstract base class for all CryptoGuard anomaly detection engines."""

    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.is_fitted = False
        self.feature_names: List[str] = []
        self.baseline_mean_: Optional[np.ndarray] = None
        self.baseline_std_: Optional[np.ndarray] = None
        self.threshold: float = 0.50

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None
    ) -> BaseAnomalyDetector:
        """Fit detector on historical feature matrix."""
        pass

    @abstractmethod
    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute continuous anomaly scores in the range [0.0, 1.0],
        where 0.0 is completely normal and 1.0 is maximum anomaly confidence.
        """
        pass

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Compute binary anomaly predictions (0 = normal, 1 = anomalous)."""
        thresh = threshold if threshold is not None else self.threshold
        scores = self.predict_score(X)
        return (scores >= thresh).astype(int)

    def explain_instance(
        self,
        x: np.ndarray,
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Return the top_k features contributing to the anomaly score based on
        normalized deviation from the training baseline: |x_i - mu_i| / sigma_i.
        """
        if self.baseline_mean_ is None or self.baseline_std_ is None:
            return []

        x_flat = np.asarray(x).ravel()
        z_scores = np.abs(x_flat - self.baseline_mean_) / (self.baseline_std_ + 1e-6)
        
        # Sort indices by largest z-score
        sorted_indices = np.argsort(z_scores)[::-1][:top_k]

        contributions: List[Tuple[str, float]] = []
        for idx in sorted_indices:
            feat_name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            contributions.append((feat_name, round(float(z_scores[idx]), 3)))

        return contributions

    @abstractmethod
    def save(self, filepath: Union[str, Path]) -> None:
        """Serialize model weights and metadata to disk."""
        pass

    @classmethod
    @abstractmethod
    def load(cls, filepath: Union[str, Path]) -> BaseAnomalyDetector:
        """Load serialized model from disk."""
        pass
