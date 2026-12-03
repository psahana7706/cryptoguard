"""
Isolation Forest detector module for CryptoGuard.
Unsupervised tree-based anomaly detection on multi-window market features.
Calibrates raw decision scores into a normalized [0, 1] risk signal.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from cryptoguard.logger import get_logger
from models.base import BaseAnomalyDetector

logger = get_logger("models.isolation_forest")


class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest anomaly detector with calibrated 0-1 continuous scoring."""

    def __init__(
        self,
        n_estimators: int = 150,
        contamination: float = 0.03,
        max_samples: Union[int, float] = 256,
        random_state: int = 42,
        version: str = "1.0.0",
    ):
        super().__init__(name="isolation_forest", version=version)
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.random_state = random_state

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._score_min: float = 0.35
        self._score_max: float = 0.75

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None
    ) -> IsolationForestDetector:
        """Fit Isolation Forest on baseline/training feature matrix."""
        X_arr = np.asarray(X)
        logger.info("Fitting IsolationForest on shape %s", X_arr.shape)
        
        self.model.fit(X_arr)
        self.is_fitted = True
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]
        
        # Calculate training baseline statistics for feature explainability
        self.baseline_mean_ = np.mean(X_arr, axis=0)
        self.baseline_std_ = np.std(X_arr, axis=0)

        # Calibrate score bounds using training sample scores
        # In sklearn, score_samples returns negative anomaly score (-0.4 = normal, -0.7 = outlier)
        raw_neg_scores = -self.model.score_samples(X_arr)
        self._score_min = float(np.percentile(raw_neg_scores, 2.0))
        self._score_max = float(np.percentile(raw_neg_scores, 98.0))
        if np.isclose(self._score_min, self._score_max):
            self._score_max = self._score_min + 0.1

        logger.info(
            "IsolationForest fitted successfully. Score calibration range: [%.3f, %.3f]",
            self._score_min, self._score_max
        )
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute normalized anomaly score in [0.0, 1.0].
        Higher value indicates greater isolation / anomaly severity.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_score can be called.")

        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        raw_scores = -self.model.score_samples(X_arr)
        # Scale into [0, 1] range based on fitted quantiles
        norm_scores = (raw_scores - self._score_min) / (self._score_max - self._score_min + 1e-8)
        return np.clip(norm_scores, 0.0, 1.0)

    def save(self, filepath: Union[str, Path]) -> None:
        """Save model artifact to joblib bundle."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "name": self.name,
            "version": self.version,
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "max_samples": self.max_samples,
            "random_state": self.random_state,
            "model": self.model,
            "is_fitted": self.is_fitted,
            "feature_names": self.feature_names,
            "baseline_mean": self.baseline_mean_,
            "baseline_std": self.baseline_std_,
            "score_min": self._score_min,
            "score_max": self._score_max,
            "threshold": self.threshold,
        }
        joblib.dump(artifact, path)
        logger.info("Saved IsolationForest artifact to %s", path)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> IsolationForestDetector:
        """Load model artifact from joblib bundle."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found at {path}")
        
        artifact = joblib.load(path)
        detector = cls(
            n_estimators=artifact["n_estimators"],
            contamination=artifact["contamination"],
            max_samples=artifact["max_samples"],
            random_state=artifact["random_state"],
            version=artifact.get("version", "1.0.0"),
        )
        detector.model = artifact["model"]
        detector.is_fitted = artifact["is_fitted"]
        detector.feature_names = artifact["feature_names"]
        detector.baseline_mean_ = artifact["baseline_mean"]
        detector.baseline_std_ = artifact["baseline_std"]
        detector._score_min = artifact["score_min"]
        detector._score_max = artifact["score_max"]
        detector.threshold = artifact.get("threshold", 0.50)
        logger.info("Loaded IsolationForest artifact from %s", path)
        return detector
