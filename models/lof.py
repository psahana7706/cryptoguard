"""
Local Outlier Factor (LOF) detector module for CryptoGuard.
Configured with novelty=True to enable streaming out-of-sample inference.
Calibrates local density deviations into a normalized [0, 1] risk signal.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import joblib
import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from cryptoguard.logger import get_logger
from models.base import BaseAnomalyDetector

logger = get_logger("models.lof")


class LocalOutlierFactorDetector(BaseAnomalyDetector):
    """Local Outlier Factor detector configured in novelty detection mode for streaming inference."""

    def __init__(
        self,
        n_neighbors: int = 25,
        contamination: float = 0.03,
        metric: str = "minkowski",
        p: int = 2,
        version: str = "1.0.0",
    ):
        super().__init__(name="local_outlier_factor", version=version)
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.metric = metric
        self.p = p

        # novelty=True is mandatory for out-of-sample streaming scoring
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=True,
            metric=self.metric,
            p=self.p,
            n_jobs=-1,
        )
        self._score_min: float = 1.0
        self._score_max: float = 3.0

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None
    ) -> LocalOutlierFactorDetector:
        """Fit LOF on historical baseline features."""
        X_arr = np.asarray(X)
        logger.info("Fitting LocalOutlierFactor (novelty=True) on shape %s", X_arr.shape)

        self.model.fit(X_arr)
        self.is_fitted = True
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]

        self.baseline_mean_ = np.mean(X_arr, axis=0)
        self.baseline_std_ = np.std(X_arr, axis=0)

        # Calibrate score range using training scores
        # In sklearn LOF with novelty=True, score_samples returns shifted opposite of LOF
        raw_neg_scores = -self.model.score_samples(X_arr)
        self._score_min = float(np.percentile(raw_neg_scores, 2.0))
        self._score_max = float(np.percentile(raw_neg_scores, 98.0))
        if np.isclose(self._score_min, self._score_max):
            self._score_max = self._score_min + 0.5

        logger.info(
            "LOF fitted successfully. Score calibration range: [%.3f, %.3f]",
            self._score_min, self._score_max
        )
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Compute normalized outlier score in [0.0, 1.0]."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_score can be called.")

        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        raw_scores = -self.model.score_samples(X_arr)
        norm_scores = (raw_scores - self._score_min) / (self._score_max - self._score_min + 1e-8)
        return np.clip(norm_scores, 0.0, 1.0)

    def save(self, filepath: Union[str, Path]) -> None:
        """Save model artifact to joblib bundle."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "name": self.name,
            "version": self.version,
            "n_neighbors": self.n_neighbors,
            "contamination": self.contamination,
            "metric": self.metric,
            "p": self.p,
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
        logger.info("Saved LocalOutlierFactor artifact to %s", path)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> LocalOutlierFactorDetector:
        """Load model artifact from joblib bundle."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found at {path}")

        artifact = joblib.load(path)
        detector = cls(
            n_neighbors=artifact["n_neighbors"],
            contamination=artifact["contamination"],
            metric=artifact["metric"],
            p=artifact["p"],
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
        logger.info("Loaded LocalOutlierFactor artifact from %s", path)
        return detector
