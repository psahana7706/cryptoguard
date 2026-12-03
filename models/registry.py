"""
Model registry and artifact manager for CryptoGuard.
Handles model serialization, version tracking, artifact caching, and unified loader interface.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union
import joblib

from cryptoguard.config import get_project_root
from cryptoguard.logger import get_logger
from models.base import BaseAnomalyDetector
from models.isolation_forest import IsolationForestDetector
from models.lof import LocalOutlierFactorDetector

logger = get_logger("models.registry")


class ModelRegistry:
    """Central registry and cache for trained model artifacts."""

    def __init__(self, artifacts_dir: Optional[Union[Path, str]] = None):
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else (get_project_root() / "models" / "artifacts")
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, BaseAnomalyDetector] = {}

    def get_artifact_path(self, model_name: str, extension: str = "joblib") -> Path:
        """Resolve standard artifact path for a given model name."""
        return self.artifacts_dir / f"{model_name}.{extension}"

    def save_model(self, detector: BaseAnomalyDetector, filename: Optional[str] = None) -> Path:
        """Persist a detector artifact and cache it in memory."""
        ext = "pt" if detector.name == "lstm_autoencoder" else "joblib"
        name = filename or f"{detector.name}.{ext}"
        target_path = self.artifacts_dir / name
        detector.save(target_path)
        self._cache[detector.name] = detector
        logger.info("Registered model '%s' at %s", detector.name, target_path)
        return target_path

    def load_model(self, model_name: str, force_reload: bool = False) -> BaseAnomalyDetector:
        """Load detector from disk or memory cache."""
        if not force_reload and model_name in self._cache:
            return self._cache[model_name]

        ext = "pt" if model_name == "lstm_autoencoder" else "joblib"
        path = self.get_artifact_path(model_name, ext)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found for '{model_name}' at {path}")

        if model_name == "isolation_forest":
            detector = IsolationForestDetector.load(path)
        elif model_name == "local_outlier_factor":
            detector = LocalOutlierFactorDetector.load(path)
        elif model_name == "lstm_autoencoder":
            from models.lstm_autoencoder import LSTMAutoencoderDetector
            detector = LSTMAutoencoderDetector.load(path)
        elif model_name == "xgboost":
            from models.xgboost_detector import XGBoostDetector
            detector = XGBoostDetector.load(path)
        else:
            raise ValueError(f"Unknown model type for registry: {model_name}")

        self._cache[model_name] = detector
        return detector

    def has_model(self, model_name: str) -> bool:
        """Check if serialized artifact exists."""
        ext = "pt" if model_name == "lstm_autoencoder" else "joblib"
        return self.get_artifact_path(model_name, ext).is_file()

    def list_available(self) -> List[str]:
        """List names of all models with present artifacts."""
        return [
            name
            for name in ["isolation_forest", "local_outlier_factor", "lstm_autoencoder", "xgboost"]
            if self.has_model(name)
        ]


    def list_artifacts(self) -> List[Dict[str, Any]]:
        """List all serialized models present in the artifacts directory."""
        results = []
        for f in self.artifacts_dir.glob("*.joblib"):
            try:
                data = joblib.load(f)
                results.append({
                    "name": data.get("name", f.stem),
                    "version": data.get("version", "1.0.0"),
                    "file_path": str(f),
                    "is_fitted": data.get("is_fitted", False),
                    "feature_count": len(data.get("feature_names", [])),
                })
            except Exception as e:
                logger.warning("Could not read artifact %s: %e", f.name, e)
        return results
