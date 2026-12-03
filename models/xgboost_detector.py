"""
XGBoost supervised classifier with SHAP explainability for CryptoGuard.
Trained on weak labels with class imbalance weighting (scale_pos_weight).
Computes posterior probability of manipulation and exact TreeExplainer SHAP attributions.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import shap
import xgboost as xgb

from cryptoguard.logger import get_logger
from models.base import BaseAnomalyDetector

logger = get_logger("models.xgboost")


class XGBoostDetector(BaseAnomalyDetector):
    """Supervised XGBoost detector with scale_pos_weight and SHAP TreeExplainer."""
    def __init__(
        self,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        n_estimators: int = 200,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        scale_pos_weight: float = 12.0,
        random_state: int = 42,
        version: str = "1.0.0",
    ):
        super().__init__(name="xgboost", version=version)
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state

        self.model = xgb.XGBClassifier(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=self.scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.explainer: Optional[shap.TreeExplainer] = None

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> XGBoostDetector:
        """Fit XGBoost on training feature matrix and weak labels."""
        if y is None:
            raise ValueError("Supervised XGBoostDetector requires non-null target labels y.")

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=int)
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]
        self.baseline_mean_ = np.mean(X_arr, axis=0)
        self.baseline_std_ = np.std(X_arr, axis=0)

        eval_set = []
        if X_val is not None and y_val is not None:
            eval_set = [(X_arr, y_arr), (np.asarray(X_val, dtype=np.float32), np.asarray(y_val, dtype=int))]

        logger.info(
            "Fitting XGBoost on %s samples (positives: %d, scale_pos_weight=%.1f)",
            X_arr.shape[0], int(np.sum(y_arr)), self.scale_pos_weight
        )

        self.model.fit(
            X_arr,
            y_arr,
            eval_set=eval_set if eval_set else None,
            verbose=False,
        )
        self.is_fitted = True

        # Initialize SHAP TreeExplainer
        try:
            self.explainer = shap.TreeExplainer(self.model)
            logger.info("SHAP TreeExplainer initialized successfully.")
        except Exception as e:
            logger.warning("Failed to initialize SHAP TreeExplainer: %s", e)
            self.explainer = None

        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Return posterior probability P(is_pump=1 | X) in [0.0, 1.0]."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_score can be called.")

        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        probs = self.model.predict_proba(X_arr)[:, 1]
        return np.clip(probs, 0.0, 1.0)

    def explain_instance(
        self,
        x: np.ndarray,
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Compute true SHAP feature attributions for instance x.
        Falls back to z-score deviations if SHAP explainer is unavailable.
        """
        x_flat = np.asarray(x, dtype=np.float32).reshape(1, -1)

        if self.explainer is not None:
            try:
                shap_values = self.explainer.shap_values(x_flat)
                # For binary classification, shap_values is array of shape (1, D)
                if isinstance(shap_values, list):
                    vals = shap_values[1][0]
                elif shap_values.ndim == 2:
                    vals = shap_values[0]
                else:
                    vals = shap_values

                # Sort by absolute SHAP attribution
                abs_indices = np.argsort(np.abs(vals))[::-1][:top_k]
                contributions = []
                for idx in abs_indices:
                    name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
                    contributions.append((name, round(float(vals[idx]), 4)))
                return contributions
            except Exception as e:
                logger.warning("SHAP explanation failed, falling back to baseline: %s", e)

        # Baseline fallback
        return super().explain_instance(x, top_k=top_k)

    def save(self, filepath: Union[str, Path]) -> None:
        """Save model weights, configuration, and feature names."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "name": self.name,
            "version": self.version,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "n_estimators": self.n_estimators,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "scale_pos_weight": self.scale_pos_weight,
            "random_state": self.random_state,
            "is_fitted": self.is_fitted,
            "feature_names": self.feature_names,
            "baseline_mean": self.baseline_mean_,
            "baseline_std": self.baseline_std_,
            "threshold": self.threshold,
            "model": self.model,
        }
        joblib.dump(artifact, path)
        logger.info("Saved XGBoost artifact to %s", path)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> XGBoostDetector:
        """Load XGBoost model and restore SHAP TreeExplainer."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found at {path}")

        artifact = joblib.load(path)
        detector = cls(
            max_depth=artifact["max_depth"],
            learning_rate=artifact["learning_rate"],
            n_estimators=artifact["n_estimators"],
            subsample=artifact["subsample"],
            colsample_bytree=artifact["colsample_bytree"],
            scale_pos_weight=artifact["scale_pos_weight"],
            random_state=artifact["random_state"],
            version=artifact.get("version", "1.0.0"),
        )
        detector.model = artifact["model"]
        detector.is_fitted = artifact["is_fitted"]
        detector.feature_names = artifact["feature_names"]
        detector.baseline_mean_ = artifact["baseline_mean"]
        detector.baseline_std_ = artifact["baseline_std"]
        detector.threshold = artifact.get("threshold", 0.50)

        try:
            detector.explainer = shap.TreeExplainer(detector.model)
        except Exception:
            detector.explainer = None

        logger.info("Loaded XGBoost artifact from %s", path)
        return detector


XGBoostAnomalyDetector = XGBoostDetector

