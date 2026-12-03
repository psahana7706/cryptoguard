"""
Ensemble risk scorer for CryptoGuard.
Combines multiple unsupervised and supervised detector signals into a unified 0-100 risk index.
Features dynamic missing-model reweighting, calibrated severity tiers, and trigger generation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from cryptoguard.logger import get_logger

logger = get_logger("scoring.ensemble")

DEFAULT_WEIGHTS = {
    "isolation_forest": 0.20,
    "local_outlier_factor": 0.15,
    "lstm_autoencoder": 0.30,
    "xgboost": 0.35,
}

SEVERITY_TIERS = [
    ("CRITICAL", 90.0),
    ("HIGH", 80.0),
    ("MEDIUM", 65.0),
    ("LOW", 40.0),
    ("NORMAL", 0.0),
]


@dataclass
class ScoredObservation:
    """Consolidated risk assessment for a single symbol snapshot."""
    symbol: str
    timestamp_ms: int
    risk_score: float                   # 0.0 to 100.0
    severity: str                       # NORMAL, LOW, MEDIUM, HIGH, CRITICAL
    model_scores: Dict[str, float]      # Individual detector outputs in [0, 1]
    active_weights: Dict[str, float]    # Dynamically re-normalized weights
    triggers: List[str]                 # Human-readable explanation reasons
    feature_contributions: List[Dict[str, Any]]  # Top driving features with values
    is_anomaly: bool                    # True if risk_score >= threshold
    latency_ms: float = 0.0


class EnsembleRiskScorer:
    """Combines heterogeneous detector outputs into an explainable heuristic risk index."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        alert_threshold: float = 65.0,
    ):
        self.base_weights = weights or DEFAULT_WEIGHTS.copy()
        self.alert_threshold = alert_threshold

    def compute_risk(
        self,
        symbol: str,
        timestamp_ms: int,
        model_scores: Dict[str, Optional[float]],
        triggers: Optional[List[str]] = None,
        feature_contributions: Optional[List[Dict[str, Any]]] = None,
    ) -> ScoredObservation:
        """
        Aggregate available model scores into a 0-100 composite risk index.
        Gracefully re-normalizes weights if one or more models are offline or missing.
        """
        available_scores: Dict[str, float] = {}
        available_weights: Dict[str, float] = {}

        # 1. Identify active models
        for model_name, weight in self.base_weights.items():
            score = model_scores.get(model_name)
            if score is not None and not np.isnan(score):
                available_scores[model_name] = float(np.clip(score, 0.0, 1.0))
                available_weights[model_name] = weight

        # 2. Re-normalize weights to sum to 1.0
        total_w = sum(available_weights.values())
        if total_w > 0:
            norm_weights = {k: v / total_w for k, v in available_weights.items()}
            # Weighted average scaled to [0, 100]
            composite_score = sum(norm_weights[k] * available_scores[k] for k in available_scores) * 100.0
        else:
            norm_weights = {}
            composite_score = 0.0

        composite_score = round(float(np.clip(composite_score, 0.0, 100.0)), 2)

        # 3. Categorize severity tier
        severity = "NORMAL"
        for tier_name, cutoff in SEVERITY_TIERS:
            if composite_score >= cutoff:
                severity = tier_name
                break

        is_anomaly = composite_score >= self.alert_threshold

        return ScoredObservation(
            symbol=symbol.upper(),
            timestamp_ms=timestamp_ms,
            risk_score=composite_score,
            severity=severity,
            model_scores=available_scores,
            active_weights=norm_weights,
            triggers=triggers or [],
            feature_contributions=feature_contributions or [],
            is_anomaly=is_anomaly,
        )


CompositeRiskEngine = EnsembleRiskScorer

