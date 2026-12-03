"""
River-based online concept-drift detector for CryptoGuard.
Utilizes ADWIN (Adaptive Windowing) to detect statistical distribution shifts
in streaming market dynamics (volatility, volume surges, and returns).
Maintains controlled offline retraining triggers rather than uncontrolled online weight updates.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from river import drift

from cryptoguard.logger import get_logger

logger = get_logger("models.river_drift")


class RiverDriftDetector:
    """Monitors incoming streaming features for distribution drift using River's ADWIN."""

    def __init__(
        self,
        monitored_features: Optional[List[str]] = None,
        delta: float = 0.002,
        clock: int = 32,
    ):
        self.monitored_features = monitored_features or [
            "return_5m",
            "volume_spike_ratio_5m",
            "volatility_15m",
        ]
        self.delta = delta
        self.clock = clock

        # Initialize an ADWIN instance for each monitored feature
        self.detectors: Dict[str, drift.ADWIN] = {
            feat: drift.ADWIN(delta=self.delta, clock=self.clock)
            for feat in self.monitored_features
        }
        self.drift_history: List[Dict[str, Any]] = []

    def update(
        self,
        symbol: str,
        timestamp_ms: int,
        feature_values: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Feed new streaming observation into ADWIN detectors.
        Returns drift status and list of features exhibiting statistical change.
        """
        drifting_feats: List[str] = []

        for feat in self.monitored_features:
            val = feature_values.get(feat)
            if val is not None:
                detector = self.detectors[feat]
                detector.update(float(val))
                if detector.drift_detected:
                    drifting_feats.append(feat)
                    logger.warning(
                        "Concept drift detected on %s for feature '%s' at timestamp %d (ADWIN width: %d)",
                        symbol, feat, timestamp_ms, detector.width
                    )

        has_drift = len(drifting_feats) > 0
        status = {
            "symbol": symbol.upper(),
            "timestamp_ms": timestamp_ms,
            "drift_detected": has_drift,
            "drifting_features": drifting_feats,
            "monitored_features": self.monitored_features,
        }

        if has_drift:
            self.drift_history.append(status)
            if len(self.drift_history) > 500:
                self.drift_history.pop(0)

        return status

    def get_recent_drifts(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return history of detected drift alerts."""
        return self.drift_history[-limit:]
