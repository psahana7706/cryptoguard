"""
Surveillance alert engine for CryptoGuard.
Evaluates risk scores against severity thresholds, enforces symbol cooldowns,
suppresses duplicate alerts, and tracks alert lifecycles.
"""

from __future__ import annotations
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from cryptoguard.logger import get_logger
from scoring.ensemble import ScoredObservation

logger = get_logger("alerts.engine")


@dataclass
class Alert:
    """Surveillance alert record emitted by the platform."""
    alert_id: str
    symbol: str
    timestamp_ms: int
    risk_score: float
    severity: str
    triggers: List[str]
    model_agreement: Dict[str, float]
    feature_contributions: List[Dict[str, Any]]
    is_suppressed: bool = False
    suppression_reason: Optional[str] = None
    created_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AlertEngine:
    """Manages alert thresholds, deduplication windows, and per-symbol cooldown timers."""

    def __init__(
        self,
        min_risk_threshold: float = 65.0,
        cooldown_seconds: int = 300,  # 5 minutes cooldown per symbol
        dedup_window_seconds: int = 60,
    ):
        self.min_risk_threshold = min_risk_threshold
        self.cooldown_seconds = cooldown_seconds
        self.dedup_window_seconds = dedup_window_seconds

        self._last_alert_times: Dict[str, int] = {}       # symbol -> timestamp_ms
        self._last_alert_scores: Dict[str, float] = {}     # symbol -> risk_score
        self._recent_alerts: List[Alert] = []

    def process_observation(self, observation: ScoredObservation) -> Optional[Alert]:
        """
        Evaluate observation risk score. Returns Alert object if eligible,
        or None if score is below threshold.
        """
        if observation.risk_score < self.min_risk_threshold:
            return None

        sym = observation.symbol.upper()
        now_ms = observation.timestamp_ms
        last_t = self._last_alert_times.get(sym)
        last_score = self._last_alert_scores.get(sym, 0.0)

        is_suppressed = False
        suppress_reason = None

        if last_t is not None:
            elapsed_sec = (now_ms - last_t) / 1000.0

            # 1. Deduplication check: same candle or within dedup window with similar score
            if elapsed_sec <= self.dedup_window_seconds:
                is_suppressed = True
                suppress_reason = "deduplication_window_active"
            # 2. Cooldown check: within cooldown period and not an escalation to CRITICAL
            elif elapsed_sec < self.cooldown_seconds:
                if observation.severity != "CRITICAL" or observation.risk_score <= (last_score + 15.0):
                    is_suppressed = True
                    suppress_reason = f"cooldown_active ({int(self.cooldown_seconds - elapsed_sec)}s remaining)"

        alert = Alert(
            alert_id=str(uuid.uuid4())[:12],
            symbol=sym,
            timestamp_ms=now_ms,
            risk_score=observation.risk_score,
            severity=observation.severity,
            triggers=observation.triggers,
            model_agreement=observation.model_scores,
            feature_contributions=observation.feature_contributions,
            is_suppressed=is_suppressed,
            suppression_reason=suppress_reason,
        )

        if not is_suppressed:
            self._last_alert_times[sym] = now_ms
            self._last_alert_scores[sym] = observation.risk_score
            logger.warning(
                "SURVEILLANCE ALERT: %s [%s] Risk Score: %.1f | %s",
                sym, observation.severity, observation.risk_score,
                "; ".join(observation.triggers[:2])
            )

        self._recent_alerts.append(alert)
        if len(self._recent_alerts) > 1000:
            self._recent_alerts.pop(0)

        return alert

    def get_recent_alerts(
        self,
        symbol: Optional[str] = None,
        min_severity: Optional[str] = None,
        limit: int = 50,
        include_suppressed: bool = False,
    ) -> List[Alert]:
        """Query alert history with optional symbol and severity filtering."""
        severity_rank = {"NORMAL": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
        min_rank = severity_rank.get(min_severity.upper(), 0) if min_severity else 0

        filtered = []
        for a in reversed(self._recent_alerts):
            if not include_suppressed and a.is_suppressed:
                continue
            if symbol and a.symbol != symbol.upper():
                continue
            if severity_rank.get(a.severity, 0) < min_rank:
                continue
            filtered.append(a)
            if len(filtered) >= limit:
                break

        return filtered
