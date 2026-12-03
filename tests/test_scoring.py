"""
Unit tests for CryptoGuard ensemble risk scoring, trigger generation,
River concept-drift detector, and alert engine cooldown/deduplication.
"""

import time
import pytest

from alerts.engine import AlertEngine
from models.river_drift import RiverDriftDetector
from scoring.ensemble import EnsembleRiskScorer
from scoring.triggers import generate_trigger_reasons


def test_ensemble_risk_scorer_bounds_and_reweighting():
    """Verify ensemble score stays within [0, 100] and re-normalizes weights when a detector is missing."""
    scorer = EnsembleRiskScorer(
        weights={
            "isolation_forest": 0.20,
            "local_outlier_factor": 0.15,
            "lstm_autoencoder": 0.30,
            "xgboost": 0.35,
        },
        alert_threshold=65.0,
    )

    # All 4 models active
    obs = scorer.compute_risk(
        symbol="BTCUSDT",
        timestamp_ms=1700000000000,
        model_scores={
            "isolation_forest": 0.90,
            "local_outlier_factor": 0.80,
            "lstm_autoencoder": 0.95,
            "xgboost": 0.85,
        },
    )

    assert 0.0 <= obs.risk_score <= 100.0
    assert obs.severity == "HIGH"  # 88.25 is in HIGH tier [80, 90)
    assert obs.is_anomaly is True
    assert pytest.approx(sum(obs.active_weights.values())) == 1.0

    # Missing model: local_outlier_factor is None
    obs_partial = scorer.compute_risk(
        symbol="BTCUSDT",
        timestamp_ms=1700000060000,
        model_scores={
            "isolation_forest": 0.50,
            "local_outlier_factor": None,
            "lstm_autoencoder": 0.60,
            "xgboost": 0.70,
        },
    )

    assert "local_outlier_factor" not in obs_partial.active_weights
    assert pytest.approx(sum(obs_partial.active_weights.values())) == 1.0
    assert obs_partial.severity in ["MEDIUM", "LOW"]


def test_trigger_reasons_generation():
    """Verify human-readable trigger statements for abnormal features."""
    features = {
        "volume_spike_ratio_5m": 12.5,
        "return_1m": 0.045,
        "taker_buy_ratio_5m": 0.88,
        "z_score_price_15m": 3.8,
        "bollinger_pband_20m": 1.25,
        "rsi_14m": 88.0,
    }
    model_scores = {"xgboost": 0.95, "lstm_autoencoder": 0.85}
    thresholds = {"xgboost": 0.85, "lstm_autoencoder": 0.80}

    triggers = generate_trigger_reasons(features, model_scores, thresholds)

    assert any("Volume surged 12.5x" in t for t in triggers)
    assert any("price acceleration (+4.50%)" in t for t in triggers)
    assert any("taker market buying" in t for t in triggers)
    assert any("Supervised classifier" in t for t in triggers)


def test_river_drift_detector():
    """Verify River ADWIN detector updates on continuous stream without error."""
    detector = RiverDriftDetector(
        monitored_features=["return_5m", "volume_spike_ratio_5m"],
        delta=0.01,
        clock=16,
    )

    # Feed normal values
    for t in range(50):
        detector.update(
            symbol="BTCUSDT",
            timestamp_ms=1700000000000 + t * 60_000,
            feature_values={"return_5m": 0.0001, "volume_spike_ratio_5m": 1.0},
        )

    # Introduce sudden concept shift
    for t in range(50, 100):
        res = detector.update(
            symbol="BTCUSDT",
            timestamp_ms=1700000000000 + t * 60_000,
            feature_values={"return_5m": 0.08, "volume_spike_ratio_5m": 15.0},
        )
        if res["drift_detected"]:
            assert len(res["drifting_features"]) > 0
            break


def test_alert_engine_cooldown_and_deduplication():
    """Verify alert engine enforces deduplication window and cooldown."""
    engine = AlertEngine(
        min_risk_threshold=65.0,
        cooldown_seconds=300,  # 5 min
        dedup_window_seconds=60,  # 1 min
    )
    scorer = EnsembleRiskScorer(alert_threshold=65.0)

    t0 = 1700000000000  # ms
    obs1 = scorer.compute_risk(
        symbol="BTCUSDT",
        timestamp_ms=t0,
        model_scores={"isolation_forest": 0.85, "xgboost": 0.85},
        triggers=["Volume Surge"],
    )

    # 1. First alert at t0 -> Should trigger
    alert1 = engine.process_observation(obs1)
    assert alert1 is not None
    assert alert1.is_suppressed is False

    # 2. Duplicate alert at t0 + 30s -> Should be suppressed (dedup window)
    obs2 = scorer.compute_risk(
        symbol="BTCUSDT",
        timestamp_ms=t0 + 30_000,
        model_scores={"isolation_forest": 0.85, "xgboost": 0.85},
    )
    alert2 = engine.process_observation(obs2)
    assert alert2 is not None
    assert alert2.is_suppressed is True
    assert "deduplication" in alert2.suppression_reason

    # 3. Alert at t0 + 120s (inside 300s cooldown) -> Should be suppressed (cooldown)
    obs3 = scorer.compute_risk(
        symbol="BTCUSDT",
        timestamp_ms=t0 + 120_000,
        model_scores={"isolation_forest": 0.85, "xgboost": 0.85},
    )
    alert3 = engine.process_observation(obs3)
    assert alert3 is not None
    assert alert3.is_suppressed is True
    assert "cooldown_active" in alert3.suppression_reason

    # 4. Alert at t0 + 360s (cooldown expired) -> Should trigger cleanly
    obs4 = scorer.compute_risk(
        symbol="BTCUSDT",
        timestamp_ms=t0 + 360_000,
        model_scores={"isolation_forest": 0.85, "xgboost": 0.85},
    )
    alert4 = engine.process_observation(obs4)
    assert alert4 is not None
    assert alert4.is_suppressed is False
