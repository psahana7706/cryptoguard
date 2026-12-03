"""
CryptoGuard End-to-End System Integration Test
==============================================
Validates the complete pipeline:
Historical candles -> Buffer -> SurveillanceWorker -> Causal RollingWindowManager
-> Multi-Model Inference (IF + LOF + LSTM + XGBoost) -> EnsembleRiskScorer
-> Storage Repository -> Alert Deduplication Engine.
"""

import os
import pytest
import asyncio
from pathlib import Path

from ingestion.loader import load_csv_candles
from ingestion.buffer import AsyncioEventBuffer
from alerts.engine import AlertEngine
from alerts.channels import AlertDispatcher
from scoring.ensemble import EnsembleRiskScorer
from models.registry import ModelRegistry
from storage.database import init_db
from storage.repository import StorageRepository
from backend.worker import SurveillanceWorker


@pytest.mark.asyncio
async def test_end_to_end_surveillance_pipeline():
    """
    Simulates a full streaming ingestion run with real models and verifies
    database persistence, risk scoring, and alert generation.
    """
    artifacts_dir = Path("models/artifacts")
    test_csv = Path("data/raw/sample_pump_candidate_1m.csv")

    assert test_csv.exists(), f"Sample dataset not found at {test_csv}"

    # 1. Initialize SQLite database schema
    await init_db()
    repo = StorageRepository()

    # 2. Setup Model Registry and verify active models
    registry = ModelRegistry(artifacts_dir=str(artifacts_dir))
    models_available = registry.list_available()
    assert len(models_available) >= 2, f"Expected at least 2 models, found {models_available}"

    # 3. Initialize pipeline components
    risk_engine = EnsembleRiskScorer(alert_threshold=50.0)
    alert_engine = AlertEngine(cooldown_seconds=60, dedup_window_seconds=30)
    event_buffer = AsyncioEventBuffer(maxsize=500, drop_policy="drop_oldest")
    dispatcher = AlertDispatcher(enable_console=False)

    worker = SurveillanceWorker(
        event_buffer=event_buffer,
        repository=repo,
        dispatcher=dispatcher,
        alert_engine=alert_engine,
        ensemble_scorer=risk_engine,
        registry=registry,
    )
    worker.load_active_models()

    # 4. Stream 60 sequential candles around the pump surge window (index 570-630)
    # Warmup occurs 570-599, Coordinated Surge occurs 600-625
    candles = load_csv_candles(test_csv, symbol="PUMPUSDT")[570:630]
    assert len(candles) == 60

    for candle in candles:
        observation = await worker.process_kline(candle)
        assert 0.0 <= observation.risk_score <= 100.0
        assert observation.symbol == "PUMPUSDT"

    # 5. Verify database records
    # Verify candles persisted
    stored_candles = await repo.get_candles(symbol="PUMPUSDT", limit=100)
    assert len(stored_candles) > 0, f"Expected stored candles, found {len(stored_candles)}"

    # Verify alert generation
    alerts = await repo.get_alerts(symbol="PUMPUSDT", limit=50)
    assert len(alerts) > 0, "Expected at least one alert triggered during pump sequence"

    top_alert = alerts[0]
    assert top_alert["symbol"] == "PUMPUSDT"
    assert top_alert["severity"] in ("MEDIUM", "HIGH", "CRITICAL")
    assert top_alert["risk_score"] >= 50.0
    assert len(top_alert["triggers"]) > 0
