"""
Streaming surveillance worker for CryptoGuard.
Consumes candles from EventBuffer, computes rolling features, runs parallel detector models,
calculates ensemble risk scores, tracks concept drift, and broadcasts real-time updates.
"""

from __future__ import annotations
import asyncio
import time
from typing import Any, Dict, List, Optional
import numpy as np

from alerts.channels import AlertDispatcher
from alerts.engine import Alert, AlertEngine
from backend.schemas import SymbolSnapshot
from cryptoguard.logger import get_logger
from features.pipeline import CANONICAL_FEATURES, FeaturePipeline
from features.rolling_windows import RollingWindowManager
from ingestion.buffer import BaseEventBuffer
from ingestion.normalizer import NormalizedKline
from models.registry import ModelRegistry
from models.river_drift import RiverDriftDetector
from scoring.ensemble import EnsembleRiskScorer, ScoredObservation
from scoring.triggers import generate_trigger_reasons
from storage.repository import StorageRepository

logger = get_logger("backend.worker")


class SurveillanceWorker:
    """Core orchestrator executing end-to-end streaming detection loop."""

    def __init__(
        self,
        event_buffer: BaseEventBuffer,
        repository: StorageRepository,
        dispatcher: AlertDispatcher,
        alert_engine: AlertEngine,
        ensemble_scorer: EnsembleRiskScorer,
        registry: ModelRegistry,
    ):
        self.buffer = event_buffer
        self.repository = repository
        self.dispatcher = dispatcher
        self.alert_engine = alert_engine
        self.ensemble_scorer = ensemble_scorer
        self.registry = registry

        self.window_manager = RollingWindowManager(max_window_candles=200)
        self.pipeline = FeaturePipeline()
        self.drift_detector = RiverDriftDetector()

        # In-memory latest snapshot per symbol
        self.live_snapshots: Dict[str, SymbolSnapshot] = {}
        self.latest_features: Dict[str, Dict[str, float]] = {}

        self._is_running = False
        self._task: Optional[asyncio.Task] = None
        self._models: Dict[str, Any] = {}

    def load_active_models(self) -> None:
        """Load trained models from registry into worker memory."""
        for name in ["isolation_forest", "local_outlier_factor", "lstm_autoencoder", "xgboost"]:
            try:
                if self.registry.has_model(name):
                    self._models[name] = self.registry.load_model(name)
                    logger.info("Worker loaded model '%s'", name)
            except Exception as e:
                logger.warning("Could not load model '%s': %s", name, e)

    async def start(self) -> None:
        """Start async event loop."""
        if self._is_running:
            return
        self.load_active_models()
        self._is_running = True
        self._task = asyncio.create_task(self._consume_loop())
        logger.info("SurveillanceWorker started successfully.")

    async def stop(self) -> None:
        """Stop worker cleanly."""
        self._is_running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        logger.info("SurveillanceWorker stopped.")

    async def _consume_loop(self) -> None:
        while self._is_running:
            kline = await self.buffer.pop(timeout_seconds=0.5)
            if kline is None:
                continue

            try:
                await self.process_kline(kline)
            except Exception as e:
                logger.error("Error processing kline for %s: %s", kline.symbol, e, exc_info=True)

    async def process_kline(self, kline: NormalizedKline) -> ScoredObservation:
        """Process a single incoming candle end-to-end through features and detectors."""
        t0 = time.perf_counter()
        sym = kline.symbol.upper()

        # 1. Feature Engineering
        feature_dict = self.pipeline.transform_kline(kline, self.window_manager)
        self.latest_features[sym] = feature_dict

        # Feature vector array
        vec = np.array([feature_dict.get(f, 0.0) for f in CANONICAL_FEATURES], dtype=np.float32)

        # 2. Parallel Model Inference
        model_scores: Dict[str, float] = {}
        feature_contribs: List[Dict[str, Any]] = []

        # A. Isolation Forest
        if "isolation_forest" in self._models:
            model_scores["isolation_forest"] = float(self._models["isolation_forest"].predict_score(vec)[0])

        # B. Local Outlier Factor
        if "local_outlier_factor" in self._models:
            model_scores["local_outlier_factor"] = float(self._models["local_outlier_factor"].predict_score(vec)[0])

        # C. LSTM Autoencoder
        if "lstm_autoencoder" in self._models:
            seq_candles = self.window_manager.get_candles(sym)
            if len(seq_candles) >= 30:
                df_seq = self.window_manager.to_dataframe(sym).iloc[-30:]
                feat_seq = self.pipeline.transform_dataframe(df_seq)[CANONICAL_FEATURES].values
                model_scores["lstm_autoencoder"] = self._models["lstm_autoencoder"].predict_score_sequence(feat_seq)
            else:
                model_scores["lstm_autoencoder"] = 0.0

        # D. XGBoost
        if "xgboost" in self._models:
            model_scores["xgboost"] = float(self._models["xgboost"].predict_score(vec)[0])
            # SHAP feature contributions
            raw_explanations = self._models["xgboost"].explain_instance(vec, top_k=4)
            feature_contribs = [{"feature": f, "impact": imp} for f, imp in raw_explanations]
        elif "isolation_forest" in self._models:
            raw_explanations = self._models["isolation_forest"].explain_instance(vec, top_k=3)
            feature_contribs = [{"feature": f, "impact": imp} for f, imp in raw_explanations]

        # 3. Trigger Explanations
        model_threshs = {
            "isolation_forest": getattr(self._models.get("isolation_forest"), "threshold", 0.85),
            "local_outlier_factor": getattr(self._models.get("local_outlier_factor"), "threshold", 0.90),
            "lstm_autoencoder": getattr(self._models.get("lstm_autoencoder"), "threshold", 0.80),
            "xgboost": getattr(self._models.get("xgboost"), "threshold", 0.85),
        }
        triggers = generate_trigger_reasons(feature_dict, model_scores, model_threshs)

        # 4. Ensemble Risk Score
        obs = self.ensemble_scorer.compute_risk(
            symbol=sym,
            timestamp_ms=kline.open_time,
            model_scores=model_scores,
            triggers=triggers,
            feature_contributions=feature_contribs,
        )
        obs.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 5. Concept Drift Tracking
        drift_res = self.drift_detector.update(sym, kline.open_time, feature_dict)

        # 6. Update Live Snapshot
        self.live_snapshots[sym] = SymbolSnapshot(
            symbol=sym,
            price=kline.close,
            return_1m=feature_dict.get("return_1m", 0.0),
            return_5m=feature_dict.get("return_5m", 0.0),
            volume_spike_ratio=feature_dict.get("volume_spike_ratio_5m", 1.0),
            risk_score=obs.risk_score,
            severity=obs.severity,
            is_anomaly=obs.is_anomaly,
            last_update_ms=kline.open_time,
            model_agreement=obs.model_scores,
            triggers=obs.triggers,
        )

        # 7. Alert Processing & Dispatch
        alert = self.alert_engine.process_observation(obs)
        if alert is not None:
            await self.dispatcher.dispatch(alert)
            await self.repository.save_alert(alert)

        # 8. Async Persistence
        await self.repository.save_candle(kline)
        await self.repository.save_feature_snapshot(obs, feature_dict)

        return obs
