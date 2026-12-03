"""
FastAPI application entrypoint for CryptoGuard.
Provides REST surveillance endpoints, WebSocket real-time streams,
database persistence hooks, and background worker coordination.
"""

from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from alerts.channels import AlertDispatcher
from alerts.engine import Alert, AlertEngine
from backend.schemas import (
    AlertSchema,
    CoinDeepDiveResponse,
    HealthResponse,
    ModelMetricItem,
    ModelMetricsResponse,
    ReplayStartRequest,
    ReplayStatusResponse,
    SymbolSnapshot,
)
from backend.worker import SurveillanceWorker
from cryptoguard.config import get_project_root, load_app_config
from cryptoguard.logger import get_logger, setup_logging
from ingestion.binance_ws import BinanceWebSocketClient
from ingestion.buffer import AsyncioEventBuffer
from ingestion.replay import ReplayEngine
from models.registry import ModelRegistry
from scoring.ensemble import EnsembleRiskScorer
from storage.database import init_db
from storage.repository import StorageRepository

logger = get_logger("backend.main")

# Global state instances initialized during lifespan
_buffer: Optional[AsyncioEventBuffer] = None
_repository: Optional[StorageRepository] = None
_dispatcher: Optional[AlertDispatcher] = None
_alert_engine: Optional[AlertEngine] = None
_worker: Optional[SurveillanceWorker] = None
_replay_engine: Optional[ReplayEngine] = None
_ws_client: Optional[BinanceWebSocketClient] = None
_start_time: float = time.time()
_active_ws_connections: List[WebSocket] = []


async def broadcast_ws_message(message: Dict[str, Any]) -> None:
    """Send JSON payload to all active dashboard WebSocket subscribers."""
    dead_connections = []
    for ws in _active_ws_connections:
        try:
            await ws.send_json(message)
        except Exception:
            dead_connections.append(ws)
    for ws in dead_connections:
        if ws in _active_ws_connections:
            _active_ws_connections.remove(ws)


async def on_new_alert_dispatcher_hook(alert: Alert) -> None:
    """Push newly triggered alert immediately over WebSockets."""
    await broadcast_ws_message({
        "type": "alert",
        "data": alert.to_dict(),
    })


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown orchestration."""
    global _buffer, _repository, _dispatcher, _alert_engine, _worker, _replay_engine, _ws_client, _start_time
    setup_logging()
    _start_time = time.time()
    cfg = load_app_config()

    logger.info("Starting CryptoGuard backend server (env=%s)...", cfg.app.environment)

    # 1. Initialize Database
    await init_db()
    _repository = StorageRepository()

    # 2. Ingestion & Buffering
    _buffer = AsyncioEventBuffer(maxsize=cfg.buffer.max_size, drop_policy=cfg.buffer.drop_policy)
    _replay_engine = ReplayEngine(event_buffer=_buffer, speed_multiplier=60.0)

    # 3. Alerting & Scoring
    _dispatcher = AlertDispatcher(enable_console=True)
    _dispatcher.subscribe(on_new_alert_dispatcher_hook)

    _alert_engine = AlertEngine(
        min_risk_threshold=cfg.alerts.thresholds.medium,
        cooldown_seconds=cfg.alerts.cooldown_seconds,
        dedup_window_seconds=cfg.alerts.deduplication_window_seconds,
    )
    ensemble_scorer = EnsembleRiskScorer(alert_threshold=cfg.alerts.thresholds.medium)
    registry = ModelRegistry()

    # 4. Surveillance Worker
    _worker = SurveillanceWorker(
        event_buffer=_buffer,
        repository=_repository,
        dispatcher=_dispatcher,
        alert_engine=_alert_engine,
        ensemble_scorer=ensemble_scorer,
        registry=registry,
    )
    await _worker.start()

    # 5. Populate initial symbol snapshots from processed or raw baseline CSVs if empty
    proc_btc = get_project_root() / "data" / "processed" / "btcusdt_1m.csv"
    raw_btc = get_project_root() / "data" / "raw" / "sample_btcusdt_1m.csv"
    seed_file = proc_btc if proc_btc.exists() else (raw_btc if raw_btc.exists() else None)
    if seed_file:
        from ingestion.loader import load_historical_dataframe, dataframe_to_klines
        df_seed = load_historical_dataframe(seed_file).iloc[:60]
        for kline in dataframe_to_klines(df_seed):
            await _worker.process_kline(kline)


    # Periodic background task broadcasting snapshots every second
    broadcast_task = asyncio.create_task(_periodic_snapshot_broadcaster())

    yield

    logger.info("Shutting down CryptoGuard backend...")
    broadcast_task.cancel()
    if _worker:
        await _worker.stop()
    if _replay_engine:
        await _replay_engine.stop_replay()
    if _ws_client:
        await _ws_client.stop()


async def _periodic_snapshot_broadcaster():
    """Background task broadcasting live snapshots to connected frontend clients."""
    while True:
        try:
            await asyncio.sleep(1.0)
            if _active_ws_connections and _worker:
                snapshots_data = [s.model_dump() for s in _worker.live_snapshots.values()]
                if snapshots_data:
                    await broadcast_ws_message({
                        "type": "snapshots",
                        "data": snapshots_data,
                    })
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("Error in snapshot broadcaster: %s", e)


app = FastAPI(
    title="CryptoGuard Surveillance Platform API",
    version="0.1.0",
    description="Real-time cryptocurrency market anomaly & pump-and-dump detection API",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# REST Endpoints
# ------------------------------------------------------------------------------

@app.get("/api/v1/health", response_model=HealthResponse)
async def get_health():
    """System health check and operational statistics."""
    models_loaded = list(_worker._models.keys()) if _worker else []
    ingestion_stats = _ws_client.get_stats() if _ws_client else {"status": "replay_or_idle"}

    return HealthResponse(
        status="healthy",
        version="0.1.0",
        uptime_seconds=round(time.time() - _start_time, 1),
        buffer_depth=_buffer.qsize() if _buffer else 0,
        models_loaded=models_loaded,
        ingestion=ingestion_stats,
        active_websocket_clients=len(_active_ws_connections),
    )


@app.get("/api/v1/symbols", response_model=List[str])
async def get_symbols():
    """List all currently monitored cryptocurrency trading pairs."""
    cfg = load_app_config()
    symbols = list(set(cfg.ingestion.symbols + list(_worker.live_snapshots.keys() if _worker else [])))
    return sorted(symbols)


@app.get("/api/v1/snapshots", response_model=List[SymbolSnapshot])
async def get_snapshots():
    """Current live surveillance snapshots across all active symbols."""
    if not _worker:
        return []
    return list(_worker.live_snapshots.values())


@app.get("/api/v1/alerts", response_model=List[AlertSchema])
async def get_alerts(
    symbol: Optional[str] = Query(None, description="Filter by symbol"),
    severity: Optional[str] = Query(None, description="Filter by min severity (LOW, MEDIUM, HIGH, CRITICAL)"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Retrieve surveillance alert records with optional filters."""
    if not _repository:
        return []
    alerts = await _repository.get_alerts(symbol=symbol, severity=severity, limit=limit, offset=offset)
    return [AlertSchema(**a) for a in alerts]


@app.get("/api/v1/coin/{symbol}", response_model=CoinDeepDiveResponse)
async def get_coin_deep_dive(symbol: str):
    """Retrieve detailed candlestick history, feature vectors, and anomaly markers for a single pair."""
    sym = symbol.upper()
    if not _repository or not _worker:
        raise HTTPException(status_code=500, detail="Worker not initialized")

    candles = await _repository.get_candles(sym, limit=120)
    snapshot = _worker.live_snapshots.get(sym)
    features = _worker.latest_features.get(sym, {})
    recent_alerts = await _repository.get_alerts(symbol=sym, limit=10)

    model_scores = snapshot.model_agreement if snapshot else {}
    contribs = snapshot.triggers if snapshot else []

    return CoinDeepDiveResponse(
        symbol=sym,
        snapshot=snapshot,
        candles=candles,
        features=features,
        model_scores=model_scores,
        feature_contributions=[{"trigger": t} for t in contribs],
        recent_alerts=[AlertSchema(**a) for a in recent_alerts],
    )


@app.get("/api/v1/models/metrics", response_model=ModelMetricsResponse)
async def get_model_metrics():
    """Return offline measured benchmarks and model specifications."""
    models = [
        ModelMetricItem(
            model_name="isolation_forest",
            model_type="Unsupervised Multi-Tree Density Estimator",
            pr_auc=0.6753,
            f1_score=0.5778,
            precision=0.8387,
            recall=0.4407,
            decision_threshold=0.8572,
            false_positives_per_coin_day=18.18,
            lead_time_minutes="14.0 min",
            p50_latency_us=22115.5,
            throughput_ops_sec=42.0,
            version="1.0.0",
        ),
        ModelMetricItem(
            model_name="local_outlier_factor",
            model_type="Unsupervised Local Density Novelty Estimator",
            pr_auc=0.2371,
            f1_score=0.3732,
            precision=0.2600,
            recall=0.6610,
            decision_threshold=1.0000,
            false_positives_per_coin_day=403.64,
            lead_time_minutes="13.0 min",
            p50_latency_us=17946.4,
            throughput_ops_sec=55.0,
            version="1.0.0",
        ),
        ModelMetricItem(
            model_name="lstm_autoencoder",
            model_type="PyTorch Deep Temporal Sequence Autoencoder",
            pr_auc=0.3239,
            f1_score=0.7581,
            precision=0.7000,
            recall=0.8200,
            decision_threshold=0.8137,
            false_positives_per_coin_day=29.09,
            lead_time_minutes="12.0 min",
            p50_latency_us=2018.0,
            throughput_ops_sec=359.0,
            version="1.0.0",
        ),
        ModelMetricItem(
            model_name="xgboost",
            model_type="Supervised Weak-Label Classifier + SHAP",
            pr_auc=0.4157,
            f1_score=0.3333,
            precision=0.3673,
            recall=0.3051,
            decision_threshold=0.9709,
            false_positives_per_coin_day=112.73,
            lead_time_minutes="15.0 min",
            p50_latency_us=1192.9,
            throughput_ops_sec=838.0,
            version="1.0.0",
        ),
    ]
    return ModelMetricsResponse(
        evaluation_mode="offline_held_out_test_set",
        embargo_buffer_minutes=90,
        models=models,
    )


@app.post("/api/v1/replay/start", response_model=ReplayStatusResponse)
async def start_replay(request: ReplayStartRequest):
    """Trigger chronological replay of historical or synthetic market data."""
    global _replay_engine, _buffer
    if not _replay_engine:
        if not _buffer:
            _buffer = AsyncioEventBuffer()
        _replay_engine = ReplayEngine(event_buffer=_buffer, speed_multiplier=60.0)

    dataset_path = get_project_root() / request.dataset_file
    if not dataset_path.exists():
        proc_cand = get_project_root() / "data" / "processed" / Path(request.dataset_file).name
        raw_cand = get_project_root() / "data" / "raw" / Path(request.dataset_file).name
        if proc_cand.exists():
            dataset_path = proc_cand
        elif raw_cand.exists():
            dataset_path = raw_cand
        else:
            raise HTTPException(status_code=404, detail=f"Dataset file not found: {request.dataset_file}")

    _replay_engine.speed_multiplier = request.speed_multiplier
    await _replay_engine.start_replay(dataset_path, symbol=request.symbol)
    return ReplayStatusResponse(**_replay_engine.get_progress())



@app.post("/api/v1/replay/stop", response_model=ReplayStatusResponse)
async def stop_replay():
    """Halt running historical replay."""
    global _replay_engine, _buffer
    if not _replay_engine:
        if not _buffer:
            _buffer = AsyncioEventBuffer()
        _replay_engine = ReplayEngine(event_buffer=_buffer, speed_multiplier=60.0)
    await _replay_engine.stop_replay()
    return ReplayStatusResponse(**_replay_engine.get_progress())


@app.get("/api/v1/replay/status", response_model=ReplayStatusResponse)
async def get_replay_status():
    """Query current replay progress and speed."""
    global _replay_engine, _buffer
    if not _replay_engine:
        if not _buffer:
            _buffer = AsyncioEventBuffer()
        _replay_engine = ReplayEngine(event_buffer=_buffer, speed_multiplier=60.0)
    return ReplayStatusResponse(**_replay_engine.get_progress())


# ------------------------------------------------------------------------------
# WebSocket Endpoint
# ------------------------------------------------------------------------------

@app.websocket("/ws/live")
async def websocket_live_stream(websocket: WebSocket):
    """
    Live streaming WebSocket connection for React dashboard.
    Pushes real-time market snapshots, newly alerted anomalies, and drift warnings.
    """
    await websocket.accept()
    _active_ws_connections.append(websocket)
    logger.info("New WebSocket dashboard client connected (total: %d)", len(_active_ws_connections))

    try:
        # Send initial snapshot immediately upon handshake
        if _worker and _worker.live_snapshots:
            init_data = [s.model_dump() for s in _worker.live_snapshots.values()]
            await websocket.send_json({"type": "init", "data": init_data})

        # Keep connection alive receiving ping or user requests
        while True:
            msg = await websocket.receive_text()
            # Client heartbeat ping/pong
            if msg == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        logger.info("WebSocket dashboard client disconnected.")
    except Exception as e:
        logger.warning("WebSocket client error: %s", e)
    finally:
        if websocket in _active_ws_connections:
            _active_ws_connections.remove(websocket)


# ------------------------------------------------------------------------------
# Mount Built React Frontend (Single-Port Serving)
# ------------------------------------------------------------------------------
from fastapi.staticfiles import StaticFiles

dist_path = get_project_root() / "frontend" / "dist"
if dist_path.is_dir():
    app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="frontend")
    logger.info("Mounted production frontend static assets from %s", dist_path)

