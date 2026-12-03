"""
Pydantic v2 schemas for CryptoGuard FastAPI REST endpoints and WebSocket payloads.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "0.1.0"
    uptime_seconds: float
    buffer_depth: int
    models_loaded: List[str]
    ingestion: Dict[str, Any]
    active_websocket_clients: int


class SymbolSnapshot(BaseModel):
    symbol: str
    price: float
    return_1m: float
    return_5m: float
    volume_spike_ratio: float
    risk_score: float
    severity: str
    is_anomaly: bool
    last_update_ms: int
    model_agreement: Dict[str, float] = Field(default_factory=dict)
    triggers: List[str] = Field(default_factory=list)


class AlertSchema(BaseModel):
    alert_id: str
    symbol: str
    timestamp_ms: int
    risk_score: float
    severity: str
    triggers: List[str]
    model_agreement: Dict[str, float]
    is_suppressed: bool = False
    suppression_reason: Optional[str] = None
    created_at_ms: int


class CoinDeepDiveResponse(BaseModel):
    symbol: str
    snapshot: Optional[SymbolSnapshot]
    candles: List[Dict[str, Any]]
    features: Dict[str, float] = Field(default_factory=dict)
    model_scores: Dict[str, float] = Field(default_factory=dict)
    feature_contributions: List[Dict[str, Any]] = Field(default_factory=list)
    recent_alerts: List[AlertSchema] = Field(default_factory=list)


class ModelMetricItem(BaseModel):
    model_name: str
    model_type: str
    pr_auc: float
    f1_score: float
    precision: float
    recall: float
    decision_threshold: float
    false_positives_per_coin_day: float
    lead_time_minutes: str
    p50_latency_us: float
    throughput_ops_sec: float
    version: str


class ModelMetricsResponse(BaseModel):
    evaluation_mode: str = "offline_held_out_test_set"
    embargo_buffer_minutes: int = 90
    models: List[ModelMetricItem]


class ReplayStartRequest(BaseModel):
    dataset_file: str = "data/raw/sample_pump_candidate_1m.csv"
    symbol: str = "PUMP_CANDIDATE"
    speed_multiplier: float = 60.0


class ReplayStatusResponse(BaseModel):
    is_running: bool
    current_index: int
    total_candles: int
    progress_percent: float
    speed_multiplier: float
    current_symbol: Optional[str] = None
    current_price: Optional[float] = None
    current_timestamp_ms: Optional[int] = None
