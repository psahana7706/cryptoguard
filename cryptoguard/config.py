"""
Type-safe configuration loader and validation for CryptoGuard.
Parses YAML files and merges environment variables into Pydantic models.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field, field_validator


# ------------------------------------------------------------------------------
# App Configuration Schemas
# ------------------------------------------------------------------------------

class RestConfig(BaseModel):
    base_url: str = "https://api.binance.com"
    klines_endpoint: str = "/api/v3/klines"
    depth_endpoint: str = "/api/v3/depth"
    rate_limit_per_minute: int = 1200
    timeout_seconds: int = 10
    retry_attempts: int = 3
    retry_backoff_factor: float = 1.5


class WebSocketConfig(BaseModel):
    base_url: str = "wss://stream.binance.com:9443/ws"
    combined_stream_url: str = "wss://stream.binance.com:9443/stream"
    streams: List[str] = Field(default_factory=lambda: ["kline_1m", "trade", "depth5@100ms"])
    heartbeat_interval_seconds: int = 30
    reconnect_delay_seconds: int = 5
    max_reconnect_attempts: int = 10
    stale_data_timeout_seconds: int = 45


class PublicDataConfig(BaseModel):
    base_url: str = "https://data.binance.vision/data/spot"
    default_symbols: List[str] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    default_interval: str = "1m"
    default_start_date: str = "2025-01-01"
    default_end_date: str = "2025-01-02"
    raw_dir: str = "data/raw/binance_public"
    processed_dir: str = "data/processed"


class IngestionConfig(BaseModel):
    exchange: str = "binance"
    symbols: List[str] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT"])
    rest: RestConfig = Field(default_factory=RestConfig)
    websocket: WebSocketConfig = Field(default_factory=WebSocketConfig)
    public_data: PublicDataConfig = Field(default_factory=PublicDataConfig)



class RedisConfig(BaseModel):
    url: str = "redis://localhost:6379/0"
    stream_key: str = "cryptoguard:market_events"
    consumer_group: str = "detector_workers"
    consumer_name: str = "worker_1"
    max_len: int = 20000


class BufferConfig(BaseModel):
    mode: str = "asyncio"  # "asyncio" or "redis"
    max_size: int = 10000
    drop_policy: str = "drop_oldest"  # "drop_oldest", "block", "error"
    redis: RedisConfig = Field(default_factory=RedisConfig)


class FeatureConfig(BaseModel):
    time_windows_minutes: List[int] = Field(default_factory=lambda: [1, 5, 15, 60])
    bollinger_window: int = 20
    bollinger_std_dev: float = 2.0
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    volume_spike_quantile: float = 0.95
    orderbook_depth_levels: int = 5
    history_buffer_minutes: int = 180


class StorageConfig(BaseModel):
    database_url: str = "sqlite+aiosqlite:///data/storage/cryptoguard.db"
    batch_size: int = 50
    flush_interval_seconds: float = 2.0
    clean_history_retention_days: int = 30


class AlertThresholds(BaseModel):
    low: float = 40.0
    medium: float = 65.0
    high: float = 80.0
    critical: float = 90.0


class AlertChannels(BaseModel):
    console: bool = True
    websocket: bool = True
    telegram: bool = False
    discord: bool = False


class AlertConfig(BaseModel):
    thresholds: AlertThresholds = Field(default_factory=AlertThresholds)
    cooldown_seconds: int = 300
    deduplication_window_seconds: int = 60
    channels: AlertChannels = Field(default_factory=AlertChannels)


class ApiConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])
    websocket_broadcast_interval_ms: int = 1000


class AppMetadata(BaseModel):
    name: str = "CryptoGuard"
    version: str = "0.1.0"
    description: str = "Streaming Anomaly & Pump-and-Dump Detection Platform"
    environment: str = "development"
    debug: bool = False


class AppConfig(BaseModel):
    app: AppMetadata = Field(default_factory=AppMetadata)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    buffer: BufferConfig = Field(default_factory=BufferConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    alerts: AlertConfig = Field(default_factory=AlertConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


# ------------------------------------------------------------------------------
# Model Configuration Schemas
# ------------------------------------------------------------------------------

class ModelFeaturesConfig(BaseModel):
    numerical_features: List[str] = Field(default_factory=list)
    scaling: str = "robust"


class IsolationForestConfig(BaseModel):
    enabled: bool = True
    n_estimators: int = 150
    contamination: float = 0.03
    max_samples: int = 256
    random_state: int = 42
    n_jobs: int = -1


class LocalOutlierFactorConfig(BaseModel):
    enabled: bool = True
    n_neighbors: int = 25
    contamination: float = 0.03
    novelty: bool = True
    metric: str = "minkowski"
    p: int = 2


class LstmAutoencoderConfig(BaseModel):
    enabled: bool = True
    sequence_length: int = 30
    input_dim: int = 16
    hidden_dims: List[int] = Field(default_factory=lambda: [64, 32])
    latent_dim: int = 16
    dropout: float = 0.15
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 50
    early_stopping_patience: int = 7
    reconstruction_percentile_threshold: float = 97.5
    device: str = "cpu"
    random_seed: int = 42


class XGBoostConfig(BaseModel):
    enabled: bool = True
    max_depth: int = 5
    learning_rate: float = 0.05
    n_estimators: int = 200
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    scale_pos_weight: float = 12.0
    objective: str = "binary:logistic"
    eval_metric: str = "aucpr"
    decision_threshold: float = 0.65
    random_state: int = 42
    enable_shap: bool = True


class RiverDriftConfig(BaseModel):
    enabled: bool = True
    monitored_features: List[str] = Field(default_factory=lambda: ["return_5m", "volume_spike_ratio_5m"])
    delta: float = 0.002
    clock: int = 32


class EnsembleWeights(BaseModel):
    isolation_forest: float = 0.20
    local_outlier_factor: float = 0.15
    lstm_autoencoder: float = 0.30
    xgboost: float = 0.35


class EnsembleCalibration(BaseModel):
    lstm_error_scale: float = 1.5
    iforest_shift: float = 0.5
    lof_shift: float = 1.0


class EnsembleConfig(BaseModel):
    weights: EnsembleWeights = Field(default_factory=EnsembleWeights)
    calibration: EnsembleCalibration = Field(default_factory=EnsembleCalibration)
    severity_tiers: Dict[str, List[float]] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    features: ModelFeaturesConfig = Field(default_factory=ModelFeaturesConfig)
    isolation_forest: IsolationForestConfig = Field(default_factory=IsolationForestConfig)
    local_outlier_factor: LocalOutlierFactorConfig = Field(default_factory=LocalOutlierFactorConfig)
    lstm_autoencoder: LstmAutoencoderConfig = Field(default_factory=LstmAutoencoderConfig)
    xgboost: XGBoostConfig = Field(default_factory=XGBoostConfig)
    river_drift: RiverDriftConfig = Field(default_factory=RiverDriftConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)


# ------------------------------------------------------------------------------
# Configuration Loaders
# ------------------------------------------------------------------------------

def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def load_yaml(file_path: Path | str) -> Dict[str, Any]:
    """Safely parse a YAML file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_app_config(custom_path: Optional[str] = None) -> AppConfig:
    """Load, validate, and return the application configuration."""
    if custom_path:
        path = Path(custom_path)
    else:
        path = get_project_root() / "configs" / "app_config.yaml"
    
    data = load_yaml(path)
    
    # Environment variable overrides
    if "DATABASE_URL" in os.environ and "storage" in data:
        data["storage"]["database_url"] = os.environ["DATABASE_URL"]
    if "BUFFER_MODE" in os.environ and "buffer" in data:
        data["buffer"]["mode"] = os.environ["BUFFER_MODE"]
    if "API_PORT" in os.environ and "api" in data:
        data["api"]["port"] = int(os.environ["API_PORT"])

    return AppConfig.model_validate(data)


def load_model_config(custom_path: Optional[str] = None) -> ModelConfig:
    """Load, validate, and return the model hyperparameters configuration."""
    if custom_path:
        path = Path(custom_path)
    else:
        path = get_project_root() / "configs" / "model_config.yaml"
    
    data = load_yaml(path)
    return ModelConfig.model_validate(data)
