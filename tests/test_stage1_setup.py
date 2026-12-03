"""
Stage 1 verification test suite for CryptoGuard.
Verifies project directory structure, YAML configs, Pydantic validation,
logging initialization, and sample dataset integrity.
"""

from pathlib import Path
import pytest
from cryptoguard.config import (
    get_project_root,
    load_app_config,
    load_model_config,
    AppConfig,
    ModelConfig,
)
from cryptoguard.logger import setup_logging, get_logger
from scripts.seed_sample_data import BINANCE_COLUMNS, verify_dataset
import pandas as pd


def test_directory_structure_exists():
    """Verify that all core monorepo packages and directories exist."""
    root = get_project_root()
    expected_dirs = [
        "configs",
        "data/raw",
        "data/processed",
        "data/synthetic",
        "data/storage",
        "cryptoguard",
        "ingestion",
        "features",
        "labeling",
        "models",
        "scoring",
        "alerts",
        "storage",
        "evaluation",
        "backend",
        "frontend",
        "scripts",
        "tests",
    ]
    for d in expected_dirs:
        dir_path = root / d
        assert dir_path.is_dir(), f"Expected directory missing: {dir_path}"


def test_app_config_validation():
    """Verify app_config.yaml loads and conforms to Pydantic schema."""
    config = load_app_config()
    assert isinstance(config, AppConfig)
    assert config.app.name == "CryptoGuard"
    assert "BTCUSDT" in config.ingestion.symbols
    assert config.buffer.mode in ["asyncio", "redis"]
    assert config.alerts.thresholds.critical >= config.alerts.thresholds.high
    assert config.features.bollinger_window > 0


def test_model_config_validation():
    """Verify model_config.yaml loads and conforms to Pydantic schema."""
    config = load_model_config()
    assert isinstance(config, ModelConfig)
    
    # Check baseline models are enabled
    assert config.isolation_forest.enabled is True
    assert config.local_outlier_factor.enabled is True
    assert config.local_outlier_factor.novelty is True  # Mandatory for streaming out-of-sample inference
    assert config.lstm_autoencoder.sequence_length > 0
    assert config.xgboost.scale_pos_weight > 1.0  # Imbalance handled
    
    # Check ensemble weights
    weights = config.ensemble.weights
    total_weight = (
        weights.isolation_forest
        + weights.local_outlier_factor
        + weights.lstm_autoencoder
        + weights.xgboost
    )
    assert pytest.approx(total_weight, rel=1e-3) == 1.0


def test_logger_initialization(tmp_path):
    """Verify structured logger initializes without error and can emit logs."""
    setup_logging()
    logger = get_logger("test_module")
    logger.info("Stage 1 test log emission successful")
    assert logger.name == "cryptoguard.test_module"


def test_sample_datasets_integrity():
    """Verify sample datasets exist, have non-zero candles, and pass strict exchange schema validation."""
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    btc_file = raw_dir / "sample_btcusdt_1m.csv"
    pump_file = raw_dir / "sample_pump_candidate_1m.csv"

    assert btc_file.exists(), f"Missing {btc_file}"
    assert pump_file.exists(), f"Missing {pump_file}"

    btc_df = pd.read_csv(btc_file)
    pump_df = pd.read_csv(pump_file)

    assert len(btc_df) >= 1440, "BTC sample must have at least 1,440 candles (24h)"
    assert len(pump_df) >= 1440, "Pump candidate sample must have at least 1,440 candles (24h)"

    assert verify_dataset(btc_df, "BTCUSDT 1m") is True
    assert verify_dataset(pump_df, "Pump Candidate 1m") is True
