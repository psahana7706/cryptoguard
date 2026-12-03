"""
Unit tests for CryptoGuard ingestion, validation, and historical data loading.
"""

import time
import pytest
from cryptoguard.config import get_project_root
from ingestion.loader import load_historical_dataframe, dataframe_to_klines
from ingestion.normalizer import (
    EventDeduplicator,
    NormalizedKline,
    StreamGapDetector,
    normalize_binance_raw_kline,
)


def test_normalized_kline_geometry_validation():
    """Verify geometry checks on candlestick extremes and volume constraints."""
    # 1. Valid candle
    valid_kline = NormalizedKline(
        symbol="BTCUSDT",
        open_time=1700000000000,
        open=50000.0,
        high=50500.0,
        low=49800.0,
        close=50200.0,
        volume=10.5,
        close_time=1700000059999,
        taker_buy_base_volume=5.2,
    )
    is_valid, err = valid_kline.validate_geometry()
    assert is_valid is True
    assert err is None

    # 2. Invalid high: high is less than close
    bad_high = valid_kline.model_copy(update={"high": 50100.0, "close": 50200.0})
    is_valid, err = bad_high.validate_geometry()
    assert is_valid is False
    assert "Invalid high" in err

    # 3. Invalid low: low is greater than open
    bad_low = valid_kline.model_copy(update={"low": 50100.0, "open": 50000.0})
    is_valid, err = bad_low.validate_geometry()
    assert is_valid is False
    assert "Invalid low" in err

    # 4. Negative volume
    bad_vol = valid_kline.model_copy(update={"volume": -1.0})
    is_valid, err = bad_vol.validate_geometry()
    assert is_valid is False
    assert "Negative volume" in err

    # 5. Taker buy exceeding total volume
    bad_taker = valid_kline.model_copy(update={"volume": 10.0, "taker_buy_base_volume": 15.0})
    is_valid, err = bad_taker.validate_geometry()
    assert is_valid is False
    assert "exceeds total volume" in err


def test_event_deduplicator():
    """Verify duplicate stream events are recognized and filtered."""
    dedup = EventDeduplicator(capacity=100)

    # First event
    assert dedup.is_duplicate("BTCUSDT", 1700000000000) is False
    
    # Duplicate event
    assert dedup.is_duplicate("BTCUSDT", 1700000000000) is True

    # Same timestamp, different symbol
    assert dedup.is_duplicate("ETHUSDT", 1700000000000) is False

    # New timestamp
    assert dedup.is_duplicate("BTCUSDT", 1700000060000) is False


def test_stream_gap_detector():
    """Verify gap detector reports exact missed candle intervals."""
    detector = StreamGapDetector(step_ms=60_000)

    # First candle
    assert detector.check_gap("BTCUSDT", 1700000000000) is None

    # Sequential candle (+60s)
    assert detector.check_gap("BTCUSDT", 1700000060000) == 0

    # Gap of 3 minutes (+180s = 2 missing intervals)
    assert detector.check_gap("BTCUSDT", 1700000240000) == 2

    # Out of order timestamp
    assert detector.check_gap("BTCUSDT", 1700000180000) == -1


def test_raw_kline_normalization():
    """Verify conversion from raw Binance REST array into NormalizedKline."""
    raw_array = [
        1700000000000, "50000.00", "50500.00", "49800.00", "50200.00", "12.345",
        1700000059999, "618500.00", 350, "6.123", "307000.00", "0"
    ]
    kline = normalize_binance_raw_kline(raw_array, "BTCUSDT")

    assert kline.symbol == "BTCUSDT"
    assert kline.open == 50000.0
    assert kline.close == 50200.0
    assert kline.number_of_trades == 350
    assert kline.taker_buy_base_volume == 6.123


def test_load_historical_dataframe():
    """Verify loading historical CSV dataset."""
    root = get_project_root()
    path = root / "data" / "raw" / "sample_btcusdt_1m.csv"
    df = load_historical_dataframe(path)

    assert not df.empty
    assert len(df) == 1440
    assert df["open_time"].is_monotonic_increasing
    klines = dataframe_to_klines(df)
    assert len(klines) == 1440
    assert klines[0].symbol == "BTCUSDT"
