"""
Unit and integration tests for Binance Public Data ingestion, normalization,
timestamp resolution (microseconds to UTC ms), deduplication, gap detection,
and feature engineering pipeline compatibility.
"""

import io
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from ingestion.normalizer import normalize_timestamp_ms, NormalizedKline
from ingestion.binance_public_data import (
    BinancePublicDataDownloader,
    BINANCE_KLINE_COLUMNS,
)
from ingestion.loader import load_historical_dataframe
from features.pipeline import FeaturePipeline, CANONICAL_FEATURES


def test_normalize_timestamp_ms():
    """Verify timestamp normalization across seconds, milliseconds, and microseconds."""
    # 1. 10-digit seconds timestamp (e.g. 1704067200 -> 2024-01-01 00:00:00 UTC)
    ts_sec = 1704067200
    assert normalize_timestamp_ms(ts_sec) == 1704067200000

    # 2. 13-digit milliseconds timestamp (standard Binance format before 2025)
    ts_ms = 1704067200000
    assert normalize_timestamp_ms(ts_ms) == 1704067200000

    # 3. 16-digit microseconds timestamp (Binance SPOT 2025+ format)
    ts_us = 1735689600000000
    assert normalize_timestamp_ms(ts_us) == 1735689600000

    # 4. String input conversion
    assert normalize_timestamp_ms("1735689600000000") == 1735689600000
    assert normalize_timestamp_ms("1704067200000") == 1704067200000


def test_parse_kline_csv_bytes_headerless():
    """Verify parsing authentic headerless 12-column CSV bytes."""
    # Simulate authentic raw Binance Public Data CSV lines (no header)
    csv_raw = (
        "1704067200000,42280.00,42300.00,42250.00,42290.00,10.5,1704067259999,444000.0,150,5.2,219000.0,0\n"
        "1704067260000,42290.00,42310.00,42285.00,42305.00,12.0,1704067319999,507000.0,180,6.0,253000.0,0\n"
    ).encode("utf-8")

    df = BinancePublicDataDownloader.parse_kline_csv_bytes(csv_raw, symbol="BTCUSDT")
    assert len(df) == 2
    assert list(df.columns) == BINANCE_KLINE_COLUMNS + ["symbol"]
    assert df["symbol"].iloc[0] == "BTCUSDT"
    assert df["open"].iloc[0] == 42280.00
    assert df["high"].iloc[0] == 42300.00
    assert df["close"].iloc[1] == 42305.00
    assert df["open_time"].iloc[0] == 1704067200000
    assert df["open_time"].iloc[1] == 1704067260000


def test_parse_kline_csv_bytes_with_header_and_microseconds():
    """Verify parsing CSV bytes with header row and 2025+ microsecond timestamps."""
    csv_raw = (
        "open_time,open,high,low,close,volume,close_time,quote_asset_volume,number_of_trades,taker_buy_base_volume,taker_buy_quote_volume,ignore\n"
        "1735689600000000,93500.00,93600.00,93450.00,93580.00,8.5,1735689659999999,795000.0,1200,4.2,393000.0,0\n"
        "1735689660000000,93580.00,93650.00,93570.00,93620.00,9.1,1735689719999999,851000.0,1350,5.0,468000.0,0\n"
    ).encode("utf-8")

    df = BinancePublicDataDownloader.parse_kline_csv_bytes(csv_raw, symbol="BTCUSDT")
    assert len(df) == 2
    # Timestamps must be normalized from 16-digit microseconds to 13-digit milliseconds
    assert df["open_time"].iloc[0] == 1735689600000
    assert df["close_time"].iloc[0] == 1735689659999
    assert df["open_time"].iloc[1] == 1735689660000


def test_duplicate_timestamp_handling():
    """Verify duplicate open_times are removed while preserving chronological order."""
    csv_raw = (
        "1704067200000,42000,42100,41900,42050,10,1704067259999,420000,100,5,210000,0\n"
        "1704067200000,42000,42100,41900,42050,10,1704067259999,420000,100,5,210000,0\n"  # Duplicate
        "1704067260000,42050,42120,42040,42080,11,1704067319999,462000,110,6,252000,0\n"
    ).encode("utf-8")

    df = BinancePublicDataDownloader.parse_kline_csv_bytes(csv_raw, symbol="BTCUSDT")
    assert len(df) == 2
    assert df["open_time"].is_monotonic_increasing
    assert not df["open_time"].duplicated().any()


def test_invalid_candle_geometry_filtering():
    """Verify candles violating geometry (e.g. low > high, negative volume) are purged."""
    csv_raw = (
        "1704067200000,42000,42100,41900,42050,10,1704067259999,420000,100,5,210000,0\n"
        "1704067260000,42000,41800,42200,42050,10,1704067319999,420000,100,5,210000,0\n"  # Invalid: high < low
        "1704067320000,42000,42100,41900,42050,-5,1704067379999,420000,100,5,210000,0\n"  # Invalid: negative volume
        "1704067380000,42050,42150,42000,42100,12,1704067439999,505000,120,6,252000,0\n"
    ).encode("utf-8")

    df = BinancePublicDataDownloader.parse_kline_csv_bytes(csv_raw, symbol="BTCUSDT")
    assert len(df) == 2
    assert df["open_time"].iloc[0] == 1704067200000
    assert df["open_time"].iloc[1] == 1704067380000


def test_feature_pipeline_compatibility(tmp_path):
    """Verify processed real data schema passes through FeaturePipeline cleanly."""
    # Generate 65 continuous 1-minute candles
    rows = []
    base_time = 1735689600000
    price = 90000.0
    for i in range(65):
        t = base_time + (i * 60_000)
        p_close = price + (i * 10.0)
        rows.append({
            "open_time": t,
            "open": price,
            "high": p_close + 5.0,
            "low": price - 5.0,
            "close": p_close,
            "volume": 20.0 + (i % 5),
            "close_time": t + 59_999,
            "quote_asset_volume": 1800000.0,
            "number_of_trades": 500,
            "taker_buy_base_volume": 10.0,
            "taker_buy_quote_volume": 900000.0,
            "ignore": 0,
            "symbol": "BTCUSDT",
        })

    df = pd.DataFrame(rows)
    test_csv = tmp_path / "btcusdt_1m_test.csv"
    df.to_csv(test_csv, index=False)

    loaded_df = load_historical_dataframe(test_csv)
    assert len(loaded_df) == 65

    pipeline = FeaturePipeline()
    feat_df = pipeline.transform_dataframe(loaded_df)
    assert len(feat_df) == 65
    for feat in CANONICAL_FEATURES:
        assert feat in feat_df.columns
        assert not feat_df[feat].isna().any(), f"NaN values in feature {feat}"
