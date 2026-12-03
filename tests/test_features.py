"""
Unit tests for CryptoGuard feature engineering pipeline.
Verifies mathematical correctness, zero look-ahead bias, train-serve skew parity,
and robustness against zero-division and edge cases.
"""

import numpy as np
import pandas as pd
import pytest

from features.pipeline import CANONICAL_FEATURES, FeaturePipeline
from features.rolling_windows import RollingWindowManager
from features.technical import (
    compute_bollinger_bands,
    compute_log_returns,
    compute_macd,
    compute_rsi,
    compute_simple_returns,
)
from ingestion.loader import load_historical_dataframe, dataframe_to_klines
from cryptoguard.config import get_project_root


@pytest.fixture
def sample_btc_df():
    """Load sample BTC 1m dataset."""
    root = get_project_root()
    path = root / "data" / "raw" / "sample_btcusdt_1m.csv"
    return load_historical_dataframe(path)


def test_zero_lookahead_leakage(sample_btc_df):
    """
    CRITICAL QUANT TEST:
    Verify that altering future prices has ZERO impact on historical feature values at timestamp t.
    """
    pipeline = FeaturePipeline()
    df_original = sample_btc_df.copy()
    features_orig = pipeline.transform_dataframe(df_original)

    # Pick an evaluation index t = 100
    t = 100
    orig_values_at_t = features_orig.loc[t, CANONICAL_FEATURES].to_dict()

    # Now alter future rows (from t+1 onwards) with massive fake pump numbers
    df_altered = df_original.copy()
    df_altered.loc[t + 1:, "close"] *= 10.0
    df_altered.loc[t + 1:, "high"] *= 10.0
    df_altered.loc[t + 1:, "volume"] *= 50.0

    features_altered = pipeline.transform_dataframe(df_altered)
    altered_values_at_t = features_altered.loc[t, CANONICAL_FEATURES].to_dict()

    for feat in CANONICAL_FEATURES:
        orig_val = orig_values_at_t[feat]
        alt_val = altered_values_at_t[feat]
        assert pytest.approx(orig_val, rel=1e-5, abs=1e-5) == alt_val, (
            f"Lookahead leakage detected on feature '{feat}'! Original: {orig_val}, Altered: {alt_val}"
        )


def test_streaming_vs_batch_feature_parity(sample_btc_df):
    """
    CRITICAL PRODUCTION TEST:
    Verify exact parity between vectorized batch transformation (offline training)
    and incremental rolling window transformation (live streaming inference).
    """
    pipeline = FeaturePipeline()
    window_manager = RollingWindowManager(max_window_candles=120)

    # Compute batch features
    df_subset = sample_btc_df.iloc[:80].copy()
    batch_features = pipeline.transform_dataframe(df_subset)

    klines = dataframe_to_klines(df_subset)

    # Stream candles sequentially into rolling manager
    streaming_features_list = []
    for kline in klines:
        feat_dict = pipeline.transform_kline(kline, window_manager)
        streaming_features_list.append(feat_dict)

    # Check parity on last 20 candles (after warm-up)
    for idx in range(60, 80):
        batch_row = batch_features.iloc[idx]
        stream_row = streaming_features_list[idx]

        for feat in CANONICAL_FEATURES:
            if feat == "minutes_since_last_anomaly":
                continue  # Stateful recency is default
            b_val = float(batch_row[feat])
            s_val = float(stream_row[feat])
            assert pytest.approx(b_val, rel=1e-4, abs=1e-4) == s_val, (
                f"Train-serve skew at index {idx} on feature '{feat}': batch={b_val}, stream={s_val}"
            )


def test_rsi_bounds_and_dynamics():
    """Verify RSI produces values strictly bounded within [0, 100]."""
    # Monotonically increasing prices -> RSI should be high (>70)
    rising_prices = pd.Series([100.0 * (1.01 ** i) for i in range(50)])
    rsi_rising = compute_rsi(rising_prices, period=14)
    assert (rsi_rising >= 0.0).all() and (rsi_rising <= 100.0).all()
    assert rsi_rising.iloc[-1] > 80.0

    # Monotonically falling prices -> RSI should be low (<30)
    falling_prices = pd.Series([100.0 * (0.99 ** i) for i in range(50)])
    rsi_falling = compute_rsi(falling_prices, period=14)
    assert (rsi_falling >= 0.0).all() and (rsi_falling <= 100.0).all()
    assert rsi_falling.iloc[-1] < 20.0


def test_bollinger_bands_geometry():
    """Verify Upper Band >= Middle Band >= Lower Band."""
    np.random.seed(42)
    prices = pd.Series(np.random.normal(100, 2, size=60))
    bb = compute_bollinger_bands(prices, window=20, num_std=2.0)
    
    assert (bb["bollinger_upper_20m"] >= bb["bollinger_sma_20m"]).all()
    assert (bb["bollinger_sma_20m"] >= bb["bollinger_lower_20m"]).all()
    assert (bb["bollinger_bandwidth_20m"] >= 0.0).all()


def test_zero_division_and_flat_data():
    """Verify pipeline handles completely flat prices and zero volumes without NaNs or Infs."""
    flat_df = pd.DataFrame({
        "open_time": [1000 + i * 60_000 for i in range(60)],
        "close_time": [1000 + (i + 1) * 60_000 - 1 for i in range(60)],
        "open": [100.0] * 60,
        "high": [100.0] * 60,
        "low": [100.0] * 60,
        "close": [100.0] * 60,
        "volume": [0.0] * 60,
        "quote_asset_volume": [0.0] * 60,
        "number_of_trades": [0] * 60,
        "taker_buy_base_volume": [0.0] * 60,
        "taker_buy_quote_volume": [0.0] * 60,
        "symbol": ["TESTUSDT"] * 60,
    })

    pipeline = FeaturePipeline()
    feat_df = pipeline.transform_dataframe(flat_df)

    # Must contain zero NaNs and zero Infs
    assert not feat_df[CANONICAL_FEATURES].isna().any().any()
    assert not np.isinf(feat_df[CANONICAL_FEATURES].values).any()
