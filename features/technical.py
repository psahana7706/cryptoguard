"""
Technical indicators and price dynamic features for CryptoGuard.
All calculations are strictly causal (no future data leakage) and handle zero-division.
Supports both vectorized pandas series and streaming window computation.
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd

EPSILON = 1e-8


def compute_simple_returns(prices: pd.Series, periods: List[int] = [1, 5, 15, 60]) -> pd.DataFrame:
    """Calculate simple percentage returns over multiple time horizons: (P_t - P_{t-k}) / P_{t-k}."""
    df_ret = pd.DataFrame(index=prices.index)
    for p in periods:
        df_ret[f"return_{p}m"] = (prices - prices.shift(p)) / (prices.shift(p) + EPSILON)
    return df_ret.fillna(0.0)


def compute_log_returns(prices: pd.Series, periods: List[int] = [1, 5, 15, 60]) -> pd.DataFrame:
    """Calculate continuously compounded logarithmic returns: ln(P_t / P_{t-k})."""
    df_log = pd.DataFrame(index=prices.index)
    for p in periods:
        # np.log(P_t / P_{t-k})
        ratio = (prices / (prices.shift(p) + EPSILON)).clip(lower=1e-6)
        df_log[f"log_return_{p}m"] = np.log(ratio)
    return df_log.fillna(0.0)


def compute_rolling_volatility(log_returns_1m: pd.Series, windows: List[int] = [15, 60]) -> pd.DataFrame:
    """Calculate rolling sample standard deviation of 1-minute log returns over multiple windows."""
    df_vol = pd.DataFrame(index=log_returns_1m.index)
    for w in windows:
        # min_periods=2 to ensure variance can be computed
        vol = log_returns_1m.rolling(window=w, min_periods=2).std()
        df_vol[f"volatility_{w}m"] = vol.fillna(0.0)
    return df_vol


def compute_price_zscores(prices: pd.Series, windows: List[int] = [15, 60]) -> pd.DataFrame:
    """Calculate distance of current price from rolling mean normalized by standard deviation: (P_t - mu) / sigma."""
    df_z = pd.DataFrame(index=prices.index)
    for w in windows:
        mean = prices.rolling(window=w, min_periods=2).mean()
        std = prices.rolling(window=w, min_periods=2).std().replace(0.0, EPSILON)
        df_z[f"z_score_price_{w}m"] = ((prices - mean) / (std + EPSILON)).fillna(0.0)
        df_z[f"ma_distance_{w}m"] = ((prices - mean) / (mean + EPSILON)).fillna(0.0)
    return df_z


def compute_bollinger_bands(
    prices: pd.Series,
    window: int = 20,
    num_std: float = 2.0
) -> pd.DataFrame:
    """
    Calculate Bollinger Bands:
    - Middle Band (SMA)
    - Upper Band (SMA + num_std * sigma)
    - Lower Band (SMA - num_std * sigma)
    - Bandwidth: (Upper - Lower) / Middle
    - %B (PBand): (Price - Lower) / (Upper - Lower)
    """
    sma = prices.rolling(window=window, min_periods=2).mean()
    rstd = prices.rolling(window=window, min_periods=2).std()
    
    upper = sma + (num_std * rstd)
    lower = sma - (num_std * rstd)
    width = (upper - lower) / (sma + EPSILON)
    
    # %B oscillates around 0.5; >1.0 indicates breakout above upper band
    band_range = (upper - lower).replace(0.0, EPSILON)
    pband = (prices - lower) / (band_range + EPSILON)

    return pd.DataFrame({
        f"bollinger_sma_{window}m": sma.fillna(prices),
        f"bollinger_upper_{window}m": upper.fillna(prices),
        f"bollinger_lower_{window}m": lower.fillna(prices),
        f"bollinger_bandwidth_{window}m": width.fillna(0.0),
        f"bollinger_pband_{window}m": pband.fillna(0.5).clip(-0.5, 2.0),
    }, index=prices.index)


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI) using exponential moving averages.
    Ensures bounded output in [0, 100].
    """
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    # Use alpha = 1 / period for Wilder's smoothing equivalent
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / (avg_loss + EPSILON)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    
    # Initial warm-up values default to neutral 50.0
    return rsi.fillna(50.0).clip(0.0, 100.0)


def compute_macd(
    prices: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> pd.DataFrame:
    """
    Calculate Moving Average Convergence Divergence (MACD):
    - MACD Line = EMA(fast) - EMA(slow)
    - Signal Line = EMA(MACD Line, signal)
    - Histogram = MACD Line - Signal Line
    """
    ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
    ema_slow = prices.ewm(span=slow_period, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame({
        "macd_line": macd_line.fillna(0.0),
        "macd_signal": signal_line.fillna(0.0),
        "macd_histogram": histogram.fillna(0.0),
    }, index=prices.index)


def compute_distance_from_high(
    high_prices: pd.Series,
    current_prices: pd.Series,
    windows: List[int] = [15, 60]
) -> pd.DataFrame:
    """Calculate percentage drawdown from recent rolling high: (P_t - RollingMax) / RollingMax."""
    df_high = pd.DataFrame(index=current_prices.index)
    for w in windows:
        rolling_max = high_prices.rolling(window=w, min_periods=1).max()
        drawdown = (current_prices - rolling_max) / (rolling_max + EPSILON)
        df_high[f"high_distance_{w}m"] = drawdown.fillna(0.0)
    return df_high
