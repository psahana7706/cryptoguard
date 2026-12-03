"""
Volume dynamics, spike detection, and trade flow features for CryptoGuard.
Captures unusual volume surges, order aggressiveness (taker ratios), and trade frequency shifts.
"""

from __future__ import annotations
from typing import List
import numpy as np
import pandas as pd

EPSILON = 1e-8


def compute_volume_spike_ratios(
    volumes: pd.Series,
    windows: List[int] = [5, 15, 60]
) -> pd.DataFrame:
    """
    Calculate volume spike ratio relative to recent rolling median:
    ratio = V_t / (median(V_{t-w : t-1}) + eps)
    A value of 10.0 means current volume is 10x the recent baseline.
    """
    df_spike = pd.DataFrame(index=volumes.index)
    for w in windows:
        # Shift 1 to ensure current volume does not inflate baseline
        rolling_median = volumes.shift(1).rolling(window=w, min_periods=2).median()
        spike = volumes / (rolling_median + EPSILON)
        df_spike[f"volume_spike_ratio_{w}m"] = spike.fillna(1.0).clip(0.0, 50.0)
    return df_spike


def compute_volume_zscores(
    volumes: pd.Series,
    windows: List[int] = [15, 60]
) -> pd.DataFrame:
    """Calculate rolling z-score of trade volume: (V_t - mu) / sigma."""
    df_vz = pd.DataFrame(index=volumes.index)
    for w in windows:
        mean = volumes.shift(1).rolling(window=w, min_periods=2).mean()
        std = volumes.shift(1).rolling(window=w, min_periods=2).std().replace(0.0, EPSILON)
        zscore = (volumes - mean) / (std + EPSILON)
        df_vz[f"volume_zscore_{w}m"] = zscore.fillna(0.0).clip(-5.0, 20.0)
    return df_vz


def compute_trade_count_zscores(
    trade_counts: pd.Series,
    windows: List[int] = [15, 60]
) -> pd.DataFrame:
    """Calculate rolling z-score of trade frequency (number of trades per candle)."""
    df_tz = pd.DataFrame(index=trade_counts.index)
    for w in windows:
        mean = trade_counts.shift(1).rolling(window=w, min_periods=2).mean()
        std = trade_counts.shift(1).rolling(window=w, min_periods=2).std().replace(0.0, EPSILON)
        zscore = (trade_counts - mean) / (std + EPSILON)
        df_tz[f"trade_count_zscore_{w}m"] = zscore.fillna(0.0).clip(-5.0, 20.0)
    return df_tz


def compute_taker_flow_features(
    total_volume: pd.Series,
    taker_buy_volume: pd.Series,
    windows: List[int] = [5, 15]
) -> pd.DataFrame:
    """
    Compute aggressive order flow metrics:
    - taker_buy_ratio: V_buy / V_total
    - taker_imbalance: (V_buy - V_sell) / V_total  (ranges between -1.0 and +1.0)
    - rolling taker buy ratio
    """
    taker_sell = (total_volume - taker_buy_volume).clip(lower=0.0)
    instant_ratio = taker_buy_volume / (total_volume + EPSILON)
    instant_imbalance = (taker_buy_volume - taker_sell) / (total_volume + EPSILON)

    df_flow = pd.DataFrame({
        "taker_buy_ratio_1m": instant_ratio.fillna(0.5).clip(0.0, 1.0),
        "taker_imbalance_1m": instant_imbalance.fillna(0.0).clip(-1.0, 1.0),
    }, index=total_volume.index)

    for w in windows:
        roll_buy = taker_buy_volume.rolling(window=w, min_periods=1).sum()
        roll_tot = total_volume.rolling(window=w, min_periods=1).sum()
        roll_ratio = roll_buy / (roll_tot + EPSILON)
        df_flow[f"taker_buy_ratio_{w}m"] = roll_ratio.fillna(0.5).clip(0.0, 1.0)

    return df_flow
