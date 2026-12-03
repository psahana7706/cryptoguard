"""
Unified feature pipeline for CryptoGuard.
Transforms raw market data into canonical multi-window feature vectors
for offline model training, backtesting, and live streaming inference.
Guarantees zero look-ahead bias and identical features between offline and online inference.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from cryptoguard.config import load_model_config
from cryptoguard.logger import get_logger
from ingestion.normalizer import NormalizedKline
from features.rolling_windows import RollingWindowManager
from features.technical import (
    compute_simple_returns,
    compute_log_returns,
    compute_rolling_volatility,
    compute_price_zscores,
    compute_bollinger_bands,
    compute_rsi,
    compute_macd,
    compute_distance_from_high,
)
from features.volume import (
    compute_volume_spike_ratios,
    compute_volume_zscores,
    compute_trade_count_zscores,
    compute_taker_flow_features,
)

logger = get_logger("features.pipeline")

# Canonical feature list expected by all detectors (matches configs/model_config.yaml)
CANONICAL_FEATURES: List[str] = [
    "return_1m",
    "return_5m",
    "return_15m",
    "log_return_1m",
    "volatility_15m",
    "volatility_60m",
    "z_score_price_15m",
    "bollinger_pband_20m",
    "rsi_14m",
    "macd_histogram",
    "volume_spike_ratio_5m",
    "volume_zscore_15m",
    "trade_count_zscore_15m",
    "taker_buy_ratio_5m",
    "high_distance_60m",
    "minutes_since_last_anomaly",
]


class FeaturePipeline:
    """End-to-end streaming and batch feature engineering pipeline."""

    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names or CANONICAL_FEATURES

    def transform_dataframe(
        self,
        df: pd.DataFrame,
        anomaly_timestamps: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Transform a full historical DataFrame into a feature matrix.
        Causally calculates rolling metrics with no future look-ahead.
        """
        if df.empty:
            return pd.DataFrame(columns=self.feature_names)

        prices = df["close"].astype(float)
        highs = df["high"].astype(float)
        volumes = df["volume"].astype(float)
        trades = df.get("number_of_trades", volumes * 1.5).astype(float)
        taker_vol = df.get("taker_buy_base_volume", volumes * 0.5).astype(float)

        # 1. Technical price features
        df_returns = compute_simple_returns(prices, periods=[1, 5, 15, 60])
        df_log_ret = compute_log_returns(prices, periods=[1, 5, 15, 60])
        df_vol = compute_rolling_volatility(df_log_ret["log_return_1m"], windows=[15, 60])
        df_z = compute_price_zscores(prices, windows=[15, 60])
        df_bb = compute_bollinger_bands(prices, window=20, num_std=2.0)
        s_rsi = compute_rsi(prices, period=14)
        df_macd = compute_macd(prices, fast_period=12, slow_period=26, signal_period=9)
        df_high = compute_distance_from_high(highs, prices, windows=[15, 60])

        # 2. Volume and flow features
        df_v_spikes = compute_volume_spike_ratios(volumes, windows=[5, 15, 60])
        df_v_z = compute_volume_zscores(volumes, windows=[15, 60])
        df_t_z = compute_trade_count_zscores(trades, windows=[15, 60])
        df_flow = compute_taker_flow_features(volumes, taker_vol, windows=[5, 15])

        # 3. Recency of previous anomaly
        recency = self._calculate_batch_anomaly_recency(df["open_time"], anomaly_timestamps)

        # 4. Assemble canonical feature matrix
        feat_df = pd.DataFrame(index=df.index)
        feat_df["return_1m"] = df_returns["return_1m"]
        feat_df["return_5m"] = df_returns["return_5m"]
        feat_df["return_15m"] = df_returns["return_15m"]
        feat_df["log_return_1m"] = df_log_ret["log_return_1m"]
        feat_df["volatility_15m"] = df_vol["volatility_15m"]
        feat_df["volatility_60m"] = df_vol["volatility_60m"]
        feat_df["z_score_price_15m"] = df_z["z_score_price_15m"]
        feat_df["bollinger_pband_20m"] = df_bb["bollinger_pband_20m"]
        feat_df["rsi_14m"] = s_rsi
        feat_df["macd_histogram"] = df_macd["macd_histogram"]
        feat_df["volume_spike_ratio_5m"] = df_v_spikes["volume_spike_ratio_5m"]
        feat_df["volume_zscore_15m"] = df_v_z["volume_zscore_15m"]
        feat_df["trade_count_zscore_15m"] = df_t_z["trade_count_zscore_15m"]
        feat_df["taker_buy_ratio_5m"] = df_flow["taker_buy_ratio_5m"]
        feat_df["high_distance_60m"] = df_high["high_distance_60m"]
        feat_df["minutes_since_last_anomaly"] = recency

        # Include essential metadata columns alongside features
        metadata_cols = ["open_time", "close_time", "open", "high", "low", "close", "volume"]
        for col in metadata_cols:
            if col in df.columns:
                feat_df[col] = df[col]

        if "symbol" in df.columns:
            feat_df["symbol"] = df["symbol"]

        # Ensure no infinite or NaN values remain
        feat_df[self.feature_names] = (
            feat_df[self.feature_names]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

        return feat_df

    def transform_kline(
        self,
        kline: NormalizedKline,
        window_manager: RollingWindowManager
    ) -> Dict[str, float]:
        """
        Compute instantaneous feature vector for a newly arrived streaming candle.
        Pushes candle into window_manager, slices recent history, and computes features.
        """
        window_manager.append_kline(kline)
        df_window = window_manager.to_dataframe(kline.symbol)

        # Batch transform current sliding window
        df_features = self.transform_dataframe(df_window)
        
        # Extract the latest computed row
        latest_row = df_features.iloc[-1]
        feature_dict = {
            f: float(latest_row[f]) for f in self.feature_names if f in latest_row
        }
        
        # Override recency from rolling manager's dynamic state
        feature_dict["minutes_since_last_anomaly"] = window_manager.get_minutes_since_last_anomaly(
            kline.symbol, kline.open_time
        )

        return feature_dict

    def _calculate_batch_anomaly_recency(
        self,
        timestamps: pd.Series,
        anomaly_timestamps: Optional[List[int]] = None
    ) -> pd.Series:
        """Compute rolling minutes elapsed since previous flagged anomaly in batch."""
        if not anomaly_timestamps:
            return pd.Series(1440.0, index=timestamps.index)

        sorted_anomalies = sorted(anomaly_timestamps)
        recency = []
        last_a = None
        a_idx = 0

        for t in timestamps:
            # Advance to last anomaly strictly prior to t
            while a_idx < len(sorted_anomalies) and sorted_anomalies[a_idx] < t:
                last_a = sorted_anomalies[a_idx]
                a_idx += 1
            if last_a is None:
                recency.append(1440.0)
            else:
                elapsed = max(0.0, (t - last_a) / 60_000.0)
                recency.append(min(1440.0, elapsed))

        return pd.Series(recency, index=timestamps.index)
