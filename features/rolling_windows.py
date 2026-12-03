"""
Stateful rolling window buffer for live streaming feature calculations.
Maintains a bounded chronological window of candles per symbol to compute
causal streaming features with zero look-ahead bias and zero train-serve skew.
"""

from __future__ import annotations
from collections import deque
from typing import Dict, List, Optional
import pandas as pd

from ingestion.normalizer import NormalizedKline


class RollingWindowManager:
    """Maintains a sliding history buffer of recent candles for each monitored symbol."""

    def __init__(self, max_window_candles: int = 240):
        # 240 candles = 4 hours of 1-minute candles, ample for 60m features + warmup
        self.max_window_candles = max_window_candles
        self._buffers: Dict[str, deque[NormalizedKline]] = {}
        self._last_anomaly_timestamps: Dict[str, Optional[int]] = {}

    def append_kline(self, kline: NormalizedKline) -> None:
        """Add a new candle to the rolling buffer for its symbol."""
        sym = kline.symbol.upper()
        if sym not in self._buffers:
            self._buffers[sym] = deque(maxlen=self.max_window_candles)
            self._last_anomaly_timestamps[sym] = None

        buf = self._buffers[sym]
        
        # If an unclosed candle with same open_time arrives, update it in place
        if len(buf) > 0 and buf[-1].open_time == kline.open_time:
            buf[-1] = kline
        else:
            buf.append(kline)

    def record_anomaly(self, symbol: str, timestamp_ms: int) -> None:
        """Record the timestamp of an alerted anomaly for recency tracking."""
        self._last_anomaly_timestamps[symbol.upper()] = timestamp_ms

    def get_minutes_since_last_anomaly(self, symbol: str, current_time_ms: int) -> float:
        """Compute minutes elapsed since previous flagged anomaly, bounded to [0, 1440]."""
        last_time = self._last_anomaly_timestamps.get(symbol.upper())
        if last_time is None:
            return 1440.0  # Default to 24 hours (clean baseline)
        elapsed_min = max(0.0, (current_time_ms - last_time) / 60_000.0)
        return min(1440.0, elapsed_min)

    def get_candles(self, symbol: str) -> List[NormalizedKline]:
        """Return shallow copy of current candle window for symbol."""
        sym = symbol.upper()
        if sym not in self._buffers:
            return []
        return list(self._buffers[sym])

    def to_dataframe(self, symbol: str) -> pd.DataFrame:
        """Export current sliding window to pandas DataFrame."""
        candles = self.get_candles(symbol)
        if not candles:
            return pd.DataFrame()

        records = [
            {
                "symbol": c.symbol,
                "open_time": c.open_time,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
                "close_time": c.close_time,
                "quote_asset_volume": c.quote_asset_volume,
                "number_of_trades": c.number_of_trades,
                "taker_buy_base_volume": c.taker_buy_base_volume,
                "taker_buy_quote_volume": c.taker_buy_quote_volume,
                "is_closed": c.is_closed,
            }
            for c in candles
        ]
        return pd.DataFrame(records)

    def clear(self, symbol: Optional[str] = None) -> None:
        """Clear memory buffers."""
        if symbol:
            self._buffers.pop(symbol.upper(), None)
            self._last_anomaly_timestamps.pop(symbol.upper(), None)
        else:
            self._buffers.clear()
            self._last_anomaly_timestamps.clear()
