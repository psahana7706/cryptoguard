"""
Market event validation, timestamp normalization, and deduplication.
Ensures strict UTC alignment, schema compliance, and anomaly-free streaming inputs.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field, field_validator


class NormalizedKline(BaseModel):
    """Canonical 1-minute candlestick representation across REST, WebSocket, and Replay feeds."""
    symbol: str
    open_time: int  # UTC timestamp in milliseconds
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: int  # UTC timestamp in milliseconds
    quote_asset_volume: float = 0.0
    number_of_trades: int = 0
    taker_buy_base_volume: float = 0.0
    taker_buy_quote_volume: float = 0.0
    is_closed: bool = True
    ingestion_time_ms: int = Field(default_factory=lambda: int(time.time() * 1000))

    @field_validator("high")
    @classmethod
    def validate_high(cls, v: float, info: Any) -> float:
        # High must be >= open, close, and low (checked after all fields or in post_validation)
        return v

    def validate_geometry(self) -> Tuple[bool, Optional[str]]:
        """Verify candlestick geometric integrity (High/Low boundaries and non-negative volume)."""
        if self.high < self.open or self.high < self.close or self.high < self.low:
            return False, f"Invalid high price ({self.high}) relative to open ({self.open}), close ({self.close}), low ({self.low})"
        if self.low > self.open or self.low > self.close:
            return False, f"Invalid low price ({self.low}) relative to open ({self.open}), close ({self.close})"
        if self.volume < 0.0:
            return False, f"Negative volume ({self.volume})"
        if self.taker_buy_base_volume > self.volume * 1.0001:
            return False, f"Taker buy volume ({self.taker_buy_base_volume}) exceeds total volume ({self.volume})"
        if self.open_time >= self.close_time:
            return False, f"Open time ({self.open_time}) >= close time ({self.close_time})"
        return True, None

    def latency_ms(self) -> int:
        """Calculate ingestion delay from candle close to receipt."""
        return max(0, self.ingestion_time_ms - self.close_time)

    def is_stale(self, max_delay_seconds: float = 45.0) -> bool:
        """Check if candle is older than the configured staleness threshold."""
        current_time_ms = int(time.time() * 1000)
        delay_seconds = (current_time_ms - self.close_time) / 1000.0
        return delay_seconds > max_delay_seconds


class EventDeduplicator:
    """Bounded cache to reject duplicate market events."""
    def __init__(self, capacity: int = 5000):
        self.capacity = capacity
        self._seen: Set[str] = set()
        self._order: List[str] = []

    def is_duplicate(self, symbol: str, open_time: int) -> bool:
        event_key = f"{symbol.upper()}:{open_time}"
        if event_key in self._seen:
            return True
        
        self._seen.add(event_key)
        self._order.append(event_key)
        if len(self._order) > self.capacity:
            oldest = self._order.pop(0)
            self._seen.discard(oldest)
        return False


class StreamGapDetector:
    """Tracks sequence of candle timestamps per symbol to detect missing or delayed intervals."""
    def __init__(self, step_ms: int = 60_000):
        self.step_ms = step_ms
        self._last_open_times: Dict[str, int] = {}

    def check_gap(self, symbol: str, open_time: int) -> Optional[int]:
        """
        Returns number of missed candles if a gap is detected, 0 if sequential,
        or None if this is the first observed candle for the symbol.
        """
        sym = symbol.upper()
        if sym not in self._last_open_times:
            self._last_open_times[sym] = open_time
            return None

        last_time = self._last_open_times[sym]
        diff = open_time - last_time

        if diff == self.step_ms:
            self._last_open_times[sym] = open_time
            return 0
        elif diff > self.step_ms:
            missing_count = int(diff // self.step_ms) - 1
            self._last_open_times[sym] = open_time
            return missing_count
        else:
            # Out-of-order or duplicate timestamp
            return -1


def normalize_timestamp_ms(val: Any) -> int:
    """
    Normalize timestamps of varying resolutions into standard integer UTC milliseconds.
    - Nanoseconds (>= 1e17): divide by 1,000,000
    - Microseconds (>= 1e14, e.g. 16-digit timestamps from Binance SPOT 2025 onward): divide by 1,000
    - Milliseconds (1e11 <= val < 1e14, e.g. standard 13-digit timestamps): return as int
    - Seconds (< 1e11, e.g. 10-digit timestamps): multiply by 1,000
    """
    ts = int(float(val))
    if ts >= 100_000_000_000_000_000:  # nanoseconds
        return ts // 1_000_000
    if ts >= 100_000_000_000_000:      # microseconds (Binance 2025+)
        return ts // 1_000
    if ts < 100_000_000_000:          # seconds
        return ts * 1_000
    return ts                          # milliseconds


def normalize_binance_raw_kline(raw: List[Any], symbol: str) -> NormalizedKline:
    """
    Transform raw Binance REST or WebSocket kline array into NormalizedKline.
    Standard array structure:
    [
      0: open_time, 1: open, 2: high, 3: low, 4: close, 5: volume,
      6: close_time, 7: quote_asset_volume, 8: number_of_trades,
      9: taker_buy_base_volume, 10: taker_buy_quote_volume, 11: ignore
    ]
    Handles both millisecond and microsecond timestamps.
    """
    return NormalizedKline(
        symbol=symbol.upper(),
        open_time=normalize_timestamp_ms(raw[0]),
        open=float(raw[1]),
        high=float(raw[2]),
        low=float(raw[3]),
        close=float(raw[4]),
        volume=float(raw[5]),
        close_time=normalize_timestamp_ms(raw[6]),
        quote_asset_volume=float(raw[7]),
        number_of_trades=int(raw[8]),
        taker_buy_base_volume=float(raw[9]),
        taker_buy_quote_volume=float(raw[10]),
        is_closed=True,
    )



def normalize_ws_kline_payload(payload: Dict[str, Any]) -> Optional[NormalizedKline]:
    """Parse Binance WebSocket kline stream payload ('k' object)."""
    k = payload.get("k", {})
    if not k:
        return None

    return NormalizedKline(
        symbol=str(payload.get("s", k.get("s", ""))).upper(),
        open_time=int(k["t"]),
        open=float(k["o"]),
        high=float(k["h"]),
        low=float(k["l"]),
        close=float(k["c"]),
        volume=float(k["v"]),
        close_time=int(k["T"]),
        quote_asset_volume=float(k["q"]),
        number_of_trades=int(k["n"]),
        taker_buy_base_volume=float(k["V"]),
        taker_buy_quote_volume=float(k["Q"]),
        is_closed=bool(k["x"]),
    )
