"""
Deterministic historical and synthetic market replay engine for CryptoGuard.
Feeds candles chronologically into the event buffer at configurable speed multipliers.
Enforces strict temporal causality and reports simulation progress.
"""

from __future__ import annotations
import asyncio
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import pandas as pd

from cryptoguard.logger import get_logger
from ingestion.buffer import BaseEventBuffer
from ingestion.loader import dataframe_to_klines, load_historical_dataframe
from ingestion.normalizer import NormalizedKline

logger = get_logger("ingestion.replay")


class ReplayEngine:
    """Chronologically replays historical candle streams at variable speed."""

    def __init__(
        self,
        event_buffer: BaseEventBuffer,
        speed_multiplier: float = 60.0,  # 60x default = 1 real second per 1 simulated minute
    ):
        self.event_buffer = event_buffer
        self.speed_multiplier = speed_multiplier
        self._is_running = False
        self._task: Optional[asyncio.Task] = None
        self._current_idx = 0
        self._total_candles = 0
        self._current_kline: Optional[NormalizedKline] = None

    @property
    def is_running(self) -> bool:
        return self._is_running

    def get_progress(self) -> Dict[str, Any]:
        """Return current simulation status and progress percentage."""
        pct = (self._current_idx / max(1, self._total_candles)) * 100.0 if self._total_candles > 0 else 0.0
        return {
            "is_running": self._is_running,
            "current_index": self._current_idx,
            "total_candles": self._total_candles,
            "progress_percent": round(pct, 1),
            "speed_multiplier": self.speed_multiplier,
            "current_timestamp_ms": self._current_kline.open_time if self._current_kline else None,
            "current_symbol": self._current_kline.symbol if self._current_kline else None,
            "current_price": self._current_kline.close if self._current_kline else None,
        }

    async def start_replay(
        self,
        dataset_source: Union[str, Path, pd.DataFrame],
        symbol: Optional[str] = None,
        on_candle_callback: Optional[Callable[[NormalizedKline], None]] = None,
    ) -> None:
        """Start async replay loop."""
        if self._is_running:
            logger.warning("Replay already running. Stopping previous run.")
            await self.stop_replay()

        if isinstance(dataset_source, pd.DataFrame):
            df = dataset_source
        else:
            df = load_historical_dataframe(dataset_source, symbol=symbol)

        klines = dataframe_to_klines(df)
        self._total_candles = len(klines)
        self._current_idx = 0
        self._is_running = True

        self._task = asyncio.create_task(self._run_loop(klines, on_candle_callback))
        logger.info("Started historical replay for %d candles (speed=%.1fx)", self._total_candles, self.speed_multiplier)

    async def _run_loop(
        self,
        klines: List[NormalizedKline],
        callback: Optional[Callable[[NormalizedKline], None]] = None
    ) -> None:
        try:
            for idx, kline in enumerate(klines):
                if not self._is_running:
                    break

                self._current_idx = idx + 1
                self._current_kline = kline

                # Push to buffer
                await self.event_buffer.push(kline)

                if callback:
                    try:
                        callback(kline)
                    except Exception as e:
                        logger.error("Error in replay callback: %s", e)

                # Delay between 1m candles: 60.0s / speed_multiplier
                if self.speed_multiplier > 0:
                    delay = max(0.005, 60.0 / self.speed_multiplier)
                    await asyncio.sleep(delay)

            logger.info("Replay completed for all %d candles.", self._total_candles)
        except asyncio.CancelledError:
            logger.info("Replay task was cancelled.")
        finally:
            self._is_running = False

    async def stop_replay(self) -> None:
        """Halt running replay."""
        self._is_running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        logger.info("Replay stopped.")
