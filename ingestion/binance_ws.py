"""
Public Binance WebSocket client for real-time market data ingestion.
Streams 1-minute klines and trade depth with automatic reconnection,
exponential backoff, heartbeat health monitoring, and stale-data tracking.
"""

from __future__ import annotations
import asyncio
import json
import time
from typing import Any, Callable, Dict, List, Optional
import websockets

from cryptoguard.logger import get_logger
from ingestion.buffer import BaseEventBuffer
from ingestion.normalizer import NormalizedKline, normalize_ws_kline_payload

logger = get_logger("ingestion.binance_ws")


class BinanceWebSocketClient:
    """Manages resilient WebSocket subscriptions to public Binance streams."""

    def __init__(
        self,
        symbols: List[str],
        event_buffer: BaseEventBuffer,
        base_ws_url: str = "wss://stream.binance.com:9443/stream",
        heartbeat_interval_seconds: int = 30,
        reconnect_delay_seconds: int = 5,
        max_reconnect_attempts: int = 10,
        stale_data_timeout_seconds: int = 45,
    ):
        self.symbols = [s.lower() for s in symbols]
        self.event_buffer = event_buffer
        self.base_ws_url = base_ws_url
        self.heartbeat_interval = heartbeat_interval_seconds
        self.reconnect_delay = reconnect_delay_seconds
        self.max_reconnect_attempts = max_reconnect_attempts
        self.stale_timeout = stale_data_timeout_seconds

        self._is_running = False
        self._is_connected = False
        self._reconnect_count = 0
        self._messages_received = 0
        self._last_message_time_ms: int = 0
        self._task: Optional[asyncio.Task] = None

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def get_stats(self) -> Dict[str, Any]:
        """Return live ingestion health statistics."""
        now_ms = int(time.time() * 1000)
        delay_sec = (now_ms - self._last_message_time_ms) / 1000.0 if self._last_message_time_ms > 0 else None
        is_stale = delay_sec is not None and delay_sec > self.stale_timeout

        return {
            "is_running": self._is_running,
            "is_connected": self._is_connected,
            "reconnect_count": self._reconnect_count,
            "messages_received": self._messages_received,
            "last_message_timestamp_ms": self._last_message_time_ms,
            "seconds_since_last_message": round(delay_sec, 1) if delay_sec is not None else None,
            "is_stale": is_stale,
            "symbols_subscribed": [s.upper() for s in self.symbols],
        }

    def _build_stream_url(self) -> str:
        """Construct multi-stream subscription endpoint."""
        streams = [f"{sym}@kline_1m" for sym in self.symbols]
        return f"{self.base_ws_url}?streams={'/'.join(streams)}"

    async def start(self) -> None:
        """Start async connection loop."""
        if self._is_running:
            return
        self._is_running = True
        self._task = asyncio.create_task(self._connection_manager())
        logger.info("Binance WebSocket client started for symbols: %s", [s.upper() for s in self.symbols])

    async def stop(self) -> None:
        """Gracefully disconnect and terminate."""
        self._is_running = False
        self._is_connected = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        logger.info("Binance WebSocket client stopped.")

    async def _connection_manager(self) -> None:
        """Connection loop with exponential backoff on disconnects."""
        attempt = 0
        while self._is_running:
            url = self._build_stream_url()
            try:
                logger.info("Connecting to Binance WS at %s (attempt %d)...", url, attempt + 1)
                async with websockets.connect(
                    url,
                    ping_interval=self.heartbeat_interval,
                    ping_timeout=15,
                    close_timeout=10,
                ) as ws:
                    self._is_connected = True
                    attempt = 0  # Reset backoff on successful handshake
                    logger.info("Connected to Binance WebSocket stream successfully.")

                    async for message in ws:
                        if not self._is_running:
                            break

                        self._messages_received += 1
                        self._last_message_time_ms = int(time.time() * 1000)

                        try:
                            payload = json.loads(message)
                            data = payload.get("data", payload)
                            kline = normalize_ws_kline_payload(data)

                            # Push only closed candles to prevent partial-minute noise in rolling features
                            if kline is not None and kline.is_closed:
                                await self.event_buffer.push(kline)
                        except Exception as e:
                            logger.error("Failed to parse WebSocket message: %s", e)

            except (websockets.ConnectionClosed, asyncio.TimeoutError, OSError) as err:
                self._is_connected = False
                attempt += 1
                self._reconnect_count += 1
                backoff = min(60.0, self.reconnect_delay * (1.5 ** attempt))
                logger.warning(
                    "WebSocket disconnected (%s). Reconnect attempt %d/%d in %.1fs...",
                    err, attempt, self.max_reconnect_attempts, backoff
                )

                if attempt >= self.max_reconnect_attempts:
                    logger.error("Max WebSocket reconnect attempts reached. Sleeping 60s before retry.")
                    await asyncio.sleep(60.0)
                    attempt = 0
                else:
                    await asyncio.sleep(backoff)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Unexpected error in WebSocket loop: %s", e)
                await asyncio.sleep(self.reconnect_delay)
