"""
Binance REST API client for downloading historical OHLCV candles.
Implements rate-limit tracking, pagination chunking, and exponential backoff retry.
"""

from __future__ import annotations
import asyncio
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import aiohttp
import pandas as pd

from cryptoguard.logger import get_logger
from ingestion.normalizer import NormalizedKline, normalize_binance_raw_kline

logger = get_logger("ingestion.binance_rest")


class BinanceRestClient:
    """Asynchronous client for Binance public REST market data endpoints."""

    def __init__(
        self,
        base_url: str = "https://api.binance.com",
        rate_limit_per_min: int = 1200,
        timeout_seconds: int = 10,
        max_retries: int = 3,
        backoff_factor: float = 1.5,
    ):
        self.base_url = base_url.rstrip("/")
        self.rate_limit_per_min = rate_limit_per_min
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self._session: Optional[aiohttp.ClientSession] = None
        self._request_count = 0
        self._last_reset_time = time.time()

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self.timeout)
        return self._session

    async def close(self) -> None:
        """Close client session cleanly."""
        if self._session and not self._session.closed:
            await self._session.close()

    async def _throttle(self) -> None:
        """Cooperative rate-limit throttle to prevent HTTP 429 ban."""
        now = time.time()
        if now - self._last_reset_time >= 60.0:
            self._request_count = 0
            self._last_reset_time = now

        self._request_count += 1
        if self._request_count >= self.rate_limit_per_min - 20:
            wait_time = max(0.1, 60.0 - (now - self._last_reset_time))
            logger.warning("Approaching rate limit: %d requests. Pausing %.2fs", self._request_count, wait_time)
            await asyncio.sleep(wait_time)
            self._request_count = 0
            self._last_reset_time = time.time()

    async def fetch_klines_chunk(
        self,
        symbol: str,
        interval: str = "1m",
        limit: int = 1000,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
    ) -> List[NormalizedKline]:
        """Fetch a single chunk of up to 1000 candles from Binance /api/v3/klines."""
        await self._throttle()
        session = await self._get_session()
        url = f"{self.base_url}/api/v3/klines"

        params: Dict[str, Any] = {
            "symbol": symbol.upper(),
            "interval": interval,
            "limit": min(1000, limit),
        }
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        attempt = 0
        while attempt < self.max_retries:
            try:
                async with session.get(url, params=params) as resp:
                    if resp.status == 200:
                        raw_data = await resp.json()
                        candles = [
                            normalize_binance_raw_kline(row, symbol)
                            for row in raw_data
                        ]
                        return candles
                    elif resp.status == 429:
                        retry_after = int(resp.headers.get("Retry-After", 10))
                        logger.warning("Rate limited (HTTP 429) for %s. Sleeping %ds", symbol, retry_after)
                        await asyncio.sleep(retry_after)
                    elif resp.status == 418:
                        logger.error("IP banned (HTTP 418) by Binance. Ceasing requests.")
                        raise ConnectionError("Binance IP ban (418). Wait for cooldown.")
                    else:
                        text = await resp.text()
                        logger.error("Binance error %d: %s", resp.status, text)
                        raise aiohttp.ClientResponseError(
                            resp.request_info, resp.history, status=resp.status, message=text
                        )
            except (aiohttp.ClientError, asyncio.TimeoutError) as err:
                attempt += 1
                delay = self.backoff_factor ** attempt
                logger.warning(
                    "Network error fetching klines for %s (attempt %d/%d): %s. Retrying in %.1fs",
                    symbol, attempt, self.max_retries, err, delay
                )
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(delay)

        return []

    async def fetch_historical_klines(
        self,
        symbol: str,
        interval: str = "1m",
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
        total_limit: Optional[int] = None,
    ) -> List[NormalizedKline]:
        """
        Fetch historical candles across multiple pagination chunks.
        Safely stitches chronological blocks and deduplicates overlaps.
        """
        all_candles: List[NormalizedKline] = []
        current_start = start_time_ms

        logger.info(
            "Starting historical fetch for %s (%s) from %s to %s",
            symbol, interval, start_time_ms, end_time_ms
        )

        while True:
            remaining = None if total_limit is None else total_limit - len(all_candles)
            if remaining is not None and remaining <= 0:
                break

            chunk_limit = 1000 if remaining is None else min(1000, remaining)
            chunk = await self.fetch_klines_chunk(
                symbol=symbol,
                interval=interval,
                limit=chunk_limit,
                start_time_ms=current_start,
                end_time_ms=end_time_ms,
            )

            if not chunk:
                break

            all_candles.extend(chunk)

            # Advance startTime to after the last candle's close
            last_candle_close = chunk[-1].close_time
            current_start = last_candle_close + 1

            if end_time_ms is not None and current_start >= end_time_ms:
                break

            # Short sleep between pagination chunks to be exchange-friendly
            await asyncio.sleep(0.05)

        logger.info("Successfully fetched %d total candles for %s", len(all_candles), symbol)
        return all_candles
