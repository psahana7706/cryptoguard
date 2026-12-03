"""
Event buffering layer for CryptoGuard.
Supports high-throughput in-memory asyncio queues and optional distributed Redis Streams.
Implements bounded capacity, backpressure, and drop policies.
"""

from __future__ import annotations
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from cryptoguard.logger import get_logger
from ingestion.normalizer import NormalizedKline

logger = get_logger("ingestion.buffer")


class BaseEventBuffer(ABC):
    """Abstract interface for decoupling ingestion from feature computation and detectors."""

    @abstractmethod
    async def push(self, kline: NormalizedKline) -> bool:
        """Push a candle into the event buffer."""
        pass

    @abstractmethod
    async def pop(self, timeout_seconds: Optional[float] = None) -> Optional[NormalizedKline]:
        """Pop the next available candle from the buffer."""
        pass

    @abstractmethod
    def qsize(self) -> int:
        """Current queue depth."""
        pass


class AsyncioEventBuffer(BaseEventBuffer):
    """Local, high-throughput in-memory asyncio queue for local development and standalone mode."""

    def __init__(self, maxsize: int = 10000, drop_policy: str = "drop_oldest"):
        self.maxsize = maxsize
        self.drop_policy = drop_policy
        self._queue: asyncio.Queue[NormalizedKline] = asyncio.Queue(maxsize=maxsize)
        self._dropped_count = 0

    async def push(self, kline: NormalizedKline) -> bool:
        if self._queue.full():
            if self.drop_policy == "drop_oldest":
                try:
                    _ = self._queue.get_nowait()
                    self._dropped_count += 1
                except asyncio.QueueEmpty:
                    pass
            elif self.drop_policy == "error":
                raise BufferError(f"AsyncioEventBuffer full ({self.maxsize})")
            else:
                # Block until space available
                await self._queue.put(kline)
                return True

        await self._queue.put(kline)
        return True

    async def pop(self, timeout_seconds: Optional[float] = None) -> Optional[NormalizedKline]:
        try:
            if timeout_seconds is not None:
                return await asyncio.wait_for(self._queue.get(), timeout=timeout_seconds)
            return await self._queue.get()
        except asyncio.TimeoutError:
            return None

    def qsize(self) -> int:
        return self._queue.qsize()

    @property
    def dropped_count(self) -> int:
        return self._dropped_count
