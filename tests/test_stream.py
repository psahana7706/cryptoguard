"""
Unit tests for event buffering, historical replay engine, and WebSocket payload normalization.
"""

import asyncio
import pandas as pd
import pytest

from ingestion.buffer import AsyncioEventBuffer
from ingestion.normalizer import NormalizedKline, normalize_ws_kline_payload
from ingestion.replay import ReplayEngine


@pytest.fixture
def sample_kline():
    return NormalizedKline(
        symbol="BTCUSDT",
        open_time=1700000000000,
        open=65000.0,
        high=65100.0,
        low=64900.0,
        close=65050.0,
        volume=25.0,
        close_time=1700000059999,
    )


@pytest.mark.asyncio
async def test_asyncio_event_buffer_drop_oldest(sample_kline):
    """Verify in-memory buffer handles capacity and drop_oldest policy correctly."""
    buffer = AsyncioEventBuffer(maxsize=3, drop_policy="drop_oldest")

    # Push 3 items
    for i in range(3):
        k = sample_kline.model_copy(update={"open_time": 1700000000000 + i * 60_000})
        await buffer.push(k)

    assert buffer.qsize() == 3
    assert buffer.dropped_count == 0

    # Push 4th item -> should drop the oldest item (i=0)
    k_new = sample_kline.model_copy(update={"open_time": 1700000180000})
    await buffer.push(k_new)

    assert buffer.qsize() == 3
    assert buffer.dropped_count == 1

    # First popped item must now be i=1
    first_out = await buffer.pop()
    assert first_out.open_time == 1700000060000


@pytest.mark.asyncio
async def test_replay_engine_chronological_delivery(sample_kline):
    """Verify ReplayEngine delivers historical candles chronologically into the event buffer."""
    buffer = AsyncioEventBuffer(maxsize=50)
    # High speed replay for testing
    replay = ReplayEngine(event_buffer=buffer, speed_multiplier=2000.0)

    # 5 test candles in DataFrame
    records = []
    for i in range(5):
        records.append({
            "open_time": 1700000000000 + i * 60_000,
            "open": 65000.0 + i,
            "high": 65100.0 + i,
            "low": 64900.0 + i,
            "close": 65050.0 + i,
            "volume": 20.0,
            "close_time": 1700000059999 + i * 60_000,
            "quote_asset_volume": 1300000.0,
            "number_of_trades": 100,
            "taker_buy_base_volume": 10.0,
            "taker_buy_quote_volume": 650000.0,
            "symbol": "BTCUSDT",
        })
    df = pd.DataFrame(records)

    await replay.start_replay(df)

    # Allow background replay to feed buffer
    await asyncio.sleep(0.3)
    await replay.stop_replay()

    # Verify candles popped from buffer are in exact chronological order
    popped = []
    while buffer.qsize() > 0:
        k = await buffer.pop()
        popped.append(k)

    assert len(popped) == 5
    times = [p.open_time for p in popped]
    assert times == sorted(times)


def test_ws_kline_payload_normalization():
    """Verify Binance WebSocket JSON payload parsing."""
    ws_payload = {
        "e": "kline",
        "E": 1700000060123,
        "s": "ETHUSDT",
        "k": {
            "t": 1700000000000,
            "T": 1700000059999,
            "s": "ETHUSDT",
            "i": "1m",
            "f": 100,
            "L": 200,
            "o": "3400.00",
            "c": "3415.50",
            "h": "3420.00",
            "l": "3395.00",
            "v": "150.25",
            "n": 100,
            "x": True,  # Candle closed
            "q": "512500.00",
            "V": "85.10",
            "Q": "290000.00",
            "B": "0"
        }
    }
    kline = normalize_ws_kline_payload(ws_payload)

    assert kline is not None
    assert kline.symbol == "ETHUSDT"
    assert kline.open == 3400.0
    assert kline.close == 3415.5
    assert kline.volume == 150.25
    assert kline.is_closed is True
