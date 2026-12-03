"""
Data access repository for CryptoGuard.
Provides asynchronous CRUD methods with pagination, time-range querying, and batch inserts.
"""

from __future__ import annotations
import json
from typing import Any, Dict, List, Optional
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from alerts.engine import Alert
from cryptoguard.logger import get_logger
from ingestion.normalizer import NormalizedKline
from scoring.ensemble import ScoredObservation
from storage.database import get_session_maker
from storage.models import AlertRecord, CandleRecord, FeatureSnapshotRecord

logger = get_logger("storage.repository")


class StorageRepository:
    """Async repository for time-series persistence."""

    def __init__(self, session_maker=None):
        self.session_maker = session_maker or get_session_maker()

    async def save_candle(self, k: NormalizedKline) -> None:
        """Insert or ignore candle record."""
        async with self.session_maker() as session:
            async with session.begin():
                record = CandleRecord(
                    symbol=k.symbol.upper(),
                    open_time=k.open_time,
                    open=k.open,
                    high=k.high,
                    low=k.low,
                    close=k.close,
                    volume=k.volume,
                    close_time=k.close_time,
                    quote_asset_volume=k.quote_asset_volume,
                    number_of_trades=k.number_of_trades,
                    taker_buy_base_volume=k.taker_buy_base_volume,
                    taker_buy_quote_volume=k.taker_buy_quote_volume,
                )
                session.add(record)
                try:
                    await session.commit()
                except Exception:
                    await session.rollback()

    async def save_feature_snapshot(
        self,
        observation: ScoredObservation,
        features: Dict[str, float]
    ) -> None:
        """Persist a streaming feature snapshot and risk score."""
        async with self.session_maker() as session:
            async with session.begin():
                record = FeatureSnapshotRecord(
                    symbol=observation.symbol.upper(),
                    timestamp_ms=observation.timestamp_ms,
                    risk_score=observation.risk_score,
                    severity=observation.severity,
                    is_anomaly=observation.is_anomaly,
                    features_json=json.dumps(features),
                    model_scores_json=json.dumps(observation.model_scores),
                )
                session.add(record)
                await session.commit()

    async def save_alert(self, alert: Alert) -> None:
        """Persist surveillance alert."""
        async with self.session_maker() as session:
            async with session.begin():
                record = AlertRecord(
                    alert_id=alert.alert_id,
                    symbol=alert.symbol.upper(),
                    timestamp_ms=alert.timestamp_ms,
                    risk_score=alert.risk_score,
                    severity=alert.severity,
                    triggers_json=json.dumps(alert.triggers),
                    model_agreement_json=json.dumps(alert.model_agreement),
                    is_suppressed=alert.is_suppressed,
                    suppression_reason=alert.suppression_reason,
                    created_at_ms=alert.created_at_ms,
                )
                session.add(record)
                await session.commit()

    async def get_candles(
        self,
        symbol: str,
        limit: int = 150,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Query chronological candles for a given symbol."""
        async with self.session_maker() as session:
            stmt = select(CandleRecord).where(CandleRecord.symbol == symbol.upper())
            if start_time_ms is not None:
                stmt = stmt.where(CandleRecord.open_time >= start_time_ms)
            if end_time_ms is not None:
                stmt = stmt.where(CandleRecord.open_time <= end_time_ms)

            stmt = stmt.order_by(desc(CandleRecord.open_time)).limit(limit)
            result = await session.execute(stmt)
            records = result.scalars().all()

            # Return in chronological order (oldest to newest)
            return [
                {
                    "symbol": r.symbol,
                    "open_time": r.open_time,
                    "open": r.open,
                    "high": r.high,
                    "low": r.low,
                    "close": r.close,
                    "volume": r.volume,
                    "close_time": r.close_time,
                    "number_of_trades": r.number_of_trades,
                    "taker_buy_base_volume": r.taker_buy_base_volume,
                }
                for r in reversed(records)
            ]

    async def get_alerts(
        self,
        symbol: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
        include_suppressed: bool = False,
    ) -> List[Dict[str, Any]]:
        """Query surveillance alerts with filters and pagination."""
        async with self.session_maker() as session:
            stmt = select(AlertRecord)
            if symbol:
                stmt = stmt.where(AlertRecord.symbol == symbol.upper())
            if severity:
                stmt = stmt.where(AlertRecord.severity == severity.upper())
            if not include_suppressed:
                stmt = stmt.where(AlertRecord.is_suppressed == False)

            stmt = stmt.order_by(desc(AlertRecord.timestamp_ms)).offset(offset).limit(limit)
            result = await session.execute(stmt)
            records = result.scalars().all()

            return [
                {
                    "alert_id": r.alert_id,
                    "symbol": r.symbol,
                    "timestamp_ms": r.timestamp_ms,
                    "risk_score": r.risk_score,
                    "severity": r.severity,
                    "triggers": json.loads(r.triggers_json),
                    "model_agreement": json.loads(r.model_agreement_json),
                    "is_suppressed": r.is_suppressed,
                    "suppression_reason": r.suppression_reason,
                    "created_at_ms": r.created_at_ms,
                }
                for r in records
            ]
