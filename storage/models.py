"""
SQLAlchemy database models for CryptoGuard.
Supports both local SQLite and PostgreSQL/TimescaleDB time-series persistence.
"""

from __future__ import annotations
import json
import time
from typing import Any, Dict, List
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Float,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class CandleRecord(Base):
    """Historical and streaming candlestick record."""
    __tablename__ = "candles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), nullable=False, index=True)
    open_time = Column(BigInteger, nullable=False, index=True)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    close_time = Column(BigInteger, nullable=False)
    quote_asset_volume = Column(Float, default=0.0)
    number_of_trades = Column(Integer, default=0)
    taker_buy_base_volume = Column(Float, default=0.0)
    taker_buy_quote_volume = Column(Float, default=0.0)

    __table_args__ = (
        Index("idx_candle_symbol_time", "symbol", "open_time", unique=True),
    )


class FeatureSnapshotRecord(Base):
    """Streaming feature vector and ensemble risk assessment record."""
    __tablename__ = "feature_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), nullable=False, index=True)
    timestamp_ms = Column(BigInteger, nullable=False, index=True)
    risk_score = Column(Float, nullable=False)
    severity = Column(String(20), nullable=False, index=True)
    is_anomaly = Column(Boolean, default=False)
    features_json = Column(Text, nullable=False)  # JSON string of canonical features
    model_scores_json = Column(Text, nullable=False)  # JSON string of detector scores

    __table_args__ = (
        Index("idx_feature_symbol_time", "symbol", "timestamp_ms"),
    )


class AlertRecord(Base):
    """Surveillance alert record emitted by AlertEngine."""
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(32), unique=True, nullable=False, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    timestamp_ms = Column(BigInteger, nullable=False, index=True)
    risk_score = Column(Float, nullable=False)
    severity = Column(String(20), nullable=False, index=True)
    triggers_json = Column(Text, nullable=False)
    model_agreement_json = Column(Text, nullable=False)
    is_suppressed = Column(Boolean, default=False)
    suppression_reason = Column(String(100), nullable=True)
    created_at_ms = Column(BigInteger, default=lambda: int(time.time() * 1000))

    __table_args__ = (
        Index("idx_alert_symbol_time", "symbol", "timestamp_ms"),
        Index("idx_alert_severity", "severity"),
    )
