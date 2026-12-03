"""
Async database engine, session factory, and table initializers for CryptoGuard.
Compatible with SQLite (aiosqlite) and PostgreSQL/TimescaleDB (asyncpg).
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from cryptoguard.config import get_project_root, load_app_config
from cryptoguard.logger import get_logger
from storage.models import Base

logger = get_logger("storage.database")

_engine: AsyncEngine | None = None
_session_maker: async_sessionmaker[AsyncSession] | None = None


def resolve_db_url(raw_url: str) -> str:
    """Resolve SQLite relative paths against project root."""
    if "sqlite+aiosqlite:///" in raw_url:
        path_str = raw_url.replace("sqlite+aiosqlite:///", "")
        db_path = Path(path_str)
        if not db_path.is_absolute():
            db_path = get_project_root() / db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite+aiosqlite:///{db_path}"
    return raw_url


def get_engine() -> AsyncEngine:
    """Return singleton async SQLAlchemy engine."""
    global _engine
    if _engine is None:
        cfg = load_app_config()
        db_url = resolve_db_url(cfg.storage.database_url)
        _engine = create_async_engine(
            db_url,
            echo=False,
            future=True,
            connect_args={"check_same_thread": False} if "sqlite" in db_url else {},
        )
        logger.info("Initialized database engine with URL: %s", db_url)
    return _engine


def get_session_maker() -> async_sessionmaker[AsyncSession]:
    """Return singleton sessionmaker."""
    global _session_maker
    if _session_maker is None:
        engine = get_engine()
        _session_maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return _session_maker


async def init_db() -> None:
    """Create all database tables if they do not exist."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database schema initialized successfully.")


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency injector yielding an async database session."""
    session_factory = get_session_maker()
    async with session_factory() as session:
        try:
            yield session
        finally:
            await session.close()
