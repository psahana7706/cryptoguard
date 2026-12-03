"""
Integration tests for CryptoGuard FastAPI REST endpoints and database persistence.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from backend.main import app


@pytest.mark.asyncio
async def test_health_endpoint():
    """Verify /api/v1/health returns 200 and valid system metadata."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["version"] == "0.1.0"
        assert "models_loaded" in data


@pytest.mark.asyncio
async def test_symbols_and_snapshots_endpoints():
    """Verify symbols list and snapshots return populated list."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp_sym = await client.get("/api/v1/symbols")
        assert resp_sym.status_code == 200
        symbols = resp_sym.json()
        assert "BTCUSDT" in symbols

        resp_snap = await client.get("/api/v1/snapshots")
        assert resp_snap.status_code == 200
        assert isinstance(resp_snap.json(), list)


@pytest.mark.asyncio
async def test_alerts_endpoint():
    """Verify alerts endpoint supports limit and offset parameters."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/alerts?limit=10&offset=0")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_model_metrics_endpoint():
    """Verify /api/v1/models/metrics returns measured performance benchmarks."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/models/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert data["evaluation_mode"] == "offline_held_out_test_set"
        assert len(data["models"]) == 4
        names = [m["model_name"] for m in data["models"]]
        assert "isolation_forest" in names
        assert "local_outlier_factor" in names
        assert "lstm_autoencoder" in names
        assert "xgboost" in names


@pytest.mark.asyncio
async def test_replay_status_endpoint():
    """Verify replay status endpoint returns status schema."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/replay/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "is_running" in data
        assert "progress_percent" in data
