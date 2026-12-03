# Multi-stage Dockerfile for CryptoGuard Market Surveillance Platform

# Stage 1: Build React/Vite Frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# Stage 2: Production Python Backend & Surveillance Server
FROM python:3.11-slim AS production

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies (build-essential, git, curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for high-speed deterministic dependency management
RUN pip install --no-cache-dir uv

# Copy and install python dependencies
COPY requirements.txt ./
RUN uv pip install --no-cache --system -r requirements.txt

# Copy backend application and ML artifacts
COPY . /app/

# Copy built frontend static assets into backend static mount
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist

# Expose FastAPI REST/WS Surveillance Port
EXPOSE 8000

# Healthcheck endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

# Launch production ASGI server
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
