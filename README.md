# CryptoGuard: Streaming Anomaly & Pump-and-Dump Detection Platform

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org)
[![React](https://img.shields.io/badge/React-18+-61dafb.svg)](https://react.dev)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Important Disclaimer**: CryptoGuard is an academic, research, and compliance-oriented market surveillance and quantitative anomaly detection platform. It is **not** a financial trading system or financial recommendation tool.

---

## 1. System Overview

**CryptoGuard** detects suspicious trading patterns—specifically pump-and-dump manipulations, sudden liquidity vacuums, and volume-price decoupling—across cryptocurrency spot markets in real time.

### Core Pipeline
```
[Binance WS / REST / Replay Engine]
                │
                ▼
  [Event Normalizer & Deduplicator]
                │
                ▼
      [Asyncio Event Buffer]
                │
                ▼
  [Causal Rolling Feature Pipeline (1m, 5m, 15m, 60m)]
                │
        ┌───────┴────────────────────────┐
        ▼                                ▼
[Unsupervised Detectors]        [Supervised & Deep Models]
- Isolation Forest              - PyTorch LSTM Autoencoder
- Local Outlier Factor          - XGBoost Classifier + SHAP
        │                                │
        └───────┬────────────────────────┘
                ▼
      [Ensemble Risk Scorer (0-100 Heuristic Index)]
                │
                ▼
   [Alert Engine (Cooldowns & Deduplication)]
                │
        ┌───────┴────────────────────────┐
        ▼                                ▼
[Persistent Store (SQLite)]     [FastAPI REST & WebSocket Server]
                                         │
                                         ▼
                             [React + Plotly Surveillance UI]
```

---

## 2. Directory Structure

```text
cryptoguard/
├── .env.example              # Environment variables template
├── .gitignore                # Comprehensive ignore rules
├── README.md                 # System documentation & quickstart
├── pyproject.toml            # Python packaging metadata & dependencies
├── requirements.txt          # Direct pip-compatible dependencies
├── configs/
│   ├── app_config.yaml       # Ingestion, buffer, persistence, and alert rules
│   ├── model_config.yaml     # Feature list, model hyperparams, and ensemble weights
│   └── logging_config.yaml   # Structured logging configuration
├── cryptoguard/
│   ├── __init__.py           # Package version and export
│   ├── config.py             # Strongly-typed Pydantic configuration loader
│   └── logger.py             # Structured logging initializer
├── data/
│   ├── raw/                  # Binance historical & baseline klines (CSV)
│   ├── processed/            # Scaled and featurized historical windows
│   ├── synthetic/            # Injected pump-and-dump benchmark datasets
│   └── storage/              # SQLite persistent database storage
├── ingestion/                # Binance REST & WebSocket clients, normalizer, buffer
├── features/                 # Causal rolling windows, technical & volume indicators
├── labeling/                 # Retrospective weak labeling & synthetic injector
├── models/                   # Isolation Forest, LOF, LSTM Autoencoder, XGBoost, River
├── scoring/                  # Calibrated risk scorer & human-readable trigger generator
├── alerts/                   # Alert deduplication, severity rating, and notification dispatch
├── storage/                  # Async database repository (SQLite / TimescaleDB)
├── evaluation/               # Metrics (PR-AUC, F1, lead time, latency benchmark)
├── backend/                  # FastAPI REST endpoints & WebSocket broadcaster
├── frontend/                 # React, TypeScript, Vite, and Plotly surveillance UI
├── scripts/
│   └── seed_sample_data.py   # Historical sample generator and validator
└── tests/
    ├── conftest.py           # Shared test fixtures and path resolution
    └── test_stage1_setup.py  # Stage 1 verification test suite
```

---

## 3. Important Design Decisions & Algorithmic Rationale

1. **Temporal Causality & Zero Look-Ahead Leakage**:
   - Feature engineering calculations at timestamp $t$ only consider historical observations $t' \le t$. Future candles are strictly forbidden during live inference.
   - Future candles are used exclusively in retrospective weak-label construction (Stage 3).

2. **Local Outlier Factor Novelty Mode**:
   - Standard scikit-learn `LocalOutlierFactor` operates in transductive outlier detection mode without an out-of-sample `predict()` method. We configure `novelty=True`, fitting on clean historical baseline windows to enable fast streaming $O(k)$ distance inference.

3. **PyTorch LSTM Autoencoder**:
   - Learns the temporal sequence manifold of normal volatility and volume behavior. Sequences that exhibit sudden coordinated pump dynamics produce high reconstruction error ($L_2$ norm between input and reconstructed sequence), signaling structural shifts.

4. **Weak Labeling with Embargoed Splits**:
   - Because true ground-truth pump-and-dump timestamps are unobserved, we build rule-based retrospective weak labels based on price-volume runups and subsequent sharp drawdowns.
   - Chronological splits include an embargo buffer between training and test sets to prevent autocorrelation leakage across rolling feature windows.

5. **Composite 0–100 Risk Score**:
   - Combines normalized anomaly indicators with calibrated sigmoid scaling:
     $$\text{RiskScore} = \sum_{m} w_m \cdot S_m \cdot 100$$
   - Each alert includes human-readable trigger reasons indicating which specific features drove the score.

---

## 4. Setup & Verification (Windows PowerShell)

### Prerequisites
- Python 3.11+
- `uv` (recommended) or standard `pip`

### Step 1: Virtual Environment Setup
Using `uv`:
```powershell
# Create Python 3.11 virtual environment
uv venv --python 3.11 .venv

# Install dependencies
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Step 2: Seed Sample Data
Generate authentic Binance-format 1-minute OHLCV datasets:
```powershell
.venv\Scripts\python.exe scripts\seed_sample_data.py --target-dir .
```

### Step 3: Run Stage 1 Verification Tests
```powershell
.venv\Scripts\python.exe -m pytest tests\test_stage1_setup.py -v
```

---

## 5. Real Historical Market Data Integration (Binance Public Data)

CryptoGuard natively ingests real SPOT 1-minute OHLCV klines from the official [Binance Public Data archive](https://data.binance.vision/) ([GitHub: binance/binance-public-data](https://github.com/binance/binance-public-data)).

### 5.1 Kline Format & Parser Specifications
The official archive delivers daily and monthly zip archives containing CSV files without header rows:
```text
open_time, open, high, low, close, volume, close_time, quote_asset_volume, number_of_trades, taker_buy_base_asset_volume, taker_buy_quote_asset_volume, ignore
```

- **Timestamp Normalization**: Starting in 2025, Binance SPOT klines output 16-digit integer timestamps (microseconds, e.g. `1735689600000000`). CryptoGuard automatically detects and normalizes timestamps:
  - Second timestamps ($< 10^{11}$): multiplied by 1,000.
  - Millisecond timestamps ($10^{11} \le t < 10^{14}$): preserved as standard 13-digit UTC epoch.
  - Microsecond timestamps ($\ge 10^{14}$): integer-divided by 1,000 into standard millisecond epoch.
- **Data Integrity & Validation**: Checksum verification (SHA-256), duplicate removal keeping latest, zero/negative price filtering, and gap detection alerting to missing 60-second intervals.
- **Dataset Provenance Manifest**: Cleaned files are saved under `data/processed/` accompanied by `data/processed/dataset_metadata.json` recording source URLs, SHA-256 hashes, date ranges, intervals, and download timestamps.

### 5.2 Downloading Real Binance Market Data (CLI)
Download real SPOT 1m kline data for any symbol pair and date range:
```powershell
# Download BTCUSDT and ETHUSDT 1m klines for January 1-2, 2025
.venv\Scripts\python.exe scripts\download_binance_data.py --symbols BTCUSDT ETHUSDT --start-date 2025-01-01 --end-date 2025-01-02 --interval 1m
```
This stores raw daily zip archives in `data/raw/binance_public/<SYMBOL>/1m/` and generates cleaned, sorted CSVs:
- `data/processed/btcusdt_1m.csv`
- `data/processed/ethusdt_1m.csv`
- `data/processed/dataset_metadata.json`

### 5.3 Training Detection Models on Real Data
Retrain the model suite against downloaded market data:
```powershell
# 1. Unsupervised Baselines (Isolation Forest & LOF)
.venv\Scripts\python.exe scripts\train_baselines.py --data data/processed/btcusdt_1m.csv

# 2. PyTorch LSTM Autoencoder
.venv\Scripts\python.exe scripts\train_lstm.py --data data/processed/btcusdt_1m.csv --epochs 20

# 3. Supervised XGBoost Classifier & SHAP Explainer
.venv\Scripts\python.exe scripts\train_xgboost.py --data data/processed/btcusdt_1m.csv
```

### 5.4 Running the Surveillance Platform
```powershell
# Terminal 1: Launch FastAPI Backend Server
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Run React Surveillance Dashboard
cd frontend
npm run dev
```
Navigate to `http://localhost:5173` to access the Live Surveillance, Replay Studio, Model Performance, and System Health consoles.

---

## 6. Methodological Scope & Limitations
- **No Ground-Truth Exchange Labels**: Real cryptocurrency exchanges do not publish verified "pump-and-dump" labels. Supervised models trained on real data use rule-based retrospective weak labeling (identifying extreme price runups paired with volume surges and subsequent sharp retracements).
- **Statistical Anomaly Disclaimer**: High risk scores ($\ge 75$) indicate statistically anomalous joint price-volume behavior and distribution shifts under historical baselines. They do **not** constitute legal proof of market manipulation, fraud, or financial trading recommendations.
- **Synthetic Data Role**: Synthetic event injection (`data/synthetic/`) is provided strictly as a deterministic benchmarking and testing fixture to stress-test lead times and reconstruction sensitivities.

---

## 7. Development Stages Tracker

- [x] **Stage 1**: Architecture, Repository Setup, Configuration, Sample Data, and Stage Verification.
- [x] **Stage 2**: Historical Data Loader, Validation, and Causal Feature Engineering with Tests.
- [x] **Stage 3**: Weak Labels, Synthetic Event Generation, and Leakage-Safe Chronological Splits.
- [x] **Stage 4**: Isolation Forest and LOF Baselines with PR-AUC / Latency Evaluation.
- [x] **Stage 5**: PyTorch LSTM Autoencoder Training, Inference, and Reconstruction Thresholding.
- [x] **Stage 6**: XGBoost Supervised Classifier, Imbalance Handling, Threshold Tuning, and SHAP.
- [x] **Stage 7**: Ensemble Risk Scorer (0-100), Drift Monitoring, and Alert Deduplication Logic.
- [x] **Stage 8**: Historical Replay Engine & Live Binance WebSocket Ingestion.
- [x] **Stage 9**: FastAPI REST & WebSocket Backend with Persistent Storage.
- [x] **Stage 10**: React, TypeScript, Vite & Plotly Surveillance Dashboard.
- [x] **Stage 11**: End-to-End Integration Tests, Latency Benchmarks, Docker Compose & Final Artifacts.
- [x] **Stage 12**: Real Binance Public Data Pipeline Integration, 12-Column Microsecond Parser, Provenance Tracking, and Re-training.

