"""
CryptoGuard Streaming Pipeline & Model Latency Benchmark Suite
=============================================================
Runs high-precision performance benchmarks across all sub-components:
- Rolling window feature extraction
- Isolation Forest scoring
- LOF scoring
- PyTorch LSTM Autoencoder sequence scoring
- XGBoost + SHAP TreeExplainer attribution
- Composite Risk Index + Trigger explanation
- End-to-End streaming event cycle
"""

import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from typing import List, Dict, Any

from ingestion.normalizer import NormalizedKline
from features.rolling_windows import RollingWindowManager
from features.pipeline import FeaturePipeline, CANONICAL_FEATURES
from models.isolation_forest import IsolationForestDetector
from models.lof import LocalOutlierFactorDetector
from models.lstm_autoencoder import LSTMAutoencoderDetector
from models.xgboost_detector import XGBoostDetector
from scoring.ensemble import EnsembleRiskScorer
from ingestion.loader import load_csv_candles
from cryptoguard.logger import get_logger

logger = get_logger("cryptoguard.benchmark")


def compute_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    arr = np.array(latencies_ms)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def main():
    print("=" * 80)
    print(" CRYPTOGUARD COMPREHENSIVE PIPELINE & INFERENCE BENCHMARK")
    print("=" * 80)

    artifacts_dir = PROJECT_ROOT / "models" / "artifacts"
    data_path = PROJECT_ROOT / "data" / "raw" / "sample_pump_candidate_1m.csv"
    candles = load_csv_candles(data_path, symbol="PUMPUSDT")
    print(f"Loaded {len(candles)} sample candles for benchmarking.")

    # 1. Benchmark Feature Extraction
    print("\n[1/6] Benchmarking Rolling Window Feature Pipeline (500 warmup/eval)...")
    window_mgr = RollingWindowManager(max_window_candles=200)
    pipeline = FeaturePipeline()

    # Warmup
    for c in candles[:60]:
        pipeline.transform_kline(c, window_mgr)

    feat_latencies = []
    for c in candles[60:560]:
        t0 = time.perf_counter()
        feats = pipeline.transform_kline(c, window_mgr)
        t1 = time.perf_counter()
        feat_latencies.append((t1 - t0) * 1000.0)

    feat_stats = compute_latency_stats(feat_latencies)
    print(f"  Feature Extraction: p50={feat_stats['p50_ms']:.3f}ms | p95={feat_stats['p95_ms']:.3f}ms | p99={feat_stats['p99_ms']:.3f}ms")

    # Sample feature vector
    vec = np.array([feats.get(f, 0.0) for f in CANONICAL_FEATURES], dtype=np.float32)

    # 2. Benchmark Isolation Forest
    print("\n[2/6] Benchmarking Isolation Forest Inference...")
    if_model = IsolationForestDetector.load(artifacts_dir / "isolation_forest.joblib")
    if_latencies = []
    for _ in range(500):
        t0 = time.perf_counter()
        score = if_model.predict_score(vec)
        t1 = time.perf_counter()
        if_latencies.append((t1 - t0) * 1000.0)
    if_stats = compute_latency_stats(if_latencies)
    print(f"  Isolation Forest:   p50={if_stats['p50_ms']:.3f}ms | p95={if_stats['p95_ms']:.3f}ms | p99={if_stats['p99_ms']:.3f}ms")

    # 3. Benchmark Local Outlier Factor
    print("\n[3/6] Benchmarking Local Outlier Factor (novelty=True)...")
    lof_model = LocalOutlierFactorDetector.load(artifacts_dir / "local_outlier_factor.joblib")
    lof_latencies = []
    for _ in range(500):
        t0 = time.perf_counter()
        score = lof_model.predict_score(vec)
        t1 = time.perf_counter()
        lof_latencies.append((t1 - t0) * 1000.0)
    lof_stats = compute_latency_stats(lof_latencies)
    print(f"  LOF (Streaming):    p50={lof_stats['p50_ms']:.3f}ms | p95={lof_stats['p95_ms']:.3f}ms | p99={lof_stats['p99_ms']:.3f}ms")

    # 4. Benchmark PyTorch LSTM Autoencoder
    print("\n[4/6] Benchmarking PyTorch LSTM Autoencoder Sequence Scoring...")
    lstm_model = LSTMAutoencoderDetector.load(artifacts_dir / "lstm_autoencoder.pt")
    # Generate 30-step sequence
    seq_matrix = np.random.randn(30, 16).astype(np.float32)
    lstm_latencies = []
    for _ in range(300):
        t0 = time.perf_counter()
        score = lstm_model.predict_score_sequence(seq_matrix)
        t1 = time.perf_counter()
        lstm_latencies.append((t1 - t0) * 1000.0)
    lstm_stats = compute_latency_stats(lstm_latencies)
    print(f"  LSTM Autoencoder:   p50={lstm_stats['p50_ms']:.3f}ms | p95={lstm_stats['p95_ms']:.3f}ms | p99={lstm_stats['p99_ms']:.3f}ms")

    # 5. Benchmark XGBoost + SHAP TreeExplainer
    print("\n[5/6] Benchmarking XGBoost Inference + SHAP Explanation...")
    xgb_model = XGBoostDetector.load(artifacts_dir / "xgboost.joblib")
    xgb_latencies = []
    for _ in range(300):
        t0 = time.perf_counter()
        score = xgb_model.predict_score(vec)
        explanations = xgb_model.explain_instance(vec, top_k=4)
        t1 = time.perf_counter()
        xgb_latencies.append((t1 - t0) * 1000.0)
    xgb_stats = compute_latency_stats(xgb_latencies)
    print(f"  XGBoost + SHAP:     p50={xgb_stats['p50_ms']:.3f}ms | p95={xgb_stats['p95_ms']:.3f}ms | p99={xgb_stats['p99_ms']:.3f}ms")

    # 6. Benchmark Composite Risk Engine
    print("\n[6/6] Benchmarking Composite Risk Engine + Trigger Explanations...")
    risk_engine = EnsembleRiskScorer()
    model_scores = {
        "isolation_forest": 0.85,
        "local_outlier_factor": 0.72,
        "lstm_autoencoder": 0.91,
        "xgboost": 0.88,
    }
    ensemble_latencies = []
    for _ in range(500):
        t0 = time.perf_counter()
        risk_result = risk_engine.compute_risk(
            symbol="PUMPUSDT",
            timestamp_ms=1792454400000,
            model_scores=model_scores,
            triggers=["Coordinated Volume Surge > 5.0x", "Momentum 15m Return > 4.5%"],
            feature_contributions=[{"feature": "vol_spike_ratio_15m", "impact": 0.42}],
        )
        t1 = time.perf_counter()
        ensemble_latencies.append((t1 - t0) * 1000.0)
    ens_stats = compute_latency_stats(ensemble_latencies)
    print(f"  Ensemble Scorer:    p50={ens_stats['p50_ms']:.3f}ms | p95={ens_stats['p95_ms']:.3f}ms | p99={ens_stats['p99_ms']:.3f}ms")

    # Summary Benchmark Table
    print("\n" + "=" * 90)
    print(f"{'Component':<28} | {'p50 (ms)':<10} | {'p90 (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10} | {'Ops / Sec':<10}")
    print("-" * 90)

    rows = [
        ("Causal Rolling Features", feat_stats),
        ("Isolation Forest", if_stats),
        ("Local Outlier Factor", lof_stats),
        ("LSTM Autoencoder (PyTorch)", lstm_stats),
        ("XGBoost + TreeSHAP", xgb_stats),
        ("Composite Risk + Triggers", ens_stats),
    ]

    total_p50 = sum(r[1]["p50_ms"] for r in rows)
    total_p95 = sum(r[1]["p95_ms"] for r in rows)

    for name, s in rows:
        ops = 1000.0 / s["mean_ms"] if s["mean_ms"] > 0 else 0
        print(f"{name:<28} | {s['p50_ms']:<10.3f} | {s['p90_ms']:<10.3f} | {s['p95_ms']:<10.3f} | {s['p99_ms']:<10.3f} | {ops:<10.0f}")

    print("-" * 90)
    full_throughput = 1000.0 / total_p50
    print(f"{'End-to-End Pipeline Latency':<28} | {total_p50:<10.3f} | {'-':<10} | {total_p95:<10.3f} | {'-':<10} | {full_throughput:<10.0f}")
    print("=" * 90)
    print(f"[SUCCESS] Streaming pipeline processes end-to-end ticks in {total_p50:.2f} ms ({full_throughput:.0f} candles/sec per core).")


if __name__ == "__main__":
    main()
