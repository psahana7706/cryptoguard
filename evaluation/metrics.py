"""
Model evaluation, precision-recall analysis, lead time, and latency benchmarking.
Treats positive label rarity explicitly without relying on misleading accuracy.
"""

from __future__ import annotations
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def evaluate_anomaly_detector(
    y_true: Union[np.ndarray, pd.Series],
    y_scores: Union[np.ndarray, pd.Series],
    threshold: float = 0.50,
    total_candles: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute rigorous surveillance metrics on continuous anomaly scores.
    Uses PR-AUC as the primary metric due to severe class imbalance.
    """
    y_t = np.asarray(y_true).astype(int)
    scores = np.asarray(y_scores).astype(float)
    y_pred = (scores >= threshold).astype(int)

    n_samples = len(y_t)
    n_positives = int(np.sum(y_t))
    candles_count = total_candles or n_samples

    # If only one class present in test ground truth, handle safely
    if len(np.unique(y_t)) < 2:
        pr_auc = 0.0
    else:
        pr_auc = float(average_precision_score(y_t, scores))

    prec = float(precision_score(y_t, y_pred, zero_division=0))
    rec = float(recall_score(y_t, y_pred, zero_division=0))
    f1 = float(f1_score(y_t, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    # False positives per coin per day (1,440 1-minute candles per 24 hours)
    day_fraction = max(1e-4, candles_count / 1440.0)
    fp_per_day = float(fp / day_fraction)

    # Precision-Recall Curve points for UI plotting
    if len(np.unique(y_t)) > 1:
        p_curve, r_curve, thresholds = precision_recall_curve(y_t, scores)
        # Sample down to max 50 points for efficient visualization
        step = max(1, len(thresholds) // 50)
        curve_data = {
            "precisions": [round(float(p), 4) for p in p_curve[::step]],
            "recalls": [round(float(r), 4) for r in r_curve[::step]],
            "thresholds": [round(float(t), 4) for t in thresholds[::step]],
        }
    else:
        curve_data = {"precisions": [], "recalls": [], "thresholds": []}

    return {
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "threshold": round(threshold, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "positives_count": n_positives,
        "total_test_samples": n_samples,
        "false_positives_per_coin_day": round(fp_per_day, 2),
        "pr_curve": curve_data,
    }


def find_optimal_threshold(
    y_true: Union[np.ndarray, pd.Series],
    y_scores: Union[np.ndarray, pd.Series],
    metric: str = "f1"
) -> Tuple[float, float]:
    """Find the decision threshold that maximizes F1 score on validation data."""
    y_t = np.asarray(y_true).astype(int)
    scores = np.asarray(y_scores).astype(float)

    if len(np.unique(y_t)) < 2 or np.sum(y_t) == 0:
        return 0.50, 0.0

    p_curve, r_curve, thresholds = precision_recall_curve(y_t, scores)
    f1_scores = 2 * (p_curve * r_curve) / (p_curve + r_curve + 1e-8)

    best_idx = int(np.argmax(f1_scores[:-1])) if len(thresholds) > 0 else 0
    best_thresh = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.50
    best_f1 = float(f1_scores[best_idx]) if len(f1_scores) > 0 else 0.0

    return round(best_thresh, 4), round(best_f1, 4)


def compute_detection_lead_time(
    timestamps_ms: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    peak_timestamps_ms: List[int],
    max_lead_minutes: int = 30
) -> List[Dict[str, Any]]:
    """
    Measure detection lead time: how many minutes before the retrospectively
    identified peak was the first positive alert triggered?
    
    IMPORTANT NOTE:
    Lead time is a retrospective measurement. It must not imply that the future peak
    was known at inference time.
    """
    times = np.asarray(timestamps_ms)
    preds = np.asarray(y_pred)
    results = []

    for peak_t in peak_timestamps_ms:
        window_start = peak_t - (max_lead_minutes * 60_000)
        # Find predictions strictly within [peak_t - max_lead, peak_t]
        mask = (times >= window_start) & (times <= peak_t)
        event_times = times[mask]
        event_preds = preds[mask]

        alert_indices = np.where(event_preds == 1)[0]
        if len(alert_indices) > 0:
            first_alert_t = event_times[alert_indices[0]]
            lead_time_min = (peak_t - first_alert_t) / 60_000.0
            detected = True
        else:
            lead_time_min = 0.0
            detected = False

        results.append({
            "peak_timestamp_ms": int(peak_t),
            "detected": detected,
            "lead_time_minutes": round(lead_time_min, 1),
        })

    return results


def benchmark_single_instance_latency(
    detector: Any,
    sample_feature_vector: np.ndarray,
    num_runs: int = 1000
) -> Dict[str, float]:
    """Measure single-instance prediction latency distribution (p50, p95, p99, throughput)."""
    # Warmup
    vec = sample_feature_vector.reshape(1, -1)
    for _ in range(50):
        _ = detector.predict_score(vec)

    latencies_us: List[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = detector.predict_score(vec)
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1_000_000.0)  # Microseconds

    arr = np.array(latencies_us)
    p50_us = float(np.percentile(arr, 50))
    p95_us = float(np.percentile(arr, 95))
    p99_us = float(np.percentile(arr, 99))
    mean_us = float(np.mean(arr))
    throughput = 1_000_000.0 / max(1e-6, mean_us)

    return {
        "p50_latency_us": round(p50_us, 1),
        "p95_latency_us": round(p95_us, 1),
        "p99_latency_us": round(p99_us, 1),
        "mean_latency_us": round(mean_us, 1),
        "throughput_predictions_per_sec": round(throughput, 1),
    }
