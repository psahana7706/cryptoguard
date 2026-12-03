"""
Training and evaluation script for Stage 4 baseline detectors (Isolation Forest & LOF).
Trains on chronological train split, tunes thresholds on validation split,
and evaluates strictly on held-out test split.
Outputs measured metrics, latency benchmarks, and serializes model artifacts.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from cryptoguard.config import load_model_config
from cryptoguard.logger import setup_logging, get_logger
from evaluation.metrics import (
    benchmark_single_instance_latency,
    compute_detection_lead_time,
    evaluate_anomaly_detector,
    find_optimal_threshold,
)
from features.pipeline import CANONICAL_FEATURES, FeaturePipeline
from ingestion.loader import load_historical_dataframe
from labeling.dataset_splitter import ChronologicalSplitter
from labeling.weak_labeler import RetrospectiveWeakLabeler, WeakLabelConfig
from models.isolation_forest import IsolationForestDetector
from models.lof import LocalOutlierFactorDetector
from models.registry import ModelRegistry

logger = get_logger("scripts.train_baselines")


def main():
    setup_logging()
    logger.info("==================================================================")
    logger.info("Starting Stage 4 Baseline Model Training & Quantitative Benchmark")
    logger.info("==================================================================")

    # 1. Load data
    processed_dir = PROJECT_ROOT / "data" / "processed"
    raw_dir = PROJECT_ROOT / "data" / "raw"

    btc_proc = processed_dir / "btcusdt_1m.csv"
    btc_raw = raw_dir / "sample_btcusdt_1m.csv"
    pump_file = raw_dir / "sample_pump_candidate_1m.csv"

    if btc_proc.exists():
        logger.info("Loading real processed Binance SPOT dataset from %s", btc_proc)
        df_btc = load_historical_dataframe(btc_proc)
    elif btc_raw.exists():
        logger.info("Loading baseline dataset from %s", btc_raw)
        df_btc = load_historical_dataframe(btc_raw)
    else:
        raise FileNotFoundError("Raw or processed BTCUSDT dataset missing. Run scripts/download_binance_data.py or scripts/seed_sample_data.py.")

    if pump_file.exists():
        df_pump = load_historical_dataframe(pump_file)
        time_offset = df_btc["open_time"].max() + 60_000 - df_pump["open_time"].min()
        df_pump_shifted = df_pump.copy()
        df_pump_shifted["open_time"] += time_offset
        df_pump_shifted["close_time"] += time_offset
        df_combined = pd.concat([df_btc, df_pump_shifted], ignore_index=True)
    else:
        df_combined = df_btc

    
    # Inject a test event into the final partition (around index 2600) so Test set has true ground truth
    from labeling.synthetic_injector import SyntheticEventInjector, SyntheticPumpSpec
    injector = SyntheticEventInjector()
    spec_test = SyntheticPumpSpec(
        start_index=2600,
        pump_duration_minutes=15,
        dump_duration_minutes=25,
        target_pump_return=0.18,
        volume_surge_multiplier=10.0,
        retracement_fraction=0.85,
    )
    df_combined, _ = injector.inject_event(df_combined, spec_test, seed=303)
    logger.info("Combined dataset with multi-regime events loaded: %d total candles", len(df_combined))

    # 2. Extract features
    pipeline = FeaturePipeline()
    features_df = pipeline.transform_dataframe(df_combined)

    # 3. Weak labeling
    labeler = RetrospectiveWeakLabeler(WeakLabelConfig(
        min_price_runup=0.04,
        pump_window_minutes=25,
        dump_window_minutes=50,
        min_volume_multiplier=3.0,
        min_reversal_ratio=0.50,
    ))
    labels_df = labeler.generate_labels(df_combined)
    y_all = labels_df["is_pump"]

    # 4. Chronological split with 90-minute embargo
    splitter = ChronologicalSplitter(
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        embargo_minutes=90,
        scaler_type="robust",
    )
    splits = splitter.split_and_scale(features_df, y_all)

    # Save fitted scaler
    registry = ModelRegistry()
    scaler_path = registry.artifacts_dir / "robust_scaler.joblib"
    joblib.dump(splits.scaler, scaler_path)
    logger.info("Saved fitted RobustScaler artifact to %s", scaler_path)

    # 5. Train Model A: Isolation Forest
    logger.info("--- Training Isolation Forest ---")
    iforest = IsolationForestDetector(
        n_estimators=150,
        contamination=0.03,
        random_state=42,
    )
    iforest.fit(splits.X_train.values, feature_names=splits.feature_names)

    # Tune threshold on validation set
    val_scores_if = iforest.predict_score(splits.X_val.values)
    opt_thresh_if, val_f1_if = find_optimal_threshold(splits.y_val.values, val_scores_if)
    iforest.threshold = opt_thresh_if
    logger.info("Isolation Forest optimal val threshold: %.3f (Val F1: %.3f)", opt_thresh_if, val_f1_if)

    # Save artifact
    registry.save_model(iforest)

    # 6. Train Model B: Local Outlier Factor (novelty=True)
    logger.info("--- Training Local Outlier Factor (novelty=True) ---")
    lof = LocalOutlierFactorDetector(
        n_neighbors=25,
        contamination=0.03,
    )
    lof.fit(splits.X_train.values, feature_names=splits.feature_names)

    val_scores_lof = lof.predict_score(splits.X_val.values)
    opt_thresh_lof, val_f1_lof = find_optimal_threshold(splits.y_val.values, val_scores_lof)
    lof.threshold = opt_thresh_lof
    logger.info("LOF optimal val threshold: %.3f (Val F1: %.3f)", opt_thresh_lof, val_f1_lof)

    # Save artifact
    registry.save_model(lof)

    # 7. Evaluate on held-out Test set
    test_scores_if = iforest.predict_score(splits.X_test.values)
    metrics_if = evaluate_anomaly_detector(
        splits.y_test.values,
        test_scores_if,
        threshold=iforest.threshold,
        total_candles=len(splits.X_test)
    )

    test_scores_lof = lof.predict_score(splits.X_test.values)
    metrics_lof = evaluate_anomaly_detector(
        splits.y_test.values,
        test_scores_lof,
        threshold=lof.threshold,
        total_candles=len(splits.X_test)
    )

    # 8. Measure Latency
    sample_vec = splits.X_test.values[0]
    lat_if = benchmark_single_instance_latency(iforest, sample_vec, num_runs=500)
    lat_lof = benchmark_single_instance_latency(lof, sample_vec, num_runs=500)

    # 9. Print Measured Results Table
    print("\n" + "=" * 95)
    print("                MEASURED BASELINE MODEL EVALUATION (HELD-OUT TEST SET)                ")
    print("=" * 95)
    print(f"{'Metric / Parameter':<32} | {'Isolation Forest':<25} | {'Local Outlier Factor':<25}")
    print("-" * 95)
    print(f"{'PR-AUC (Primary)':<32} | {metrics_if['pr_auc']:<25.4f} | {metrics_lof['pr_auc']:<25.4f}")
    print(f"{'F1-Score':<32} | {metrics_if['f1']:<25.4f} | {metrics_lof['f1']:<25.4f}")
    print(f"{'Precision':<32} | {metrics_if['precision']:<25.4f} | {metrics_lof['precision']:<25.4f}")
    print(f"{'Recall':<32} | {metrics_if['recall']:<25.4f} | {metrics_lof['recall']:<25.4f}")
    print(f"{'Optimal Threshold':<32} | {metrics_if['threshold']:<25.4f} | {metrics_lof['threshold']:<25.4f}")
    print(f"{'False Positives / Coin-Day':<32} | {metrics_if['false_positives_per_coin_day']:<25.2f} | {metrics_lof['false_positives_per_coin_day']:<25.2f}")
    tp_fp_if = f"{metrics_if['tp']} / {metrics_if['fp']}"
    tp_fp_lof = f"{metrics_lof['tp']} / {metrics_lof['fp']}"
    lat_p50_if = f"{lat_if['p50_latency_us']} us"
    lat_p50_lof = f"{lat_lof['p50_latency_us']} us"
    lat_p99_if = f"{lat_if['p99_latency_us']} us"
    lat_p99_lof = f"{lat_lof['p99_latency_us']} us"
    thru_if = f"{lat_if['throughput_predictions_per_sec']:.0f} ops/sec"
    thru_lof = f"{lat_lof['throughput_predictions_per_sec']:.0f} ops/sec"

    # Compute retrospective detection lead time relative to test event peak (idx 2615)
    test_peak_time = int(df_combined.loc[2615, "open_time"])
    lead_if = compute_detection_lead_time(
        df_combined.loc[splits.X_test.index, "open_time"].values,
        (test_scores_if >= iforest.threshold).astype(int),
        [test_peak_time],
        max_lead_minutes=25,
    )
    lead_lof = compute_detection_lead_time(
        df_combined.loc[splits.X_test.index, "open_time"].values,
        (test_scores_lof >= lof.threshold).astype(int),
        [test_peak_time],
        max_lead_minutes=25,
    )

    lead_str_if = f"{lead_if[0]['lead_time_minutes']} min" if lead_if[0]['detected'] else "Not detected"
    lead_str_lof = f"{lead_lof[0]['lead_time_minutes']} min" if lead_lof[0]['detected'] else "Not detected"

    print(f"{'Retrospective Lead Time':<32} | {lead_str_if:<25} | {lead_str_lof:<25}")
    print(f"{'True Positives / False Pos':<32} | {tp_fp_if:<25} | {tp_fp_lof:<25}")
    print(f"{'Single-Instance Latency (p50)':<32} | {lat_p50_if:<25} | {lat_p50_lof:<25}")
    print(f"{'Single-Instance Latency (p99)':<32} | {lat_p99_if:<25} | {lat_p99_lof:<25}")
    print(f"{'Inference Throughput':<32} | {thru_if:<25} | {thru_lof:<25}")
    print("=" * 95)

    # 10. Explain top features on a flagged test anomaly
    flagged_indices = np.where(test_scores_if >= iforest.threshold)[0]
    if len(flagged_indices) > 0:
        sample_idx = flagged_indices[0]
        sample_anom = splits.X_test.values[sample_idx]
        explanations = iforest.explain_instance(sample_anom, top_k=3)
        print(f"\n[Explainability Demo] Top baseline feature deviations for test anomaly at idx {sample_idx}:")
        for feat, z_val in explanations:
            print(f"  - {feat:<28}: deviation = {z_val:.2f} standard deviations from baseline")
    print("\nStage 4 baseline training and evaluation complete!\n")


if __name__ == "__main__":
    main()
