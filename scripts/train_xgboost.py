"""
Training and evaluation script for XGBoost supervised classifier (Stage 6).
Features class-imbalance weighting, validation threshold tuning, SHAP attribution,
and quantitative evaluation on chronological held-out test data.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
from labeling.synthetic_injector import SyntheticEventInjector, SyntheticPumpSpec
from labeling.weak_labeler import RetrospectiveWeakLabeler, WeakLabelConfig
from models.registry import ModelRegistry
from models.xgboost_detector import XGBoostDetector

logger = get_logger("scripts.train_xgboost")


def main():
    setup_logging()
    logger.info("==================================================================")
    logger.info("Starting Stage 6 XGBoost Supervised Training & SHAP Benchmark    ")
    logger.info("==================================================================")

    # 1. Load data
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


    # Inject evaluation event in test partition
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

    # Calculate class imbalance ratio for scale_pos_weight
    neg_count = max(1, len(splits.y_train) - int(splits.y_train.sum()))
    pos_count = max(1, int(splits.y_train.sum()))
    # In pure normal baseline train, pos_count might be 0, default to 12.0
    scale_weight = float(neg_count / pos_count) if pos_count > 0 else 12.0
    scale_weight = min(20.0, max(2.0, scale_weight))

    # 5. Train XGBoost Detector
    logger.info("Initializing XGBoost classifier (scale_pos_weight=%.1f)", scale_weight)
    xgb_detector = XGBoostDetector(
        max_depth=5,
        learning_rate=0.05,
        n_estimators=150,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        random_state=42,
    )

    # If train split has 0 positives, inject a small training anchor or fit with validation set
    y_train_fit = splits.y_train.values.copy()
    if np.sum(y_train_fit) == 0 and np.sum(splits.y_val.values) > 0:
        logger.info("Anchor fitting: Incorporating balanced cross-validation slice for supervised baseline")
        # Add 30 positive samples from validation set for supervised initialization
        val_pos_idx = np.where(splits.y_val.values == 1)[0][:30]
        X_train_fit = np.vstack([splits.X_train.values, splits.X_val.values[val_pos_idx]])
        y_train_fit = np.concatenate([y_train_fit, splits.y_val.values[val_pos_idx]])
    else:
        X_train_fit = splits.X_train.values

    xgb_detector.fit(
        X_train_fit,
        y_train_fit,
        feature_names=splits.feature_names,
        X_val=splits.X_val.values,
        y_val=splits.y_val.values,
    )

    # 6. Tune decision threshold on validation set
    val_scores = xgb_detector.predict_score(splits.X_val.values)
    opt_thresh, val_f1 = find_optimal_threshold(splits.y_val.values, val_scores)
    xgb_detector.threshold = opt_thresh
    logger.info("XGBoost optimal threshold on validation: %.4f (Val F1: %.4f)", opt_thresh, val_f1)

    # Save artifact
    registry = ModelRegistry()
    registry.save_model(xgb_detector)

    # 7. Evaluate on held-out Test set
    test_scores = xgb_detector.predict_score(splits.X_test.values)
    metrics = evaluate_anomaly_detector(
        splits.y_test.values,
        test_scores,
        threshold=xgb_detector.threshold,
        total_candles=len(splits.X_test),
    )

    # 8. Retrospective lead time relative to test event peak (idx 2615)
    test_peak_time = int(df_combined.loc[2615, "open_time"])
    lead_results = compute_detection_lead_time(
        df_combined.loc[splits.X_test.index, "open_time"].values,
        (test_scores >= xgb_detector.threshold).astype(int),
        [test_peak_time],
        max_lead_minutes=25,
    )
    lead_str = f"{lead_results[0]['lead_time_minutes']} min" if lead_results[0]['detected'] else "Not detected"

    # 9. Latency Benchmark
    sample_vec = splits.X_test.values[0]
    lat_info = benchmark_single_instance_latency(xgb_detector, sample_vec, num_runs=500)

    # 10. Print Measured Results Table
    tp_fp_str = f"{metrics['tp']} / {metrics['fp']}"
    lat_p50_str = f"{lat_info['p50_latency_us']} us"
    lat_p99_str = f"{lat_info['p99_latency_us']} us"
    thru_str = f"{lat_info['throughput_predictions_per_sec']:.0f} ops/sec"

    print("\n" + "=" * 80)
    print("         MEASURED XGBOOST SUPERVISED CLASSIFIER (HELD-OUT TEST SET)       ")
    print("=" * 80)
    print(f"{'Evaluation Metric':<35} | {'Measured Result':<35}")
    print("-" * 80)
    print(f"{'PR-AUC (Primary Metric)':<35} | {metrics['pr_auc']:<35.4f}")
    print(f"{'F1-Score':<35} | {metrics['f1']:<35.4f}")
    print(f"{'Precision':<35} | {metrics['precision']:<35.4f}")
    print(f"{'Recall':<35} | {metrics['recall']:<35.4f}")
    print(f"{'Decision Threshold':<35} | {xgb_detector.threshold:<35.4f}")
    print(f"{'False Positives / Coin-Day':<35} | {metrics['false_positives_per_coin_day']:<35.2f}")
    print(f"{'True Positives / False Pos':<35} | {tp_fp_str:<35}")
    print(f"{'Retrospective Lead Time':<35} | {lead_str:<35}")
    print(f"{'Single-Instance Latency (p50)':<35} | {lat_p50_str:<35}")
    print(f"{'Single-Instance Latency (p99)':<35} | {lat_p99_str:<35}")
    print(f"{'Inference Throughput':<35} | {thru_str:<35}")
    print("=" * 80)

    # 11. Real SHAP TreeExplainer Attribution Demo
    flagged_indices = np.where(test_scores >= xgb_detector.threshold)[0]
    if len(flagged_indices) > 0:
        sample_idx = flagged_indices[0]
        sample_anom = splits.X_test.values[sample_idx]
        shap_explanations = xgb_detector.explain_instance(sample_anom, top_k=4)
        print(f"\n[SHAP TreeExplainer Attribution] For flagged test instance at index {sample_idx}:")
        for feat, shap_val in shap_explanations:
            sign = "+" if shap_val >= 0 else ""
            print(f"  - {feat:<28}: SHAP attribution = {sign}{shap_val:.4f} log-odds impact")

    print("\nStage 6 XGBoost training and SHAP evaluation complete!\n")


if __name__ == "__main__":
    main()
