"""
Training and quantitative benchmarking script for PyTorch LSTM Autoencoder (Stage 5).
Trains on chronological normal training sequences, validates reconstruction loss,
tunes optimal decision threshold, and evaluates on held-out test data.
Serializes model checkpoint to models/artifacts/lstm_autoencoder.pt.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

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
from models.lstm_autoencoder import LSTMAutoencoderDetector
from models.registry import ModelRegistry

logger = get_logger("scripts.train_lstm")


def main():
    setup_logging()
    logger.info("==================================================================")
    logger.info("Starting Stage 5 PyTorch LSTM Autoencoder Training & Benchmark   ")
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

    # 5. Train LSTM Autoencoder
    logger.info("Initializing PyTorch LSTM Autoencoder (seq_len=30, input_dim=%d)", len(splits.feature_names))
    lstm_detector = LSTMAutoencoderDetector(
        input_dim=len(splits.feature_names),
        sequence_length=30,
        hidden_dims=[64, 32],
        latent_dim=16,
        dropout=0.15,
        learning_rate=0.001,
        batch_size=64,
        epochs=30,
        early_stopping_patience=6,
        reconstruction_percentile=97.5,
        device="cpu",
        random_seed=42,
    )

    lstm_detector.fit(
        splits.X_train.values,
        feature_names=splits.feature_names,
        X_val=splits.X_val.values,
    )

    # 6. Tune threshold on validation set
    val_scores = lstm_detector.predict_score(splits.X_val.values)
    opt_thresh, val_f1 = find_optimal_threshold(splits.y_val.values, val_scores)
    lstm_detector.threshold = opt_thresh
    logger.info("LSTM Autoencoder optimal threshold on val: %.4f (Val F1: %.4f)", opt_thresh, val_f1)

    # Save artifact
    registry = ModelRegistry()
    registry.save_model(lstm_detector)

    # 7. Evaluate on held-out Test set
    test_scores = lstm_detector.predict_score(splits.X_test.values)
    metrics = evaluate_anomaly_detector(
        splits.y_test.values,
        test_scores,
        threshold=lstm_detector.threshold,
        total_candles=len(splits.X_test),
    )

    # 8. Retrospective lead time relative to test event peak (idx 2615)
    test_peak_time = int(df_combined.loc[2615, "open_time"])
    lead_results = compute_detection_lead_time(
        df_combined.loc[splits.X_test.index, "open_time"].values,
        (test_scores >= lstm_detector.threshold).astype(int),
        [test_peak_time],
        max_lead_minutes=25,
    )
    lead_str = f"{lead_results[0]['lead_time_minutes']} min" if lead_results[0]['detected'] else "Not detected"

    # 9. Latency Benchmark
    sample_seq = splits.X_test.values[:30]  # Shape (30, 16)
    
    # Custom latency measurement for streaming sequence inference
    latencies_us = []
    for _ in range(500):
        t0 = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        t_start = pd.Timestamp.now()
        _ = lstm_detector.predict_score_sequence(sample_seq)
        t_end = pd.Timestamp.now()
        diff_us = (t_end - t_start).total_seconds() * 1_000_000.0
        latencies_us.append(diff_us)

    arr = np.array(latencies_us)
    p50_us = float(np.percentile(arr, 50))
    p99_us = float(np.percentile(arr, 99))
    throughput = 1_000_000.0 / max(1e-6, float(np.mean(arr)))

    # 10. Print Measured Results Table
    print("\n" + "=" * 80)
    print("         MEASURED PYTORCH LSTM AUTOENCODER EVALUATION (HELD-OUT TEST SET)         ")
    print("=" * 80)
    print(f"{'Evaluation Metric':<35} | {'Measured Result':<35}")
    print("-" * 80)
    print(f"{'PR-AUC (Primary Metric)':<35} | {metrics['pr_auc']:<35.4f}")
    print(f"{'F1-Score':<35} | {metrics['f1']:<35.4f}")
    print(f"{'Precision':<35} | {metrics['precision']:<35.4f}")
    print(f"{'Recall':<35} | {metrics['recall']:<35.4f}")
    print(f"{'Reconstruction Threshold':<35} | {lstm_detector.threshold:<35.4f}")
    tp_fp_str = f"{metrics['tp']} / {metrics['fp']}"
    print(f"{'False Positives / Coin-Day':<35} | {metrics['false_positives_per_coin_day']:<35.2f}")
    print(f"{'True Positives / False Pos':<35} | {tp_fp_str:<35}")
    print(f"{'Retrospective Lead Time':<35} | {lead_str:<35}")
    print(f"{'Streaming Sequence Latency (p50)':<35} | {f'{p50_us:.1f} us ({p50_us/1000:.2f} ms)':<35}")
    print(f"{'Streaming Sequence Latency (p99)':<35} | {f'{p99_us:.1f} us ({p99_us/1000:.2f} ms)':<35}")
    print(f"{'Inference Throughput':<35} | {f'{throughput:.0f} sequences/sec':<35}")
    print("=" * 80)

    # 11. Explainability on flagged test sequence
    flagged_indices = np.where(test_scores >= lstm_detector.threshold)[0]
    if len(flagged_indices) > 0:
        sample_idx = flagged_indices[0]
        sample_anom = splits.X_test.values[sample_idx]
        explanations = lstm_detector.explain_instance(sample_anom, top_k=3)
        print(f"\n[Temporal Anomaly Feature Attribution] At test index {sample_idx}:")
        for feat, z_val in explanations:
            print(f"  - {feat:<28}: deviation = {z_val:.2f} standard deviations from baseline")

    print("\nStage 5 LSTM Autoencoder training and evaluation complete!\n")


if __name__ == "__main__":
    main()
