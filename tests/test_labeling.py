"""
Unit tests for CryptoGuard weak labeling, synthetic event injection,
and chronological embargoed dataset splitting.
"""

import numpy as np
import pandas as pd
import pytest

from cryptoguard.config import get_project_root
from features.pipeline import FeaturePipeline
from ingestion.loader import load_historical_dataframe
from labeling import LabelProvenance
from labeling.dataset_splitter import ChronologicalSplitter
from labeling.synthetic_injector import SyntheticEventInjector, SyntheticPumpSpec
from labeling.weak_labeler import RetrospectiveWeakLabeler, WeakLabelConfig


@pytest.fixture
def pump_candidate_df():
    """Load sample pump candidate dataset (contains injected pump around candle 600)."""
    root = get_project_root()
    path = root / "data" / "raw" / "sample_pump_candidate_1m.csv"
    return load_historical_dataframe(path)


@pytest.fixture
def baseline_btc_df():
    """Load sample normal BTC 1m dataset."""
    root = get_project_root()
    path = root / "data" / "raw" / "sample_btcusdt_1m.csv"
    return load_historical_dataframe(path)


def test_retrospective_weak_labeler(pump_candidate_df):
    """Verify weak labeler correctly detects pump and dump event in candidate dataset."""
    labeler = RetrospectiveWeakLabeler(WeakLabelConfig(
        min_price_runup=0.04,
        pump_window_minutes=25,
        dump_window_minutes=50,
        min_volume_multiplier=3.0,
        min_reversal_ratio=0.50,
    ))
    labels_df = labeler.generate_labels(pump_candidate_df)

    assert "is_pump" in labels_df.columns
    assert "event_phase" in labels_df.columns
    assert labels_df["label_provenance"].iloc[0] == LabelProvenance.WEAK_RULE.value

    # Verify that positive labels exist around the known event (minute 600-675)
    event_slice = labels_df.iloc[590:680]
    positives_in_event = event_slice["is_pump"].sum()
    assert positives_in_event > 10, f"Expected positive weak labels in event window, got {positives_in_event}"

    # Verify event phases are assigned
    phases_present = set(event_slice["event_phase"].unique())
    assert "pump_onset" in phases_present or "pump_peak" in phases_present


def test_synthetic_event_injector(baseline_btc_df):
    """Verify parametric synthetic injection maintains exchange invariants and marks provenance."""
    injector = SyntheticEventInjector()
    spec = SyntheticPumpSpec(
        start_index=100,
        pump_duration_minutes=15,
        dump_duration_minutes=25,
        target_pump_return=0.20,
        volume_surge_multiplier=12.0,
        retracement_fraction=0.85,
    )

    df_subset = baseline_btc_df.iloc[:300].copy()
    injected_df, ground_truth = injector.inject_event(df_subset, spec, seed=42)

    # Invariants
    assert len(injected_df) == 300
    assert (injected_df["high"] >= injected_df["low"]).all()
    assert (injected_df["high"] >= injected_df["open"]).all()
    assert (injected_df["high"] >= injected_df["close"]).all()
    assert (injected_df["volume"] > 0).all()

    # Ground truth
    total_injected_candles = spec.pump_duration_minutes + spec.dump_duration_minutes
    assert ground_truth["is_pump"].sum() == total_injected_candles
    assert ground_truth["label_provenance"].iloc[100] == LabelProvenance.SYNTHETIC.value

    # Verify peak price is approximately +20% higher than base
    base_price = df_subset.loc[100, "close"]
    peak_price = injected_df.loc[115, "close"]
    assert peak_price > base_price * 1.15


def test_chronological_embargo_splitter(baseline_btc_df):
    """
    CRITICAL QUANT TEST:
    Verify chronological train/val/test split with zero leakage and embargo buffer.
    """
    pipeline = FeaturePipeline()
    features_df = pipeline.transform_dataframe(baseline_btc_df)
    labels = pd.Series(np.zeros(len(features_df)), index=features_df.index)

    embargo_min = 90
    splitter = ChronologicalSplitter(
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        embargo_minutes=embargo_min,
        scaler_type="robust",
    )

    splits = splitter.split_and_scale(features_df, labels)

    # 1. Check mutual exclusivity of indices
    train_idx = set(splits.X_train.index)
    val_idx = set(splits.X_val.index)
    test_idx = set(splits.X_test.index)

    assert len(train_idx.intersection(val_idx)) == 0
    assert len(val_idx.intersection(test_idx)) == 0
    assert len(train_idx.intersection(test_idx)) == 0

    # 2. Check temporal gap (embargo) between train and val
    train_max_time = splits.split_info["train_range"][1]
    val_min_time = splits.split_info["val_range"][0]
    gap_train_val_ms = val_min_time - train_max_time
    assert gap_train_val_ms >= embargo_min * 60_000, (
        f"Train-Val embargo violated! Gap is {gap_train_val_ms / 60000}m, expected >= {embargo_min}m"
    )

    # 3. Check temporal gap between val and test
    val_max_time = splits.split_info["val_range"][1]
    test_min_time = splits.split_info["test_range"][0]
    gap_val_test_ms = test_min_time - val_max_time
    assert gap_val_test_ms >= embargo_min * 60_000, (
        f"Val-Test embargo violated! Gap is {gap_val_test_ms / 60000}m, expected >= {embargo_min}m"
    )

    # 4. Check scaler is fitted
    assert hasattr(splits.scaler, "center_")
    assert len(splits.scaler.center_) == len(splits.feature_names)
