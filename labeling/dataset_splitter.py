"""
Chronological dataset splitter with embargo buffers and leakage-safe preprocessing.
Prevents autocorrelation and window overlap leakage across train, validation, and test sets.
Fits scalers strictly on training data.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from cryptoguard.logger import get_logger
from features.pipeline import CANONICAL_FEATURES

logger = get_logger("labeling.dataset_splitter")


@dataclass
class DatasetSplits:
    """Container holding strictly partitioned and scaled chronological datasets."""
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    scaler: Any
    feature_names: List[str]
    split_info: Dict[str, Any]


class ChronologicalSplitter:
    """
    Partitions time-series feature matrices into chronological train, val, and test splits
    with configurable embargo gaps to prevent look-ahead and feature window bleed.
    """

    def __init__(
        self,
        train_ratio: float = 0.60,
        val_ratio: float = 0.20,
        test_ratio: float = 0.20,
        embargo_minutes: int = 90,  # 60m max window + 30m sequence length
        scaler_type: str = "robust",
    ):
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0 (got {train_ratio + val_ratio + test_ratio})")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.embargo_minutes = embargo_minutes
        self.scaler_type = scaler_type

    def split_and_scale(
        self,
        features_df: pd.DataFrame,
        labels_series: pd.Series,
        feature_cols: Optional[List[str]] = None
    ) -> DatasetSplits:
        """
        Partition feature matrix into Train / Embargo / Val / Embargo / Test.
        Fits scaler strictly on Train and transforms Val and Test.
        """
        cols = feature_cols or [c for c in CANONICAL_FEATURES if c in features_df.columns]
        n = len(features_df)
        
        # Calculate raw boundaries
        n_train_raw = int(n * self.train_ratio)
        n_val_raw = int(n * self.val_ratio)

        # 1. Train slice: [0, n_train_raw]
        train_idx = np.arange(0, n_train_raw)
        
        # 2. Embargo after train: [n_train_raw, n_train_raw + embargo]
        val_start = n_train_raw + self.embargo_minutes
        val_end = min(n, val_start + n_val_raw)
        
        if val_start >= n:
            raise ValueError(f"Dataset too small ({n} rows) for {self.embargo_minutes}m embargo split.")
        
        val_idx = np.arange(val_start, val_end)

        # 3. Embargo after val: [val_end, val_end + embargo]
        test_start = val_end + self.embargo_minutes
        if test_start >= n:
            raise ValueError(f"Dataset too small ({n} rows) for test split after double embargo.")

        test_idx = np.arange(test_start, n)

        # Extract subsets
        X_train_raw = features_df.iloc[train_idx][cols].copy()
        y_train = labels_series.iloc[train_idx].copy()

        X_val_raw = features_df.iloc[val_idx][cols].copy()
        y_val = labels_series.iloc[val_idx].copy()

        X_test_raw = features_df.iloc[test_idx][cols].copy()
        y_test = labels_series.iloc[test_idx].copy()

        # Fit scaler ONLY on training data
        if self.scaler_type == "robust":
            scaler = RobustScaler(quantile_range=(5.0, 95.0))
        elif self.scaler_type == "standard":
            scaler = StandardScaler()
        else:
            raise ValueError(f"Unsupported scaler_type: {self.scaler_type}")

        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train_raw),
            columns=cols,
            index=X_train_raw.index
        )
        X_val_scaled = pd.DataFrame(
            scaler.transform(X_val_raw),
            columns=cols,
            index=X_val_raw.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test_raw),
            columns=cols,
            index=X_test_raw.index
        )

        split_info = {
            "total_rows": n,
            "embargo_minutes": self.embargo_minutes,
            "train_range": (int(features_df["open_time"].iloc[train_idx[0]]), int(features_df["open_time"].iloc[train_idx[-1]])),
            "train_count": len(train_idx),
            "train_positives": int(y_train.sum()),
            "val_range": (int(features_df["open_time"].iloc[val_idx[0]]), int(features_df["open_time"].iloc[val_idx[-1]])),
            "val_count": len(val_idx),
            "val_positives": int(y_val.sum()),
            "test_range": (int(features_df["open_time"].iloc[test_idx[0]]), int(features_df["open_time"].iloc[test_idx[-1]])),
            "test_count": len(test_idx),
            "test_positives": int(y_test.sum()),
        }

        logger.info(
            "Chronological split created: Train=%d (pos: %d), Val=%d (pos: %d), Test=%d (pos: %d), Embargo=%dm",
            len(train_idx), split_info["train_positives"],
            len(val_idx), split_info["val_positives"],
            len(test_idx), split_info["test_positives"],
            self.embargo_minutes,
        )

        return DatasetSplits(
            X_train=X_train_scaled,
            y_train=y_train,
            X_val=X_val_scaled,
            y_val=y_val,
            X_test=X_test_scaled,
            y_test=y_test,
            scaler=scaler,
            feature_names=cols,
            split_info=split_info,
        )
