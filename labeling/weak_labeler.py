"""
Retrospective weak-labeling module for CryptoGuard.
Constructs heuristic labels for pump-and-dump events by analyzing future price run-ups
and subsequent sharp reversals.

IMPORTANT QUANTITATIVE NOTE:
Future candles are strictly utilized ONLY for retrospective label construction.
Weak labels are NEVER fed into feature pipelines during live streaming inference.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from cryptoguard.logger import get_logger
from labeling import LabelProvenance

logger = get_logger("labeling.weak_labeler")


@dataclass
class WeakLabelConfig:
    """Hyperparameters for retrospective pump-and-dump pattern recognition."""
    min_price_runup: float = 0.04       # 4% minimum price increase during pump phase
    pump_window_minutes: int = 15       # Window to observe maximum run-up
    dump_window_minutes: int = 30       # Window after peak to observe reversal
    min_volume_multiplier: float = 3.0  # Volume must be at least 3x recent median
    min_reversal_ratio: float = 0.50    # Retracement must erase >= 50% of the pump gain
    min_taker_ratio: float = 0.65       # Elevated taker buying during run-up


class RetrospectiveWeakLabeler:
    """
    Applies quantitative rules to retrospectively identify pump-and-dump candidates.
    Outputs binary labels, event phases, and provenance metadata.
    """

    def __init__(self, config: Optional[WeakLabelConfig] = None):
        self.config = config or WeakLabelConfig()

    def generate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Produce retrospective labels for an OHLCV DataFrame.
        Returns a DataFrame aligned with df indices containing:
        - is_pump (int: 0 or 1)
        - event_phase (str: normal, pump_onset, pump_peak, dump, aftermath)
        - runup_return (float)
        - reversal_ratio (float)
        - label_provenance (str)
        """
        n = len(df)
        labels = np.zeros(n, dtype=int)
        phases = ["normal"] * n
        runup_returns = np.zeros(n, dtype=float)
        reversal_ratios = np.zeros(n, dtype=float)

        if n < (self.config.pump_window_minutes + self.config.dump_window_minutes + 15):
            logger.warning("Dataset length (%d) too short for retrospective labeling windows.", n)
            return pd.DataFrame({
                "is_pump": labels,
                "event_phase": phases,
                "runup_return": runup_returns,
                "reversal_ratio": reversal_ratios,
                "label_provenance": [LabelProvenance.WEAK_RULE.value] * n,
            }, index=df.index)

        closes = df["close"].values
        highs = df["high"].values
        lows = df["low"].values
        volumes = df["volume"].values
        taker_vols = df.get("taker_buy_base_volume", df["volume"] * 0.5).values

        # Rolling median volume baseline (20-period lookback)
        vol_baseline = pd.Series(volumes).rolling(window=20, min_periods=5).median().bfill().values

        W_pump = self.config.pump_window_minutes
        W_dump = self.config.dump_window_minutes

        # Step through candles up to n - (W_pump + W_dump)
        i = 0
        while i < n - (W_pump + W_dump):
            base_price = closes[i]
            base_vol = max(1e-6, vol_baseline[i])

            # 1. Forward pump window: look for maximum high price in [i+1, i+W_pump]
            forward_highs = highs[i + 1 : i + W_pump + 1]
            if len(forward_highs) == 0:
                i += 1
                continue

            rel_peak_idx = int(np.argmax(forward_highs))
            peak_idx = i + 1 + rel_peak_idx
            peak_price = forward_highs[rel_peak_idx]

            runup = (peak_price - base_price) / max(1e-6, base_price)

            # Check if runup exceeds threshold
            if runup >= self.config.min_price_runup:
                # 2. Check volume surge during runup phase [i, peak_idx]
                pump_vols = volumes[i : peak_idx + 1]
                max_pump_vol = np.max(pump_vols)
                vol_surge = max_pump_vol / base_vol

                # Check taker buy ratio in pump phase
                tot_p_vol = np.sum(pump_vols)
                tot_t_vol = np.sum(taker_vols[i : peak_idx + 1])
                avg_taker_ratio = tot_t_vol / max(1e-6, tot_p_vol)

                if vol_surge >= self.config.min_volume_multiplier:
                    # 3. Check subsequent dump / reversal in [peak_idx, peak_idx + W_dump]
                    dump_end_idx = min(n, peak_idx + W_dump + 1)
                    forward_lows = lows[peak_idx : dump_end_idx]
                    
                    if len(forward_lows) > 0:
                        min_trough = np.min(forward_lows)
                        rel_trough_idx = int(np.argmin(forward_lows))
                        trough_idx = peak_idx + rel_trough_idx
                        
                        gain = peak_price - base_price
                        loss = peak_price - min_trough
                        reversal = loss / max(1e-6, gain)

                        if reversal >= self.config.min_reversal_ratio:
                            # Confirmed retrospective pump-and-dump pattern!
                            # Mark pump onset phase [i, peak_idx - 1]
                            for p_i in range(i, peak_idx):
                                labels[p_i] = 1
                                phases[p_i] = "pump_onset"
                                runup_returns[p_i] = runup
                                reversal_ratios[p_i] = reversal

                            # Mark peak
                            labels[peak_idx] = 1
                            phases[peak_idx] = "pump_peak"
                            runup_returns[peak_idx] = runup
                            reversal_ratios[peak_idx] = reversal

                            # Mark dump phase [peak_idx + 1, trough_idx]
                            for d_i in range(peak_idx + 1, min(n, trough_idx + 1)):
                                labels[d_i] = 1
                                phases[d_i] = "dump"
                                runup_returns[d_i] = runup
                                reversal_ratios[d_i] = reversal

                            # Advance index past the event to prevent duplicate overlapping triggers
                            i = trough_idx + 5
                            continue

            i += 1

        label_df = pd.DataFrame({
            "is_pump": labels,
            "event_phase": phases,
            "runup_return": np.round(runup_returns, 4),
            "reversal_ratio": np.round(reversal_ratios, 4),
            "label_provenance": [LabelProvenance.WEAK_RULE.value] * n,
        }, index=df.index)

        positive_count = int(labels.sum())
        logger.info(
            "Retrospective weak labeling complete: %d / %d candles flagged as positive (%.2f%%)",
            positive_count, n, (positive_count / max(1, n)) * 100.0
        )
        return label_df
