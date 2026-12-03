"""
Synthetic pump-and-dump event injection for CryptoGuard.
Injects parametric anomalies into clean baseline datasets for controlled, reproducible evaluation.
Ensures strict candlestick geometry and preserves label provenance.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from cryptoguard.logger import get_logger
from labeling import LabelProvenance
from scripts.seed_sample_data import BINANCE_COLUMNS, verify_dataset

logger = get_logger("labeling.synthetic_injector")


@dataclass
class SyntheticPumpSpec:
    """Parametric specification for an injected pump-and-dump event."""
    start_index: int                       # Candle index to begin pump
    pump_duration_minutes: int = 15        # Length of runup phase
    dump_duration_minutes: int = 25        # Length of crash / dump phase
    target_pump_return: float = 0.25       # +25% price gain at apex
    volume_surge_multiplier: float = 14.0  # Peak volume multiplier relative to baseline
    retracement_fraction: float = 0.90     # Reversal erases 90% of pump gain
    taker_buy_peak_ratio: float = 0.85     # Aggressive market buying proportion
    noise_sigma: float = 0.003             # Microstructure price noise


class SyntheticEventInjector:
    """Injects controlled parametric pump events into baseline OHLCV series."""

    def inject_event(
        self,
        base_df: pd.DataFrame,
        spec: SyntheticPumpSpec,
        seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Inject a pump-and-dump event into base_df according to spec.
        Returns:
        - injected_df: Modified OHLCV DataFrame strictly adhering to Binance schema
        - ground_truth_df: Ground truth labels (is_pump, event_phase, provenance)
        """
        np.random.seed(seed)
        df = base_df.copy().reset_index(drop=True)
        n = len(df)

        start = spec.start_index
        peak = start + spec.pump_duration_minutes
        end = peak + spec.dump_duration_minutes

        if end >= n:
            raise ValueError(f"Event end ({end}) exceeds dataset length ({n}). Choose an earlier start_index.")

        is_pump = np.zeros(n, dtype=int)
        phases = ["normal"] * n
        provenance = [LabelProvenance.SYNTHETIC.value] * n

        base_price = df.loc[start, "close"]
        peak_target_price = base_price * (1.0 + spec.target_pump_return)
        dump_target_price = peak_target_price - (peak_target_price - base_price) * spec.retracement_fraction

        # Base volume benchmark
        med_vol = df.loc[max(0, start - 30) : start, "volume"].median()
        med_vol = max(1.0, med_vol)

        curr_price = base_price

        # 1. Pump Phase: [start, peak]
        pump_steps = spec.pump_duration_minutes
        for step in range(pump_steps):
            idx = start + step
            progress = (step + 1) / pump_steps
            # Quadratic acceleration
            expected_price = base_price + (peak_target_price - base_price) * (progress ** 1.3)
            noise = np.random.normal(0, spec.noise_sigma)
            next_close = expected_price * (1.0 + noise)

            o = curr_price
            c = next_close
            h = max(o, c) * (1.0 + abs(np.random.normal(0, spec.noise_sigma * 1.5)))
            l = min(o, c) * (1.0 - abs(np.random.normal(0, spec.noise_sigma * 0.8)))

            vol_mult = 1.0 + (spec.volume_surge_multiplier - 1.0) * (progress ** 1.5)
            vol = med_vol * vol_mult * np.random.lognormal(0, 0.2)
            taker_ratio = np.clip(0.50 + (spec.taker_buy_peak_ratio - 0.50) * progress, 0.45, 0.95)
            taker_vol = vol * taker_ratio

            df.loc[idx, "open"] = round(o, 4)
            df.loc[idx, "high"] = round(h, 4)
            df.loc[idx, "low"] = round(l, 4)
            df.loc[idx, "close"] = round(c, 4)
            df.loc[idx, "volume"] = round(vol, 4)
            df.loc[idx, "quote_asset_volume"] = round(vol * ((o + h + l + c) / 4.0), 4)
            df.loc[idx, "taker_buy_base_volume"] = round(taker_vol, 4)
            df.loc[idx, "taker_buy_quote_volume"] = round(taker_vol * c, 4)
            df.loc[idx, "number_of_trades"] = int(max(10, vol * 2.0))

            is_pump[idx] = 1
            phases[idx] = "pump_peak" if step == pump_steps - 1 else "pump_onset"
            curr_price = c

        # 2. Dump Phase: [peak, end]
        dump_steps = spec.dump_duration_minutes
        for step in range(dump_steps):
            idx = peak + step
            progress = (step + 1) / dump_steps
            # S-curve collapse
            expected_price = peak_target_price - (peak_target_price - dump_target_price) * (progress ** 0.8)
            noise = np.random.normal(0, spec.noise_sigma * 1.5)
            next_close = expected_price * (1.0 + noise)

            o = curr_price
            c = next_close
            h = max(o, c) * (1.0 + abs(np.random.normal(0, spec.noise_sigma * 2.0)))
            l = min(o, c) * (1.0 - abs(np.random.normal(0, spec.noise_sigma * 2.5)))

            vol_mult = max(2.0, spec.volume_surge_multiplier * 0.6 * (1.0 - progress * 0.5))
            vol = med_vol * vol_mult * np.random.lognormal(0, 0.3)
            taker_ratio = np.clip(0.20 + 0.15 * progress, 0.05, 0.40)  # Panic dumping
            taker_vol = vol * taker_ratio

            df.loc[idx, "open"] = round(o, 4)
            df.loc[idx, "high"] = round(h, 4)
            df.loc[idx, "low"] = round(l, 4)
            df.loc[idx, "close"] = round(c, 4)
            df.loc[idx, "volume"] = round(vol, 4)
            df.loc[idx, "quote_asset_volume"] = round(vol * ((o + h + l + c) / 4.0), 4)
            df.loc[idx, "taker_buy_base_volume"] = round(taker_vol, 4)
            df.loc[idx, "taker_buy_quote_volume"] = round(taker_vol * c, 4)
            df.loc[idx, "number_of_trades"] = int(max(10, vol * 2.5))

            is_pump[idx] = 1
            phases[idx] = "dump"
            curr_price = c

        # Verify geometry
        verify_dataset(df, "Synthetic Injected Dataset")

        ground_truth = pd.DataFrame({
            "open_time": df["open_time"],
            "is_pump": is_pump,
            "event_phase": phases,
            "label_provenance": provenance,
        }, index=df.index)

        logger.info(
            "Successfully injected synthetic event from idx %d to %d (pump: %d..%d, dump: %d..%d)",
            start, end, start, peak, peak, end
        )
        return df, ground_truth
