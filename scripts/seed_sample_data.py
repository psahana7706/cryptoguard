"""
Sample data generation and integrity verification for CryptoGuard.
Generates realistic 1-minute OHLCV klines matching Binance REST/WebSocket schema.
Includes both normal BTC baseline market data and a volatile pump-and-dump candidate.
"""

import argparse
import math
import os
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd

BINANCE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def generate_candle_series(
    start_time_ms: int,
    num_candles: int,
    initial_price: float,
    drift: float = 0.00001,
    volatility: float = 0.0015,
    base_volume: float = 100.0,
    seed: int = 42,
    pump_window: Tuple[int, int] | None = None,
    pump_multiplier: float = 1.35,
    volume_multiplier: float = 15.0,
) -> pd.DataFrame:
    """
    Generate synthetic yet realistic 1-minute OHLCV data using geometric Brownian
    motion with optional pump-and-dump event injection.
    """
    np.random.seed(seed)
    records = []
    
    current_price = initial_price
    current_time = start_time_ms
    step_ms = 60_000  # 1 minute

    for i in range(num_candles):
        # Determine if current candle is in pump or dump phase
        is_pump = False
        is_dump = False
        eff_vol = volatility
        eff_drift = drift
        eff_volume_scale = 1.0

        if pump_window:
            pump_start, pump_peak = pump_window
            dump_end = pump_peak + (pump_peak - pump_start) * 2
            
            if pump_start <= i < pump_peak:
                # Pump phase: strong positive drift, surging volume, elevated volatility
                is_pump = True
                progress = (i - pump_start) / max(1, (pump_peak - pump_start))
                eff_drift = 0.015 + 0.01 * progress
                eff_vol = volatility * 3.0
                eff_volume_scale = 1.0 + (volume_multiplier - 1.0) * (progress ** 1.5)
            elif pump_peak <= i < dump_end:
                # Dump phase: severe negative drift, heavy panic volume
                is_dump = True
                progress = (i - pump_peak) / max(1, (dump_end - pump_peak))
                eff_drift = -0.020 * (1.0 - progress * 0.5)
                eff_vol = volatility * 4.0
                eff_volume_scale = volume_multiplier * 0.7

        # Simulate 1m return
        step_return = np.random.normal(eff_drift, eff_vol)
        open_price = current_price
        close_price = max(0.0001, open_price * math.exp(step_return))
        
        # Intra-minute high and low bounds
        intra_vol = abs(np.random.normal(0, eff_vol * 1.4))
        high_price = max(open_price, close_price) * (1.0 + intra_vol)
        low_price = min(open_price, close_price) * (1.0 - intra_vol * 0.8)
        low_price = max(0.0001, low_price)

        # Volume dynamics
        vol_noise = np.random.lognormal(mean=0.0, sigma=0.5)
        volume = base_volume * eff_volume_scale * vol_noise
        avg_price = (open_price + high_price + low_price + close_price) / 4.0
        quote_asset_volume = volume * avg_price

        # Trade count and taker buy proportion
        base_trades = int(max(10, volume * 1.5))
        if is_pump:
            taker_ratio = np.clip(np.random.normal(0.78, 0.08), 0.60, 0.95)
            number_of_trades = int(base_trades * 3.5)
        elif is_dump:
            taker_ratio = np.clip(np.random.normal(0.25, 0.08), 0.05, 0.40)
            number_of_trades = int(base_trades * 4.0)
        else:
            taker_ratio = np.clip(np.random.normal(0.50, 0.06), 0.35, 0.65)
            number_of_trades = base_trades

        taker_buy_base = volume * taker_ratio
        taker_buy_quote = taker_buy_base * avg_price

        close_time = current_time + step_ms - 1

        records.append({
            "open_time": current_time,
            "open": round(open_price, 4),
            "high": round(high_price, 4),
            "low": round(low_price, 4),
            "close": round(close_price, 4),
            "volume": round(volume, 4),
            "close_time": close_time,
            "quote_asset_volume": round(quote_asset_volume, 4),
            "number_of_trades": number_of_trades,
            "taker_buy_base_volume": round(taker_buy_base, 4),
            "taker_buy_quote_volume": round(taker_buy_quote, 4),
            "ignore": 0,
        })

        current_price = close_price
        current_time += step_ms

    return pd.DataFrame(records, columns=BINANCE_COLUMNS)


def verify_dataset(df: pd.DataFrame, name: str = "Dataset") -> bool:
    """Verify dataset conforms strictly to Binance conventions and has zero anomalies in formatting."""
    print(f"[*] Validating {name} ({len(df)} candles)...")
    
    # 1. Column presence
    missing_cols = set(BINANCE_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in {name}: {missing_cols}")

    # 2. Monotonic increasing timestamps
    time_diffs = df["open_time"].diff().dropna()
    if not (time_diffs == 60_000).all():
        bad_steps = df[df["open_time"].diff() != 60_000]
        raise ValueError(f"Non-standard step size in {name} open_time: {len(bad_steps)} irregular intervals")

    # 3. Candle consistency: High >= Open, Close, Low and Low <= Open, Close, High
    invalid_high = df[(df["high"] < df["open"]) | (df["high"] < df["close"]) | (df["high"] < df["low"])]
    if not invalid_high.empty:
        raise ValueError(f"Found {len(invalid_high)} candles where High is invalid in {name}")

    invalid_low = df[(df["low"] > df["open"]) | (df["low"] > df["close"])]
    if not invalid_low.empty:
        raise ValueError(f"Found {len(invalid_low)} candles where Low is invalid in {name}")

    # 4. Volume validity
    if (df["volume"] < 0).any():
        raise ValueError(f"Found negative volume in {name}")
    if (df["taker_buy_base_volume"] > df["volume"] * 1.0001).any():
        raise ValueError(f"Taker buy volume exceeds total volume in {name}")

    # 5. Null checks
    if df.isna().any().any():
        raise ValueError(f"NaN values detected in {name}")

    print(f"[+] {name} PASSED all integrity checks! (Time range: {df['open_time'].min()} -> {df['open_time'].max()})")
    return True


def seed_data(target_dir: Path | str, overwrite: bool = False) -> None:
    """Generate both sample datasets and persist them to target_dir/data/raw."""
    raw_dir = Path(target_dir) / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    btc_path = raw_dir / "sample_btcusdt_1m.csv"
    pump_path = raw_dir / "sample_pump_candidate_1m.csv"

    # Base start timestamp: 2026-10-20 00:00:00 UTC = 1792454400000 ms
    start_ms = 1792454400000

    # 1. Standard BTC dataset (1,440 candles = 24 hours of normal market behavior)
    if not btc_path.exists() or overwrite:
        print("[*] Generating sample_btcusdt_1m.csv...")
        btc_df = generate_candle_series(
            start_time_ms=start_ms,
            num_candles=1440,
            initial_price=68500.0,
            drift=0.00002,
            volatility=0.0012,
            base_volume=85.0,
            seed=101,
        )
        verify_dataset(btc_df, "BTCUSDT 1m")
        btc_df.to_csv(btc_path, index=False)
        print(f"[+] Saved BTCUSDT to {btc_path}")
    else:
        print(f"[-] {btc_path} already exists. Skipping.")

    # 2. Volatile Pump Candidate (1,440 candles with pump at minute 600-625 and dump at 625-675)
    if not pump_path.exists() or overwrite:
        print("[*] Generating sample_pump_candidate_1m.csv with injected event...")
        pump_df = generate_candle_series(
            start_time_ms=start_ms,
            num_candles=1440,
            initial_price=0.2500,
            drift=0.00001,
            volatility=0.0025,
            base_volume=15000.0,
            seed=202,
            pump_window=(600, 625),
            pump_multiplier=1.45,
            volume_multiplier=18.0,
        )
        verify_dataset(pump_df, "Pump Candidate 1m")
        pump_df.to_csv(pump_path, index=False)
        print(f"[+] Saved Pump Candidate to {pump_path}")
    else:
        print(f"[-] {pump_path} already exists. Skipping.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed sample historical data for CryptoGuard")
    parser.add_argument("--target-dir", type=str, default=".", help="Project root directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing sample files")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing sample datasets")
    args = parser.parse_args()

    project_root = Path(args.target_dir).resolve()
    raw_dir = project_root / "data" / "raw"

    if args.verify_only:
        btc_file = raw_dir / "sample_btcusdt_1m.csv"
        pump_file = raw_dir / "sample_pump_candidate_1m.csv"
        if not btc_file.exists() or not pump_file.exists():
            raise FileNotFoundError(f"Sample files missing in {raw_dir}. Run without --verify-only first.")
        verify_dataset(pd.read_csv(btc_file), "BTCUSDT 1m")
        verify_dataset(pd.read_csv(pump_file), "Pump Candidate 1m")
        print("\nAll datasets verified successfully!")
    else:
        seed_data(project_root, overwrite=args.overwrite)
