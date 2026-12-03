"""
Unified historical data loader for CryptoGuard.
Loads and validates historical CSV datasets into memory or streaming generators.
"""

from __future__ import annotations
from pathlib import Path
from typing import Generator, List, Optional, Union
import pandas as pd

from cryptoguard.config import get_project_root
from cryptoguard.logger import get_logger
from ingestion.normalizer import NormalizedKline, normalize_timestamp_ms

logger = get_logger("ingestion.loader")

REQUIRED_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
]

BINANCE_12_COLUMNS = [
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


def load_historical_dataframe(
    file_path: Union[str, Path],
    symbol: Optional[str] = None,
    sort_chronological: bool = True,
) -> pd.DataFrame:
    """
    Load an OHLCV CSV file into a pandas DataFrame, validating columns,
    normalizing timestamps (including Binance 2025+ microseconds to UTC ms),
    deduplicating, and ensuring temporal monotonicity.
    """
    path = Path(file_path)
    if not path.is_file():
        # Try relative to project root
        root_path = get_project_root() / path
        if root_path.is_file():
            path = root_path
        else:
            # Check data/processed or data/raw
            proc_path = get_project_root() / "data" / "processed" / path.name
            raw_path = get_project_root() / "data" / "raw" / path.name
            if proc_path.is_file():
                path = proc_path
            elif raw_path.is_file():
                path = raw_path
            else:
                raise FileNotFoundError(f"Dataset not found at {file_path}")

    # Inspect first line to detect header
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()

    has_header = any(c in first_line.lower() for c in ["open_time", "open", "close", "timestamp", "date"])

    if has_header:
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path, header=None)
        if len(df.columns) >= 12:
            df = df.iloc[:, :12]
            df.columns = BINANCE_12_COLUMNS
        elif len(df.columns) >= 7:
            df.columns = REQUIRED_COLUMNS[:len(df.columns)]

    # Check minimum columns
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV file {path.name} missing required columns: {missing}")

    # Determine symbol from parameter, column, or filename
    if "symbol" in df.columns and pd.notna(df["symbol"].iloc[0]):
        inferred_symbol = str(df["symbol"].iloc[0]).upper()
    elif symbol:
        inferred_symbol = symbol.upper()
    else:
        stem = path.stem.upper()
        if "BTC" in stem:
            inferred_symbol = "BTCUSDT"
        elif "ETH" in stem:
            inferred_symbol = "ETHUSDT"
        else:
            inferred_symbol = stem.replace("SAMPLE_", "").replace("_1M", "").replace(".CSV", "")

    df["symbol"] = inferred_symbol

    # Normalize timestamps (handle microseconds from Binance 2025+ and standard milliseconds)
    df["open_time"] = df["open_time"].apply(normalize_timestamp_ms)
    df["close_time"] = df["close_time"].apply(normalize_timestamp_ms)

    # Coerce numeric types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "taker_buy_base_volume" in df.columns:
        df["taker_buy_base_volume"] = pd.to_numeric(df["taker_buy_base_volume"], errors="coerce").fillna(0.0)
    else:
        df["taker_buy_base_volume"] = df["volume"] * 0.5

    if "number_of_trades" in df.columns:
        df["number_of_trades"] = pd.to_numeric(df["number_of_trades"], errors="coerce").fillna(0).astype(int)
    else:
        df["number_of_trades"] = (df["volume"] * 1.5).astype(int)

    # Drop NaNs in core price/time
    before_len = len(df)
    df = df.dropna(subset=["open_time", "open", "high", "low", "close", "volume"])
    if len(df) < before_len:
        logger.warning("Dropped %d rows containing NaN values from %s", before_len - len(df), path.name)

    # Deduplicate timestamps
    if df["open_time"].duplicated().any():
        dups = int(df["open_time"].duplicated().sum())
        logger.warning("Deduplicating %d repeated timestamps from %s", dups, path.name)
        df = df.drop_duplicates(subset=["open_time"], keep="first")

    if sort_chronological:
        df = df.sort_values("open_time").reset_index(drop=True)

    # Check monotonicity
    if not df["open_time"].is_monotonic_increasing:
        raise ValueError(f"Timestamps in {path.name} are not monotonically increasing after sorting.")

    logger.info("Loaded %d candles for %s from %s", len(df), inferred_symbol, path.name)
    return df



def dataframe_to_klines(df: pd.DataFrame) -> List[NormalizedKline]:
    """Convert validated DataFrame rows into a list of NormalizedKline objects."""
    klines: List[NormalizedKline] = []
    for _, row in df.iterrows():
        klines.append(
            NormalizedKline(
                symbol=str(row["symbol"]).upper(),
                open_time=int(row["open_time"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
                close_time=int(row["close_time"]),
                quote_asset_volume=float(row.get("quote_asset_volume", row["volume"] * row["close"])),
                number_of_trades=int(row.get("number_of_trades", 0)),
                taker_buy_base_volume=float(row.get("taker_buy_base_volume", row["volume"] * 0.5)),
                taker_buy_quote_volume=float(row.get("taker_buy_quote_volume", 0.0)),
                is_closed=True,
            )
        )
    return klines


def stream_klines_from_csv(
    file_path: Union[str, Path],
    symbol: Optional[str] = None
) -> Generator[NormalizedKline, None, None]:
    """Generator yielding NormalizedKline instances one-by-one from a CSV file."""
    df = load_historical_dataframe(file_path, symbol=symbol)
    for kline in dataframe_to_klines(df):
        yield kline


def load_csv_candles(
    file_path: Union[str, Path],
    symbol: Optional[str] = None
) -> List[NormalizedKline]:
    """Load all NormalizedKline candles directly from a CSV file."""
    df = load_historical_dataframe(file_path, symbol=symbol)
    return dataframe_to_klines(df)

