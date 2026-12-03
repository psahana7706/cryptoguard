"""
Binance Public Data Archive Ingestion & Preprocessing Engine.
============================================================
Official Source: https://github.com/binance/binance-public-data
Archive URL: https://data.binance.vision/

Downloads authentic historical SPOT OHLCV klines from Binance Public Data archives,
verifies checksums, parses 12-column kline CSVs, normalizes timestamps
(converting microsecond timestamps from 2025+ to UTC milliseconds),
deduplicates timestamps, detects missing intervals, and outputs cleaned
merged datasets to data/processed/ with a complete provenance metadata manifest.
"""

from __future__ import annotations
import datetime
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import urllib.request
import zipfile
import numpy as np
import pandas as pd

from cryptoguard.config import get_project_root
from cryptoguard.logger import get_logger
from ingestion.normalizer import NormalizedKline, normalize_timestamp_ms

logger = get_logger("ingestion.binance_public_data")

BINANCE_PUBLIC_BASE_URL = "https://data.binance.vision/data/spot"

BINANCE_KLINE_COLUMNS = [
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


class BinancePublicDataDownloader:
    """Downloader and preprocessor for Binance Public Data archive."""

    def __init__(
        self,
        base_url: str = BINANCE_PUBLIC_BASE_URL,
        raw_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
        user_agent: str = "CryptoGuard-Surveillance/1.0",
    ):
        root = get_project_root()
        self.base_url = base_url.rstrip("/")
        self.raw_dir = raw_dir or (root / "data" / "raw" / "binance_public")
        self.processed_dir = processed_dir or (root / "data" / "processed")
        self.user_agent = user_agent

        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def build_daily_url(self, symbol: str, interval: str, date_str: str) -> str:
        """
        Build URL for a daily kline zip archive.
        Example: https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2025-01-01.zip
        """
        sym = symbol.upper()
        return f"{self.base_url}/daily/klines/{sym}/{interval}/{sym}-{interval}-{date_str}.zip"

    def build_monthly_url(self, symbol: str, interval: str, year_month: str) -> str:
        """
        Build URL for a monthly kline zip archive.
        Example: https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2024-01.zip
        """
        sym = symbol.upper()
        return f"{self.base_url}/monthly/klines/{sym}/{interval}/{sym}-{interval}-{year_month}.zip"

    def fetch_url_bytes(self, url: str) -> Tuple[Optional[bytes], Optional[str]]:
        """Download binary content from URL with custom User-Agent and error capture."""
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                if resp.status == 200:
                    return resp.read(), None
                return None, f"HTTP {resp.status}"
        except urllib.error.HTTPError as e:
            return None, f"HTTP {e.code}: {e.reason}"
        except Exception as e:
            return None, str(e)

    def download_daily_archive(
        self,
        symbol: str,
        interval: str,
        date_str: str,
        verify_checksum: bool = True,
    ) -> Tuple[Optional[Path], Dict[str, Any]]:
        """
        Download a single day's zip archive and save under raw_dir.
        Optionally verifies .CHECKSUM if available.
        """
        sym = symbol.upper()
        sym_dir = self.raw_dir / sym / interval
        sym_dir.mkdir(parents=True, exist_ok=True)

        zip_filename = f"{sym}-{interval}-{date_str}.zip"
        zip_path = sym_dir / zip_filename
        zip_url = self.build_daily_url(sym, interval, date_str)

        info: Dict[str, Any] = {
            "symbol": sym,
            "interval": interval,
            "date": date_str,
            "url": zip_url,
            "downloaded": False,
            "checksum_verified": None,
            "error": None,
        }

        # 1. Download zip bytes
        zip_bytes, err = self.fetch_url_bytes(zip_url)
        if not zip_bytes:
            info["error"] = err
            logger.warning("Failed to download %s: %s", zip_url, err)
            return None, info

        # 2. Checksum verification
        if verify_checksum:
            checksum_url = f"{zip_url}.CHECKSUM"
            checksum_bytes, c_err = self.fetch_url_bytes(checksum_url)
            if checksum_bytes:
                expected_sha256 = checksum_bytes.decode("utf-8").strip().split()[0]
                actual_sha256 = hashlib.sha256(zip_bytes).hexdigest()
                if expected_sha256.lower() == actual_sha256.lower():
                    info["checksum_verified"] = True
                else:
                    info["checksum_verified"] = False
                    logger.warning("Checksum mismatch for %s: expected %s, got %s", zip_filename, expected_sha256, actual_sha256)
            else:
                info["checksum_verified"] = None  # No checksum file provided

        # Save to disk
        zip_path.write_bytes(zip_bytes)
        info["downloaded"] = True
        info["local_path"] = str(zip_path)
        logger.info("Saved archive %s (%d bytes)", zip_path.name, len(zip_bytes))
        return zip_path, info

    @staticmethod
    def parse_kline_csv_bytes(csv_bytes: bytes, symbol: str) -> pd.DataFrame:
        """
        Parse raw Binance SPOT kline CSV bytes into a cleaned DataFrame.
        Handles:
        - 12 standard columns
        - Header or headerless CSVs
        - Microseconds vs milliseconds normalization
        - Type coercion and invalid row dropping
        """
        # Read text
        text = csv_bytes.decode("utf-8", errors="replace")
        lines = text.strip().splitlines()
        if not lines:
            return pd.DataFrame(columns=BINANCE_KLINE_COLUMNS)

        # Check if first line is a header
        first_line = lines[0]
        has_header = "open_time" in first_line.lower() or "open" in first_line.lower()

        data_io = io.StringIO(text)
        if has_header:
            df = pd.read_csv(data_io)
            # Map column names if different
            if len(df.columns) >= 12:
                df.columns = BINANCE_KLINE_COLUMNS[:len(df.columns)]
        else:
            df = pd.read_csv(data_io, header=None)
            if len(df.columns) >= 12:
                df = df.iloc[:, :12]
                df.columns = BINANCE_KLINE_COLUMNS

        # Ensure all required columns exist
        for col in BINANCE_KLINE_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0

        # Normalize timestamps (handle microseconds vs milliseconds)
        df["open_time"] = df["open_time"].apply(normalize_timestamp_ms)
        df["close_time"] = df["close_time"].apply(normalize_timestamp_ms)

        # Numeric conversions
        numeric_cols = [
            "open", "high", "low", "close", "volume",
            "quote_asset_volume", "number_of_trades",
            "taker_buy_base_volume", "taker_buy_quote_volume"
        ]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["number_of_trades"] = df["number_of_trades"].fillna(0).astype(int)
        df["symbol"] = symbol.upper()

        # Drop invalid rows (NaN prices, zero/negative lows, high < low)
        valid_mask = (
            df["open_time"].notna() &
            df["open"].notna() &
            df["high"].notna() &
            df["low"].notna() &
            df["close"].notna() &
            df["volume"].notna() &
            (df["high"] >= df["low"]) &
            (df["high"] >= df["open"]) &
            (df["high"] >= df["close"]) &
            (df["low"] <= df["open"]) &
            (df["low"] <= df["close"]) &
            (df["low"] > 0) &
            (df["volume"] >= 0)
        )
        df = df[valid_mask].copy()

        # Deduplicate on open_time keeping first
        df = df.drop_duplicates(subset=["open_time"], keep="first")
        df = df.sort_values("open_time").reset_index(drop=True)
        return df

    def extract_and_parse_zip(self, zip_path: Path, symbol: str) -> pd.DataFrame:
        """Extract and parse CSV from a saved zip file."""
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV file found inside {zip_path}")
            csv_bytes = zf.read(csv_names[0])
            return self.parse_kline_csv_bytes(csv_bytes, symbol)

    def download_and_process_range(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str = "1m",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Download and merge daily archives for [start_date, end_date] inclusive.
        Dates formatted as 'YYYY-MM-DD'.
        """
        sym = symbol.upper()
        start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
        end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()

        if start_dt > end_dt:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        current_dt = start_dt
        daily_dfs: List[pd.DataFrame] = []
        download_logs: List[Dict[str, Any]] = []

        logger.info("Beginning Binance Public Data download for %s (%s to %s)...", sym, start_date, end_date)

        while current_dt <= end_dt:
            date_str = current_dt.strftime("%Y-%m-%d")
            zip_path, log_info = self.download_daily_archive(sym, interval, date_str)
            download_logs.append(log_info)

            if zip_path and zip_path.exists():
                try:
                    day_df = self.extract_and_parse_zip(zip_path, sym)
                    daily_dfs.append(day_df)
                    logger.info("Parsed %d candles for %s on %s", len(day_df), sym, date_str)
                except Exception as e:
                    logger.error("Failed to parse archive %s: %s", zip_path.name, e)

            current_dt += datetime.timedelta(days=1)

        if not daily_dfs:
            raise RuntimeError(f"No valid data downloaded for {sym} between {start_date} and {end_date}.")

        merged_df = pd.concat(daily_dfs, ignore_index=True)

        # Drop inter-day duplicates
        initial_count = len(merged_df)
        merged_df = merged_df.drop_duplicates(subset=["open_time"], keep="first")
        merged_df = merged_df.sort_values("open_time").reset_index(drop=True)
        duplicates_dropped = initial_count - len(merged_df)

        # Detect gaps in 1m intervals (expected diff = 60,000 ms)
        time_diffs = merged_df["open_time"].diff().dropna()
        gaps_detected = int((time_diffs > 60_000).sum())
        missing_candles_estimated = int(((time_diffs[time_diffs > 60_000] - 60_000) / 60_000).sum())

        # Save processed CSV
        processed_csv_path = self.processed_dir / f"{sym.lower()}_{interval}.csv"
        merged_df.to_csv(processed_csv_path, index=False)
        logger.info("Wrote %d cleaned candles to %s", len(merged_df), processed_csv_path)

        # Calculate file hash
        file_sha256 = hashlib.sha256(processed_csv_path.read_bytes()).hexdigest()

        summary: Dict[str, Any] = {
            "symbol": sym,
            "interval": interval,
            "start_date": start_date,
            "end_date": end_date,
            "total_candles": len(merged_df),
            "start_timestamp_ms": int(merged_df["open_time"].iloc[0]),
            "end_timestamp_ms": int(merged_df["open_time"].iloc[-1]),
            "duplicates_dropped": duplicates_dropped,
            "gaps_count": gaps_detected,
            "missing_candles_estimated": missing_candles_estimated,
            "processed_file": str(processed_csv_path),
            "file_sha256": file_sha256,
            "download_logs": download_logs,
        }
        return merged_df, summary

    def update_metadata_manifest(self, summaries: List[Dict[str, Any]]) -> Path:
        """Write or update dataset_metadata.json in data/processed/."""
        manifest_path = self.processed_dir / "dataset_metadata.json"
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

        manifest: Dict[str, Any] = {
            "source": "https://data.binance.vision/",
            "source_repository": "https://github.com/binance/binance-public-data",
            "last_updated_utc": now_utc,
            "dataset_provenance": "ACTUAL_MARKET_OBSERVATIONS",
            "label_provenance_note": (
                "Raw market observations contain no ground-truth pump-and-dump annotations. "
                "Any weak labels or anomaly flags are statistical derivations or hypotheses, "
                "not definitive proof of manipulation."
            ),
            "datasets": {},
        }

        if manifest_path.exists():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                if "datasets" in existing and isinstance(existing["datasets"], dict):
                    manifest["datasets"] = existing["datasets"]
            except Exception:
                pass

        for s in summaries:
            sym = s["symbol"]
            manifest["datasets"][sym] = {
                "symbol": sym,
                "interval": s["interval"],
                "start_date": s["start_date"],
                "end_date": s["end_date"],
                "total_candles": s["total_candles"],
                "start_timestamp_ms": s["start_timestamp_ms"],
                "end_timestamp_ms": s["end_timestamp_ms"],
                "duplicates_dropped": s["duplicates_dropped"],
                "missing_intervals_count": s["gaps_count"],
                "missing_candles_estimated": s["missing_candles_estimated"],
                "file_path": s["processed_file"],
                "sha256": s["file_sha256"],
                "archive_download_count": len([d for d in s.get("download_logs", []) if d.get("downloaded")]),
            }

        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        logger.info("Updated dataset metadata manifest at %s", manifest_path)
        return manifest_path
