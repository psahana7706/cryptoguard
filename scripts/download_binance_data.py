"""
CLI utility to download and preprocess authentic historical market data
from the official Binance Public Data archive (https://data.binance.vision/).
=============================================================================
Usage:
    python scripts/download_binance_data.py --symbols BTCUSDT,ETHUSDT --start-date 2025-01-01 --end-date 2025-01-02
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cryptoguard.logger import get_logger, setup_logging
from ingestion.binance_public_data import BinancePublicDataDownloader

logger = get_logger("scripts.download_binance_data")


def main():
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Download and preprocess historical SPOT OHLCV data from Binance Public Data archive"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="BTCUSDT,ETHUSDT",
        help="Comma-separated list of symbols (default: BTCUSDT,ETHUSDT)",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2025-01-01",
        help="Start date in YYYY-MM-DD format (default: 2025-01-01)",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default="2025-01-02",
        help="End date in YYYY-MM-DD format (default: 2025-01-02)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="1m",
        help="Kline interval (default: 1m)",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw/binance_public",
        help="Target directory for downloaded raw zip archives",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Target directory for cleaned merged CSV files",
    )

    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    raw_path = PROJECT_ROOT / args.raw_dir
    processed_path = PROJECT_ROOT / args.processed_dir

    downloader = BinancePublicDataDownloader(
        raw_dir=raw_path,
        processed_dir=processed_path,
    )

    logger.info("=================================================================")
    logger.info(" Binance Public Data Ingestion & Preprocessing Suite")
    logger.info("=================================================================")
    logger.info("Source Archive: https://data.binance.vision/data/spot")
    logger.info("Symbols:        %s", ", ".join(symbols))
    logger.info("Date Range:     %s to %s", args.start_date, args.end_date)
    logger.info("Interval:       %s", args.interval)
    logger.info("Raw Storage:    %s", raw_path)
    logger.info("Processed Out:  %s", processed_path)
    logger.info("-----------------------------------------------------------------")

    summaries = []
    for sym in symbols:
        try:
            df, summary = downloader.download_and_process_range(
                symbol=sym,
                start_date=args.start_date,
                end_date=args.end_date,
                interval=args.interval,
            )
            summaries.append(summary)
            logger.info(
                "[SUCCESS] %s: Processed %d candles (gaps=%d, dropped_dups=%d) -> %s",
                sym,
                summary["total_candles"],
                summary["gaps_count"],
                summary["duplicates_dropped"],
                summary["processed_file"],
            )
        except Exception as e:
            logger.error("[FAILED] Could not process %s: %s", sym, e, exc_info=True)

    if summaries:
        manifest_path = downloader.update_metadata_manifest(summaries)
        logger.info("=================================================================")
        logger.info("All downloads completed. Manifest written to %s", manifest_path)
        logger.info("=================================================================")
    else:
        logger.warning("No datasets were processed successfully.")
        sys.exit(1)


if __name__ == "__main__":
    main()
