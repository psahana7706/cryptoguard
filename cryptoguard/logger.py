"""
Structured logging module for CryptoGuard.
Provides consistent formatting, log levels, and optional JSON formatting.
"""

import logging
import logging.config
import os
from pathlib import Path
from typing import Optional
import yaml


def setup_logging(
    config_path: Optional[str] = None,
    default_level: int = logging.INFO
) -> None:
    """Initialize logging configuration from YAML or fallback to basicConfig."""
    if config_path is None:
        # Default relative to root
        project_root = Path(__file__).resolve().parent.parent
        config_path = str(project_root / "configs" / "logging_config.yaml")

    path = Path(config_path)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                config_dict = yaml.safe_load(f)
            
            # Ensure log directory or file can be written to
            handlers = config_dict.get("handlers", {})
            if "file" in handlers:
                log_file = handlers["file"].get("filename", "cryptoguard.log")
                log_path = Path(log_file)
                if not log_path.is_absolute():
                    log_path = path.parent.parent / log_file
                    handlers["file"]["filename"] = str(log_path)
            
            logging.config.dictConfig(config_dict)
            return
        except Exception as e:
            print(f"[CryptoGuard Logger Warning] Failed to load {config_path}: {e}. Using fallback.")

    # Fallback configuration
    logging.basicConfig(
        level=default_level,
        format="%(asctime)s [%(levelname)s] [%(name)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured under the cryptoguard hierarchy."""
    if not name.startswith("cryptoguard"):
        name = f"cryptoguard.{name}"
    return logging.getLogger(name)
