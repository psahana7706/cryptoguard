"""
Pytest configuration and shared fixtures for CryptoGuard test suites.
"""

import sys
from pathlib import Path

# Ensure cryptoguard and project root are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
