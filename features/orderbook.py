"""
Order book microstructural feature extraction.
Computes bid-ask spreads, depth imbalance, and micro-price when L2 order book data is available.
Includes graceful fallback for historical candle replay mode.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

EPSILON = 1e-8


def compute_orderbook_metrics_from_snapshot(
    bids: List[List[float]],
    asks: List[List[float]],
    depth_levels: int = 5
) -> Dict[str, float]:
    """
    Compute microstructural metrics from an L2 order-book snapshot.
    bids / asks: list of [price, quantity] pairs sorted from best to worst.
    """
    if not bids or not asks:
        return {
            "bid_ask_spread_bps": 0.0,
            "orderbook_imbalance": 0.0,
            "microprice_spread": 0.0,
            "bid_depth_top": 0.0,
            "ask_depth_top": 0.0,
        }

    best_bid, best_bid_qty = float(bids[0][0]), float(bids[0][1])
    best_ask, best_ask_qty = float(asks[0][0]), float(asks[0][1])

    mid_price = (best_bid + best_ask) / 2.0
    spread = max(0.0, best_ask - best_bid)
    spread_bps = (spread / (mid_price + EPSILON)) * 10_000.0  # Basis points

    # Cumulative depth across top N levels
    top_bids = bids[:depth_levels]
    top_asks = asks[:depth_levels]
    total_bid_qty = sum(float(b[1]) for b in top_bids)
    total_ask_qty = sum(float(a[1]) for a in top_asks)

    imbalance = (total_bid_qty - total_ask_qty) / (total_bid_qty + total_ask_qty + EPSILON)

    # Micro-price (weighting price by opposite side quantity)
    micro_price = (best_bid * best_ask_qty + best_ask * best_bid_qty) / (best_bid_qty + best_ask_qty + EPSILON)
    microprice_deviation = (micro_price - mid_price) / (mid_price + EPSILON)

    return {
        "bid_ask_spread_bps": round(spread_bps, 2),
        "orderbook_imbalance": round(float(np.clip(imbalance, -1.0, 1.0)), 4),
        "microprice_spread": round(microprice_deviation, 6),
        "bid_depth_top": round(total_bid_qty, 2),
        "ask_depth_top": round(total_ask_qty, 2),
    }


def default_orderbook_features() -> Dict[str, float]:
    """Fallback values when live orderbook stream is not attached."""
    return {
        "bid_ask_spread_bps": 5.0,  # Realistic nominal spread ~5 bps
        "orderbook_imbalance": 0.0,
        "microprice_spread": 0.0,
        "bid_depth_top": 0.0,
        "ask_depth_top": 0.0,
    }
