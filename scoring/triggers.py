"""
Human-readable trigger reason and explanation generator for CryptoGuard.
Translates raw feature spikes, order flow imbalances, and model activations
into clear, actionable surveillance explanations.
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple


def generate_trigger_reasons(
    features: Dict[str, float],
    model_scores: Dict[str, float],
    model_thresholds: Dict[str, float],
) -> List[str]:
    """Generate human-readable trigger reasons explaining why an observation was flagged."""
    triggers: List[str] = []

    # 1. Volume Spikes
    v_spike = features.get("volume_spike_ratio_5m", 1.0)
    if v_spike >= 4.0:
        triggers.append(f"Volume surged {v_spike:.1f}x above recent 20-minute rolling median")
    elif v_spike >= 2.5:
        triggers.append(f"Elevated volume activity ({v_spike:.1f}x baseline)")

    # 2. Price Runup & Momentum
    ret_1m = features.get("return_1m", 0.0)
    ret_5m = features.get("return_5m", 0.0)
    if ret_1m >= 0.03:
        triggers.append(f"Sharp 1-minute price acceleration (+{ret_1m * 100.0:.2f}%)")
    elif ret_5m >= 0.05:
        triggers.append(f"Rapid 5-minute upward runup (+{ret_5m * 100.0:.2f}%)")

    # 3. Order Flow Aggressiveness (Taker Buying)
    taker_ratio = features.get("taker_buy_ratio_5m", 0.5)
    if taker_ratio >= 0.75:
        triggers.append(f"Heavy aggressive taker market buying ({taker_ratio * 100.0:.1f}% taker buy ratio)")
    elif taker_ratio <= 0.25 and (ret_1m < -0.02 or ret_5m < -0.04):
        triggers.append(f"Panic distribution / sell dump ({100.0 - taker_ratio * 100.0:.1f}% market selling)")

    # 4. Volatility & Statistical Outliers
    price_z = features.get("z_score_price_15m", 0.0)
    if abs(price_z) >= 3.0:
        triggers.append(f"Extreme price deviation ({price_z:+.2f} standard deviations from rolling mean)")

    # 5. Technical Overbought / Bollinger Band Outliers
    pband = features.get("bollinger_pband_20m", 0.5)
    rsi = features.get("rsi_14m", 50.0)
    if pband >= 1.05:
        triggers.append(f"Breakout above upper Bollinger Band (%B = {pband:.2f}, RSI = {rsi:.0f})")

    # 6. Model-Specific High Activations
    xgb_score = model_scores.get("xgboost", 0.0)
    xgb_thresh = model_thresholds.get("xgboost", 0.85)
    if xgb_score >= xgb_thresh:
        triggers.append(f"Supervised classifier flagged high manipulation confidence ({xgb_score * 100.0:.1f}%)")

    lstm_score = model_scores.get("lstm_autoencoder", 0.0)
    lstm_thresh = model_thresholds.get("lstm_autoencoder", 0.80)
    if lstm_score >= lstm_thresh:
        triggers.append(f"Temporal sequence anomaly detected (LSTM reconstruction error activation: {lstm_score * 100.0:.1f}%)")

    iforest_score = model_scores.get("isolation_forest", 0.0)
    if iforest_score >= 0.85:
        triggers.append("Multi-dimensional tree isolation detected structural market dislocation")

    if not triggers:
        triggers.append("Elevated risk index across correlated multi-model consensus")

    return triggers
