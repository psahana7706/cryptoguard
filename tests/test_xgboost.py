"""
Unit tests for XGBoost supervised detector and SHAP TreeExplainer integration.
"""

from pathlib import Path
import numpy as np
import pytest

from models.xgboost_detector import XGBoostDetector


@pytest.fixture
def imbalanced_training_data():
    """Create synthetic imbalanced dataset (95% normal, 5% pump events)."""
    np.random.seed(42)
    N_normal = 300
    N_pos = 15
    D = 16

    X_norm = np.random.normal(0, 1, size=(N_normal, D))
    y_norm = np.zeros(N_normal, dtype=int)

    # Injected pump samples with elevated volume (idx 10) and returns (idx 0)
    X_pos = np.random.normal(0, 1, size=(N_pos, D))
    X_pos[:, 0] += 5.0   # High return_1m
    X_pos[:, 10] += 8.0  # High volume_spike_ratio_5m
    y_pos = np.ones(N_pos, dtype=int)

    X = np.vstack([X_norm, X_pos]).astype(np.float32)
    y = np.concatenate([y_norm, y_pos])
    return X, y


def test_xgboost_lifecycle_and_probabilities(imbalanced_training_data, tmp_path):
    """Verify XGBoost training, probability scoring in [0, 1], and artifact roundtripping."""
    X, y = imbalanced_training_data
    feature_names = [f"feat_{i}" for i in range(16)]

    detector = XGBoostDetector(
        max_depth=3,
        n_estimators=30,
        scale_pos_weight=10.0,
        random_state=42,
    )
    detector.fit(X, y, feature_names=feature_names)

    assert detector.is_fitted is True

    # Check predictions on normal vs extreme point
    x_normal = np.zeros((1, 16), dtype=np.float32)
    x_pump = np.zeros((1, 16), dtype=np.float32)
    x_pump[0, 0] = 5.0
    x_pump[0, 10] = 8.0

    prob_normal = detector.predict_score(x_normal)[0]
    prob_pump = detector.predict_score(x_pump)[0]

    assert 0.0 <= prob_normal <= 1.0
    assert 0.0 <= prob_pump <= 1.0
    assert prob_pump > prob_normal

    # Test serialization
    model_path = tmp_path / "xgboost_test.joblib"
    detector.save(model_path)

    loaded = XGBoostDetector.load(model_path)
    assert loaded.is_fitted is True
    assert pytest.approx(prob_pump, rel=1e-5) == loaded.predict_score(x_pump)[0]


def test_shap_tree_explainer_integration(imbalanced_training_data):
    """Verify real SHAP TreeExplainer produces non-zero feature attributions."""
    X, y = imbalanced_training_data
    feature_names = [
        "return_1m", "return_5m", "return_15m", "log_return_1m",
        "volatility_15m", "volatility_60m", "z_score_price_15m", "bollinger_pband_20m",
        "rsi_14m", "macd_histogram", "volume_spike_ratio_5m", "volume_zscore_15m",
        "trade_count_zscore_15m", "taker_buy_ratio_5m", "high_distance_60m", "minutes_since_last_anomaly"
    ]

    detector = XGBoostDetector(max_depth=3, n_estimators=30, scale_pos_weight=10.0)
    detector.fit(X, y, feature_names=feature_names)

    assert detector.explainer is not None

    # Anomaly vector with huge volume spike
    x_anom = np.zeros(16, dtype=np.float32)
    x_anom[10] = 12.0  # volume_spike_ratio_5m

    shap_exps = detector.explain_instance(x_anom, top_k=3)
    assert len(shap_exps) == 3
    top_feature_names = [f[0] for f in shap_exps]
    assert "volume_spike_ratio_5m" in top_feature_names or "return_1m" in top_feature_names
    assert shap_exps[0][1] != 0.0
