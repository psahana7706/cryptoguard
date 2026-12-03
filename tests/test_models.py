"""
Unit tests for CryptoGuard anomaly detectors (Isolation Forest & LOF) and evaluation metrics.
"""

from pathlib import Path
import numpy as np
import pytest

from evaluation.metrics import (
    compute_detection_lead_time,
    evaluate_anomaly_detector,
    find_optimal_threshold,
)
from models.isolation_forest import IsolationForestDetector
from models.lof import LocalOutlierFactorDetector
from models.registry import ModelRegistry


@pytest.fixture
def synthetic_training_matrix():
    """Generate normal baseline feature matrix and injected anomalous points."""
    np.random.seed(42)
    # 500 normal points from Gaussian N(0, 1)
    X_normal = np.random.normal(0, 1, size=(500, 16))
    return X_normal


def test_isolation_forest_lifecycle(synthetic_training_matrix, tmp_path):
    """Verify Isolation Forest fitting, scoring in [0, 1], explainability, and serialization."""
    detector = IsolationForestDetector(n_estimators=50, random_state=42)
    detector.fit(synthetic_training_matrix, feature_names=[f"feat_{i}" for i in range(16)])

    assert detector.is_fitted is True

    # Test scoring on normal vs extreme point
    X_test_normal = np.random.normal(0, 1, size=(10, 16))
    X_extreme = np.full((1, 16), 15.0)  # Extreme 15-sigma outlier

    normal_scores = detector.predict_score(X_test_normal)
    extreme_score = detector.predict_score(X_extreme)

    assert (normal_scores >= 0.0).all() and (normal_scores <= 1.0).all()
    assert (extreme_score >= 0.0).all() and (extreme_score <= 1.0).all()
    assert extreme_score[0] > np.mean(normal_scores)

    # Test explainability
    explanations = detector.explain_instance(X_extreme[0], top_k=3)
    assert len(explanations) == 3
    assert explanations[0][1] > 5.0  # High z-score

    # Test save and load
    save_path = tmp_path / "iforest_test.joblib"
    detector.save(save_path)
    loaded_detector = IsolationForestDetector.load(save_path)

    assert loaded_detector.is_fitted is True
    loaded_scores = loaded_detector.predict_score(X_test_normal)
    np.testing.assert_allclose(normal_scores, loaded_scores, rtol=1e-5)


def test_lof_novelty_streaming_mode(synthetic_training_matrix, tmp_path):
    """Verify Local Outlier Factor operates in streaming novelty mode."""
    detector = LocalOutlierFactorDetector(n_neighbors=20)
    detector.fit(synthetic_training_matrix, feature_names=[f"feat_{i}" for i in range(16)])

    assert detector.is_fitted is True
    assert detector.model.novelty is True

    # Test out-of-sample inference
    X_unseen = np.random.normal(0, 1, size=(5, 16))
    scores = detector.predict_score(X_unseen)
    assert len(scores) == 5
    assert (scores >= 0.0).all() and (scores <= 1.0).all()

    # Save and reload
    save_path = tmp_path / "lof_test.joblib"
    detector.save(save_path)
    loaded = LocalOutlierFactorDetector.load(save_path)
    np.testing.assert_allclose(scores, loaded.predict_score(X_unseen), rtol=1e-5)


def test_model_registry(tmp_path):
    """Verify registry caching and artifact discovery."""
    registry = ModelRegistry(artifacts_dir=tmp_path)
    detector = IsolationForestDetector(n_estimators=30, random_state=42)
    X = np.random.normal(0, 1, size=(100, 5))
    detector.fit(X)

    registry.save_model(detector)
    assert registry.has_model("isolation_forest") is True

    loaded = registry.load_model("isolation_forest")
    assert loaded.name == "isolation_forest"


def test_metrics_evaluation():
    """Verify PR-AUC and false positives per coin per day calculations."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 0])
    y_score = np.array([0.1, 0.2, 0.15, 0.3, 0.85, 0.9, 0.2, 0.4, 0.75, 0.1])

    metrics = evaluate_anomaly_detector(y_true, y_score, threshold=0.5, total_candles=1440)
    assert metrics["pr_auc"] > 0.80
    assert metrics["tp"] == 3
    assert metrics["fp"] == 0
    assert metrics["f1"] == 1.0
    assert metrics["false_positives_per_coin_day"] == 0.0


def test_detection_lead_time():
    """Verify lead time calculation relative to retrospective peak."""
    timestamps = np.array([
        1000, 61000, 121000, 181000, 241000, 301000  # 1m intervals up to 5 min
    ])
    # Peak at 301000 (minute 5). Alert triggered at 121000 (minute 2)
    y_pred = np.array([0, 0, 1, 1, 1, 1])
    peak_times = [301000]

    lead_results = compute_detection_lead_time(timestamps, y_pred, peak_times, max_lead_minutes=10)
    assert len(lead_results) == 1
    assert lead_results[0]["detected"] is True
    # Lead time = (301000 - 121000) / 60000 = 180000 / 60000 = 3.0 minutes
    assert pytest.approx(lead_results[0]["lead_time_minutes"]) == 3.0
