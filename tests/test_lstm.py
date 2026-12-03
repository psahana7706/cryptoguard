"""
Unit tests for PyTorch LSTM Autoencoder architecture, sliding sequence creation,
reconstruction error scoring, and streaming sequence inference.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from models.lstm_autoencoder import (
    LSTMAutoencoderDetector,
    LSTMAutoencoderNet,
    create_sliding_sequences,
)


def test_sliding_sequence_creation():
    """Verify sliding sequence tensor dimension and temporal alignment."""
    N, D, L = 100, 16, 30
    X = np.arange(N * D, dtype=np.float32).reshape(N, D)
    seqs = create_sliding_sequences(X, sequence_length=L)

    expected_samples = N - L + 1
    assert seqs.shape == (expected_samples, L, D)

    # First sequence must match rows 0 to 29
    np.testing.assert_allclose(seqs[0], X[:L])
    # Last sequence must match rows N-L to N-1
    np.testing.assert_allclose(seqs[-1], X[N - L : N])


def test_lstm_network_architecture_forward():
    """Verify LSTM Autoencoder encoder-decoder forward pass preserves tensor dimensions."""
    B, L, D = 4, 30, 16
    net = LSTMAutoencoderNet(input_dim=D, hidden_dims=[32, 16], latent_dim=8, sequence_length=L)
    x = torch.randn(B, L, D)
    out = net(x)

    assert out.shape == (B, L, D)


def test_lstm_reconstruction_error_sensitivity(tmp_path):
    """Verify that an anomalous sequence yields significantly higher reconstruction error than a normal sequence."""
    np.random.seed(42)
    torch.manual_seed(42)

    # Clean normal stationary data
    X_train = np.random.normal(0, 1, size=(200, 16)).astype(np.float32)

    detector = LSTMAutoencoderDetector(
        input_dim=16,
        sequence_length=20,
        hidden_dims=[32, 16],
        latent_dim=8,
        epochs=10,
        batch_size=32,
        device="cpu",
    )
    detector.fit(X_train)

    assert detector.is_fitted is True

    # Normal test sequence
    seq_normal = np.random.normal(0, 1, size=(20, 16)).astype(np.float32)
    # Extreme anomaly sequence (10-sigma volume and price deviation)
    seq_anomaly = seq_normal.copy()
    seq_anomaly[-5:, :] += 12.0

    score_normal = detector.predict_score_sequence(seq_normal)
    score_anomaly = detector.predict_score_sequence(seq_anomaly)

    assert 0.0 <= score_normal <= 1.0
    assert 0.0 <= score_anomaly <= 1.0
    assert score_anomaly > score_normal, f"Anomaly score ({score_anomaly}) should exceed normal score ({score_normal})"

    # Test serialization
    pt_path = tmp_path / "test_lstm.pt"
    detector.save(pt_path)
    loaded = LSTMAutoencoderDetector.load(pt_path, device="cpu")

    assert loaded.is_fitted is True
    loaded_score = loaded.predict_score_sequence(seq_anomaly)
    assert pytest.approx(score_anomaly, rel=1e-4) == loaded_score
