"""
PyTorch LSTM Autoencoder for temporal anomaly detection in CryptoGuard.
Learns the manifold of normal multi-feature market sequence dynamics.
Uses reconstruction error as an anomaly signal and provides fast streaming inference.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cryptoguard.logger import get_logger
from models.base import BaseAnomalyDetector

logger = get_logger("models.lstm_autoencoder")


class LSTMAutoencoderNet(nn.Module):
    """
    Encoder-Decoder LSTM architecture for sequence reconstruction.
    Encoder: (B, L, D) -> (B, latent_dim)
    Decoder: (B, latent_dim) -> (B, L, D)
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dims: List[int] = [64, 32],
        latent_dim: int = 16,
        sequence_length: int = 30,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.latent_dim = latent_dim

        # Encoder: 2-layer LSTM
        self.enc_lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dims[0],
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)
        self.enc_lstm2 = nn.LSTM(
            input_size=hidden_dims[0],
            hidden_size=hidden_dims[1],
            batch_first=True,
        )
        self.latent_linear = nn.Linear(hidden_dims[1], latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, hidden_dims[1])
        self.dec_lstm1 = nn.LSTM(
            input_size=hidden_dims[1],
            hidden_size=hidden_dims[0],
            batch_first=True,
        )
        self.dropout2 = nn.Dropout(dropout)
        self.output_linear = nn.Linear(hidden_dims[0], input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, L, D)
        B, L, D = x.shape

        # 1. Encode
        out1, _ = self.enc_lstm1(x)
        out1 = self.dropout1(out1)
        out2, (hn, _) = self.enc_lstm2(out1)
        
        # Latent representation from final encoder step
        latent = self.latent_linear(hn[-1])  # (B, latent_dim)

        # 2. Decode: Repeat latent across sequence length L
        dec_in = self.decoder_input(latent)  # (B, hidden_dims[1])
        dec_seq = dec_in.unsqueeze(1).repeat(1, L, 1)  # (B, L, hidden_dims[1])

        dec_out, _ = self.dec_lstm1(dec_seq)
        dec_out = self.dropout2(dec_out)
        reconstruction = self.output_linear(dec_out)  # (B, L, D)

        return reconstruction


def create_sliding_sequences(
    X: np.ndarray,
    sequence_length: int = 30
) -> np.ndarray:
    """
    Transform 2D array (N, D) into 3D sliding sequence tensor (N - L + 1, L, D).
    Index i in the output contains rows from [i, i + L - 1].
    """
    N, D = X.shape
    if N < sequence_length:
        raise ValueError(f"Feature matrix length ({N}) must be >= sequence_length ({sequence_length})")

    sequences = []
    for i in range(N - sequence_length + 1):
        sequences.append(X[i : i + sequence_length])
    return np.array(sequences, dtype=np.float32)


class LSTMAutoencoderDetector(BaseAnomalyDetector):
    """
    High-level LSTM Autoencoder detector conforming to BaseAnomalyDetector interface.
    Trains on normal sequences; scores incoming sequences based on reconstruction loss.
    """

    def __init__(
        self,
        input_dim: int = 16,
        sequence_length: int = 30,
        hidden_dims: List[int] = [64, 32],
        latent_dim: int = 16,
        dropout: float = 0.15,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 40,
        early_stopping_patience: int = 6,
        reconstruction_percentile: float = 97.5,
        device: str = "cpu",
        random_seed: int = 42,
        version: str = "1.0.0",
    ):
        super().__init__(name="lstm_autoencoder", version=version)
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.reconstruction_percentile = reconstruction_percentile
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.random_seed = random_seed

        # Set reproducible seeds
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        self.net = LSTMAutoencoderNet(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            latent_dim=self.latent_dim,
            sequence_length=self.sequence_length,
            dropout=self.dropout,
        ).to(self.device)

        self.reconstruction_threshold_: float = 0.10
        self.error_min_: float = 0.01
        self.error_max_: float = 0.50

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        X_val: Optional[np.ndarray] = None,
    ) -> LSTMAutoencoderDetector:
        """
        Train LSTM Autoencoder on 2D feature matrix X (creating sequences internally).
        Optionally evaluates validation loss for early stopping.
        """
        X_arr = np.asarray(X, dtype=np.float32)
        self.feature_names = feature_names or [f"f_{i}" for i in range(X_arr.shape[1])]
        self.baseline_mean_ = np.mean(X_arr, axis=0)
        self.baseline_std_ = np.std(X_arr, axis=0)

        seqs_train = create_sliding_sequences(X_arr, self.sequence_length)
        train_loader = DataLoader(
            TensorDataset(torch.tensor(seqs_train)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        val_loader = None
        if X_val is not None and len(X_val) >= self.sequence_length:
            seqs_val = create_sliding_sequences(np.asarray(X_val, dtype=np.float32), self.sequence_length)
            val_loader = DataLoader(
                TensorDataset(torch.tensor(seqs_val)),
                batch_size=self.batch_size,
                shuffle=False,
            )

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate, weight_decay=1e-5)

        logger.info(
            "Training LSTM Autoencoder on %d sequences (device=%s, epochs=%d)",
            len(seqs_train), self.device, self.epochs
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        self.net.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for (batch_x,) in train_loader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                recon = self.net(batch_x)
                loss = criterion(recon, batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_x)

            train_loss = total_loss / len(seqs_train)

            # Validation
            if val_loader:
                self.net.eval()
                val_loss_total = 0.0
                with torch.no_grad():
                    for (batch_v,) in val_loader:
                        batch_v = batch_v.to(self.device)
                        recon_v = self.net(batch_v)
                        v_loss = criterion(recon_v, batch_v)
                        val_loss_total += v_loss.item() * len(batch_v)
                val_loss = val_loss_total / len(seqs_val)
                self.net.train()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        logger.info("Early stopping triggered at epoch %d (best val loss: %.6f)", epoch, best_val_loss)
                        break

            if epoch % 5 == 0 or epoch == self.epochs:
                val_str = f", Val Loss: {val_loss:.6f}" if val_loader else ""
                logger.info("Epoch %d/%d - Train Loss: %.6f%s", epoch, self.epochs, train_loss, val_str)

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        # Calculate reconstruction error distribution on training data to set baseline threshold
        self.net.eval()
        train_errors = self._compute_reconstruction_errors_seq(seqs_train)
        log_train = np.log1p(train_errors)
        self.reconstruction_threshold_ = float(np.percentile(log_train, self.reconstruction_percentile))
        self.error_min_ = float(np.percentile(log_train, 5.0))
        self.error_max_ = float(np.percentile(log_train, 98.0))
        if np.isclose(self.error_min_, self.error_max_):
            self.error_max_ = self.error_min_ + 1.0

        self.is_fitted = True
        logger.info(
            "LSTM Autoencoder fitted. Log Threshold: %.4f (min: %.4f, max: %.4f)",
            self.reconstruction_threshold_, self.error_min_, self.error_max_
        )
        return self

    def _compute_reconstruction_errors_seq(self, sequences: np.ndarray) -> np.ndarray:
        """Compute MSE between input sequences and reconstructed sequences."""
        self.net.eval()
        dataset = TensorDataset(torch.tensor(sequences))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        errors = []

        with torch.no_grad():
            for (batch_x,) in loader:
                batch_x = torch.clamp(batch_x.to(self.device), -10.0, 10.0)
                recon = self.net(batch_x)
                # Sample-level MSE across (L, D)
                mse_per_sample = torch.mean((recon - batch_x) ** 2, dim=(1, 2))
                # Final step MSE (extra focus on current candle)
                final_step_mse = torch.mean((recon[:, -1, :] - batch_x[:, -1, :]) ** 2, dim=1)
                combined_err = 0.5 * mse_per_sample + 0.5 * final_step_mse
                errors.extend(combined_err.cpu().numpy())

        return np.array(errors, dtype=np.float32)

    def predict_score_sequence(self, sequence: np.ndarray) -> float:
        """
        Fast single-instance streaming scoring for an incoming (L, D) sequence.
        Returns continuous anomaly score in [0.0, 1.0].
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predict_score_sequence can be called.")

        seq_arr = np.asarray(sequence, dtype=np.float32)
        if seq_arr.ndim == 2:
            seq_arr = np.expand_dims(seq_arr, 0)  # (1, L, D)

        self.net.eval()
        with torch.no_grad():
            t_in = torch.clamp(torch.tensor(seq_arr).to(self.device), -10.0, 10.0)
            recon = self.net(t_in)
            mse_seq = torch.mean((recon - t_in) ** 2).item()
            mse_final = torch.mean((recon[:, -1, :] - t_in[:, -1, :]) ** 2).item()
            raw_error = 0.5 * mse_seq + 0.5 * mse_final

        log_err = float(np.log1p(raw_error))
        norm_score = (log_err - self.error_min_) / (self.error_max_ - self.error_min_ + 1e-8)
        return float(np.clip(norm_score, 0.0, 1.0))

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute continuous anomaly scores for 2D matrix X by building rolling sequences.
        For indices < sequence_length, pads with initial available score.
        """
        X_arr = np.asarray(X, dtype=np.float32)
        N = len(X_arr)
        if N < self.sequence_length:
            return np.zeros(N, dtype=float)

        seqs = create_sliding_sequences(X_arr, self.sequence_length)
        raw_errors = self._compute_reconstruction_errors_seq(seqs)
        log_errors = np.log1p(raw_errors)

        norm_scores = (log_errors - self.error_min_) / (self.error_max_ - self.error_min_ + 1e-8)
        norm_scores = np.clip(norm_scores, 0.0, 1.0)

        # Pad the initial sequence_length - 1 warm-up steps
        pad_len = self.sequence_length - 1
        warmup_scores = np.full(pad_len, norm_scores[0] if len(norm_scores) > 0 else 0.0)
        return np.concatenate([warmup_scores, norm_scores])

    def save(self, filepath: Union[str, Path]) -> None:
        """Save PyTorch model weights and architecture hyperparameters."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "name": self.name,
            "version": self.version,
            "input_dim": self.input_dim,
            "sequence_length": self.sequence_length,
            "hidden_dims": self.hidden_dims,
            "latent_dim": self.latent_dim,
            "dropout": self.dropout,
            "is_fitted": self.is_fitted,
            "feature_names": self.feature_names,
            "baseline_mean": self.baseline_mean_,
            "baseline_std": self.baseline_std_,
            "reconstruction_threshold": self.reconstruction_threshold_,
            "error_min": self.error_min_,
            "error_max": self.error_max_,
            "threshold": self.threshold,
            "state_dict": self.net.state_dict(),
        }
        torch.save(checkpoint, path)
        logger.info("Saved LSTM Autoencoder checkpoint to %s", path)

    @classmethod
    def load(cls, filepath: Union[str, Path], device: str = "cpu") -> LSTMAutoencoderDetector:
        """Load PyTorch model checkpoint from disk."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found at {path}")

        checkpoint = torch.load(path, map_location=device, weights_only=False)
        detector = cls(
            input_dim=checkpoint["input_dim"],
            sequence_length=checkpoint["sequence_length"],
            hidden_dims=checkpoint["hidden_dims"],
            latent_dim=checkpoint["latent_dim"],
            dropout=checkpoint["dropout"],
            device=device,
            version=checkpoint.get("version", "1.0.0"),
        )
        detector.net.load_state_dict(checkpoint["state_dict"])
        detector.is_fitted = checkpoint["is_fitted"]
        detector.feature_names = checkpoint["feature_names"]
        detector.baseline_mean_ = checkpoint["baseline_mean"]
        detector.baseline_std_ = checkpoint["baseline_std"]
        detector.reconstruction_threshold_ = checkpoint["reconstruction_threshold"]
        detector.error_min_ = checkpoint["error_min"]
        detector.error_max_ = checkpoint["error_max"]
        detector.threshold = checkpoint.get("threshold", 0.50)
        logger.info("Loaded LSTM Autoencoder from %s", path)
        return detector
