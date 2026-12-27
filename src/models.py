"""
PyTorch RNN, LSTM, and GRU models for next-day sales forecasting.

All three share one design: a recurrent encoder reads the store's recent
history, and a small head combines that summary with the facts known about
the target day. The output is a correction to the baseline forecast.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ==============================================================================
# SHARED ARCHITECTURE
#
# history (batch, 30, 7) -> 2-layer RNN/LSTM/GRU -> last hidden state (128)
#                                                           |
# target-day facts (batch, 24) ------------------------> concatenate (152)
#                                                           |
#                                Linear 128 -> ReLU -> Linear 64 -> ReLU -> 1
#
# The single output is a CORRECTION to the baseline, not the sales figure.
# The three models differ only in the recurrent cell.
# ==============================================================================
class RecurrentForecaster(nn.Module):
    cell: type = nn.GRU

    def __init__(
        self,
        history_size: int,
        known_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = self.cell(
            input_size=history_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # LayerNorm keeps the summary on a stable scale, whatever the batch size.
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + known_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, history: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        # The encoder returns a hidden state for every day; we keep only the last one,
        # which has seen the whole window.
        out, _ = self.encoder(history)            # (batch, seq_len, hidden)
        summary = self.layer_norm(out[:, -1, :])  # last time step
        return self.head(torch.cat([summary, known], dim=1)).squeeze(-1)


# Vanilla RNN: h_t = tanh(Wx x_t + Wh h_(t-1) + b). No gates, fewest weights
# (~79K). Gradients can vanish over long sequences; 30 steps is fairly short.
class VanillaRNN(RecurrentForecaster):
    cell = nn.RNN


# LSTM: a separate cell state plus forget, input and output gates (~230K).
class LSTMModel(RecurrentForecaster):
    cell = nn.LSTM


# GRU: reset and update gates, no separate cell state (~180K).
class GRUModel(RecurrentForecaster):
    cell = nn.GRU


# Lets the rest of the code pick a model by name.
MODEL_REGISTRY: dict[str, type] = {"RNN": VanillaRNN, "LSTM": LSTMModel, "GRU": GRUModel}


def build_model(arch: str, history_size: int, known_size: int, **kwargs) -> nn.Module:
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[arch](history_size, known_size, **kwargs)


def mape_np(y_true, y_pred) -> float:
    """Mean absolute percentage error over rows with positive actual sales."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    # MAPE = average of |actual - predicted| / actual, in percent.
    mask = y_true > 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
