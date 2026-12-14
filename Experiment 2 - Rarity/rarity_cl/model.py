import torch
import torch.nn as nn


class GRUForecaster(nn.Module):
    """One-layer GRU over the lookback window, then a linear head for all horizons."""

    def __init__(self, n_features: int, hidden: int, horizons: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, horizons))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: [batch, lookback, features]
        _, h = self.gru(x)
        return self.head(h[-1])
