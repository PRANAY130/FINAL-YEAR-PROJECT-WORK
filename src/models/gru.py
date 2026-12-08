"""
Phase 4 — Track 0 (Non-Graph Baseline #2): Shared Multi-Layer GRU for Seoul Metro Boarding Prediction.

Processes each of the N=266 stations independently through a shared recurrent GRU encoder
(Temporal ONLY, ZERO spatial graph edges!). Comparing any STGNN against `SharedGRU`
scientifically isolates the exact accuracy gain contributed by adding the Seoul Metro graph.

Contract:
  - Input  `x`     : (B, L=19, N=266, F=10) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SharedGRU(nn.Module):
    """
    Temporal-only recurrent baseline sharing GRU weights across all 266 stations
    with an optional per-station identity embedding (no cross-station edges).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 10,
        horizon: int = 19,
        num_nodes: int = 266,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
    ) -> None:
        super().__init__()
        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.station_emb_dim = int(station_emb_dim)

        self.station_emb = (
            nn.Embedding(self.num_nodes, self.station_emb_dim)
            if self.station_emb_dim > 0
            else None
        )

        gru_input_size = self.in_features + self.station_emb_dim
        self.gru = nn.GRU(
            input_size=gru_input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, N, F)
        Returns:
            y_hat: (B, H, N)
        """
        bsz, lookback, num_nodes, in_feats = x.shape
        if in_feats != self.in_features:
            raise ValueError(f"Expected F={self.in_features}, got shape {tuple(x.shape)}")

        # (B, L, N, F) -> (B, N, L, F)
        seq = x.permute(0, 2, 1, 3).contiguous()

        if self.station_emb is not None:
            node_ids = torch.arange(num_nodes, device=x.device)
            emb = self.station_emb(node_ids)  # (N, emb_dim)
            emb = emb.view(1, num_nodes, 1, self.station_emb_dim).expand(bsz, -1, lookback, -1)
            seq = torch.cat([seq, emb], dim=-1)  # (B, N, L, F + emb_dim)

        # Merge batch & nodes -> (B * N, L, gru_input_size)
        seq_flat = seq.reshape(bsz * num_nodes, lookback, -1)
        _, h_n = self.gru(seq_flat)          # h_n: (num_layers, B * N, hidden_size)
        h_last = h_n[-1]                     # (B * N, hidden_size)

        # Project to H future hours -> (B, N, H) -> (B, H, N)
        out = self.head(h_last).view(bsz, num_nodes, self.horizon)
        return out.permute(0, 2, 1).contiguous()
