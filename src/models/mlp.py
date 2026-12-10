"""
Phase 4 — Track 0 (Non-Graph Baseline #1): Shared MLP for Seoul Metro Boarding Prediction.

Treats all N=266 stations independently (ZERO cross-station graph edges) using shared
weights plus an optional lightweight per-station identity embedding so each station can
represent its baseline demand scale without any spatial message passing.

Supports optional **Residual 7-Day Anchor Forecasting** (`use_residual_anchor=True`):
  `y_hat = anchor_7d + delta_theta(x)`
where `anchor_7d = x[:, :H, :, anchor_channel]` aligns exactly 7 days before target `y`.
Defaults `use_residual_anchor=False` so legacy checkpoints load with exact `state_dict` parity.

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.act(h + self.block(h))


class SharedMLP(nn.Module):
    """
    Non-graph feed-forward baseline flattening each station's (L x F) historical window
    and projecting directly to H future hourly boarding slots (or residual delta around
    the target-aligned 7-day anchor when `use_residual_anchor=True`).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        hidden_dim: int = 256,
        num_res_blocks: int = 2,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
        use_residual_anchor: bool = False,
        anchor_channel: int = 2,
    ) -> None:
        super().__init__()
        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.hidden_dim = int(hidden_dim)
        self.num_res_blocks = int(num_res_blocks)
        self.dropout = float(dropout)
        self.station_emb_dim = int(station_emb_dim)
        self.use_residual_anchor = bool(use_residual_anchor)
        self.anchor_channel = int(anchor_channel)

        if self.use_residual_anchor:
            if self.horizon > self.lookback:
                raise ValueError(
                    f"use_residual_anchor=True requires horizon ({self.horizon}) <= lookback ({self.lookback})."
                )
            if not (0 <= self.anchor_channel < self.in_features):
                raise ValueError(
                    f"anchor_channel ({self.anchor_channel}) out of range for in_features={self.in_features}."
                )

        self.station_emb = (
            nn.Embedding(self.num_nodes, self.station_emb_dim)
            if self.station_emb_dim > 0
            else None
        )

        flat_dim = self.lookback * self.in_features + self.station_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(flat_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(self.hidden_dim, dropout=self.dropout) for _ in range(self.num_res_blocks)]
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.LayerNorm(self.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, self.horizon),
        )

        if self.use_residual_anchor:
            nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, N, F)
        Returns:
            y_hat: (B, H, N)
        """
        bsz, lookback, num_nodes, in_feats = x.shape
        if lookback != self.lookback or in_feats != self.in_features:
            raise ValueError(
                f"Expected x with L={self.lookback}, F={self.in_features}, "
                f"got shape {tuple(x.shape)}"
            )

        # (B, L, N, F) -> (B, N, L * F)
        h = x.permute(0, 2, 1, 3).reshape(bsz, num_nodes, lookback * in_feats)

        if self.station_emb is not None:
            node_ids = torch.arange(num_nodes, device=x.device)
            emb = self.station_emb(node_ids).unsqueeze(0).expand(bsz, -1, -1)  # (B, N, emb_dim)
            h = torch.cat([h, emb], dim=-1)

        h = self.input_proj(h)
        for blk in self.blocks:
            h = blk(h)

        # (B, N, H) -> (B, H, N)
        out = self.head(h).permute(0, 2, 1).contiguous()
        if self.use_residual_anchor:
            anchor = x[:, : self.horizon, :, self.anchor_channel].to(dtype=out.dtype)
            out = anchor + out
        return out
