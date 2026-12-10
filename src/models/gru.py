"""
Phase 4 — Track 0 (Non-Graph Baseline #2): Shared Multi-Layer GRU for Seoul Metro Boarding Prediction.

Processes each of the N=266 stations independently through a shared recurrent GRU encoder
(Temporal ONLY, ZERO spatial graph edges!). Comparing any STGNN against `SharedGRU`
scientifically isolates the exact accuracy gain contributed by adding the Seoul Metro graph.

Supports opt-in Phase 4 audit upgrades (enabled in `02_Shared_GRU.ipynb` for new runs, while
defaulting to legacy mode so existing checkpoints load with 100% `state_dict` compatibility):
  - `use_per_horizon_decoder=True`: Per-Horizon Temporal Cross-Attention over all L GRU states,
    unmixed ego skip, learned horizon embeddings, and direct `target_is_kr_holiday` bypass.
  - `use_residual_anchor=True`: Residual 7-Day Anchor Forecasting (`y_hat = anchor_7d + delta`).

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GRUHorizonCrossAttention(nn.Module):
    """Per-horizon cross-attention over per-station GRU states `(B, L, N, C)`."""

    def __init__(self, hidden_dim: int, attn_dim: int, horizon: int) -> None:
        super().__init__()
        self.attn_dim = int(attn_dim)
        self.horizon = int(horizon)
        self.scale = 1.0 / math.sqrt(float(self.attn_dim))
        self.key_proj = nn.Linear(hidden_dim, self.attn_dim)
        self.horizon_queries = nn.Parameter(torch.empty(self.horizon, self.attn_dim))
        nn.init.xavier_uniform_(self.horizon_queries)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        keys = self.key_proj(states).float()  # (B, L, N, D_a)
        queries = self.horizon_queries.float()  # (H, D_a)
        energy = torch.einsum("hd,blnd->bhln", queries, keys) * self.scale
        alpha = F.softmax(energy, dim=2)
        context = torch.einsum("bhln,blnc->bhnc", alpha, states.float()).to(dtype=states.dtype)
        return context


class SharedGRU(nn.Module):
    """
    Temporal-only recurrent baseline sharing GRU weights across all 266 stations
    with an optional per-station identity embedding (no cross-station edges).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
        use_residual_anchor: bool = False,
        anchor_channel: int = 2,
        use_per_horizon_decoder: bool = False,
        attn_dim: int = 64,
        horizon_emb_dim: int = 16,
        use_holiday_bypass: bool = True,
        holiday_channel: int = -1,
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
        self.use_residual_anchor = bool(use_residual_anchor)
        self.anchor_channel = int(anchor_channel)
        self.use_per_horizon_decoder = bool(use_per_horizon_decoder)
        self.attn_dim = int(attn_dim)
        self.horizon_emb_dim = int(horizon_emb_dim)
        self.use_holiday_bypass = bool(use_holiday_bypass)
        self.holiday_channel = (
            self.in_features + int(holiday_channel) if int(holiday_channel) < 0 else int(holiday_channel)
        )

        if self.use_residual_anchor:
            if self.horizon > self.lookback:
                raise ValueError(
                    f"use_residual_anchor=True requires horizon ({self.horizon}) <= lookback ({self.lookback})."
                )
            if not (0 <= self.anchor_channel < self.in_features):
                raise ValueError(
                    f"anchor_channel ({self.anchor_channel}) out of range for in_features={self.in_features}."
                )
        if self.use_per_horizon_decoder and self.use_holiday_bypass:
            if self.horizon > self.lookback:
                raise ValueError(
                    f"use_holiday_bypass=True requires horizon ({self.horizon}) <= lookback ({self.lookback})."
                )
            if not (0 <= self.holiday_channel < self.in_features):
                raise ValueError(
                    f"holiday_channel ({self.holiday_channel}) out of range for in_features={self.in_features}."
                )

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

        if not self.use_per_horizon_decoder:
            self.head = nn.Sequential(
                nn.LayerNorm(self.hidden_size),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_size, self.horizon),
            )
            if self.use_residual_anchor:
                nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.05)
                nn.init.zeros_(self.head[-1].bias)
        else:
            self.seq_norm = nn.LayerNorm(self.hidden_size)
            self.temporal_attn = _GRUHorizonCrossAttention(
                hidden_dim=self.hidden_size,
                attn_dim=self.attn_dim,
                horizon=self.horizon,
            )
            self.ego_skip_proj = (
                nn.Linear(self.in_features, self.hidden_size) if self.horizon <= self.lookback else None
            )
            self.horizon_emb = (
                nn.Embedding(self.horizon, self.horizon_emb_dim)
                if self.horizon_emb_dim > 0
                else None
            )
            ego_dim = self.hidden_size if self.ego_skip_proj is not None else 0
            bypass_dim = (1 if self.use_residual_anchor else 0) + (1 if self.use_holiday_bypass else 0)
            head_in = self.hidden_size * 2 + ego_dim + self.horizon_emb_dim + bypass_dim

            self.dec_norm = nn.LayerNorm(head_in)
            self.dec_fc1 = nn.Linear(head_in, self.hidden_size)
            self.dec_drop = nn.Dropout(self.dropout)
            self.dec_out = nn.Linear(self.hidden_size, 1)
            if self.use_residual_anchor:
                nn.init.normal_(self.dec_out.weight, mean=0.0, std=0.05)
                nn.init.zeros_(self.dec_out.bias)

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
        out_seq, h_n = self.gru(seq_flat)    # out_seq: (B*N, L, C), h_n: (num_layers, B*N, C)

        if not self.use_per_horizon_decoder:
            h_last = h_n[-1]                 # (B * N, hidden_size)
            out = self.head(h_last).view(bsz, num_nodes, self.horizon).permute(0, 2, 1).contiguous()
            if self.use_residual_anchor:
                anchor = x[:, : self.horizon, :, self.anchor_channel].to(dtype=out.dtype)
                out = anchor + out
            return out

        # (B*N, L, C) -> (B, L, N, C)
        states = self.seq_norm(out_seq.view(bsz, num_nodes, lookback, self.hidden_size).permute(0, 2, 1, 3))
        context = self.temporal_attn(states)  # (B, H, N, C)
        h_last_exp = states[:, -1:, :, :].expand(-1, self.horizon, -1, -1)

        dec_parts = [context, h_last_exp]
        if self.ego_skip_proj is not None:
            dec_parts.append(self.ego_skip_proj(x[:, : self.horizon, :, :]).to(dtype=context.dtype))
        if self.horizon_emb is not None:
            h_ids = torch.arange(self.horizon, device=x.device)
            h_emb = self.horizon_emb(h_ids).view(1, self.horizon, 1, self.horizon_emb_dim)
            dec_parts.append(h_emb.expand(bsz, -1, num_nodes, -1).to(dtype=context.dtype))

        anchor = None
        if self.use_residual_anchor:
            anchor = x[:, : self.horizon, :, self.anchor_channel]
            dec_parts.append(anchor.unsqueeze(-1).to(dtype=context.dtype))
        if self.use_holiday_bypass:
            target_hol = x[:, : self.horizon, :, self.holiday_channel : self.holiday_channel + 1]
            dec_parts.append(target_hol.to(dtype=context.dtype))

        fused = torch.cat(dec_parts, dim=-1)
        delta = self.dec_out(self.dec_drop(F.gelu(self.dec_fc1(self.dec_norm(fused))))).squeeze(-1)
        return (anchor.to(dtype=delta.dtype) + delta) if anchor is not None else delta
