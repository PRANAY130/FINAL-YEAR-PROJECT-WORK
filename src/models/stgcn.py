"""
Phase 4 — STGNN Track 1 (Static Graph Shootout): Spatio-Temporal Graph Convolutional Network (STGCN).

Implements Yu et al. (IJCAI 2018) adapted for direct 1-day multi-step Seoul Metro
boarding prediction (`L=19 -> H=19` or `H=3`), using:
  - 2 ST-Conv "Sandwich" Blocks (each with ego-preserving `[X, A_hat @ X]` spatial graph conv
    and full residual connections preventing over-smoothing):
      Causal Temporal Gated Conv (GLU) -> Spatial Spectral Graph Conv -> Causal Temporal Gated Conv
  - Symmetrically normalized static graph `A_hat = D_tilde^(-1/2) (A + I) D_tilde^(-1/2)`
    loaded via `load_graphs(mode=..., norm="symmetric")` and registered as a model buffer
  - Optional lightweight station identity embedding (`station_emb_dim=16`)
  - Opt-in Phase 4 audit upgrades (enabled in `03_STGCN.ipynb` for new runs, while defaulting to
    legacy mode so already-trained `stgcn_bin` & `stgcn_type` `.pt` checkpoints load with 100%
    `state_dict` compatibility!):
      * `use_per_horizon_decoder=True`: Per-Horizon Temporal Cross-Attention over all L ST-Conv
        states + unmixed ego skip + horizon embeddings + direct `target_is_kr_holiday` bypass.
      * `use_residual_anchor=True`: Residual 7-Day Anchor Forecasting (`y_hat = anchor_7d + delta`).

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalTemporalGatedConv(nn.Module):
    """
    1D causal gated convolution (GLU) along the temporal axis (`dim=-1`).

    Uses strict left-padding `(kernel_size - 1)` so sequence length `L` is preserved
    without future-within-window leakage.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=2 * out_channels,
            kernel_size=(1, self.kernel_size),
            padding=0,
        )
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x of shape (B, C_in, N, L) -> returns (B, C_out, N, L)."""
        res = self.residual(x)
        padded = F.pad(x, (self.kernel_size - 1, 0, 0, 0)) if self.kernel_size > 1 else x
        p, q = self.conv(padded).chunk(2, dim=1)
        return (p + res) * torch.sigmoid(q)


class _SpatialGraphConv(nn.Module):
    """
    K-hop spectral / polynomial graph convolution over symmetrically normalized `adj`.

    Concatenates multi-hop propagations `[X, A_hat @ X, ..., A_hat^(K-1) @ X]`
    and projects via a 1x1 convolution + ReLU (preserving unmixed ego `X`).
    """

    def __init__(self, in_channels: int, out_channels: int, cheb_k: int = 2) -> None:
        super().__init__()
        if cheb_k < 1:
            raise ValueError(f"cheb_k must be >= 1, got {cheb_k}")
        self.cheb_k = int(cheb_k)
        self.proj = nn.Conv2d(in_channels * self.cheb_k, out_channels, kernel_size=(1, 1))
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x   : (B, C_in, N, L)
            adj : (N, N) symmetrically normalized adjacency matrix
        Returns:
            out : (B, C_out, N, L)
        """
        adj_t = adj.to(dtype=x.dtype).t()
        supports = [x]
        cur = x
        for _ in range(1, self.cheb_k):
            # Permute node dim last so matmul dispatches a contiguous Tensor-Core GEMM
            cur = torch.matmul(cur.permute(0, 1, 3, 2), adj_t).permute(0, 1, 3, 2)
            supports.append(cur)
        h = torch.cat(supports, dim=1)
        return self.act(self.proj(h))


class _STConvBlock(nn.Module):
    """STGCN 'Sandwich' Block: Temporal Gated Conv -> Spatial Graph Conv -> Temporal Gated Conv."""

    def __init__(
        self,
        temporal_channels: int,
        spatial_channels: int,
        kernel_size: int = 3,
        cheb_k: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.temp1 = _CausalTemporalGatedConv(temporal_channels, spatial_channels, kernel_size=kernel_size)
        self.spatial = _SpatialGraphConv(spatial_channels, spatial_channels, cheb_k=cheb_k)
        self.temp2 = _CausalTemporalGatedConv(spatial_channels, temporal_channels, kernel_size=kernel_size)
        self.norm = nn.LayerNorm(temporal_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Args: x of shape (B, C_t, N, L) -> returns (B, C_t, N, L)."""
        h = self.temp1(x)
        h = self.spatial(h, adj)
        h = self.temp2(h)
        out = x + h
        # Normalize across channel dimension: (B, C_t, N, L) -> (B, L, N, C_t) -> (B, C_t, N, L)
        out = self.norm(out.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        return self.dropout(out)


class _STGCNHorizonCrossAttention(nn.Module):
    """Per-horizon cross-attention over ST-Conv temporal states `(B, L, N, C_t)`."""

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


class STGCN(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Network for Seoul Metro station-line
    boarding demand forecasting (`(B, L, N, F) -> (B, H, N)`).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        temporal_channels: int = 64,
        spatial_channels: int = 32,
        kernel_size: int = 3,
        cheb_k: int = 2,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
        use_residual_anchor: bool = False,
        anchor_channel: int = 2,
        use_per_horizon_decoder: bool = False,
        attn_dim: int = 64,
        horizon_emb_dim: int = 16,
        use_holiday_bypass: bool = True,
        holiday_channel: int = -1,
        supports: list[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.temporal_channels = int(temporal_channels)
        self.spatial_channels = int(spatial_channels)
        self.kernel_size = int(kernel_size)
        self.cheb_k = int(cheb_k)
        self.dropout_p = float(dropout)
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

        if supports is None:
            # Placeholder buffer so `load_best_checkpoint(..., model_cls=STGCN)` can
            # instantiate from JSON `model_kwargs` and populate `adj` via `load_state_dict`.
            adj_init = torch.zeros((self.num_nodes, self.num_nodes), dtype=torch.float32)
        elif isinstance(supports, (list, tuple)):
            if len(supports) != 1:
                raise ValueError(f"STGCN expects exactly 1 normalized support matrix, got {len(supports)}")
            adj_init = supports[0].detach().clone().float()
        else:
            adj_init = supports.detach().clone().float()

        if adj_init.shape != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"Expected support shape ({self.num_nodes}, {self.num_nodes}), got {tuple(adj_init.shape)}"
            )
        self.register_buffer("adj", adj_init)

        self.station_emb = (
            nn.Embedding(self.num_nodes, self.station_emb_dim)
            if self.station_emb_dim > 0
            else None
        )

        total_in = self.in_features + self.station_emb_dim
        self.input_proj = nn.Conv2d(total_in, self.temporal_channels, kernel_size=(1, 1))

        self.block1 = _STConvBlock(
            temporal_channels=self.temporal_channels,
            spatial_channels=self.spatial_channels,
            kernel_size=self.kernel_size,
            cheb_k=self.cheb_k,
            dropout=self.dropout_p,
        )
        self.block2 = _STConvBlock(
            temporal_channels=self.temporal_channels,
            spatial_channels=self.spatial_channels,
            kernel_size=self.kernel_size,
            cheb_k=self.cheb_k,
            dropout=self.dropout_p,
        )

        if not self.use_per_horizon_decoder:
            # Legacy output head (preserved identically for existing checkpoints!)
            head_dim = self.temporal_channels * 2
            self.temporal_agg = nn.Conv2d(
                self.temporal_channels,
                head_dim,
                kernel_size=(1, self.lookback),
                padding=0,
            )
            self.head_norm = nn.LayerNorm(head_dim)
            self.head_act = nn.GELU()
            self.head_drop = nn.Dropout(self.dropout_p)
            self.output_proj = nn.Linear(head_dim, self.horizon)
            if self.use_residual_anchor:
                nn.init.normal_(self.output_proj.weight, mean=0.0, std=0.05)
                nn.init.zeros_(self.output_proj.bias)
        else:
            self.seq_norm = nn.LayerNorm(self.temporal_channels)
            self.temporal_attn = _STGCNHorizonCrossAttention(
                hidden_dim=self.temporal_channels,
                attn_dim=self.attn_dim,
                horizon=self.horizon,
            )
            self.ego_skip_proj = (
                nn.Linear(self.in_features, self.temporal_channels) if self.horizon <= self.lookback else None
            )
            self.horizon_emb = (
                nn.Embedding(self.horizon, self.horizon_emb_dim)
                if self.horizon_emb_dim > 0
                else None
            )
            ego_dim = self.temporal_channels if self.ego_skip_proj is not None else 0
            bypass_dim = (1 if self.use_residual_anchor else 0) + (1 if self.use_holiday_bypass else 0)
            dec_in = self.temporal_channels * 2 + ego_dim + self.horizon_emb_dim + bypass_dim

            self.dec_norm = nn.LayerNorm(dec_in)
            self.dec_fc1 = nn.Linear(dec_in, self.temporal_channels * 2)
            self.dec_drop = nn.Dropout(self.dropout_p)
            self.dec_out = nn.Linear(self.temporal_channels * 2, 1)
            if self.use_residual_anchor:
                nn.init.normal_(self.dec_out.weight, mean=0.0, std=0.05)
                nn.init.zeros_(self.dec_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, N, F)
        Returns:
            y_hat: (B, H, N) normalized Boarding predictions
        """
        bsz, lookback, num_nodes, in_feats = x.shape
        if lookback != self.lookback or num_nodes != self.num_nodes or in_feats != self.in_features:
            raise ValueError(
                f"Expected x with shape (B, {self.lookback}, {self.num_nodes}, {self.in_features}), "
                f"got {tuple(x.shape)}"
            )

        x_raw = x
        if self.station_emb is not None:
            node_ids = torch.arange(num_nodes, device=x.device)
            emb = self.station_emb(node_ids)  # (N, emb_dim)
            emb = emb.view(1, 1, num_nodes, self.station_emb_dim).expand(bsz, lookback, -1, -1)
            x_in = torch.cat([x_raw, emb], dim=-1)
        else:
            x_in = x_raw

        # (B, L, N, F_total) -> (B, F_total, N, L)
        h = x_in.permute(0, 3, 2, 1)
        h = self.input_proj(h)

        h = self.block1(h, self.adj)
        h = self.block2(h, self.adj)

        if not self.use_per_horizon_decoder:
            # (B, head_dim, N, 1) -> (B, N, head_dim) -> (B, N, H) -> (B, H, N)
            h_agg = self.temporal_agg(h).squeeze(-1).permute(0, 2, 1)
            h_agg = self.head_drop(self.head_act(self.head_norm(h_agg)))
            out = self.output_proj(h_agg).permute(0, 2, 1).contiguous()
            if self.use_residual_anchor:
                anchor = x_raw[:, : self.horizon, :, self.anchor_channel].to(dtype=out.dtype)
                out = anchor + out
            return out

        # Per-horizon cross-attention decoder: (B, C_t, N, L) -> (B, L, N, C_t)
        states = self.seq_norm(h.permute(0, 3, 2, 1))
        context = self.temporal_attn(states)  # (B, H, N, C_t)
        h_last_exp = states[:, -1:, :, :].expand(-1, self.horizon, -1, -1)

        dec_parts = [context, h_last_exp]
        if self.ego_skip_proj is not None:
            dec_parts.append(self.ego_skip_proj(x_raw[:, : self.horizon, :, :]).to(dtype=context.dtype))
        if self.horizon_emb is not None:
            h_ids = torch.arange(self.horizon, device=x_raw.device)
            h_emb = self.horizon_emb(h_ids).view(1, self.horizon, 1, self.horizon_emb_dim)
            dec_parts.append(h_emb.expand(bsz, -1, num_nodes, -1).to(dtype=context.dtype))

        anchor = None
        if self.use_residual_anchor:
            anchor = x_raw[:, : self.horizon, :, self.anchor_channel]
            dec_parts.append(anchor.unsqueeze(-1).to(dtype=context.dtype))
        if self.use_holiday_bypass:
            target_hol = x_raw[:, : self.horizon, :, self.holiday_channel : self.holiday_channel + 1]
            dec_parts.append(target_hol.to(dtype=context.dtype))

        fused = torch.cat(dec_parts, dim=-1)
        delta = self.dec_out(self.dec_drop(F.gelu(self.dec_fc1(self.dec_norm(fused))))).squeeze(-1)
        return (anchor.to(dtype=delta.dtype) + delta) if anchor is not None else delta
