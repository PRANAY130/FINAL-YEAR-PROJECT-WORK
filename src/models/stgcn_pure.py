"""
Phase 4 — Pure Convolutional STGCN (`STGCNPure`) + `TwoPhaseEarlyStopper`.

Keeps the pure Yu et al. (IJCAI 2018) convolutional ST-Conv backbone and fast
native `(B, N, head_dim) -> (B, H, N)` output head (NO heavy 4D cross-attention
decoder), while incorporating Lead Pranay's lightweight accuracy-preserving upgrades:
  1. Residual 7-Day Anchor Forecasting (`y_hat = anchor_7d + delta`, ~0.9% overhead)
     using target-aligned `boarding_last_week` (`[t-133 .. t-115]`).
  2. Lightweight `< 0.1 ms` Exogenous Holiday Skip (`Linear(2, 1, bias=False)` on
     `[hol, hol * anchor_7d]`, matching `src/models/agcrn.py`) for sharp Korean
     holiday transitions with zero attention bottlenecks.
  3. Tensor-Core / zero-allocation forward pass (`torch.matmul` instead of
     `torch.einsum`, pre-transposed `_adj_t` and `_node_ids` non-persistent buffers,
     and `temporal_channels=64` / `head_dim=128` multiples of 8 for T4 fp16).
  4. `TwoPhaseEarlyStopper`: Epochs `1..warmup_epochs` reset on any strict Val MAE drop;
     after warmup, weights still save on ANY strict drop while early-stop counter resets
     only when improvement >= `min_delta` pax (matches `PHASE4_MODELING_PLAN.md`).

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

from typing import Any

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

    def forward(self, x: torch.Tensor, adj_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x     : (B, C_in, N, L)
            adj_t : (N, N) pre-transposed contiguous symmetrically normalized adjacency matrix
        Returns:
            out   : (B, C_out, N, L)
        """
        adj_cast = adj_t if adj_t.dtype == x.dtype else adj_t.to(dtype=x.dtype)
        supports = [x]
        cur = x
        for _ in range(1, self.cheb_k):
            # Permute node dim last so matmul dispatches contiguous Tensor-Core GEMM
            cur = torch.matmul(cur.permute(0, 1, 3, 2), adj_cast).permute(0, 1, 3, 2)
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

    def forward(self, x: torch.Tensor, adj_t: torch.Tensor) -> torch.Tensor:
        """Args: x of shape (B, C_t, N, L) -> returns (B, C_t, N, L)."""
        h = self.temp1(x)
        h = self.spatial(h, adj_t)
        h = self.temp2(h)
        out = x + h
        out = self.norm(out.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        return self.dropout(out)


class TwoPhaseEarlyStopper:
    """
    Lead Pranay's Two-Phase Early Stopping tracker:
      - Always saves best checkpoint weights on ANY strict `val_mae < best_val_mae` drop.
      - Epochs `1..warmup_epochs`: resets `epochs_no_improve = 0` on any strict drop.
      - Epochs `warmup_epochs + 1+`: resets `epochs_no_improve = 0` ONLY when `val_mae`
        improves upon `es_best_val_mae` by at least `min_delta` passengers.
    """

    def __init__(
        self,
        warmup_epochs: int = 20,
        min_delta: float = 0.10,
        patience: int = 10,
    ) -> None:
        if warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0.0, got {min_delta}")
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")

        self.warmup_epochs = int(warmup_epochs)
        self.min_delta = float(min_delta)
        self.patience = int(patience)
        self.best_val_mae = float("inf")
        self.es_best_val_mae = float("inf")
        self.epochs_no_improve = 0

    def step(self, epoch: int, val_mae: float) -> tuple[bool, bool, str]:
        """Update state after an epoch; returns `(saved_new_best, should_stop, improved_tag)`."""
        val_mae = float(val_mae)
        saved_new_best = val_mae < self.best_val_mae
        if saved_new_best:
            self.best_val_mae = val_mae

        if int(epoch) <= self.warmup_epochs:
            if saved_new_best:
                self.es_best_val_mae = self.best_val_mae
                self.epochs_no_improve = 0
                improved_tag = " *BEST*"
            else:
                self.epochs_no_improve += 1
                improved_tag = ""
        else:
            if val_mae <= self.es_best_val_mae - self.min_delta:
                self.es_best_val_mae = val_mae
                self.epochs_no_improve = 0
                improved_tag = " *BEST*" if saved_new_best else ""
            else:
                self.epochs_no_improve += 1
                improved_tag = " *BEST (minor)*" if saved_new_best else ""

        should_stop = self.epochs_no_improve >= self.patience
        return saved_new_best, should_stop, improved_tag

    def state_dict(self) -> dict[str, Any]:
        """Serialize tracker state for checkpoint resume."""
        return {
            "warmup_epochs": self.warmup_epochs,
            "min_delta": self.min_delta,
            "patience": self.patience,
            "best_val_mae": self.best_val_mae,
            "es_best_val_mae": self.es_best_val_mae,
            "epochs_no_improve": self.epochs_no_improve,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore tracker state cleanly from a resume checkpoint."""
        self.best_val_mae = float(state.get("best_val_mae", self.best_val_mae))
        self.es_best_val_mae = float(state.get("es_best_val_mae", self.best_val_mae))
        self.epochs_no_improve = int(state.get("epochs_no_improve", 0))


class STGCNPure(nn.Module):
    """
    Pure Convolutional STGCN (zero attention decoder head) with Residual 7-Day Anchor
    Forecasting and lightweight exogenous `target_is_kr_holiday` skip (`(B, L, N, F) -> (B, H, N)`).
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
        use_residual_anchor: bool = True,
        anchor_channel: int = 2,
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
        if self.use_holiday_bypass:
            if self.horizon > self.lookback:
                raise ValueError(
                    f"use_holiday_bypass=True requires horizon ({self.horizon}) <= lookback ({self.lookback})."
                )
            if not (0 <= self.holiday_channel < self.in_features):
                raise ValueError(
                    f"holiday_channel ({self.holiday_channel}) out of range for in_features={self.in_features}."
                )

        if supports is None:
            adj_init = torch.zeros((self.num_nodes, self.num_nodes), dtype=torch.float32)
        elif isinstance(supports, (list, tuple)):
            if len(supports) != 1:
                raise ValueError(f"STGCNPure expects exactly 1 normalized support matrix, got {len(supports)}")
            adj_init = supports[0].detach().clone().float()
        else:
            adj_init = supports.detach().clone().float()

        if adj_init.shape != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"Expected support shape ({self.num_nodes}, {self.num_nodes}), got {tuple(adj_init.shape)}"
            )
        self.register_buffer("adj", adj_init)
        self.register_buffer("_adj_t", adj_init.t().contiguous(), persistent=False)
        self.register_buffer("_node_ids", torch.arange(self.num_nodes, dtype=torch.long), persistent=False)
        self.register_load_state_dict_post_hook(self._sync_adj_t_after_load)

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

        # Fast native convolutional collapse + per-station projection (17k tokens, zero attention)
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

        # Lightweight < 0.1 ms exogenous holiday skip matching `src/models/agcrn.py`
        if self.use_holiday_bypass:
            hol_in = 2 if self.use_residual_anchor else 1
            self.holiday_skip = nn.Linear(hol_in, 1, bias=False)
            nn.init.normal_(self.holiday_skip.weight, mean=0.0, std=0.01)
        else:
            self.holiday_skip = None

    @staticmethod
    def _sync_adj_t_after_load(module: "STGCNPure", incompatible_keys: Any) -> None:
        """Keep non-persistent `_adj_t` synchronized whenever `load_state_dict` updates `adj`."""
        del incompatible_keys
        module._adj_t.copy_(module.adj.t().contiguous())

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

        if self.station_emb is not None:
            emb = self.station_emb(self._node_ids)  # (N, emb_dim)
            emb = emb.view(1, 1, num_nodes, self.station_emb_dim).expand(bsz, lookback, -1, -1)
            x_in = torch.cat([x, emb], dim=-1)
        else:
            x_in = x

        # (B, L, N, F_total) -> (B, F_total, N, L)
        h = self.input_proj(x_in.permute(0, 3, 2, 1))
        h = self.block1(h, self._adj_t)
        h = self.block2(h, self._adj_t)

        # (B, head_dim, N, 1) -> (B, N, head_dim) -> (B, N, H) -> (B, H, N)
        h_agg = self.temporal_agg(h).squeeze(-1).permute(0, 2, 1)
        h_agg = self.head_drop(self.head_act(self.head_norm(h_agg)))
        delta = self.output_proj(h_agg).permute(0, 2, 1).contiguous()

        anchor = None
        if self.use_residual_anchor:
            anchor_src = x if self.horizon == self.lookback else x[:, : self.horizon]
            anchor = anchor_src[:, :, :, self.anchor_channel].to(dtype=delta.dtype)
            out = anchor + delta
        else:
            out = delta

        if self.holiday_skip is not None:
            hol_src = x if self.horizon == self.lookback else x[:, : self.horizon]
            hol = hol_src[:, :, :, self.holiday_channel].to(dtype=out.dtype)
            if anchor is not None:
                hol_feats = torch.stack([hol, hol * anchor], dim=-1)  # (B, H, N, 2)
            else:
                hol_feats = hol.unsqueeze(-1)  # (B, H, N, 1)
            out = out + self.holiday_skip(hol_feats).squeeze(-1)

        return out
