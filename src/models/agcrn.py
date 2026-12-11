"""
Phase 4 — STGNN Track 2B: Adaptive Graph Convolutional Recurrent Network (AGCRN).

Implements pure Bai et al. (NeurIPS 2020) adapted for direct 1-day multi-step Seoul Metro
boarding demand prediction (`L=19 -> H=19` or `H=3`) with ZERO manual maps (`mode="none"`):
  1. Data-Adaptive Graph Generation (DAGG):
       A_adp = Softmax(ReLU(E @ E^T)) from trainable station embeddings E (N, d)
  2. Node-Adaptive Parameter Learning (NAPL):
       W_G = E @ W_pool,  b_G = E @ b_pool (low-rank node-specific graph filters
       keeping ego `I` separate from adaptive neighbors `A_adp`)
  3. Stacked AGCRN-GRU encoder across all `L` lookback slots
  4. Fast native `(B, N, hidden_dim) -> (B, H, N)` projection head (`17k` tokens,
     NO heavy cross-attention!) + **Residual 7-Day Anchor Forecasting** (`y_hat = anchor_7d + delta`)
     + lightweight `< 1 ms` exogenous `target_is_kr_holiday` linear skip.

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _AVWGCN(nn.Module):
    """Node-Adaptive Graph Convolution using learned adaptive supports `[I, A_adp, ...]`."""

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        cheb_k: int = 2,
        embed_dim: int = 10,
    ) -> None:
        super().__init__()
        if cheb_k < 1:
            raise ValueError(f"cheb_k must be >= 1, got {cheb_k}")
        self.cheb_k = int(cheb_k)
        self.weights_pool = nn.Parameter(torch.empty(embed_dim, self.cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.empty(embed_dim, dim_out))
        nn.init.xavier_uniform_(self.weights_pool)
        nn.init.zeros_(self.bias_pool)

    def forward(
        self,
        x: torch.Tensor,
        node_embeddings: torch.Tensor,
        adj_adp: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x               : (B, N, dim_in)
            node_embeddings : (N, embed_dim)
            adj_adp         : (N, N) row-normalized adaptive adjacency matrix
        Returns:
            out : (B, N, dim_out)
        """
        adj = adj_adp.to(dtype=x.dtype)
        emb = node_embeddings.to(dtype=x.dtype)

        supports = [x]
        if self.cheb_k >= 2:
            x1 = torch.matmul(adj, x)
            supports.append(x1)
        for _ in range(2, self.cheb_k):
            xk = 2.0 * torch.matmul(adj, supports[-1]) - supports[-2]
            supports.append(xk)

        # (B, K, N, dim_in) -> (B, N, K, dim_in)
        x_g = torch.stack(supports, dim=1).permute(0, 2, 1, 3).contiguous()

        weights = torch.einsum("nd,dkio->nkio", emb, self.weights_pool.to(dtype=x.dtype))
        bias = torch.matmul(emb, self.bias_pool.to(dtype=x.dtype))
        return torch.einsum("bnki,nkio->bno", x_g, weights) + bias


class _AGCRNCell(nn.Module):
    """Single Node-Adaptive GRU cell powered by DAGG + NAPL."""

    def __init__(
        self,
        dim_in: int,
        hidden_dim: int,
        cheb_k: int = 2,
        embed_dim: int = 10,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.gate = _AVWGCN(dim_in + self.hidden_dim, 2 * self.hidden_dim, cheb_k=cheb_k, embed_dim=embed_dim)
        self.update = _AVWGCN(dim_in + self.hidden_dim, self.hidden_dim, cheb_k=cheb_k, embed_dim=embed_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        node_embeddings: torch.Tensor,
        adj_adp: torch.Tensor,
    ) -> torch.Tensor:
        combined = torch.cat([x_t, h_prev], dim=-1)
        z_r = torch.sigmoid(self.gate(combined, node_embeddings, adj_adp))
        z, r = torch.chunk(z_r, 2, dim=-1)
        hc = torch.tanh(self.update(torch.cat([x_t, r * h_prev], dim=-1), node_embeddings, adj_adp))
        return z * h_prev + (1.0 - z) * hc


class AGCRN(nn.Module):
    """
    Adaptive Graph Convolutional Recurrent Network for Seoul Metro station-line
    boarding demand forecasting (`(B, L, N, F) -> (B, H, N)`).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        hidden_dim: int = 64,
        embed_dim: int = 10,
        cheb_k: int = 2,
        num_layers: int = 2,
        dropout: float = 0.15,
        use_residual_anchor: bool = True,
        anchor_channel: int = 2,
        use_holiday_bypass: bool = True,
        holiday_channel: int = -1,
        supports: Any = None,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        del supports  # AGCRN is purely data-adaptive (mode="none")

        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.cheb_k = int(cheb_k)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)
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

        self.node_embeddings = nn.Parameter(torch.empty(self.num_nodes, self.embed_dim))
        nn.init.xavier_uniform_(self.node_embeddings)

        self.cells = nn.ModuleList(
            [
                _AGCRNCell(
                    dim_in=self.in_features if i == 0 else self.hidden_dim,
                    hidden_dim=self.hidden_dim,
                    cheb_k=self.cheb_k,
                    embed_dim=self.embed_dim,
                )
                for i in range(self.num_layers)
            ]
        )
        self.layer_drop = nn.Dropout(self.dropout_p) if self.num_layers > 1 else nn.Identity()

        # Fast native per-station multi-step head: (B, N, hidden_dim) -> (B, N, H)
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.horizon),
        )
        if self.use_residual_anchor:
            nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.head[-1].bias)

        # Lightweight exogenous per-horizon holiday skip (< 0.1 ms, zero attention!):
        # Applies additive + anchor-proportional holiday shift ONLY when target_is_kr_holiday == 1.
        if self.use_holiday_bypass:
            hol_in = 2 if self.use_residual_anchor else 1
            self.holiday_skip = nn.Linear(hol_in, 1, bias=False)
            nn.init.normal_(self.holiday_skip.weight, mean=0.0, std=0.01)
        else:
            self.holiday_skip = None

    def get_adaptive_matrix(self) -> torch.Tensor:
        """Compute learned (N, N) row-normalized adaptive adjacency Softmax(ReLU(E E^T))."""
        logits = F.relu(torch.matmul(self.node_embeddings.float(), self.node_embeddings.float().t()))
        return F.softmax(logits, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, L, N, F)
        Returns:
            y_hat : (B, H, N) normalized Boarding predictions
        """
        bsz, lookback, num_nodes, in_feats = x.shape
        if lookback != self.lookback or num_nodes != self.num_nodes or in_feats != self.in_features:
            raise ValueError(
                f"Expected x with shape (B, {self.lookback}, {self.num_nodes}, {self.in_features}), "
                f"got {tuple(x.shape)}"
            )

        adj_adp = self.get_adaptive_matrix()
        seq = x

        for layer_idx, cell in enumerate(self.cells):
            h = torch.zeros(
                (bsz, num_nodes, self.hidden_dim),
                device=seq.device,
                dtype=seq.dtype,
            )
            states = []
            for tau in range(lookback):
                h = cell(seq[:, tau, :, :], h, self.node_embeddings, adj_adp)
                states.append(h)
            seq = torch.stack(states, dim=1)
            if layer_idx < self.num_layers - 1:
                seq = self.layer_drop(seq)

        h_last = seq[:, -1, :, :]  # (B, N, hidden_dim)
        delta = self.head(h_last).permute(0, 2, 1).contiguous()  # (B, H, N)

        anchor = None
        if self.use_residual_anchor:
            anchor = x[:, : self.horizon, :, self.anchor_channel].to(dtype=delta.dtype)
            out = anchor + delta
        else:
            out = delta

        if self.holiday_skip is not None:
            hol = x[:, : self.horizon, :, self.holiday_channel].to(dtype=out.dtype)
            if anchor is not None:
                hol_feats = torch.stack([hol, hol * anchor], dim=-1)  # (B, H, N, 2)
            else:
                hol_feats = hol.unsqueeze(-1)  # (B, H, N, 1)
            out = out + self.holiday_skip(hol_feats).squeeze(-1)

        return out
