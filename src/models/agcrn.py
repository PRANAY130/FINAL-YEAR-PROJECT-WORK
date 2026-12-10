"""
Phase 4 — STGNN Track 2B: Adaptive Graph Convolutional Recurrent Network (AGCRN).

Implements Bai et al. (NeurIPS 2020) upgraded for direct 1-day multi-step Seoul Metro
boarding demand prediction (`L=19 -> H=19` or `H=3`) with ZERO manual maps (`mode="none"`):
  1. Data-Adaptive Graph Generation (DAGG):
       A_adp = Softmax(ReLU(E @ E^T)) from trainable station embeddings E (N, d)
  2. Node-Adaptive Parameter Learning (NAPL):
       W_G = E @ W_pool,  b_G = E @ b_pool (low-rank node-specific graph filters
       keeping ego `I` separate from adaptive neighbors `A_adp`)
  3. Stacked AGCRN-GRU encoder across all `L` lookback slots
  4. Per-Horizon Cross-Attention Decoder + Unmixed Ego Skip + Direct
     `target_is_kr_holiday` Bypass + **Residual 7-Day Anchor Forecasting**:
       `y_hat = anchor_7d + delta_theta(x)`

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import math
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


class _HorizonCrossAttention(nn.Module):
    """Per-horizon temporal cross-attention over AGCRN hidden states."""

    def __init__(self, hidden_dim: int, attn_dim: int, horizon: int) -> None:
        super().__init__()
        self.attn_dim = int(attn_dim)
        self.horizon = int(horizon)
        self.scale = 1.0 / math.sqrt(float(self.attn_dim))
        self.key_proj = nn.Linear(hidden_dim, self.attn_dim)
        self.horizon_queries = nn.Parameter(torch.empty(self.horizon, self.attn_dim))
        nn.init.xavier_uniform_(self.horizon_queries)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            states : (B, L, N, C)
        Returns:
            context : (B, H, N, C)
            weights : (B, H, L, N)
        """
        keys = self.key_proj(states).float()  # (B, L, N, D_a)
        queries = self.horizon_queries.float()  # (H, D_a)
        energy = torch.einsum("hd,blnd->bhln", queries, keys) * self.scale
        alpha = F.softmax(energy, dim=2)
        context = torch.einsum("bhln,blnc->bhnc", alpha, states.float()).to(dtype=states.dtype)
        return context, alpha.to(dtype=states.dtype)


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
        attn_dim: int = 64,
        horizon_emb_dim: int = 16,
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
        self.attn_dim = int(attn_dim)
        self.horizon_emb_dim = int(horizon_emb_dim)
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
        self.seq_norm = nn.LayerNorm(self.hidden_dim)

        self.temporal_attn = _HorizonCrossAttention(
            hidden_dim=self.hidden_dim,
            attn_dim=self.attn_dim,
            horizon=self.horizon,
        )
        self.ego_skip_proj = (
            nn.Linear(self.in_features, self.hidden_dim) if self.horizon <= self.lookback else None
        )
        self.horizon_emb = (
            nn.Embedding(self.horizon, self.horizon_emb_dim)
            if self.horizon_emb_dim > 0
            else None
        )

        # Per-horizon decoder inputs:
        #   [horizon_context (C), h_last (C), ego_skip (C), node_emb (d),
        #    horizon_emb (H_emb), anchor_h (0/1), target_holiday_h (0/1)]
        ego_dim = self.hidden_dim if self.ego_skip_proj is not None else 0
        bypass_dim = (1 if self.use_residual_anchor else 0) + (1 if self.use_holiday_bypass else 0)
        head_in = self.hidden_dim * 2 + ego_dim + self.embed_dim + self.horizon_emb_dim + bypass_dim

        self.head_norm = nn.LayerNorm(head_in)
        self.head_fc1 = nn.Linear(head_in, self.hidden_dim)
        self.head_drop = nn.Dropout(self.dropout_p)
        self.head_out = nn.Linear(self.hidden_dim, 1)

        if self.use_residual_anchor:
            nn.init.normal_(self.head_out.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.head_out.bias)

    def get_adaptive_matrix(self) -> torch.Tensor:
        """Compute learned (N, N) row-normalized adaptive adjacency Softmax(ReLU(E E^T))."""
        logits = F.relu(torch.matmul(self.node_embeddings.float(), self.node_embeddings.float().t()))
        return F.softmax(logits, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x                : (B, L, N, F)
            return_attention : if True, also return per-horizon attention weights (B, H, L, N)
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

        seq = self.seq_norm(seq)
        context, alpha = self.temporal_attn(seq)  # (B, H, N, C), (B, H, L, N)
        h_last = seq[:, -1:, :, :].expand(-1, self.horizon, -1, -1)  # (B, H, N, C)
        node_emb_exp = (
            self.node_embeddings.to(dtype=context.dtype)
            .view(1, 1, num_nodes, self.embed_dim)
            .expand(bsz, self.horizon, -1, -1)
        )

        dec_parts = [context, h_last, node_emb_exp]
        if self.ego_skip_proj is not None:
            dec_parts.append(self.ego_skip_proj(x[:, : self.horizon, :, :]).to(dtype=context.dtype))
        if self.horizon_emb is not None:
            h_ids = torch.arange(self.horizon, device=x.device)
            h_emb = self.horizon_emb(h_ids).view(1, self.horizon, 1, self.horizon_emb_dim)
            dec_parts.append(h_emb.expand(bsz, -1, num_nodes, -1).to(dtype=context.dtype))

        anchor = None
        if self.use_residual_anchor:
            anchor = x[:, : self.horizon, :, self.anchor_channel]  # (B, H, N)
            dec_parts.append(anchor.unsqueeze(-1).to(dtype=context.dtype))
        if self.use_holiday_bypass:
            target_hol = x[:, : self.horizon, :, self.holiday_channel : self.holiday_channel + 1]
            dec_parts.append(target_hol.to(dtype=context.dtype))

        fused = torch.cat(dec_parts, dim=-1)  # (B, H, N, head_in)
        delta = self.head_out(self.head_drop(F.gelu(self.head_fc1(self.head_norm(fused))))).squeeze(-1)

        out = (anchor.to(dtype=delta.dtype) + delta) if anchor is not None else delta
        if return_attention:
            return out, alpha
        return out
