"""
Phase 4 — STGNN Track 2A: Attention Temporal Graph Convolutional Network (A3T-GCN).

Implements Bai et al. (ISPRS IJGI 2021) upgraded for direct 1-day multi-step
Seoul Metro boarding demand prediction (`L=19 -> H=19` or `H=3`), combining:
  1. 1-hop Residual Ego+Neighbor Spatial GCN over symmetrically normalized `A_dist`
     (`A_hat = D_tilde^(-1/2) (A + I) D_tilde^(-1/2)`) — preserves high-volume hub
     signals (e.g., Gangnam) without double `adj^2` over-smoothing.
  2. Gated Ego-vs-Neighbor T-GCN GRU cell (`(1 - gamma) * ego + gamma * (adj @ ego)`)
     across all `L` lookback slots — prevents `adj^19` over-smoothing.
  3. Per-Horizon Temporal Cross-Attention (`H` learned horizon queries attending over
     `[h_1, ..., h_L]`) yielding distinct context `(B, H, N, C)` & weights `(B, H, L, N)`.
  4. Direct per-horizon bypass of `target_is_kr_holiday`, unmixed ego skip, learned
     horizon embeddings, and **Residual 7-Day Anchor Forecasting**:
       `y_hat = anchor_7d + delta_theta(x)`
     where `anchor_7d = x[:, :H, :, anchor_channel]` aligns exactly 7 days before `y`
     (starting near Val MAE 97.94 before Epoch 1).

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SpatialGCNEncoder(nn.Module):
    """1-hop residual Ego + Neighbor GCN applied across all time steps in parallel."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.ego_proj = nn.Linear(in_dim, hidden_dim)
        self.gcn_proj = nn.Linear(in_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x   : (B, L, N, in_dim)
            adj : (N, N) symmetrically normalized adjacency matrix
        Returns:
            out     : (B, L, N, hidden_dim) spatially enriched representation
            x_ego   : (B, L, N, hidden_dim) unmixed ego skip representation
        """
        adj_cast = adj.to(dtype=x.dtype)
        x_ego = self.ego_proj(x)  # (B, L, N, hidden_dim) — unblurred station signal
        x_nbr = torch.matmul(adj_cast, x)  # (B, L, N, in_dim) — 1-hop neighbor aggregation
        h_gcn = self.dropout(F.gelu(self.gcn_proj(torch.cat([x, x_nbr], dim=-1))))
        out = self.norm(x_ego + h_gcn)
        return out, x_ego


class _TGCNCell(nn.Module):
    """Gated Ego-vs-Neighbor Graph-conditioned GRU cell preventing multi-step over-smoothing."""

    def __init__(self, input_dim: int, hidden_dim: int, init_graph_mix: float = 0.25) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        cat_dim = int(input_dim) + self.hidden_dim
        # Learnable per-channel spatial mixing gate gamma in (0, 1):
        # starts ego-preserving (~0.25) and adapts per feature channel during training.
        clamped = min(max(float(init_graph_mix), 1e-3), 1.0 - 1e-3)
        init_logit = math.log(clamped / (1.0 - clamped))
        self.graph_mix_logit = nn.Parameter(torch.full((1, 1, cat_dim), init_logit))

        self.gate_proj = nn.Linear(cat_dim, 2 * self.hidden_dim)
        self.cand_proj = nn.Linear(cat_dim, self.hidden_dim)

    def forward(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_t    : (B, N, input_dim)
            h_prev : (B, N, hidden_dim)
            adj    : (N, N)
        Returns:
            h_next : (B, N, hidden_dim)
        """
        adj_cast = adj.to(dtype=x_t.dtype)
        gamma = torch.sigmoid(self.graph_mix_logit).to(dtype=x_t.dtype)

        xh = torch.cat([x_t, h_prev], dim=-1)
        xh_mixed = (1.0 - gamma) * xh + gamma * torch.matmul(adj_cast, xh)
        u, r = torch.sigmoid(self.gate_proj(xh_mixed)).chunk(2, dim=-1)

        xh_reset = torch.cat([x_t, r * h_prev], dim=-1)
        xh_reset_mixed = (1.0 - gamma) * xh_reset + gamma * torch.matmul(adj_cast, xh_reset)
        c = torch.tanh(self.cand_proj(xh_reset_mixed))
        return u * h_prev + (1.0 - u) * c


class _HorizonTemporalCrossAttention(nn.Module):
    """Per-horizon cross-attention: H learned horizon queries attend over L GRU states."""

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
            context : (B, H, N, C) distinct temporal context per forecast hour
            weights : (B, H, L, N) attention probabilities summing to 1 along L
        """
        keys = self.key_proj(states).float()  # (B, L, N, D_a)
        queries = self.horizon_queries.float()  # (H, D_a)
        energy = torch.einsum("hd,blnd->bhln", queries, keys) * self.scale  # (B, H, L, N)
        alpha = F.softmax(energy, dim=2)
        context = torch.einsum("bhln,blnc->bhnc", alpha, states.float()).to(dtype=states.dtype)
        return context, alpha.to(dtype=states.dtype)


class A3TGCN(nn.Module):
    """
    Attention Temporal Graph Convolutional Network for Seoul Metro station-line
    boarding demand forecasting (`(B, L, N, F) -> (B, H, N)`).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        gcn_hidden: int = 64,
        gru_hidden: int = 128,
        num_layers: int = 1,
        attn_dim: int = 64,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
        horizon_emb_dim: int = 16,
        use_residual_anchor: bool = True,
        anchor_channel: int = 2,
        use_holiday_bypass: bool = True,
        holiday_channel: int = -1,
        supports: list[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.gcn_hidden = int(gcn_hidden)
        self.gru_hidden = int(gru_hidden)
        self.num_layers = int(num_layers)
        self.attn_dim = int(attn_dim)
        self.dropout_p = float(dropout)
        self.station_emb_dim = int(station_emb_dim)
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

        if supports is None:
            # Placeholder buffer so `load_best_checkpoint(..., model_cls=A3TGCN)`
            # can instantiate from JSON `model_kwargs` and populate `adj` via `load_state_dict`.
            adj_init = torch.zeros((self.num_nodes, self.num_nodes), dtype=torch.float32)
        elif isinstance(supports, (list, tuple)):
            if len(supports) != 1:
                raise ValueError(f"A3TGCN expects exactly 1 normalized support matrix, got {len(supports)}")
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
        self.horizon_emb = (
            nn.Embedding(self.horizon, self.horizon_emb_dim)
            if self.horizon_emb_dim > 0
            else None
        )

        total_in = self.in_features + self.station_emb_dim
        self.spatial_encoder = _SpatialGCNEncoder(
            in_dim=total_in,
            hidden_dim=self.gcn_hidden,
            dropout=self.dropout_p,
        )

        self.tgcn_cells = nn.ModuleList(
            [
                _TGCNCell(
                    input_dim=self.gcn_hidden if layer_idx == 0 else self.gru_hidden,
                    hidden_dim=self.gru_hidden,
                )
                for layer_idx in range(self.num_layers)
            ]
        )
        self.layer_drop = nn.Dropout(self.dropout_p) if self.num_layers > 1 else nn.Identity()
        self.seq_norm = nn.LayerNorm(self.gru_hidden)

        self.temporal_attn = _HorizonTemporalCrossAttention(
            hidden_dim=self.gru_hidden,
            attn_dim=self.attn_dim,
            horizon=self.horizon,
        )

        # Per-horizon decoder inputs:
        #   [horizon_context (C), h_last (C), ego_skip (gcn_hidden),
        #    horizon_emb (H_emb), anchor_h (0/1), target_holiday_h (0/1)]
        ego_skip_dim = self.gcn_hidden if self.horizon <= self.lookback else 0
        bypass_dim = (1 if self.use_residual_anchor else 0) + (1 if self.use_holiday_bypass else 0)
        head_in = self.gru_hidden * 2 + ego_skip_dim + self.horizon_emb_dim + bypass_dim

        self.head_norm = nn.LayerNorm(head_in)
        self.head_fc1 = nn.Linear(head_in, self.gru_hidden)
        self.head_drop = nn.Dropout(self.dropout_p)
        self.head_out = nn.Linear(self.gru_hidden, 1)

        if self.use_residual_anchor:
            # Start near zero residual so Epoch 0 stays close to the strong 7-day anchor
            # while maintaining crisp FP16/FP32 gradients across all upstream layers from batch 1.
            nn.init.normal_(self.head_out.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.head_out.bias)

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

        x_raw = x
        if self.station_emb is not None:
            node_ids = torch.arange(num_nodes, device=x.device)
            emb = self.station_emb(node_ids)  # (N, emb_dim)
            emb = emb.view(1, 1, num_nodes, self.station_emb_dim).expand(bsz, lookback, -1, -1)
            x_in = torch.cat([x_raw, emb], dim=-1)
        else:
            x_in = x_raw

        seq, ego_seq = self.spatial_encoder(x_in, self.adj)  # (B, L, N, gcn_hidden) each

        for layer_idx, cell in enumerate(self.tgcn_cells):
            h = torch.zeros(
                (bsz, num_nodes, self.gru_hidden),
                device=seq.device,
                dtype=seq.dtype,
            )
            layer_states = []
            for tau in range(lookback):
                h = cell(seq[:, tau, :, :], h, self.adj)
                layer_states.append(h)
            seq = torch.stack(layer_states, dim=1)  # (B, L, N, gru_hidden)
            if layer_idx < self.num_layers - 1:
                seq = self.layer_drop(seq)

        seq = self.seq_norm(seq)
        context, alpha = self.temporal_attn(seq)  # (B, H, N, C), (B, H, L, N)
        h_last = seq[:, -1:, :, :].expand(-1, self.horizon, -1, -1)  # (B, H, N, C)

        dec_parts = [context, h_last]
        if self.horizon <= self.lookback:
            # Unmixed ego features aligned slot-for-slot with each forecast hour h
            dec_parts.append(ego_seq[:, : self.horizon, :, :])
        if self.horizon_emb is not None:
            h_ids = torch.arange(self.horizon, device=x_raw.device)
            h_emb = self.horizon_emb(h_ids).view(1, self.horizon, 1, self.horizon_emb_dim)
            dec_parts.append(h_emb.expand(bsz, -1, num_nodes, -1).to(dtype=context.dtype))

        anchor = None
        if self.use_residual_anchor:
            anchor = x_raw[:, : self.horizon, :, self.anchor_channel]  # (B, H, N)
            dec_parts.append(anchor.unsqueeze(-1).to(dtype=context.dtype))
        if self.use_holiday_bypass:
            target_hol = x_raw[:, : self.horizon, :, self.holiday_channel : self.holiday_channel + 1]
            dec_parts.append(target_hol.to(dtype=context.dtype))

        fused = torch.cat(dec_parts, dim=-1)  # (B, H, N, head_in)
        delta = self.head_out(self.head_drop(F.gelu(self.head_fc1(self.head_norm(fused))))).squeeze(-1)

        out = (anchor.to(dtype=delta.dtype) + delta) if anchor is not None else delta
        if return_attention:
            return out, alpha
        return out
