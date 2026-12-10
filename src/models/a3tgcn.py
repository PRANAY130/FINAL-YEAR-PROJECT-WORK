"""
Phase 4 — STGNN Track 2A: Attention Temporal Graph Convolutional Network (A3T-GCN).

Implements Bai et al. (ISPRS IJGI 2021) adapted for direct 1-day multi-step
Seoul Metro boarding demand prediction (`L=19 -> H=19` or `H=3`), combining:
  1. Per-step 2-layer Spatial GCN over symmetrically normalized `A_dist`
     (`A_hat = D_tilde^(-1/2) (A + I) D_tilde^(-1/2)`)
  2. Graph-conditioned recurrent GRU cell (T-GCN) across all `L` lookback slots
  3. Global Temporal Soft Attention over `[h_1, ..., h_L]` to recall earlier
     within-day surges (e.g., morning alighting driving evening boarding)
  4. Direct multi-step output projection `(B, N, 2*C) -> (B, H, N)`

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32
  - Output `y_hat` : (B, H=19, N=266)       float32  (normalized Boarding ONLY)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SpatialGCNEncoder(nn.Module):
    """Two-layer spectral GCN applied across all time steps in parallel."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x   : (B, L, N, in_dim)
            adj : (N, N) symmetrically normalized adjacency matrix
        Returns:
            out : (B, L, N, hidden_dim)
        """
        adj_cast = adj.to(dtype=x.dtype)
        h = torch.einsum("nm,blmd->blnd", adj_cast, x)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        h = torch.einsum("nm,blmd->blnd", adj_cast, h)
        h = F.relu(self.fc2(h))
        return self.norm(h)


class _TGCNCell(nn.Module):
    """Graph-conditioned GRU cell mixing spatial neighbors at every recurrent step."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        cat_dim = int(input_dim) + self.hidden_dim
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
        xh = torch.cat([x_t, h_prev], dim=-1)
        xh_graph = torch.einsum("nm,bmd->bnd", adj_cast, xh)
        u, r = torch.sigmoid(self.gate_proj(xh_graph)).chunk(2, dim=-1)

        xh_reset = torch.cat([x_t, r * h_prev], dim=-1)
        xh_reset_graph = torch.einsum("nm,bmd->bnd", adj_cast, xh_reset)
        c = torch.tanh(self.cand_proj(xh_reset_graph))
        return u * h_prev + (1.0 - u) * c


class _GlobalTemporalAttention(nn.Module):
    """Computes per-station attention weights alpha_1..alpha_L over GRU states."""

    def __init__(self, hidden_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            states : (B, L, N, C)
        Returns:
            context : (B, N, C)
            weights : (B, L, N) attention probabilities summing to 1 along L
        """
        energy = self.score(torch.tanh(self.proj(states))).squeeze(-1)  # (B, L, N)
        alpha = F.softmax(energy.float(), dim=1).to(dtype=states.dtype)
        context = torch.sum(alpha.unsqueeze(-1) * states, dim=1)  # (B, N, C)
        return context, alpha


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
        gru_hidden: int = 64,
        num_layers: int = 1,
        attn_dim: int = 64,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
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

        self.temporal_attn = _GlobalTemporalAttention(
            hidden_dim=self.gru_hidden,
            attn_dim=self.attn_dim,
        )

        head_in = self.gru_hidden * 2
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, self.gru_hidden),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.gru_hidden, self.horizon),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x                : (B, L, N, F)
            return_attention : if True, also return temporal attention weights (B, L, N)
        Returns:
            y_hat : (B, H, N) normalized Boarding predictions
        """
        bsz, lookback, num_nodes, in_feats = x.shape
        if lookback != self.lookback or num_nodes != self.num_nodes or in_feats != self.in_features:
            raise ValueError(
                f"Expected x with shape (B, {self.lookback}, {self.num_nodes}, {self.in_features}), "
                f"got {tuple(x.shape)}"
            )

        if self.station_emb is not None:
            node_ids = torch.arange(num_nodes, device=x.device)
            emb = self.station_emb(node_ids)  # (N, emb_dim)
            emb = emb.view(1, 1, num_nodes, self.station_emb_dim).expand(bsz, lookback, -1, -1)
            x = torch.cat([x, emb], dim=-1)

        seq = self.spatial_encoder(x, self.adj)  # (B, L, N, gcn_hidden)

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

        context, alpha = self.temporal_attn(seq)  # (B, N, C), (B, L, N)
        h_last = seq[:, -1, :, :]                  # (B, N, C)
        fused = torch.cat([context, h_last], dim=-1)

        out = self.head(fused).permute(0, 2, 1).contiguous()  # (B, H, N)
        if return_attention:
            return out, alpha
        return out
