"""
Phase 4 — STGNN Track 4 (Hybrid Multi-Graph Champion Suite): Graph WaveNet.

Implements pure Wu et al. (IJCAI 2019) adapted for fast, bottleneck-free 1-day multi-step
Seoul Metro boarding demand prediction (`L=19 -> H=19` or `H=3`) across all 4 Hybrid presets:
  - Hybrid 1 (`hybrid_dist_sim`)  : `A_dist + A_sim_train` (4 static bidirectional supports)
  - Hybrid 2 (`hybrid_dist_adp`)  : `A_dist + A_adp` (2 static + 1 directed adaptive)
  - Hybrid 3 (`hybrid_triple`)    : `A_dist + A_sim_train + A_adp` (4 static + 1 directed adaptive)
  - Hybrid 5 (`hybrid_multiphys`) : `A_track + A_transfer + A_walk` (6 static bidirectional supports)

Key Design & Zero-Bottleneck Engineering:
  1. 8 Parallel Gated Dilated Causal 1D TCN Layers (`dilations = (1, 2, 4, 2, 1, 2, 4, 2)`,
     `kernel_size = 2`) giving an EXACT receptive field of `19` hours (100% of `L=19`!) with
     zero Python time-loops and zero future-within-window leakage.
  2. Parallel Multi-Graph Bidirectional Diffusion (`_MultiGraphDiffusionConv`):
       - Preserves unmixed ego `X` (`k=0`) to prevent mega-hub over-smoothing (e.g., Gangnam).
       - Precomputes all static support powers `[P_0^1..K, ..., P_{S-1}^1..K]` into ONE
         contiguous bank (`_static_diff_bank`) so all static graph hops run in ONE single
         Tensor-Core 2D GEMM (zero `torch.einsum` overhead!).
       - Optionally appends directed self-learned adaptive adjacency
         `A_adp = Softmax(ReLU(E1 @ E2^T))` (`E1, E2` of shape `(266, apt_dim)`) computed
         once per forward pass in `fp32` for AMP stability.
  3. Native NCHW `nn.BatchNorm2d` inside every WaveNet block (zero `permute` memory copies).
  4. Fast native `1x1` skip-connection head operating on `(B, C, N, 1)` (`17k` tokens @ `bs=64`,
     **NO heavy 4D cross-attention!**) + **Residual 7-Day Anchor Forecasting** (`y_hat = anchor_7d + delta`)
     + lightweight `< 0.1 ms` exogenous `target_is_kr_holiday` linear skip (`[hol, hol * anchor_7d]`).
  5. `TwoPhaseEarlyStopper` (warmup=20, min_delta=0.10 pax, patience=10) + interpretability
     helpers (`get_adaptive_matrix()`, `get_support_filter_norms()`).

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32 (or F=10 when `use_alighting=False`)
  - Output `y_hat` : (B, H=19, N=266)       float32 (normalized Boarding ONLY; supports H=3)
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoPhaseEarlyStopper:
    """
    Phase 4 Two-Phase Early Stopping tracker:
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
        """Update tracker after an epoch; returns `(saved_new_best, should_stop, improved_tag)`."""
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
        return {
            "warmup_epochs": self.warmup_epochs,
            "min_delta": self.min_delta,
            "patience": self.patience,
            "best_val_mae": self.best_val_mae,
            "es_best_val_mae": self.es_best_val_mae,
            "epochs_no_improve": self.epochs_no_improve,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best_val_mae = float(state.get("best_val_mae", self.best_val_mae))
        self.es_best_val_mae = float(state.get("es_best_val_mae", self.best_val_mae))
        self.epochs_no_improve = int(state.get("epochs_no_improve", 0))


def _build_static_diffusion_bank(supports: torch.Tensor, order: int) -> torch.Tensor:
    """
    Precompute concatenated transposed power bank `[P_0^1.T..P_0^K.T, ..., P_{S-1}^1.T..P_{S-1}^K.T]`
    of shape `(N, S_hops * N)` where `S_hops = num_static_supports * order`.

    Enables computing ALL static multi-graph hops over `(B, C, N, L)` in ONE contiguous
    Tensor-Core 2D GEMM: `(B * C * L, N) @ static_bank -> (B * C * L, S_hops * N)`.
    """
    num_supports, num_nodes, _ = supports.shape
    if order == 0 or num_supports == 0:
        return torch.empty((num_nodes, 0), dtype=supports.dtype, device=supports.device)

    mats: list[torch.Tensor] = []
    for s in range(num_supports):
        p = supports[s].float()
        cur = p
        mats.append(cur.t().contiguous())
        for _ in range(1, order):
            cur = torch.matmul(cur, p)
            mats.append(cur.t().contiguous())
    return torch.cat(mats, dim=1).contiguous()


class _MultiGraphDiffusionConv(nn.Module):
    """
    Parallel K-hop Multi-Graph Diffusion Convolution (Wu et al., IJCAI 2019).

    Fuses unmixed ego `X` (`k=0`), all precomputed static support hops (`_static_diff_bank`),
    and optional directed adaptive support hops (`A_adp^1..K`) via a single 1x1 `Conv2d`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_static_supports: int,
        use_adaptive: bool = False,
        order: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if order < 0:
            raise ValueError(f"order must be >= 0, got {order}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_static_supports = int(num_static_supports)
        self.use_adaptive = bool(use_adaptive)
        self.order = int(order)

        self.num_static_hops = self.num_static_supports * self.order
        self.num_adp_hops = self.order if self.use_adaptive else 0
        self.num_matrices = 1 + self.num_static_hops + self.num_adp_hops

        self.mlp = nn.Conv2d(self.in_channels * self.num_matrices, self.out_channels, kernel_size=(1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        static_bank: torch.Tensor,
        adp_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x           : (B, C_in, N, L)
            static_bank : (N, num_static_hops * N) precomputed transposed static power bank
            adp_t       : optional (N, N) transposed adaptive adjacency `A_adp.T`
        Returns:
            out         : (B, C_out, N, L)
        """
        bsz, channels, num_nodes, seq_len = x.shape
        # Slice 0 is always unmixed ego `x` (protects mega-hubs from over-smoothing!)
        parts: list[torch.Tensor] = [x]

        if self.num_static_hops > 0:
            bank = static_bank if static_bank.dtype == x.dtype else static_bank.to(dtype=x.dtype)
            # (B, C, N, L) -> (B, C, L, N) -> (B*C*L, N) @ (N, S_hops*N) -> (B, S_hops*C, N, L)
            x_flat = x.permute(0, 1, 3, 2).reshape(bsz * channels * seq_len, num_nodes)
            diff = torch.matmul(x_flat, bank)
            diff = (
                diff.view(bsz, channels, seq_len, self.num_static_hops, num_nodes)
                .permute(0, 3, 1, 4, 2)
                .reshape(bsz, self.num_static_hops * channels, num_nodes, seq_len)
            )
            parts.append(diff)

        if self.use_adaptive and self.order > 0:
            if adp_t is None:
                raise RuntimeError("use_adaptive=True requires `adp_t` to be provided.")
            at = adp_t if adp_t.dtype == x.dtype else adp_t.to(dtype=x.dtype)
            # Keep node dim last during repeated hops to avoid extra permutes
            cur = x.permute(0, 1, 3, 2)  # (B, C, L, N)
            for _ in range(self.order):
                cur = torch.matmul(cur, at)
                parts.append(cur.permute(0, 1, 3, 2))  # (B, C, N, L)

        h = torch.cat(parts, dim=1)
        return self.dropout(self.mlp(h))


class _WaveNetLayer(nn.Module):
    """Single Graph WaveNet layer: Gated Dilated Causal TCN + Skip + Multi-Graph Diffusion + BN2d."""

    def __init__(
        self,
        residual_channels: int,
        dilation_channels: int,
        skip_channels: int,
        kernel_size: int,
        dilation: int,
        num_static_supports: int,
        use_adaptive: bool,
        diffusion_order: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pad_left = (int(kernel_size) - 1) * int(dilation)

        # Fused filter + gate dilated causal 1D convolution along time axis (dim=-1)
        self.tcn_conv = nn.Conv2d(
            in_channels=residual_channels,
            out_channels=2 * dilation_channels,
            kernel_size=(1, int(kernel_size)),
            dilation=(1, int(dilation)),
            padding=0,
        )
        self.skip_conv = nn.Conv2d(residual_channels, skip_channels, kernel_size=(1, 1))
        self.gconv = _MultiGraphDiffusionConv(
            in_channels=dilation_channels,
            out_channels=residual_channels,
            num_static_supports=num_static_supports,
            use_adaptive=use_adaptive,
            order=diffusion_order,
            dropout=dropout,
        )
        # Native NCHW BatchNorm2d — cuDNN-fused, ZERO permute memory copies!
        self.bn = nn.BatchNorm2d(residual_channels)

    def forward(
        self,
        x: torch.Tensor,
        static_bank: torch.Tensor,
        adp_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        True Wu et al. (IJCAI 2019) unpadded causal pyramid:
          - Temporal length shrinks by `pad_left = (k - 1) * d` each layer (`19 -> 18 -> ... -> 1`),
            cutting spatial diffusion FLOPs & VRAM by 2x vs. full-length padding.
          - Skip connection projects ONLY the final causal slice `x_next[..., -1:]` (`19x` less skip VRAM!).
        Args:
            x : (B, C_res, N, L_in)
        Returns:
            x_next : (B, C_res, N, L_out)
            skip   : (B, C_skip, N, 1)
        """
        filt, gate = self.tcn_conv(x).chunk(2, dim=1)
        h = torch.tanh(filt) * torch.sigmoid(gate)

        h_spatial = self.gconv(h, static_bank, adp_t=adp_t)
        # Align residual to the rightmost valid causal time steps of `h_spatial`
        residual = x[:, :, :, -h_spatial.shape[-1] :]
        x_next = self.bn(residual + h_spatial)
        # Emit final causal step into skip highway (all 8 layers active, L=1!)
        skip = self.skip_conv(x_next[:, :, :, -1:])
        return x_next, skip


class GraphWaveNet(nn.Module):
    """
    Graph WaveNet (Wu et al., IJCAI 2019) for Seoul Metro station-line boarding demand
    forecasting (`(B, L, N, F) -> (B, H, N)`), supporting all 4 Hybrid graph modes.
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 128,
        end_channels: int = 256,
        kernel_size: int = 2,
        dilations: Sequence[int] = (1, 2, 4, 2, 1, 2, 4, 2),
        diffusion_order: int = 2,
        num_static_supports: int = 2,
        use_adaptive: bool = True,
        apt_dim: int = 10,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
        use_residual_anchor: bool = True,
        anchor_channel: int = 2,
        use_holiday_bypass: bool = True,
        holiday_channel: int = -1,
        supports: list[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        if len(dilations) < 1:
            raise ValueError("dilations must be a non-empty sequence of positive ints.")
        if diffusion_order < 0:
            raise ValueError(f"diffusion_order must be >= 0, got {diffusion_order}")

        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.residual_channels = int(residual_channels)
        self.dilation_channels = int(dilation_channels)
        self.skip_channels = int(skip_channels)
        self.end_channels = int(end_channels)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(d) for d in dilations)
        self.receptive_field = 1 + sum((self.kernel_size - 1) * d for d in self.dilations)
        self.diffusion_order = int(diffusion_order)
        self.use_adaptive = bool(use_adaptive)
        self.apt_dim = int(apt_dim)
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

        # Register static supports as a persistent buffer so `load_best_checkpoint(..., model_cls=GraphWaveNet)`
        # works cleanly when instantiated from JSON `model_kwargs` (`supports=None`).
        if supports is None:
            self.num_static_supports = int(num_static_supports)
            sup_init = torch.zeros((self.num_static_supports, self.num_nodes, self.num_nodes), dtype=torch.float32)
        elif isinstance(supports, (list, tuple)):
            if len(supports) == 0:
                self.num_static_supports = 0
                sup_init = torch.zeros((0, self.num_nodes, self.num_nodes), dtype=torch.float32)
            else:
                sup_init = torch.stack([s.detach().clone().float() for s in supports], dim=0)
                self.num_static_supports = int(sup_init.shape[0])
        else:
            sup_tensor = supports.detach().clone().float()
            if sup_tensor.ndim == 2:
                sup_tensor = sup_tensor.unsqueeze(0)
            elif sup_tensor.ndim != 3:
                raise ValueError(f"Expected 2D or 3D supports tensor, got shape {tuple(sup_tensor.shape)}")
            sup_init = sup_tensor
            self.num_static_supports = int(sup_init.shape[0])

        if sup_init.shape[1:] != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"Expected support shape (*, {self.num_nodes}, {self.num_nodes}), got {tuple(sup_init.shape)}"
            )
        if self.num_static_supports == 0 and not self.use_adaptive:
            raise ValueError("GraphWaveNet requires at least 1 static support or `use_adaptive=True`.")

        self.register_buffer("supports", sup_init)
        self.register_buffer(
            "_static_diff_bank",
            _build_static_diffusion_bank(sup_init, self.diffusion_order),
            persistent=False,
        )
        self.register_buffer("_node_ids", torch.arange(self.num_nodes, dtype=torch.long), persistent=False)
        self.register_load_state_dict_post_hook(self._sync_static_bank_after_load)

        # Directed self-adaptive adjacency embeddings: A_adp = Softmax(ReLU(E1 @ E2^T))
        if self.use_adaptive:
            self.nodevec1 = nn.Parameter(torch.empty(self.num_nodes, self.apt_dim))
            self.nodevec2 = nn.Parameter(torch.empty(self.num_nodes, self.apt_dim))
            nn.init.xavier_uniform_(self.nodevec1)
            nn.init.xavier_uniform_(self.nodevec2)
        else:
            self.register_parameter("nodevec1", None)
            self.register_parameter("nodevec2", None)

        self.station_emb = (
            nn.Embedding(self.num_nodes, self.station_emb_dim)
            if self.station_emb_dim > 0
            else None
        )

        total_in = self.in_features + self.station_emb_dim
        self.start_conv = nn.Conv2d(total_in, self.residual_channels, kernel_size=(1, 1))

        self.layers = nn.ModuleList(
            [
                _WaveNetLayer(
                    residual_channels=self.residual_channels,
                    dilation_channels=self.dilation_channels,
                    skip_channels=self.skip_channels,
                    kernel_size=self.kernel_size,
                    dilation=d,
                    num_static_supports=self.num_static_supports,
                    use_adaptive=self.use_adaptive,
                    diffusion_order=self.diffusion_order,
                    dropout=self.dropout_p,
                )
                for d in self.dilations
            ]
        )

        # Wu et al. native 1x1 output head operating on `(B, skip_channels, N, 1)` (17k tokens — zero cross-attention!)
        self.end_conv_1 = nn.Conv2d(self.skip_channels, self.end_channels, kernel_size=(1, 1))
        self.end_drop = nn.Dropout(self.dropout_p)
        self.end_conv_2 = nn.Conv2d(self.end_channels, self.horizon, kernel_size=(1, 1))

        if self.use_residual_anchor:
            # Start near the 7-day anchor while preserving crisp AMP/FP32 gradients from batch 1
            nn.init.normal_(self.end_conv_2.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.end_conv_2.bias)

        # Lightweight < 0.1 ms exogenous holiday skip (exact 0 on non-holidays!)
        if self.use_holiday_bypass:
            hol_in = 2 if self.use_residual_anchor else 1
            self.holiday_skip = nn.Linear(hol_in, 1, bias=False)
            nn.init.normal_(self.holiday_skip.weight, mean=0.0, std=0.01)
        else:
            self.holiday_skip = None

    @staticmethod
    def _sync_static_bank_after_load(module: "GraphWaveNet", incompatible_keys: Any) -> None:
        """Keep non-persistent `_static_diff_bank` synchronized whenever `load_state_dict` updates `supports`."""
        del incompatible_keys
        rebuilt = _build_static_diffusion_bank(module.supports, module.diffusion_order).to(
            device=module._static_diff_bank.device,
            dtype=module._static_diff_bank.dtype,
        )
        module._static_diff_bank.copy_(rebuilt)

    def get_adaptive_matrix(self) -> torch.Tensor | None:
        """Compute directed (N, N) row-normalized adaptive adjacency Softmax(ReLU(E1 @ E2^T))."""
        if not self.use_adaptive or self.nodevec1 is None or self.nodevec2 is None:
            return None
        logits = F.relu(torch.matmul(self.nodevec1.float(), self.nodevec2.float().t()))
        return F.softmax(logits, dim=-1)

    @torch.no_grad()
    def get_support_filter_norms(self, support_names: Sequence[str] | None = None) -> dict[str, float]:
        """
        Interpretability helper: compute mean RMS weight norm per diffusion slice
        (`ego_k0`, each static support `k1..K`, and `A_adp_k1..K`) averaged across all WaveNet layers.
        """
        if support_names is not None and len(support_names) != self.num_static_supports:
            raise ValueError(
                f"Expected {self.num_static_supports} support_names, got {len(support_names)}"
            )
        labels = ["ego_k0"]
        for s in range(self.num_static_supports):
            sname = support_names[s] if support_names is not None else f"sup{s}"
            for k in range(1, self.diffusion_order + 1):
                labels.append(f"{sname}_k{k}")
        if self.use_adaptive:
            for k in range(1, self.diffusion_order + 1):
                labels.append(f"adp_k{k}")

        acc: dict[str, list[float]] = {lbl: [] for lbl in labels}
        for layer in self.layers:
            gconv = layer.gconv
            w = gconv.mlp.weight.detach().float()  # (out_ch, num_matrices * in_ch, 1, 1)
            in_c = gconv.in_channels
            for idx, lbl in enumerate(labels):
                w_slice = w[:, idx * in_c : (idx + 1) * in_c, :, :]
                acc[lbl].append(float(torch.sqrt(torch.mean(w_slice * w_slice)).item()))
        return {lbl: round(sum(vals) / max(1, len(vals)), 6) for lbl, vals in acc.items()}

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

        x_raw = x
        if self.station_emb is not None:
            emb = self.station_emb(self._node_ids).view(1, 1, num_nodes, self.station_emb_dim)
            emb = emb.expand(bsz, lookback, -1, -1).to(dtype=x_raw.dtype)
            x_in = torch.cat([x_raw, emb], dim=-1)
        else:
            x_in = x_raw

        # (B, L, N, F_total) -> (B, F_total, N, L) -> (B, C_res, N, L)
        h = self.start_conv(x_in.permute(0, 3, 2, 1))
        # If lookback < receptive_field (e.g. shorter custom lookback), left-pad cleanly so pyramid ends at L >= 1
        if h.shape[-1] < self.receptive_field:
            h = F.pad(h, (self.receptive_field - h.shape[-1], 0, 0, 0))

        adp_t = None
        if self.use_adaptive:
            adp = self.get_adaptive_matrix()
            assert adp is not None
            adp_t = adp.to(dtype=h.dtype).t().contiguous()

        static_bank = self._static_diff_bank
        skip_sum: torch.Tensor | None = None
        for layer in self.layers:
            h, skip = layer(h, static_bank, adp_t=adp_t)
            skip_sum = skip if skip_sum is None else (skip_sum + skip)

        assert skip_sum is not None
        # Each layer already emitted its final causal slice `(B, skip_ch, N, 1)`
        out = F.relu(skip_sum)
        out = self.end_drop(F.relu(self.end_conv_1(out)))
        delta = self.end_conv_2(out).squeeze(-1)  # (B, H, N)

        anchor = None
        if self.use_residual_anchor:
            anchor = x_raw[:, : self.horizon, :, self.anchor_channel].to(dtype=delta.dtype)
            y_hat = anchor + delta
        else:
            y_hat = delta

        if self.holiday_skip is not None:
            hol = x_raw[:, : self.horizon, :, self.holiday_channel].to(dtype=y_hat.dtype)
            if anchor is not None:
                hol_feats = torch.stack([hol, hol * anchor], dim=-1)  # (B, H, N, 2)
            else:
                hol_feats = hol.unsqueeze(-1)  # (B, H, N, 1)
            y_hat = y_hat + self.holiday_skip(hol_feats).squeeze(-1)

        return y_hat
