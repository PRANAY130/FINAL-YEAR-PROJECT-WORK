"""
Phase 4 — STGNN Track 3 (Directional Diffusion): Diffusion Convolutional Recurrent Neural Network (DCRNN).

Implements pure Li et al. (ICLR 2018) adapted for direct 1-day multi-step Seoul Metro
boarding demand prediction (`L=19 -> H=19` or `H=3`), combining:
  1. Bidirectional K-Step Random-Walk Graph Diffusion (`_DiffusionGraphConv`) over
     `load_graphs(mode="dist", norm="bidirectional")` (`[P_fwd, P_bwd]`):
       - Order k=0 keeps unmixed ego `X` (preventing mega-hub over-smoothing under global Z-score scaling)
       - Orders k=1..K precompute `[P_fwd^1..K, P_bwd^1..K]` into a single contiguous bank so all
         diffusion hops execute in ONE fused Tensor-Core 2D GEMM per gate (zero `torch.einsum` overhead)
  2. Multi-Layer Diffusion Convolutional GRU (`_DCGRUCell`) Encoder–Decoder (Seq2Seq)
     with per-sample Inverse-Sigmoid Scheduled Sampling (`compute_teacher_forcing_ratio`)
  3. Phase 4 lightweight accuracy-preserving upgrades (ZERO cross-attention, preserving pure DCRNN identity):
       - Residual 7-Day Anchor Forecasting (`y_hat = anchor_7d + delta`) using target-aligned
         `boarding_last_week` (`[t-133 .. t-115]`)
       - Slot-aligned exogenous decoder inputs `x[:, h, :, :]` (strictly observed `< t` + known calendar)
       - Lightweight `< 0.1 ms` exogenous `target_is_kr_holiday` linear skip (`[hol, hol * anchor_7d]`)
  4. `TwoPhaseEarlyStopper` matching `PHASE4_MODELING_PLAN.md` (warmup=20, min_delta=0.10 pax, patience=10)

Contract:
  - Input  `x`     : (B, L=19, N=266, F=11) float32 (or F=10 when `use_alighting=False`)
  - Output `y_hat` : (B, H=19, N=266)       float32 (normalized Boarding ONLY; supports H=3)
  - Inference calls `model(x)` with zero extra args (`labels=None, teacher_forcing_ratio=0.0`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_teacher_forcing_ratio(batches_seen: int, cl_decay_steps: float) -> float:
    """
    Inverse-sigmoid curriculum decay from Li et al. (ICLR 2018):
        epsilon(i) = tau / (tau + exp(i / tau))
    Returns 0.0 safely when `cl_decay_steps <= 0` or `i / tau` grows large (no OverflowError).
    """
    if cl_decay_steps <= 0.0:
        return 0.0
    ratio = float(max(0, int(batches_seen))) / float(cl_decay_steps)
    if ratio > 50.0:
        return 0.0
    return float(cl_decay_steps / (cl_decay_steps + math.exp(ratio)))


class TwoPhaseEarlyStopper:
    """
    Phase 4 Two-Phase Early Stopping tracker:
      - Always saves best checkpoint weights on ANY strict `val_mae < best_val_mae` drop.
      - Epochs `1..warmup_epochs`: resets `epochs_no_improve = 0` on any strict drop
        (protects DCRNN while Scheduled Sampling anneals toward pure autoregressive decoding).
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


def _build_diffusion_bank(supports: torch.Tensor, max_diffusion_step: int) -> torch.Tensor:
    """
    Precompute concatenated transposed power bank `[P_0^1.T, ..., P_0^K.T, P_1^1.T, ..., P_1^K.T]`
    of shape `(N, S * N)` where `S = num_supports * max_diffusion_step`.

    Allows computing all `S` diffusion hops `[P_s^k @ X]` for `(B, N, C)` in ONE single
    contiguous Tensor-Core 2D GEMM: `(B * C, N) @ diff_bank -> (B * C, S * N)`.
    """
    num_supports, num_nodes, _ = supports.shape
    if max_diffusion_step == 0 or num_supports == 0:
        return torch.empty((num_nodes, 0), dtype=supports.dtype, device=supports.device)

    mats: list[torch.Tensor] = []
    for s in range(num_supports):
        p = supports[s].float()
        cur = p
        mats.append(cur.t().contiguous())
        for _ in range(1, max_diffusion_step):
            cur = torch.matmul(cur, p)
            mats.append(cur.t().contiguous())
    return torch.cat(mats, dim=1).contiguous()


class _DiffusionGraphConv(nn.Module):
    """
    Fast K-step bidirectional diffusion graph convolution over precomputed support powers.

    Concatenates unmixed ego `X` (k=0) with all multi-hop random-walk diffusions
    `[P_fwd^1 X, ..., P_fwd^K X, P_bwd^1 X, ..., P_bwd^K X]` and projects via `nn.Linear`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_supports: int = 2,
        max_diffusion_step: int = 2,
    ) -> None:
        super().__init__()
        if max_diffusion_step < 0:
            raise ValueError(f"max_diffusion_step must be >= 0, got {max_diffusion_step}")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.num_supports = int(num_supports)
        self.max_diffusion_step = int(max_diffusion_step)
        self.num_hops_total = self.num_supports * self.max_diffusion_step
        self.num_matrices = 1 + self.num_hops_total
        self.proj = nn.Linear(self.in_dim * self.num_matrices, self.out_dim)

    def forward(self, x: torch.Tensor, diff_bank: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x         : (B, N, in_dim)
            diff_bank : (N, S * N) precomputed transposed diffusion power bank
        Returns:
            out       : (B, N, out_dim)
        """
        if self.num_hops_total == 0:
            return self.proj(x)

        bsz, num_nodes, channels = x.shape
        bank = diff_bank if diff_bank.dtype == x.dtype else diff_bank.to(dtype=x.dtype)

        # (B, N, C) -> (B * C, N) @ (N, S * N) -> (B, C, S, N) -> (B, N, S * C)
        x_flat = x.permute(0, 2, 1).reshape(bsz * channels, num_nodes)
        diffused = torch.matmul(x_flat, bank)
        diffused = (
            diffused.view(bsz, channels, self.num_hops_total, num_nodes)
            .permute(0, 3, 2, 1)
            .reshape(bsz, num_nodes, self.num_hops_total * channels)
        )
        # Keep unmixed ego `x` in slice 0 followed by all directional hops
        h = torch.cat([x, diffused], dim=-1)
        return self.proj(h)


class _DCGRUCell(nn.Module):
    """Diffusion Convolutional GRU Cell replacing linear gates with bidirectional graph diffusion."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_supports: int = 2,
        max_diffusion_step: int = 2,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        cat_dim = self.input_dim + self.hidden_dim

        self.gate_conv = _DiffusionGraphConv(
            in_dim=cat_dim,
            out_dim=2 * self.hidden_dim,
            num_supports=num_supports,
            max_diffusion_step=max_diffusion_step,
        )
        self.cand_conv = _DiffusionGraphConv(
            in_dim=cat_dim,
            out_dim=self.hidden_dim,
            num_supports=num_supports,
            max_diffusion_step=max_diffusion_step,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        h_prev: torch.Tensor,
        diff_bank: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_t       : (B, N, input_dim)
            h_prev    : (B, N, hidden_dim)
            diff_bank : (N, S * N)
        Returns:
            h_next    : (B, N, hidden_dim)
        """
        xh = torch.cat([x_t, h_prev], dim=-1)
        r_u = torch.sigmoid(self.gate_conv(xh, diff_bank))
        r, u = torch.chunk(r_u, 2, dim=-1)

        xh_reset = torch.cat([x_t, r * h_prev], dim=-1)
        c = torch.tanh(self.cand_conv(xh_reset, diff_bank))
        return u * h_prev + (1.0 - u) * c


class DCRNN(nn.Module):
    """
    Diffusion Convolutional Recurrent Neural Network (Li et al., ICLR 2018) for Seoul Metro
    station-line boarding demand forecasting (`(B, L, N, F) -> (B, H, N)`).
    """

    def __init__(
        self,
        lookback: int = 19,
        in_features: int = 11,
        horizon: int = 19,
        num_nodes: int = 266,
        hidden_dim: int = 64,
        num_layers: int = 2,
        max_diffusion_step: int = 2,
        num_supports: int = 2,
        dropout: float = 0.15,
        station_emb_dim: int = 16,
        use_residual_anchor: bool = True,
        anchor_channel: int = 2,
        use_holiday_bypass: bool = True,
        holiday_channel: int = -1,
        supports: list[torch.Tensor] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if max_diffusion_step < 0:
            raise ValueError(f"max_diffusion_step must be >= 0, got {max_diffusion_step}")

        self.lookback = int(lookback)
        self.in_features = int(in_features)
        self.horizon = int(horizon)
        self.num_nodes = int(num_nodes)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.max_diffusion_step = int(max_diffusion_step)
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

        # Register static bidirectional supports `[P_fwd, P_bwd]` as persistent buffer so
        # `load_best_checkpoint("dcrnn_dist", model_cls=DCRNN)` works cleanly when supports=None.
        if supports is None:
            self.num_supports = int(num_supports)
            sup_init = torch.zeros((self.num_supports, self.num_nodes, self.num_nodes), dtype=torch.float32)
        elif isinstance(supports, (list, tuple)):
            if len(supports) < 1:
                raise ValueError("DCRNN requires at least 1 support matrix when `supports` is provided.")
            sup_list = [s.detach().clone().float() for s in supports]
            sup_init = torch.stack(sup_list, dim=0)
            self.num_supports = int(sup_init.shape[0])
        else:
            sup_tensor = supports.detach().clone().float()
            if sup_tensor.ndim == 2:
                sup_tensor = sup_tensor.unsqueeze(0)
            elif sup_tensor.ndim != 3:
                raise ValueError(f"Expected 2D or 3D supports tensor, got shape {tuple(sup_tensor.shape)}")
            sup_init = sup_tensor
            self.num_supports = int(sup_init.shape[0])

        if sup_init.shape[1:] != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"Expected support shape (*, {self.num_nodes}, {self.num_nodes}), got {tuple(sup_init.shape)}"
            )

        self.register_buffer("supports", sup_init)
        self.register_buffer(
            "_diff_bank",
            _build_diffusion_bank(sup_init, self.max_diffusion_step),
            persistent=False,
        )
        self.register_buffer("_node_ids", torch.arange(self.num_nodes, dtype=torch.long), persistent=False)
        self.register_load_state_dict_post_hook(self._sync_diff_bank_after_load)

        self.station_emb = (
            nn.Embedding(self.num_nodes, self.station_emb_dim)
            if self.station_emb_dim > 0
            else None
        )

        # Encoder: processes [x_tau (F), station_emb (E)] across L lookback hours
        enc_in_dim = self.in_features + self.station_emb_dim
        self.encoder_cells = nn.ModuleList(
            [
                _DCGRUCell(
                    input_dim=enc_in_dim if layer_idx == 0 else self.hidden_dim,
                    hidden_dim=self.hidden_dim,
                    num_supports=self.num_supports,
                    max_diffusion_step=self.max_diffusion_step,
                )
                for layer_idx in range(self.num_layers)
            ]
        )

        # Decoder: processes [prev_y (1), slot-aligned x_h (F), station_emb (E)] across H future hours
        dec_in_dim = 1 + self.in_features + self.station_emb_dim
        self.decoder_cells = nn.ModuleList(
            [
                _DCGRUCell(
                    input_dim=dec_in_dim if layer_idx == 0 else self.hidden_dim,
                    hidden_dim=self.hidden_dim,
                    num_supports=self.num_supports,
                    max_diffusion_step=self.max_diffusion_step,
                )
                for layer_idx in range(self.num_layers)
            ]
        )

        self.layer_drop = nn.Dropout(self.dropout_p) if self.num_layers > 1 else nn.Identity()

        # Per-step native readout head (no cross-attention!)
        self.out_head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 1),
        )
        if self.use_residual_anchor:
            # Start close to the 7-day anchor while preserving crisp gradients from batch 1
            nn.init.normal_(self.out_head[-1].weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.out_head[-1].bias)

        # Lightweight < 0.1 ms exogenous holiday skip matching `agcrn.py` & `stgcn_pure.py`
        if self.use_holiday_bypass:
            hol_in = 2 if self.use_residual_anchor else 1
            self.holiday_skip = nn.Linear(hol_in, 1, bias=False)
            nn.init.normal_(self.holiday_skip.weight, mean=0.0, std=0.01)
        else:
            self.holiday_skip = None

    @staticmethod
    def _sync_diff_bank_after_load(module: "DCRNN", incompatible_keys: Any) -> None:
        """Keep non-persistent `_diff_bank` synchronized whenever `load_state_dict` updates `supports`."""
        del incompatible_keys
        rebuilt = _build_diffusion_bank(module.supports, module.max_diffusion_step).to(
            device=module._diff_bank.device,
            dtype=module._diff_bank.dtype,
        )
        module._diff_bank.copy_(rebuilt)

    @torch.no_grad()
    def get_diffusion_filter_norms(self) -> dict[str, Any]:
        """
        Interpretability helper: compute RMS weight norms per diffusion slice
        (`ego_k0`, `fwd_k1..K`, `bwd_k1..K`) averaged across encoder and decoder DCGRU layers.
        """
        slice_labels = ["ego_k0"]
        for s in range(self.num_supports):
            prefix = "fwd" if s == 0 else ("bwd" if s == 1 else f"sup{s}")
            for k in range(1, self.max_diffusion_step + 1):
                slice_labels.append(f"{prefix}_k{k}")

        summary: dict[str, dict[str, float]] = {}
        for block_name, cells in (("encoder", self.encoder_cells), ("decoder", self.decoder_cells)):
            acc = {lbl: [] for lbl in slice_labels}
            for cell in cells:
                for conv in (cell.gate_conv, cell.cand_conv):
                    w = conv.proj.weight.detach().float()  # (out_dim, num_matrices * in_dim)
                    in_d = conv.in_dim
                    for idx, lbl in enumerate(slice_labels):
                        w_slice = w[:, idx * in_d : (idx + 1) * in_d]
                        acc[lbl].append(float(torch.sqrt(torch.mean(w_slice * w_slice)).item()))
            summary[block_name] = {lbl: round(sum(vals) / max(1, len(vals)), 6) for lbl, vals in acc.items()}
        return summary

    def forward(
        self,
        x: torch.Tensor,
        labels: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        """
        Args:
            x                     : (B, L, N, F)
            labels                : optional (B, H, N) ground-truth normalized Boarding for Scheduled Sampling
            teacher_forcing_ratio : probability in [0, 1] of feeding `labels[:, h-1]` during training
        Returns:
            y_hat : (B, H, N) normalized Boarding predictions
        """
        bsz, lookback, num_nodes, in_feats = x.shape
        if lookback != self.lookback or num_nodes != self.num_nodes or in_feats != self.in_features:
            raise ValueError(
                f"Expected x with shape (B, {self.lookback}, {self.num_nodes}, {self.in_features}), "
                f"got {tuple(x.shape)}"
            )

        diff_bank = self._diff_bank
        if self.station_emb is not None:
            emb_step = self.station_emb(self._node_ids).unsqueeze(0).expand(bsz, -1, -1).to(dtype=x.dtype)  # (B, N, E)
        else:
            emb_step = None

        # --- 1. Seq2Seq Encoder (L sequential steps across stacked DCGRU layers) ---
        enc_states: list[torch.Tensor] = [
            torch.zeros((bsz, num_nodes, self.hidden_dim), device=x.device, dtype=x.dtype)
            for _ in range(self.num_layers)
        ]

        for tau in range(lookback):
            inp = x[:, tau, :, :]
            if emb_step is not None:
                inp = torch.cat([inp, emb_step], dim=-1)
            for layer_idx, cell in enumerate(self.encoder_cells):
                h_next = cell(inp, enc_states[layer_idx], diff_bank)
                enc_states[layer_idx] = h_next
                layer_out = (h_next + inp) if layer_idx > 0 else h_next
                if layer_idx < self.num_layers - 1:
                    inp = self.layer_drop(layer_out)

        # --- 2. Seq2Seq Decoder (H autoregressive steps initialized from encoder final states) ---
        dec_states: list[torch.Tensor] = list(enc_states)
        use_ss = (
            self.training
            and labels is not None
            and float(teacher_forcing_ratio) > 0.0
        )
        tf_prob = float(teacher_forcing_ratio)

        # Start decoder from last observed boarding at `t - 1` (strictly observed, zero leakage)
        prev_y = x[:, -1, :, 0]  # (B, N)
        preds: list[torch.Tensor] = []

        for h in range(self.horizon):
            # Slot-aligned observed/calendar context `x[:, h, :, :]` (same operating hour 1 day & 7 days prior + target holiday)
            x_h = x[:, h, :, :] if h < lookback else x[:, -1, :, :]
            dec_parts = [prev_y.unsqueeze(-1), x_h]
            if emb_step is not None:
                dec_parts.append(emb_step)
            inp = torch.cat(dec_parts, dim=-1)

            layer_out = inp
            for layer_idx, cell in enumerate(self.decoder_cells):
                h_next = cell(inp, dec_states[layer_idx], diff_bank)
                # Keep recurrent GRU state strictly inside bounded [-1, 1] envelope;
                # apply vertical residual skip only to the upward layer output.
                dec_states[layer_idx] = h_next
                layer_out = (h_next + inp) if layer_idx > 0 else h_next
                if layer_idx < self.num_layers - 1:
                    inp = self.layer_drop(layer_out)

            delta_h = self.out_head(layer_out).squeeze(-1)  # (B, N)

            anchor_h = None
            if self.use_residual_anchor:
                anchor_h = x_h[:, :, self.anchor_channel].to(dtype=delta_h.dtype)
                y_step = anchor_h + delta_h
            else:
                y_step = delta_h

            if self.holiday_skip is not None:
                hol_h = x_h[:, :, self.holiday_channel].to(dtype=y_step.dtype)
                if anchor_h is not None:
                    hol_feats = torch.stack([hol_h, hol_h * anchor_h], dim=-1)  # (B, N, 2)
                else:
                    hol_feats = hol_h.unsqueeze(-1)  # (B, N, 1)
                y_step = y_step + self.holiday_skip(hol_feats).squeeze(-1)

            preds.append(y_step)

            # Scheduled Sampling for next step `h + 1`
            if h < self.horizon - 1:
                if use_ss:
                    if tf_prob >= 1.0:
                        prev_y = labels[:, h, :].to(dtype=x.dtype)
                    else:
                        # Per-sample mixing yields smoother gradients than batch-wide coin flip
                        tf_mask = (torch.rand((bsz, 1), device=x.device) < tf_prob)
                        prev_y = torch.where(
                            tf_mask,
                            labels[:, h, :].to(dtype=y_step.dtype),
                            y_step,
                        ).to(dtype=x.dtype)
                else:
                    prev_y = y_step.to(dtype=x.dtype)

        return torch.stack(preds, dim=1)  # (B, H, N)
