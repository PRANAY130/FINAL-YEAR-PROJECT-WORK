"""
Phase 3 (Step 3.4): Shared COVID-Weighted Training Loss & Fleet-Minimization Scorecard.

Every Phase 4 baseline and STGNN notebook imports this module so all experiments
are trained with identical COVID-weighting mechanics and graded on identical
real-passenger metrics:
  - Overall: MAE, RMSE, WAPE (%), sMAPE (%)
  - Multi-Horizon: +1h, +3h, +6h, +12h, +19h, and Full-Day Average (adapts if H=3)
  - Fleet Rush-Hour Metrics: Morning Rush (slots 2-3, 07:00-09:00),
    Evening Rush (slots 12-14, 17:00-20:00), Combined Peak MAE/WAPE,
    and Under-Prediction Rate (%).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MORNING_RUSH_SLOTS = (2, 3)       # 07:00-08:00, 08:00-09:00
EVENING_RUSH_SLOTS = (12, 13, 14) # 17:00-18:00, 18:00-19:00, 19:00-20:00
ALL_RUSH_SLOTS = MORNING_RUSH_SLOTS + EVENING_RUSH_SLOTS


class COVIDWeightedLoss(nn.Module):
    """
    COVID-weighted MAE (L1) or Huber (SmoothL1) loss over (Batch, Horizon, Nodes).
    Accepts per-target-hour weights `w` of shape (Batch, Horizon) (or None for unweighted).
    """

    def __init__(self, loss_type: str = "huber", huber_delta: float = 0.1) -> None:
        """
        Args:
            loss_type   : 'huber' (SmoothL1) or 'mae' (L1, directly optimizes MAE & WAPE).
            huber_delta : L2->L1 cutoff in Z-score units. Default 0.1 (~115 passengers/hour
                          given boarding_std=1151.52) so typical errors receive L1 gradients
                          instead of acting like pure MSE (which happens if delta=1.0).
        """
        super().__init__()
        if loss_type not in ("huber", "mae"):
            raise ValueError(f"loss_type must be 'huber' or 'mae', got '{loss_type}'")
        self.loss_type = loss_type
        self.huber_delta = float(huber_delta)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shape mismatch: y_pred={y_pred.shape} vs y_true={y_true.shape}")

        if self.loss_type == "mae":
            elem_loss = torch.abs(y_pred - y_true)
        else:
            elem_loss = F.huber_loss(y_pred, y_true, reduction="none", delta=self.huber_delta)

        if weights is None:
            return elem_loss.mean()

        # Broadcast weights (B, H) -> (B, H, 1) to match (B, H, N)
        w = weights.to(device=y_pred.device, dtype=y_pred.dtype)
        if w.ndim == 2 and elem_loss.ndim == 3:
            w = w.unsqueeze(-1).expand_as(elem_loss)
        elif w.shape != elem_loss.shape:
            w = w.expand_as(elem_loss)

        denom = w.sum().clamp_min(1e-8)
        return (elem_loss * w).sum() / denom


def inverse_scale_boarding(
    y_norm: torch.Tensor | np.ndarray,
    scaler_stats: dict[str, Any],
    clamp_zero: bool = True,
) -> torch.Tensor | np.ndarray:
    """Convert Z-score standardized boarding predictions back to real passenger counts."""
    mean = float(scaler_stats["boarding_mean"])
    std = float(scaler_stats["boarding_std"])
    if isinstance(y_norm, torch.Tensor):
        out = y_norm * std + mean
        return torch.clamp(out, min=0.0) if clamp_zero else out
    out_np = np.asarray(y_norm, dtype=np.float32) * std + mean
    return np.maximum(out_np, 0.0) if clamp_zero else out_np


def _core_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = y_true.astype(np.float64, copy=False)
    yp = y_pred.astype(np.float64, copy=False)
    diff = yp - yt
    abs_err = np.abs(diff)

    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    denom_wape = float(np.sum(np.abs(yt)))
    wape_pct = float((np.sum(abs_err) / denom_wape) * 100.0) if denom_wape > 0 else 0.0
    accuracy_pct = max(0.0, 100.0 - wape_pct)
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2_pct = float((1.0 - ss_res / ss_tot) * 100.0) if ss_tot > 0 else 0.0
    smape_denom = np.abs(yt) + np.abs(yp) + 1e-6
    smape_pct = float(np.mean(2.0 * abs_err / smape_denom) * 100.0)
    under_pred_pct = float(np.mean(yp < yt) * 100.0)

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "WAPE_pct": round(wape_pct, 4),
        "Accuracy_pct": round(accuracy_pct, 4),
        "R2_pct": round(r2_pct, 4),
        "sMAPE_pct": round(smape_pct, 4),
        "under_prediction_rate_pct": round(under_pred_pct, 2),
    }


def evaluate_predictions(
    y_true_real: np.ndarray | torch.Tensor,
    y_pred_real: np.ndarray | torch.Tensor,
    target_slots: np.ndarray | torch.Tensor | None = None,
) -> dict[str, Any]:
    """
    Compute the complete Fleet-Minimization evaluation scorecard on real passenger counts.

    Args:
      y_true_real  : (num_samples, H, N) actual passenger boarding counts
      y_pred_real  : (num_samples, H, N) predicted passenger boarding counts (clamped >= 0)
      target_slots : optional (num_samples, H) canonical slot indices (0..18) for rush-hour scoring
    """
    yt = y_true_real.detach().cpu().numpy() if isinstance(y_true_real, torch.Tensor) else np.asarray(y_true_real)
    yp = y_pred_real.detach().cpu().numpy() if isinstance(y_pred_real, torch.Tensor) else np.asarray(y_pred_real)

    if yt.shape != yp.shape or yt.ndim != 3:
        raise ValueError(f"Expected matching 3D arrays (samples, H, N), got yt={yt.shape}, yp={yp.shape}")

    n_samples, horizon, n_nodes = yt.shape
    report: dict[str, Any] = {
        "num_samples": int(n_samples),
        "horizon": int(horizon),
        "num_nodes": int(n_nodes),
        "overall": _core_metrics(yt, yp),
        "horizons": {},
    }

    # Multi-horizon breakdown (automatically adapts to H=19 or H=3)
    key_steps = [h for h in (1, 2, 3, 6, 12, 19) if h <= horizon]
    if horizon not in key_steps:
        key_steps.append(horizon)
    for h in key_steps:
        report["horizons"][f"+{h}h"] = _core_metrics(yt[:, h - 1, :], yp[:, h - 1, :])

    # Rush-hour fleet metrics if canonical slot indices are provided
    if target_slots is not None:
        ts = target_slots.detach().cpu().numpy() if isinstance(target_slots, torch.Tensor) else np.asarray(target_slots)
        if ts.shape != (n_samples, horizon):
            raise ValueError(f"Expected target_slots shape ({n_samples}, {horizon}), got {ts.shape}")

        rush_report: dict[str, Any] = {}
        for label, slots in (
            ("morning_rush_07_09", MORNING_RUSH_SLOTS),
            ("evening_rush_17_20", EVENING_RUSH_SLOTS),
            ("combined_peak_rush", ALL_RUSH_SLOTS),
        ):
            mask = np.isin(ts, slots)  # (num_samples, H)
            if mask.any():
                rush_report[label] = _core_metrics(yt[mask], yp[mask])
        report["rush_hours"] = rush_report

    return report
