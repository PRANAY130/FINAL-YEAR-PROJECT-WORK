"""
Phase 3 (Step 3.2): Lazy PyTorch Sliding-Window Dataset & Option 1 Auto-Build DataLoaders.

- Automatically builds `processed/dataset/*.npy` (~15-20s on first run) if missing locally
  and verifies SHA-256 checksums against committed `dataset_metadata.json`.
- Maps frozen `covid_tier.npy` (0/1/2) into loss weights IN RAM ONLY (zero disk modifications!).
- Uses lazy slicing in `__getitem__` (<300 MB RAM) and supports both CPU & NVIDIA CUDA.

Example usage in Phase 4 Jupyter notebooks:
    from src.data.stgnn_dataset import create_dataloaders
    train_loader, val_loader, test_loader, scaler = create_dataloaders(
        batch_size=64,
        lookback=19,
        horizon=19,               # 19 (full day) or 3 (3h short-term)
        covid_weight=(0.3, 0.6),  # tiered (peak, recovery) or single float (e.g. 0.5, 1.0, 0.0)
        use_alighting=True,
        use_weekly_lag=True,
    )
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from src.data.build_stgnn_dataset import (
        DATASET_DIR,
        METADATA_PATH,
        SCALER_STATS_PATH,
        SLOTS_PER_DAY,
        build_dataset,
        sha256_file,
    )
except ImportError:
    from build_stgnn_dataset import (
        DATASET_DIR,
        METADATA_PATH,
        SCALER_STATS_PATH,
        SLOTS_PER_DAY,
        build_dataset,
        sha256_file,
    )


WEEKLY_LAG_STEPS = 7 * SLOTS_PER_DAY  # 133 slots = exact same hour 7 days earlier
HOLIDAY_FEAT_COL = 5                  # Column index of `is_kr_holiday` inside time_feats.npy

REQUIRED_NPY_FILES = (
    "flows.npy",
    "time_feats.npy",
    "covid_tier.npy",
    "slot_indices.npy",
)


def ensure_dataset_built(verify_checksums: bool = True) -> dict[str, Any]:
    """
    Option 1 Auto-Build: if local `.npy` tensors are missing, rebuilds them deterministically
    from `Datasets/Translated Korean Dataset/` + cached `kr_holidays_2011_2025.json`.
    Always verifies SHA-256 fingerprints against `dataset_metadata.json` when enabled.
    """
    missing = [f for f in REQUIRED_NPY_FILES if not (DATASET_DIR / f).exists()]
    if missing or not SCALER_STATS_PATH.exists() or not METADATA_PATH.exists():
        print(f"[stgnn_dataset] Local tensor files missing ({missing}) — running auto-build (~15-20s)...")
        build_dataset(refresh_holidays=False)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if verify_checksums and "sha256" in metadata:
        for fname, expected_hash in metadata["sha256"].items():
            fpath = DATASET_DIR / fname
            actual_hash = sha256_file(fpath)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"SHA-256 MISMATCH for {fpath}: expected {expected_hash[:16]}..., got {actual_hash[:16]}.... "
                    "Re-run `python src/data/build_stgnn_dataset.py` to regenerate clean tensors."
                )

    return metadata


def map_covid_weights_in_ram(
    covid_tier: np.ndarray,
    covid_weight: float | tuple[float, float] = (0.3, 0.6),
) -> np.ndarray:
    """
    Convert frozen calendar tiers (0=Normal, 1=Peak COVID, 2=Early-2022 Recovery)
    into float32 loss weights purely in RAM (never modifies files on disk!).
    """
    if isinstance(covid_weight, (tuple, list)):
        if len(covid_weight) != 2:
            raise ValueError(f"Tiered covid_weight must be (peak_w, recovery_w), got {covid_weight}")
        peak_w, rec_w = float(covid_weight[0]), float(covid_weight[1])
    else:
        peak_w = rec_w = float(covid_weight)

    if peak_w < 0.0 or rec_w < 0.0:
        raise ValueError(f"COVID loss weights must be >= 0.0, got peak={peak_w}, recovery={rec_w}")

    weights = np.ones(covid_tier.shape, dtype=np.float32)
    weights[covid_tier == 1] = peak_w
    weights[covid_tier == 2] = rec_w
    return weights


class SeoulMetroDataset(Dataset):
    """
    Lazy sliding-window PyTorch Dataset for Seoul Metro 266-station hourly boarding forecasting.

    Each item `idx` corresponds to a valid forecast start time `t`:
      - `x`            : (lookback, 266, F) float32  — past sequential hours [t - lookback .. t - 1]
      - `y`            : (horizon, 266)     float32  — future normalized Boarding [t .. t + horizon - 1]
      - `w`            : (horizon,)         float32  — per-target-hour COVID loss weights
      - `target_slots` : (horizon,)         int64    — canonical operating slots (0..18) for target hours
    """

    def __init__(
        self,
        flows_norm: np.ndarray,
        time_feats: np.ndarray,
        loss_weights: np.ndarray,
        slot_indices: np.ndarray,
        split: str,
        split_start: int,
        split_end: int,
        lookback: int = 19,
        horizon: int = 19,
        use_alighting: bool = True,
        use_weekly_lag: bool = True,
        use_target_holiday: bool = True,
        strict_self_contained: bool = False,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")
        if lookback < 1 or horizon < 1:
            raise ValueError(f"lookback and horizon must be >= 1, got lookback={lookback}, horizon={horizon}")

        self.flows_norm = flows_norm        # (T_total, 266, 2) float32
        self.time_feats = time_feats        # (T_total, 7) float32
        self.loss_weights = loss_weights    # (T_total,) float32
        self.slot_indices = slot_indices    # (T_total,) int8
        self.split = split
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.use_alighting = bool(use_alighting)
        self.use_weekly_lag = bool(use_weekly_lag)
        self.use_target_holiday = bool(use_target_holiday)
        self.num_nodes = int(flows_norm.shape[1])
        self.total_steps = int(flows_norm.shape[0])

        # When weekly lag is enabled, target y spans [t, t + horizon) and target-aligned
        # `boarding_last_week` spans [t - 133, t - 133 + lookback) (exact 7 days before target,
        # strictly < t with zero leakage when lookback <= 133). Thus t must be >= max(lookback, 133).
        if self.use_weekly_lag and self.lookback > WEEKLY_LAG_STEPS:
            raise ValueError(f"lookback ({self.lookback}) cannot exceed WEEKLY_LAG_STEPS ({WEEKLY_LAG_STEPS}).")
        min_past = max(self.lookback, WEEKLY_LAG_STEPS) if self.use_weekly_lag else self.lookback

        # Valid target start indices `t` such that target `[t .. t + horizon - 1]` stays STRICTLY inside [split_start, split_end)
        if split == "train" or strict_self_contained:
            first_t = split_start + min_past
        else:
            # For Val (2023) & Test (2024-2025), past-only lookback may read the last `min_past`
            # hours of the preceding year (strictly < t, zero future leakage!) so Jan 1-7 are evaluated too.
            first_t = max(split_start, min_past)

        if first_t - min_past < 0:
            raise ValueError(f"Invalid first_t={first_t} with min_past={min_past}: would slice negative indices.")

        last_t_exclusive = split_end - self.horizon + 1
        if last_t_exclusive <= first_t:
            raise ValueError(
                f"No valid windows for split='{split}' (range [{split_start}, {split_end}), "
                f"lookback={lookback}, horizon={horizon})."
            )

        self.valid_starts = np.arange(first_t, last_t_exclusive, dtype=np.int64)

        # Build feature channel list metadata
        channels = ["boarding"]
        if self.use_alighting:
            channels.append("alighting")
        if self.use_weekly_lag:
            channels.append("boarding_last_week")
        channels.extend([
            "hour_sin", "hour_cos", "dow_sin", "dow_cos",
            "is_weekend", "is_kr_holiday", "is_covid_restriction",
        ])
        if self.use_target_holiday:
            channels.append("target_is_kr_holiday")
        self.feature_names = channels
        self.num_features = len(channels)

    def __len__(self) -> int:
        return int(len(self.valid_starts))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        t = int(self.valid_starts[idx])
        s0, s1 = t - self.lookback, t
        e1 = t + self.horizon

        parts = [self.flows_norm[s0:s1, :, 0:1]]  # (L, N, 1) boarding
        if self.use_alighting:
            parts.append(self.flows_norm[s0:s1, :, 1:2])  # (L, N, 1) alighting
        if self.use_weekly_lag:
            # Target-aligned 7-day-prior boarding [t - 133 .. t - 133 + lookback - 1]:
            # exact same day-of-week & hour as target y[k] (6-7 full days strictly before t -> zero leakage!)
            w0 = t - WEEKLY_LAG_STEPS
            w1 = w0 + self.lookback
            parts.append(self.flows_norm[w0:w1, :, 0:1])  # (L, N, 1) boarding_last_week

        # Broadcast time_feats (L, 7) -> (L, N, 7) on the fly (zero extra disk bloat!)
        tf = np.broadcast_to(self.time_feats[s0:s1, None, :], (self.lookback, self.num_nodes, self.time_feats.shape[1]))
        parts.append(tf)

        if self.use_target_holiday:
            # Known future Korean public holiday flag for target hours [t .. t + lookback - 1]
            # (calendar-known years in advance -> zero data leakage; clamped safely if horizon < lookback near end of 2025)
            fut_idx = np.minimum(np.arange(t, t + self.lookback, dtype=np.int64), self.total_steps - 1)
            th = self.time_feats[fut_idx, HOLIDAY_FEAT_COL : HOLIDAY_FEAT_COL + 1]  # (L, 1)
            th_b = np.broadcast_to(th[:, None, :], (self.lookback, self.num_nodes, 1))
            parts.append(th_b)

        x = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)  # (L, N, F)
        y = self.flows_norm[t:e1, :, 0].astype(np.float32, copy=False)     # (H, N) Boarding ONLY
        w = self.loss_weights[t:e1].astype(np.float32, copy=False)         # (H,)
        target_slots = self.slot_indices[t:e1].astype(np.int64, copy=False)  # (H,)

        return {
            "x": torch.from_numpy(x.copy()),
            "y": torch.from_numpy(y.copy()),
            "w": torch.from_numpy(w.copy()),
            "target_slots": torch.from_numpy(target_slots.copy()),
        }


def create_dataloaders(
    batch_size: int = 64,
    lookback: int = 19,
    horizon: int = 19,
    covid_weight: float | tuple[float, float] = (0.3, 0.6),
    use_alighting: bool = True,
    use_weekly_lag: bool = True,
    use_target_holiday: bool = True,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    verify_checksums: bool = True,
    strict_self_contained: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    """
    Create standardized Train (2011-2022), Val (2023), and Test (2024-2025) DataLoaders.
    Automatically runs Phase 3 tensor build (~15-20s) on first run if local `.npy` files are absent.
    """
    metadata = ensure_dataset_built(verify_checksums=verify_checksums)

    with open(SCALER_STATS_PATH, "r", encoding="utf-8") as f:
        scaler_stats = json.load(f)

    # Load frozen arrays once into RAM (~225 MB total)
    flows_raw = np.load(DATASET_DIR / "flows.npy")
    time_feats = np.load(DATASET_DIR / "time_feats.npy")
    covid_tier = np.load(DATASET_DIR / "covid_tier.npy")
    slot_indices = np.load(DATASET_DIR / "slot_indices.npy")

    # Apply train-only Z-score normalization in RAM (raw disk file remains untouched)
    flows_norm = np.empty_like(flows_raw, dtype=np.float32)
    flows_norm[:, :, 0] = (flows_raw[:, :, 0] - scaler_stats["boarding_mean"]) / scaler_stats["boarding_std"]
    flows_norm[:, :, 1] = (flows_raw[:, :, 1] - scaler_stats["alighting_mean"]) / scaler_stats["alighting_std"]

    # Map frozen covid_tier (0/1/2) -> weights in RAM only
    loss_weights = map_covid_weights_in_ram(covid_tier, covid_weight=covid_weight)

    splits = metadata["splits"]
    ds_train = SeoulMetroDataset(
        flows_norm, time_feats, loss_weights, slot_indices,
        split="train",
        split_start=splits["train"]["start_idx"],
        split_end=splits["train"]["end_idx"],
        lookback=lookback, horizon=horizon,
        use_alighting=use_alighting, use_weekly_lag=use_weekly_lag,
        use_target_holiday=use_target_holiday,
        strict_self_contained=strict_self_contained,
    )
    ds_val = SeoulMetroDataset(
        flows_norm, time_feats, loss_weights, slot_indices,
        split="val",
        split_start=splits["val"]["start_idx"],
        split_end=splits["val"]["end_idx"],
        lookback=lookback, horizon=horizon,
        use_alighting=use_alighting, use_weekly_lag=use_weekly_lag,
        use_target_holiday=use_target_holiday,
        strict_self_contained=strict_self_contained,
    )
    ds_test = SeoulMetroDataset(
        flows_norm, time_feats, loss_weights, slot_indices,
        split="test",
        split_start=splits["test"]["start_idx"],
        split_end=splits["test"]["end_idx"],
        lookback=lookback, horizon=horizon,
        use_alighting=use_alighting, use_weekly_lag=use_weekly_lag,
        use_target_holiday=use_target_holiday,
        strict_self_contained=strict_self_contained,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )
    val_loader = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )
    test_loader = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )

    return train_loader, val_loader, test_loader, scaler_stats
