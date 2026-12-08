"""
Phase 4.0 (Step 4.0b): Clean 2-Level Checkpoint Manager & Standardized Scorecard Exporter.

Supports Google Colab (auto-saving to `My Drive/FYP_SeoulMetro/`), Kaggle (`/kaggle/working/`),
and local laptops (`<repo_root>/checkpoints/`), while keeping every teammate 100% free to write
and tweak their own model & training loop inside their own `.ipynb` notebook.

Folder Layout (clean 2-level design):
    checkpoints/
    ├── best_models/                     # Flat! 1 click = all winning champions, clear filenames
    │   ├── shared_gru_best.pt
    │   ├── stgcn_dist_best.pt
    │   └── gwnet_hybrid_dist_adp_best.pt
    └── other_models/                    # 1 folder per model (holds resume + non-winning trials)
        └── stgcn_dist/
            ├── last_resume.pt           # Single overwritten Colab crash-recovery checkpoint
            ├── run01_val72.40.pt        # Automatically archived non-winning trial
            └── run02_val70.10.pt

    results/                             # Tracked in GitHub (lightweight JSON scorecards!)
    └── <run_name>_scorecard.json
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
COLAB_DRIVE_DEFAULT_ROOT = Path("/content/drive/MyDrive/FYP_SeoulMetro")


def detect_runtime_env() -> str:
    """Detect whether code is executing in 'colab', 'kaggle', or 'local'."""
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    return "local"


def resolve_checkpoint_root(custom_root: str | Path | None = None) -> Path:
    """
    Resolve where checkpoints should be stored:
      - If `custom_root` is passed: use it directly.
      - On Google Colab with Google Drive mounted (`/content/drive/MyDrive`):
        use `/content/drive/MyDrive/FYP_SeoulMetro/checkpoints`.
      - On Kaggle: use `/kaggle/working/checkpoints`.
      - Locally (or Colab without Drive mounted): use `<repo_root>/checkpoints`.
    """
    if custom_root is not None:
        root = Path(custom_root)
    else:
        env = detect_runtime_env()
        if env == "colab" and Path("/content/drive/MyDrive").exists():
            root = COLAB_DRIVE_DEFAULT_ROOT / "checkpoints"
        elif env == "kaggle":
            root = Path("/kaggle/working/checkpoints")
        else:
            root = REPO_ROOT / "checkpoints"

    (root / "best_models").mkdir(parents=True, exist_ok=True)
    (root / "other_models").mkdir(parents=True, exist_ok=True)
    return root


def _sanitize_key(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip())
    if not cleaned:
        raise ValueError("model_key / run_name must contain alphanumeric characters.")
    return cleaned


def get_model_paths(
    model_key: str,
    checkpoint_root: str | Path | None = None,
) -> dict[str, Path]:
    """Return canonical paths for a given `model_key` (e.g. 'stgcn_dist')."""
    key = _sanitize_key(model_key)
    root = resolve_checkpoint_root(checkpoint_root)
    best_dir = root / "best_models"
    other_model_dir = root / "other_models" / key
    other_model_dir.mkdir(parents=True, exist_ok=True)
    return {
        "checkpoint_root": root,
        "best_dir": best_dir,
        "best_ckpt": best_dir / f"{key}_best.pt",
        "other_model_dir": other_model_dir,
        "resume_ckpt": other_model_dir / "last_resume.pt",
    }


def _next_run_number(other_model_dir: Path) -> int:
    existing = []
    for p in other_model_dir.glob("run*_val*.pt"):
        m = re.match(r"run(\d+)_val", p.name)
        if m:
            existing.append(int(m.group(1)))
    return (max(existing) + 1) if existing else 1


def build_checkpoint_payload(
    *,
    model: torch.nn.Module,
    model_key: str,
    model_name: str,
    model_kwargs: dict[str, Any],
    graph_mode: str,
    graph_norm: str,
    epoch: int,
    val_mae: float,
    scaler_stats: dict[str, Any],
    run_name: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standardized `.pt` payload so Lead Pranay can load ANY teammate's checkpoint."""
    payload: dict[str, Any] = {
        "schema_version": "phase4_v1",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name or model_key,
        "model_key": _sanitize_key(model_key),
        "model_name": str(model_name),
        "model_kwargs": dict(model_kwargs),
        "graph_mode": str(graph_mode),
        "graph_norm": str(graph_norm),
        "epoch": int(epoch),
        "val_mae": float(val_mae),
        "scaler_stats": dict(scaler_stats),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if extra_metadata:
        payload["extra_metadata"] = dict(extra_metadata)
    return payload


def save_resume_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    model_key: str,
    epoch: int,
    best_val_mae: float,
    scheduler: Any | None = None,
    extra_state: dict[str, Any] | None = None,
    checkpoint_root: str | Path | None = None,
) -> Path:
    """
    Overwrite a single `other_models/<model_key>/last_resume.pt` after each epoch
    so a Google Colab disconnect can resume cleanly from `epoch + 1`.
    """
    paths = get_model_paths(model_key, checkpoint_root=checkpoint_root)
    state: dict[str, Any] = {
        "model_key": _sanitize_key(model_key),
        "epoch": int(epoch),
        "best_val_mae": float(best_val_mae),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler_state_dict"] = scheduler.state_dict()
    if extra_state:
        state["extra_state"] = dict(extra_state)

    tmp_path = paths["resume_ckpt"].with_suffix(".pt.tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(paths["resume_ckpt"])
    return paths["resume_ckpt"]


def load_resume_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    model_key: str,
    scheduler: Any | None = None,
    device: str | torch.device = "cpu",
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load `other_models/<model_key>/last_resume.pt` if it exists; else return None."""
    paths = get_model_paths(model_key, checkpoint_root=checkpoint_root)
    resume_path = paths["resume_ckpt"]
    if not resume_path.exists():
        return None
    state = torch.load(resume_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    return state


def finalize_and_rank_run(
    payload: dict[str, Any],
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Multi-run auto-ranking between `best_models/` and `other_models/<model_key>/`.

    Example: Across 5 experiment trials where Trial #3 has the lowest `val_mae`:
      - Trial #3 stays in `best_models/<model_key>_best.pt`
      - Trials #1, #2, #4, #5 are archived automatically in `other_models/<model_key>/runXX_valYY.YY.pt`
    A worse trial can NEVER overwrite a stronger champion!
    """
    if "model_key" not in payload or "val_mae" not in payload or "model_state_dict" not in payload:
        raise ValueError("payload must be built with `build_checkpoint_payload(...)` (needs model_key, val_mae, model_state_dict).")

    model_key = _sanitize_key(payload["model_key"])
    new_mae = float(payload["val_mae"])
    paths = get_model_paths(model_key, checkpoint_root=checkpoint_root)
    best_path = paths["best_ckpt"]
    other_dir = paths["other_model_dir"]

    if not best_path.exists():
        tmp = best_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(best_path)
        return {
            "is_new_best": True,
            "saved_path": str(best_path),
            "archived_previous_path": None,
            "new_val_mae": new_mae,
            "previous_best_val_mae": None,
        }

    prev = torch.load(best_path, map_location="cpu", weights_only=False)
    prev_mae = float(prev["val_mae"])
    run_num = _next_run_number(other_dir)

    if new_mae < prev_mae:
        # Demote previous champion safely into other_models/<model_key>/
        archived_prev = other_dir / f"run{run_num:02d}_val{prev_mae:.2f}.pt"
        shutil.move(str(best_path), str(archived_prev))
        tmp = best_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(best_path)
        return {
            "is_new_best": True,
            "saved_path": str(best_path),
            "archived_previous_path": str(archived_prev),
            "new_val_mae": new_mae,
            "previous_best_val_mae": prev_mae,
        }

    # New run did not beat champion -> keep champion untouched & archive new run
    archived_new = other_dir / f"run{run_num:02d}_val{new_mae:.2f}.pt"
    tmp = archived_new.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(archived_new)
    return {
        "is_new_best": False,
        "saved_path": str(archived_new),
        "archived_previous_path": None,
        "new_val_mae": new_mae,
        "previous_best_val_mae": prev_mae,
    }


def load_best_checkpoint(
    model_key: str,
    model_cls: type[torch.nn.Module] | None = None,
    device: str | torch.device = "cpu",
    checkpoint_root: str | Path | None = None,
) -> dict[str, Any]:
    """
    Load `best_models/<model_key>_best.pt`.
    If `model_cls` is supplied, also instantiates `model_cls(**payload['model_kwargs'])`,
    loads weights, moves to `device`, sets `.eval()`, and returns it under key `'model'`.
    """
    paths = get_model_paths(model_key, checkpoint_root=checkpoint_root)
    best_path = paths["best_ckpt"]
    if not best_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {best_path}")

    payload = torch.load(best_path, map_location=device, weights_only=False)
    if model_cls is not None:
        model = model_cls(**payload["model_kwargs"]).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        payload["model"] = model
    return payload


def list_best_models(checkpoint_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Inspect all winning checkpoints currently sitting inside `best_models/`."""
    root = resolve_checkpoint_root(checkpoint_root)
    rows = []
    for p in sorted((root / "best_models").glob("*_best.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        rows.append({
            "file": p.name,
            "model_key": ck.get("model_key"),
            "model_name": ck.get("model_name"),
            "graph_mode": ck.get("graph_mode"),
            "graph_norm": ck.get("graph_norm"),
            "epoch": ck.get("epoch"),
            "val_mae": ck.get("val_mae"),
            "saved_at_utc": ck.get("saved_at_utc"),
        })
    return rows


def save_scorecard(
    *,
    run_name: str,
    model_name: str,
    is_stgnn: bool,
    graph_mode: str,
    graph_norm: str,
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any] | None = None,
    hyperparams: dict[str, Any] | None = None,
    owner: str = "",
    notes: str = "",
    results_dir: str | Path | None = None,
    mirror_to_drive_if_colab: bool = True,
) -> Path:
    """
    Save a standardized lightweight JSON scorecard into `results/<run_name>_scorecard.json`
    (tracked in GitHub for auto-building the Phase 4 Master Leaderboard!).
    """
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_key(run_name)
    out_path = out_dir / f"{safe_name}_scorecard.json"

    record = {
        "schema_version": "phase4_scorecard_v1",
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": safe_name,
        "model_name": str(model_name),
        "is_stgnn": bool(is_stgnn),
        "graph_mode": str(graph_mode),
        "graph_norm": str(graph_norm),
        "owner": str(owner),
        "hyperparams": dict(hyperparams or {}),
        "notes": str(notes),
        "val_2023": val_metrics,
        "test_2024_2025": test_metrics,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    if mirror_to_drive_if_colab and detect_runtime_env() == "colab" and Path("/content/drive/MyDrive").exists():
        drive_res = COLAB_DRIVE_DEFAULT_ROOT / "results"
        drive_res.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, drive_res / out_path.name)

    return out_path
