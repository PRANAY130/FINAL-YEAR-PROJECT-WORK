"""
Phase 3 (Step 3.3): Unified Graph Loader Adapter for all 7 static matrices and all Hybrid modes.

Loads raw unnormalized `(266, 266)` `.npy` files from `processed/graphs/`, applies
architecture-specific normalization safely (zero NaNs even for degree-0 rows in `A_transfer`
and `A_walk`), and moves tensors cleanly onto CPU or NVIDIA CUDA.

Supported `mode` presets:
  - "none"             : No static graph (Non-Graph GRU/MLP baselines)
  - "bin"              : [A_bin]
  - "type"             : [A_type]
  - "dist"             : [A_dist]
  - "sim_train"        : [A_sim_train]
  - "hybrid_dist_sim"  : [A_dist, A_sim_train]                 (Hybrid 1)
  - "hybrid_dist_adp"  : [A_dist] + use_adaptive=True          (Hybrid 2 — Graph WaveNet)
  - "hybrid_triple"    : [A_dist, A_sim_train] + adaptive=True (Hybrid 3)
  - "hybrid_dynamic"   : [A_dist] + use_dynamic_attention=True (Hybrid 4)
  - "hybrid_multiphys" : [A_track, A_transfer, A_walk]         (Hybrid 5)

Supported `norm` modes:
  - "symmetric"     : D_tilde^(-1/2) (A + I) D_tilde^(-1/2)     (STGCN / A3T-GCN)
  - "bidirectional" : [D_out^(-1) A, D_in^(-1) A^T]             (Graph WaveNet / DCRNN)
  - "sparse_pyg"    : (edge_index [2, E], edge_weight [E])      (PyTorch Geometric)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
GRAPHS_DIR = ROOT / "processed" / "graphs"

GRAPH_MODE_PRESETS: dict[str, dict[str, Any]] = {
    "none": {"files": [], "use_adaptive": False, "use_dynamic_attention": False},
    "bin": {"files": ["A_bin.npy"], "use_adaptive": False, "use_dynamic_attention": False},
    "type": {"files": ["A_type.npy"], "use_adaptive": False, "use_dynamic_attention": False},
    "dist": {"files": ["A_dist.npy"], "use_adaptive": False, "use_dynamic_attention": False},
    "sim_train": {"files": ["A_sim_train.npy"], "use_adaptive": False, "use_dynamic_attention": False},
    "hybrid_dist_sim": {"files": ["A_dist.npy", "A_sim_train.npy"], "use_adaptive": False, "use_dynamic_attention": False},
    "hybrid_dist_adp": {"files": ["A_dist.npy"], "use_adaptive": True, "use_dynamic_attention": False},
    "hybrid_triple": {"files": ["A_dist.npy", "A_sim_train.npy"], "use_adaptive": True, "use_dynamic_attention": False},
    "hybrid_dynamic": {"files": ["A_dist.npy"], "use_adaptive": False, "use_dynamic_attention": True},
    "hybrid_multiphys": {"files": ["A_track.npy", "A_transfer.npy", "A_walk.npy"], "use_adaptive": False, "use_dynamic_attention": False},
}


def normalize_symmetric(A: np.ndarray, add_self_loops: bool = True) -> np.ndarray:
    """Compute D_tilde^(-1/2) @ A_tilde @ D_tilde^(-1/2) with zero-degree safety."""
    A_tilde = A.astype(np.float32, copy=True)
    if add_self_loops:
        np.fill_diagonal(A_tilde, A_tilde.diagonal() + 1.0)
    deg = A_tilde.sum(axis=1)
    inv_sqrt_deg = np.zeros_like(deg, dtype=np.float32)
    nz = deg > 0
    inv_sqrt_deg[nz] = np.power(deg[nz], -0.5)
    norm = (inv_sqrt_deg[:, None] * A_tilde) * inv_sqrt_deg[None, :]
    return norm.astype(np.float32)


def normalize_random_walk(A: np.ndarray, add_self_loops: bool = False) -> np.ndarray:
    """Compute row-normalized transition matrix P = D^(-1) @ A with zero-degree safety."""
    M = A.astype(np.float32, copy=True)
    if add_self_loops:
        np.fill_diagonal(M, M.diagonal() + 1.0)
    row_sum = M.sum(axis=1)
    inv_row = np.zeros_like(row_sum, dtype=np.float32)
    nz = row_sum > 0
    inv_row[nz] = 1.0 / row_sum[nz]
    return (inv_row[:, None] * M).astype(np.float32)


def to_sparse_pyg(
    A: np.ndarray,
    add_self_loops: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert dense (N, N) adjacency into PyTorch Geometric (edge_index, edge_weight)."""
    M = A.astype(np.float32, copy=True)
    if add_self_loops:
        np.fill_diagonal(M, M.diagonal() + 1.0)
    rows, cols = np.nonzero(M > 0)
    edge_index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
    edge_weight = torch.tensor(M[rows, cols], dtype=torch.float32, device=device)
    return edge_index, edge_weight


def load_graphs(
    mode: str = "hybrid_dist_adp",
    norm: str = "bidirectional",
    add_self_loops: bool | None = None,
    device: torch.device | str | None = None,
    graphs_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Load and normalize static adjacency matrices for any Phase 4 STGNN architecture.

    Returns a dictionary containing:
      - `supports`              : list[torch.Tensor] (for 'symmetric' / 'bidirectional')
                                  or list[tuple[edge_index, edge_weight]] (for 'sparse_pyg')
      - `use_adaptive`          : bool (whether model should instantiate internal A_adp)
      - `use_dynamic_attention` : bool (whether model should instantiate internal A_dyn(t))
      - `mode`, `norm`, `files`, `num_nodes`, `device`
    """
    if mode not in GRAPH_MODE_PRESETS:
        raise ValueError(f"Unknown graph mode '{mode}'. Valid modes: {sorted(GRAPH_MODE_PRESETS.keys())}")
    if norm not in ("symmetric", "bidirectional", "sparse_pyg"):
        raise ValueError(f"Unknown norm '{norm}'. Valid norms: 'symmetric', 'bidirectional', 'sparse_pyg'")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    gdir = Path(graphs_dir) if graphs_dir is not None else GRAPHS_DIR
    preset = GRAPH_MODE_PRESETS[mode]
    files: list[str] = preset["files"]

    supports: list[Any] = []
    num_nodes = 266

    for fname in files:
        fpath = gdir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing static graph file: {fpath}")
        A = np.load(fpath).astype(np.float32)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"Expected square 2D matrix in {fpath}, got {A.shape}")
        num_nodes = int(A.shape[0])

        if norm == "symmetric":
            sl = True if add_self_loops is None else bool(add_self_loops)
            A_norm = normalize_symmetric(A, add_self_loops=sl)
            supports.append(torch.from_numpy(A_norm).to(device))
        elif norm == "bidirectional":
            sl = False if add_self_loops is None else bool(add_self_loops)
            P_fwd = normalize_random_walk(A, add_self_loops=sl)
            P_bwd = normalize_random_walk(A.T, add_self_loops=sl)
            supports.append(torch.from_numpy(P_fwd).to(device))
            supports.append(torch.from_numpy(P_bwd).to(device))
        elif norm == "sparse_pyg":
            sl = True if add_self_loops is None else bool(add_self_loops)
            supports.append(to_sparse_pyg(A, add_self_loops=sl, device=device))

    return {
        "mode": mode,
        "norm": norm,
        "files": list(files),
        "num_nodes": num_nodes,
        "device": str(device),
        "use_adaptive": bool(preset["use_adaptive"]),
        "use_dynamic_attention": bool(preset["use_dynamic_attention"]),
        "supports": supports,
    }
