"""
Phase 1 (Track 3): Build combined physical adjacency matrices (`A_bin.npy` & `A_type.npy`).

- Reads the canonical 266-station node order from `processed/station_index.json`
  and upstream raw matrices `processed/graphs/A_track.npy` (Track 1) and
  `processed/graphs/A_transfer.npy` (Track 2).
- Verifies that `A_track` and `A_transfer` are valid binary `(266, 266)` float32
  symmetric matrices with zero diagonal and strictly disjoint edge sets.
- Constructs:
  1. `A_bin.npy`  : Unweighted binary physical graph `clip(A_track + A_transfer, 0, 1)`
  2. `A_type.npy` : Connection-type weighted graph `max(1.0 * A_track, w_transfer * A_transfer)`
                    (default `w_transfer = 0.6`)
- Saves raw, unnormalized float32 `(266, 266)` arrays with zero diagonal to
  `processed/graphs/A_bin.npy` and `processed/graphs/A_type.npy`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

try:
    from validate_matrix import load_station_index
except ImportError:
    from src.graphs.validate_matrix import load_station_index


ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "processed" / "graphs"
TRACK_PATH = GRAPH_DIR / "A_track.npy"
TRANSFER_PATH = GRAPH_DIR / "A_transfer.npy"
BIN_OUT_PATH = GRAPH_DIR / "A_bin.npy"
TYPE_OUT_PATH = GRAPH_DIR / "A_type.npy"
DEFAULT_TRANSFER_WEIGHT = 0.6


def _validate_binary_input(A: np.ndarray, name: str, n_expected: int) -> None:
    """Fail fast if an upstream Track 1/2 matrix violates canonical standards."""
    if A.shape != (n_expected, n_expected):
        raise ValueError(f"{name} shape must be ({n_expected}, {n_expected}), got {A.shape}")
    if not np.isfinite(A).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    if float(np.max(np.abs(np.diag(A)))) > 1e-7:
        raise ValueError(f"{name} diagonal must be 0.0")
    if not np.allclose(A, A.T, atol=1e-6):
        raise ValueError(f"{name} must be symmetric")
    nz = A[A != 0.0]
    if nz.size == 0 or not np.all(np.isclose(nz, 1.0, atol=1e-6)):
        raise ValueError(f"{name} must be non-empty and strictly binary {{0.0, 1.0}}")


def build_bin_and_type_matrices(
    A_track: np.ndarray,
    A_transfer: np.ndarray,
    n_expected: int,
    transfer_weight: float = DEFAULT_TRANSFER_WEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct raw (266, 266) float32 `A_bin` and `A_type` matrices."""
    if not (0.0 < transfer_weight <= 1.0):
        raise ValueError(f"transfer_weight must be in (0.0, 1.0], got {transfer_weight}")

    _validate_binary_input(A_track, "A_track.npy", n_expected)
    _validate_binary_input(A_transfer, "A_transfer.npy", n_expected)

    overlap = int(np.triu((A_track > 0) & (A_transfer > 0), k=1).sum())
    if overlap > 0:
        raise ValueError(
            f"A_track and A_transfer must be disjoint, found {overlap} overlapping undirected edge(s)"
        )

    A_bin = np.clip(A_track + A_transfer, 0.0, 1.0).astype(np.float32)
    A_type = np.maximum(
        1.0 * A_track.astype(np.float64),
        float(transfer_weight) * A_transfer.astype(np.float64),
    ).astype(np.float32)

    np.fill_diagonal(A_bin, 0.0)
    np.fill_diagonal(A_type, 0.0)

    # Verify cross-matrix invariants before saving
    if not np.array_equal(A_bin > 0, A_type > 0):
        raise RuntimeError("A_bin and A_type edge supports do not match")

    n_comp, _ = connected_components((A_bin > 0).astype(int), directed=False)
    if n_comp != 1:
        raise RuntimeError(f"Combined physical graph must have 1 connected component, got {n_comp}")

    return A_bin, A_type


def _print_summary(name: str, A: np.ndarray, lines: np.ndarray) -> None:
    nz_mask = A > 0
    rows, cols = np.where(np.triu(nz_mask, k=1))
    n_undir = len(rows)
    n_dir = int(nz_mask.sum())
    sparsity = (1.0 - n_dir / A.size) * 100.0
    degrees = nz_mask.sum(axis=1)
    same_line = int(np.sum(lines[rows] == lines[cols]))
    cross_line = int(np.sum(lines[rows] != lines[cols]))
    unique_vals = [float(v) for v in np.unique(np.round(A[nz_mask], 6))]
    n_comp, _ = connected_components(nz_mask.astype(int), directed=False)

    print(f"\n[{name}] shape={A.shape} | dtype={A.dtype} | components={n_comp}")
    print(f"  Undirected edges   : {n_undir} (same-line={same_line}, cross-line={cross_line}) | directed={n_dir}")
    print(f"  Sparsity (zeros)   : {sparsity:.2f}%")
    print(f"  Degree (min/avg/max): {int(degrees.min())} / {degrees.mean():.2f} / {int(degrees.max())}")
    print(f"  Unique pos weights : {unique_vals}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build A_bin.npy and A_type.npy from A_track.npy and A_transfer.npy.")
    parser.add_argument(
        "--transfer-weight",
        type=float,
        default=DEFAULT_TRANSFER_WEIGHT,
        help=f"Edge weight for cross-line transfer edges in A_type.npy (default: {DEFAULT_TRANSFER_WEIGHT}).",
    )
    args = parser.parse_args()

    stations = load_station_index()
    n_expected = len(stations)
    lines = np.array([int(s["line"]) for s in stations])

    if not TRACK_PATH.exists():
        raise FileNotFoundError(f"Missing Track 1 output: {TRACK_PATH}")
    if not TRANSFER_PATH.exists():
        raise FileNotFoundError(f"Missing Track 2 output: {TRANSFER_PATH}")

    A_track = np.load(TRACK_PATH)
    A_transfer = np.load(TRANSFER_PATH)

    A_bin, A_type = build_bin_and_type_matrices(
        A_track,
        A_transfer,
        n_expected=n_expected,
        transfer_weight=args.transfer_weight,
    )

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    np.save(BIN_OUT_PATH, A_bin)
    np.save(TYPE_OUT_PATH, A_type)

    print(f"Saved {BIN_OUT_PATH.relative_to(ROOT)} and {TYPE_OUT_PATH.relative_to(ROOT)}")
    _print_summary("A_bin.npy", A_bin, lines)
    _print_summary("A_type.npy", A_type, lines)


if __name__ == "__main__":
    main()
