"""
Phase 1 (Track 4): Build the geographic distance-weighted physical adjacency matrix (`A_dist.npy`).

- Reads the canonical 266-station node order and GPS coordinates (`lat`, `lon`) from
  `processed/station_index.json` and the combined physical support `processed/graphs/A_bin.npy`
  (Track 3).
- For every physical edge where `A_bin[i, j] == 1`, computes Haversine distance `d(i, j)` in km
  and assigns Gaussian RBF weight `exp(-(d(i, j) / sigma)^2)` (default `sigma = 1.35 km`,
  placing the kernel inflection point `sigma / sqrt(2) ~= 0.955 km` at the median rail hop
  `0.948 km` while keeping long Han River crossings and outer-line spans connected).
- Non-edges and diagonal remain strictly `0.0`.
- Saves raw, unnormalized `float32` `(266, 266)` array to `processed/graphs/A_dist.npy`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

try:
    from validate_matrix import haversine_km, load_station_index
except ImportError:
    from src.graphs.validate_matrix import haversine_km, load_station_index


ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "processed" / "graphs"
BIN_PATH = GRAPH_DIR / "A_bin.npy"
DIST_OUT_PATH = GRAPH_DIR / "A_dist.npy"
DEFAULT_SIGMA_KM = 1.35


def _validate_bin_input(A_bin: np.ndarray, n_expected: int) -> None:
    """Fail fast if upstream `A_bin.npy` violates canonical physical matrix invariants."""
    if A_bin.shape != (n_expected, n_expected):
        raise ValueError(f"A_bin.npy shape must be ({n_expected}, {n_expected}), got {A_bin.shape}")
    if not np.isfinite(A_bin).all():
        raise ValueError("A_bin.npy contains NaN or Inf values")
    if float(np.max(np.abs(np.diag(A_bin)))) > 1e-7:
        raise ValueError("A_bin.npy diagonal must be 0.0")
    if not np.allclose(A_bin, A_bin.T, atol=1e-6):
        raise ValueError("A_bin.npy must be symmetric")
    nz = A_bin[A_bin != 0.0]
    if nz.size == 0 or not np.all(np.isclose(nz, 1.0, atol=1e-6)):
        raise ValueError("A_bin.npy must be non-empty and strictly binary {0.0, 1.0}")
    n_comp, _ = connected_components((A_bin > 0).astype(int), directed=False)
    if n_comp != 1:
        raise ValueError(f"A_bin.npy must have 1 connected component, got {n_comp}")


def build_dist_matrix(
    stations: list[dict],
    A_bin: np.ndarray,
    sigma_km: float = DEFAULT_SIGMA_KM,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct raw (266, 266) float32 `A_dist` matrix and array of undirected edge distances (km)."""
    if not math.isfinite(sigma_km) or sigma_km <= 0.0:
        raise ValueError(f"sigma_km must be a positive finite number, got {sigma_km}")

    n_expected = len(stations)
    _validate_bin_input(A_bin, n_expected)

    lats = [float(s["lat"]) for s in stations]
    lons = [float(s["lon"]) for s in stations]

    rows, cols = np.where(np.triu(A_bin > 0, k=1))
    edge_dists = np.empty(len(rows), dtype=np.float64)
    A_dist_f64 = np.zeros((n_expected, n_expected), dtype=np.float64)

    for idx, (i, j) in enumerate(zip(rows, cols)):
        d_km = haversine_km(lats[i], lons[i], lats[j], lons[j])
        w = math.exp(-((d_km / sigma_km) ** 2))
        edge_dists[idx] = d_km
        A_dist_f64[i, j] = w
        A_dist_f64[j, i] = w

    A_dist = A_dist_f64.astype(np.float32)
    np.fill_diagonal(A_dist, 0.0)

    # Verify strict standards and cross-matrix support invariance before saving
    if not np.isfinite(A_dist).all():
        raise RuntimeError("A_dist contains NaN or Inf values")
    if float(A_dist.min()) < 0.0 or float(A_dist.max()) > 1.0:
        raise RuntimeError(f"A_dist values out of [0.0, 1.0]: min={A_dist.min()}, max={A_dist.max()}")
    if not np.allclose(A_dist, A_dist.T, atol=1e-6):
        raise RuntimeError("A_dist symmetry check failed")
    if not np.array_equal(A_dist > 0, A_bin > 0):
        raise RuntimeError("A_dist non-zero edge support must match A_bin exactly (possible underflow)")

    n_comp, _ = connected_components((A_dist > 0).astype(int), directed=False)
    if n_comp != 1:
        raise RuntimeError(f"A_dist must form 1 connected component, got {n_comp}")

    return A_dist, edge_dists


def _print_summary(
    A_dist: np.ndarray,
    edge_dists: np.ndarray,
    stations: list[dict],
    sigma_km: float,
) -> None:
    nz_mask = A_dist > 0
    rows, cols = np.where(np.triu(nz_mask, k=1))
    lines = np.array([int(s["line"]) for s in stations])
    weights = A_dist[rows, cols]
    n_undir = len(rows)
    n_dir = int(nz_mask.sum())
    sparsity = (1.0 - n_dir / A_dist.size) * 100.0
    degrees = nz_mask.sum(axis=1)
    same_line = int(np.sum(lines[rows] == lines[cols]))
    cross_line = int(np.sum(lines[rows] != lines[cols]))
    zero_dist_edges = int(np.sum(edge_dists == 0.0))
    n_comp, _ = connected_components(nz_mask.astype(int), directed=False)

    print(f"\n[A_dist.npy] shape={A_dist.shape} | dtype={A_dist.dtype} | sigma={sigma_km:.3f} km | components={n_comp}")
    print(f"  Undirected edges   : {n_undir} (same-line={same_line}, cross-line={cross_line}) | directed={n_dir}")
    print(f"  Sparsity (zeros)   : {sparsity:.2f}%")
    print(f"  Degree (min/avg/max): {int(degrees.min())} / {degrees.mean():.2f} / {int(degrees.max())}")
    print(
        f"  Edge dist (km)     : min={edge_dists.min():.3f}, median={float(np.median(edge_dists)):.3f}, "
        f"mean={edge_dists.mean():.3f}, std={edge_dists.std():.3f}, max={edge_dists.max():.3f}"
    )
    print(
        f"  Edge weights       : min={float(weights.min()):.4f}, median={float(np.median(weights)):.4f}, "
        f"mean={float(weights.mean()):.4f}, std={float(weights.std()):.4f}, max={float(weights.max()):.4f} "
        f"(zero-dist w=1.0 edges: {zero_dist_edges})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build distance-weighted physical adjacency matrix A_dist.npy from A_bin.npy."
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=DEFAULT_SIGMA_KM,
        help=f"Gaussian RBF scale parameter sigma in km (default: {DEFAULT_SIGMA_KM}).",
    )
    args = parser.parse_args()

    stations = load_station_index()
    if not BIN_PATH.exists():
        raise FileNotFoundError(f"Missing Track 3 output: {BIN_PATH}")

    A_bin = np.load(BIN_PATH)
    A_dist, edge_dists = build_dist_matrix(stations, A_bin, sigma_km=args.sigma)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    np.save(DIST_OUT_PATH, A_dist)

    print(f"Saved {DIST_OUT_PATH.relative_to(ROOT)}")
    _print_summary(A_dist, edge_dists, stations, sigma_km=args.sigma)


if __name__ == "__main__":
    main()
