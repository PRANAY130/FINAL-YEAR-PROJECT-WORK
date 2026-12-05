"""
Phase 1 (Track 5): Build the nearby street-walking adjacency matrix (`A_walk.npy`).

- Reads the canonical 266-station node order and GPS coordinates (`lat`, `lon`) from
  `processed/station_index.json` and the combined physical support `processed/graphs/A_bin.npy`
  (Track 3).
- Connects pairs `(i, j)` on DIFFERENT lines that are NOT already physical rail/transfer edges
  (`A_bin[i, j] == 0`) when their Haversine distance satisfies `d(i, j) <= max_dist_km`
  (default `0.5 km` = `500 m`).
- Assigns Gaussian RBF weight `exp(-(d(i, j) / sigma_km)^2)` (default `sigma_km = 0.5 km`) to
  capture ~5-minute above-ground crowding/delay spillover between nearby lines in dense Seoul.
- Saves raw, unnormalized `float32` `(266, 266)` array with zero diagonal to
  `processed/graphs/A_walk.npy`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

try:
    from validate_matrix import haversine_km, load_station_index
except ImportError:
    from src.graphs.validate_matrix import haversine_km, load_station_index


ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "processed" / "graphs"
BIN_PATH = GRAPH_DIR / "A_bin.npy"
WALK_OUT_PATH = GRAPH_DIR / "A_walk.npy"
DEFAULT_MAX_DIST_KM = 0.5
DEFAULT_SIGMA_KM = 0.5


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


def build_walk_matrix(
    stations: list[dict],
    A_bin: np.ndarray,
    max_dist_km: float = DEFAULT_MAX_DIST_KM,
    sigma_km: float = DEFAULT_SIGMA_KM,
) -> tuple[np.ndarray, list[tuple[int, int, float, float]]]:
    """Construct raw (266, 266) float32 `A_walk` matrix and sorted edge audit records."""
    if not math.isfinite(max_dist_km) or max_dist_km <= 0.0:
        raise ValueError(f"max_dist_km must be positive and finite, got {max_dist_km}")
    if not math.isfinite(sigma_km) or sigma_km <= 0.0:
        raise ValueError(f"sigma_km must be positive and finite, got {sigma_km}")

    n_expected = len(stations)
    _validate_bin_input(A_bin, n_expected)

    lines = [int(s["line"]) for s in stations]
    lats = [float(s["lat"]) for s in stations]
    lons = [float(s["lon"]) for s in stations]

    A_walk_f64 = np.zeros((n_expected, n_expected), dtype=np.float64)
    edge_records: list[tuple[int, int, float, float]] = []

    for i in range(n_expected):
        for j in range(i + 1, n_expected):
            if lines[i] == lines[j]:
                continue
            if A_bin[i, j] > 0.0:
                continue
            d_km = haversine_km(lats[i], lons[i], lats[j], lons[j])
            if d_km <= max_dist_km:
                w = math.exp(-((d_km / sigma_km) ** 2))
                A_walk_f64[i, j] = w
                A_walk_f64[j, i] = w
                edge_records.append((i, j, d_km, w))

    A_walk = A_walk_f64.astype(np.float32)
    np.fill_diagonal(A_walk, 0.0)

    # Verify strict standards and zero overlap with A_bin before saving
    if not np.isfinite(A_walk).all():
        raise RuntimeError("A_walk contains NaN or Inf values")
    if float(A_walk.min()) < 0.0 or float(A_walk.max()) > 1.0:
        raise RuntimeError(f"A_walk values out of [0.0, 1.0]: min={A_walk.min()}, max={A_walk.max()}")
    if not np.allclose(A_walk, A_walk.T, atol=1e-6):
        raise RuntimeError("A_walk symmetry check failed")
    if not edge_records:
        raise RuntimeError(f"No walking edges found within {max_dist_km} km")

    overlap = int(np.triu((A_walk > 0) & (A_bin > 0), k=1).sum())
    if overlap > 0:
        raise RuntimeError(f"A_walk must be 100% disjoint from A_bin, found {overlap} overlapping edge(s)")

    edge_records.sort(key=lambda rec: rec[2])
    return A_walk, edge_records


def _print_summary(
    A_walk: np.ndarray,
    edge_records: list[tuple[int, int, float, float]],
    stations: list[dict],
    max_dist_km: float,
    sigma_km: float,
) -> None:
    nz_mask = A_walk > 0
    n_undir = len(edge_records)
    n_dir = int(nz_mask.sum())
    sparsity = (1.0 - n_dir / A_walk.size) * 100.0
    degrees = nz_mask.sum(axis=1)
    dists = np.array([r[2] for r in edge_records], dtype=np.float64)
    weights = np.array([float(A_walk[r[0], r[1]]) for r in edge_records], dtype=np.float64)

    print(
        f"\n[A_walk.npy] shape={A_walk.shape} | dtype={A_walk.dtype} | "
        f"max_dist={max_dist_km:.3f} km | sigma={sigma_km:.3f} km"
    )
    print(f"  Undirected edges   : {n_undir} (different-line & disjoint from A_bin) | directed={n_dir}")
    print(f"  Sparsity (zeros)   : {sparsity:.2f}%")
    print(f"  Degree (min/avg/max): {int(degrees.min())} / {degrees.mean():.2f} / {int(degrees.max())}")
    print(
        f"  Edge dist (km)     : min={dists.min():.3f}, median={float(np.median(dists)):.3f}, "
        f"mean={dists.mean():.3f}, max={dists.max():.3f}"
    )
    print(
        f"  Edge weights       : min={weights.min():.4f}, median={float(np.median(weights)):.4f}, "
        f"mean={weights.mean():.4f}, max={weights.max():.4f}"
    )
    print("\nEdge audit (sorted by distance):")
    for i, j, d_km, _ in edge_records:
        sa, sb = stations[i], stations[j]
        w_f32 = float(A_walk[i, j])
        print(
            f"  L{sa['line']} {sa['station_no']} {sa['name_en']} <-> "
            f"L{sb['line']} {sb['station_no']} {sb['name_en']} "
            f"({d_km:.3f} km, w={w_f32:.4f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build different-line street-walking adjacency matrix A_walk.npy (disjoint from A_bin.npy)."
    )
    parser.add_argument(
        "--max-dist",
        type=float,
        default=DEFAULT_MAX_DIST_KM,
        help=f"Maximum street-walking Haversine distance in km (default: {DEFAULT_MAX_DIST_KM}).",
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
    A_walk, edge_records = build_walk_matrix(
        stations,
        A_bin,
        max_dist_km=args.max_dist,
        sigma_km=args.sigma,
    )

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    np.save(WALK_OUT_PATH, A_walk)

    print(f"Saved {WALK_OUT_PATH.relative_to(ROOT)}")
    _print_summary(A_walk, edge_records, stations, max_dist_km=args.max_dist, sigma_km=args.sigma)


if __name__ == "__main__":
    main()
