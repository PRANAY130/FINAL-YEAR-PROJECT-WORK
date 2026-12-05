"""
Phase 0: Shared automated validator and Seoul map plotter for all 7 static adjacency matrices.

Every teammate MUST run this script on their generated `.npy` matrix before committing / PR:
    python src/graphs/validate_matrix.py --matrix processed/graphs/A_track.npy --type track
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components


ROOT = Path(__file__).resolve().parents[2]
STATION_INDEX_PATH = ROOT / "processed" / "station_index.json"
DEFAULT_PLOT_DIR = ROOT / "processed" / "graphs" / "plots"

LINE_COLORS = {
    1: "#0052A4",
    2: "#00A84D",
    3: "#EF7C1C",
    4: "#00A5DE",
    5: "#996CAC",
    6: "#CD7C2F",
    7: "#747F00",
    8: "#E6186C",
}

VALID_TYPES = ("track", "transfer", "bin", "type", "dist", "walk", "sim_train")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_station_index() -> list[dict]:
    if not STATION_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Missing {STATION_INDEX_PATH}. Run Phase 0 (`python src/graphs/build_station_index.py`) first."
        )
    with open(STATION_INDEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["stations"]


def plot_matrix_preview(A: np.ndarray, stations: list[dict], matrix_path: Path, mtype: str, plot_path: Path) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)

    lats = np.array([s["lat"] for s in stations])
    lons = np.array([s["lon"] for s in stations])
    lines = np.array([s["line"] for s in stations])

    # Draw undirected edges (upper triangle)
    rows, cols = np.where(np.triu(A, k=1) > 0)
    edge_alpha = 0.25 if mtype == "sim_train" else 0.75
    for i, j in zip(rows, cols):
        w = float(A[i, j])
        if mtype in ("track", "bin", "type", "dist") and lines[i] == lines[j]:
            color = LINE_COLORS[int(lines[i])]
            lw = 0.8 + 1.8 * w
        elif mtype == "transfer":
            color = "#111111"
            lw = 2.0
        elif mtype == "walk":
            color = "#D62728"
            lw = 1.6
        elif mtype == "sim_train":
            color = "#555555"
            lw = 0.4 + 0.8 * w
        else:
            color = "#222222"
            lw = 1.4
        ax.plot([lons[i], lons[j]], [lats[i], lats[j]], color=color, linewidth=lw, alpha=edge_alpha, zorder=1)

    # Draw station nodes colored by official Seoul Metro line
    for ln in range(1, 9):
        mask = lines == ln
        ax.scatter(
            lons[mask], lats[mask], s=18, color=LINE_COLORS[ln],
            edgecolors="white", linewidths=0.4, label=f"Line {ln}", zorder=2
        )

    n_undir = len(rows)
    sparsity = (1.0 - np.count_nonzero(A) / A.size) * 100.0
    ax.set_title(f"{matrix_path.name} ({mtype}) — {n_undir} undirected edges | {sparsity:.2f}% sparse", fontsize=12)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower right", ncol=2, fontsize=8, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def validate(matrix_path: Path, mtype: str, no_plot: bool = False) -> bool:
    stations = load_station_index()
    n_expected = len(stations)
    lines = np.array([int(s["line"]) for s in stations])
    lats = np.array([float(s["lat"]) for s in stations])
    lons = np.array([float(s["lon"]) for s in stations])

    failures: list[str] = []
    warnings: list[str] = []

    if not matrix_path.exists():
        print(f"FAIL: File not found: {matrix_path}")
        return False

    A = np.load(matrix_path)

    # --- 1. Universal format checks ---
    if A.shape != (n_expected, n_expected):
        failures.append(f"Shape must be ({n_expected}, {n_expected}), got {A.shape}.")
        # Cannot safely run elementwise checks if shape is wrong
        for f in failures:
            print(f"  [FAIL] {f}")
        return False

    if A.dtype != np.float32:
        failures.append(f"dtype must be float32, got {A.dtype}. Save with `A.astype(np.float32)`.")

    if not np.isfinite(A).all():
        failures.append("Matrix contains NaN or Inf values.")

    if float(A.min()) < 0.0 or float(A.max()) > 1.0 + 1e-6:
        failures.append(f"Values must lie strictly in [0.0, 1.0], got min={A.min():.6f}, max={A.max():.6f}.")

    diag_max = float(np.max(np.abs(np.diag(A))))
    if diag_max > 1e-7:
        failures.append(
            f"Diagonal must be 0.0 on disk (raw unnormalized format; self-loops are added at model load time). Max |diag|={diag_max:.6f}."
        )

    if not np.allclose(A, A.T, atol=1e-6):
        max_asym = float(np.max(np.abs(A - A.T)))
        failures.append(f"Matrix must be symmetric (A == A.T). Max |A - A.T|={max_asym:.6f}.")

    nz_mask = A > 0
    n_dir = int(nz_mask.sum())
    n_undir = int(np.triu(nz_mask, k=1).sum())
    if n_undir == 0:
        failures.append("Matrix is completely empty (0 non-zero edges).")

    sparsity = (1.0 - n_dir / A.size) * 100.0
    n_comp, _ = connected_components(nz_mask.astype(int), directed=False)
    degrees = nz_mask.sum(axis=1)

    rows, cols = np.where(np.triu(nz_mask, k=1))
    edge_dists = np.array([haversine_km(lats[i], lons[i], lats[j], lons[j]) for i, j in zip(rows, cols)]) if len(rows) else np.array([])
    same_line_edges = int(np.sum(lines[rows] == lines[cols])) if len(rows) else 0
    diff_line_edges = int(np.sum(lines[rows] != lines[cols])) if len(rows) else 0
    unique_pos_vals = np.unique(np.round(A[nz_mask], 6)) if n_dir else np.array([])

    # --- 2. Type-specific checks ---
    if mtype in ("track", "transfer", "bin"):
        if not np.all(np.isclose(A[nz_mask], 1.0, atol=1e-6)):
            failures.append(f"'{mtype}' must be binary {{0.0, 1.0}}, found extra values: {unique_pos_vals[:8]}.")

    if mtype == "track":
        if diff_line_edges > 0:
            failures.append(f"'track' must only contain same-line edges, found {diff_line_edges} cross-line edges.")
        if n_comp != 8:
            failures.append(f"'track' must have exactly 8 connected components (1 per Seoul Metro line), got {n_comp}.")
        if len(edge_dists) and edge_dists.max() > 5.0:
            bad_idx = int(np.argmax(edge_dists))
            i, j = rows[bad_idx], cols[bad_idx]
            failures.append(
                f"Suspiciously long track edge ({edge_dists[bad_idx]:.2f} km): "
                f"{stations[i]['station_no']} {stations[i]['name_en']} <-> {stations[j]['station_no']} {stations[j]['name_en']}."
            )

    elif mtype == "transfer":
        if same_line_edges > 0:
            failures.append(f"'transfer' must only contain cross-line edges, found {same_line_edges} same-line edges.")
        if len(edge_dists) and edge_dists.max() > 3.0:
            bad_idx = int(np.argmax(edge_dists))
            i, j = rows[bad_idx], cols[bad_idx]
            failures.append(
                f"Suspiciously long transfer edge ({edge_dists[bad_idx]:.2f} km): "
                f"{stations[i]['station_no']} {stations[i]['name_en']} <-> {stations[j]['station_no']} {stations[j]['name_en']}."
            )
        if n_undir < 30:
            warnings.append(f"Only {n_undir} transfer edges found (expected ~35-42 across 32+ hubs).")

    elif mtype == "bin":
        if n_comp != 1:
            failures.append(f"'bin' must form 1 single connected network across all 266 stations, got {n_comp} components.")

    elif mtype == "type":
        if n_comp != 1:
            failures.append(f"'type' must form 1 single connected network, got {n_comp} components.")
        if len(unique_pos_vals) < 2:
            warnings.append(f"'type' only has {len(unique_pos_vals)} unique positive weight(s): {unique_pos_vals} (expected rail vs transfer weights).")

    elif mtype == "dist":
        if n_comp != 1:
            failures.append(f"'dist' must form 1 single connected network, got {n_comp} components.")
        if len(unique_pos_vals) < 10:
            warnings.append(f"'dist' has very few unique weights ({len(unique_pos_vals)}); expected continuous distance decay values.")
        bin_path = matrix_path.parent / "A_bin.npy"
        if bin_path.exists():
            A_bin = np.load(bin_path)
            if not np.array_equal(nz_mask, A_bin > 0):
                failures.append("'dist' non-zero edge positions must match A_bin.npy exactly.")

    elif mtype == "walk":
        if same_line_edges > 0:
            failures.append(f"'walk' should only connect different-line stations, found {same_line_edges} same-line edges.")
        if len(edge_dists) and edge_dists.max() > 0.55:
            bad_idx = int(np.argmax(edge_dists))
            i, j = rows[bad_idx], cols[bad_idx]
            failures.append(
                f"'walk' edge exceeds 0.5 km threshold ({edge_dists[bad_idx]:.3f} km): "
                f"{stations[i]['station_no']} {stations[i]['name_en']} <-> {stations[j]['station_no']} {stations[j]['name_en']}."
            )
        bin_path = matrix_path.parent / "A_bin.npy"
        if bin_path.exists():
            A_bin = np.load(bin_path)
            overlap = int(np.triu(nz_mask & (A_bin > 0), k=1).sum())
            if overlap > 0:
                failures.append(f"'walk' must be 100% disjoint from A_bin.npy, found {overlap} overlapping edge(s).")

    elif mtype == "sim_train":
        if sparsity < 90.0:
            failures.append(f"'sim_train' is too dense ({sparsity:.2f}% sparse; must be >= 90% sparse via top-k sparsification).")
        if len(unique_pos_vals) < 10:
            warnings.append(f"'sim_train' has very few unique weights ({len(unique_pos_vals)}); expected continuous correlations.")

    # --- 3. Report ---
    print("=" * 72)
    print(f"Matrix Validation Report: {matrix_path.name} (type='{mtype}')")
    print("=" * 72)
    print(f"  Shape / dtype      : {A.shape} / {A.dtype}")
    print(f"  Value range (nz)   : min={A[nz_mask].min():.4f}, max={A[nz_mask].max():.4f}" if n_dir else "  Value range (nz)   : EMPTY")
    print(f"  Undirected edges   : {n_undir} (same-line={same_line_edges}, cross-line={diff_line_edges})")
    print(f"  Sparsity (zeros)   : {sparsity:.2f}%")
    print(f"  Degree (min/avg/max): {int(degrees.min())} / {degrees.mean():.2f} / {int(degrees.max())}")
    print(f"  Connected comps    : {n_comp}")
    if len(edge_dists):
        print(f"  Edge dist (km)     : min={edge_dists.min():.3f}, median={np.median(edge_dists):.3f}, max={edge_dists.max():.3f}")

    for w in warnings:
        print(f"  [WARN] {w}")
    for f in failures:
        print(f"  [FAIL] {f}")

    if not no_plot and n_undir > 0:
        plot_path = DEFAULT_PLOT_DIR / f"{matrix_path.stem}_preview.png"
        plot_matrix_preview(A, stations, matrix_path, mtype, plot_path)
        print(f"  Preview plot saved : {plot_path.relative_to(ROOT)}")

    passed = len(failures) == 0
    print("-" * 72)
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    print("=" * 72)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a 266x266 Seoul Metro static adjacency matrix.")
    parser.add_argument("--matrix", required=True, help="Path to the .npy matrix file (e.g. processed/graphs/A_track.npy)")
    parser.add_argument("--type", required=True, choices=VALID_TYPES, help="Matrix type to validate against.")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating the preview PNG map.")
    args = parser.parse_args()

    ok = validate(Path(args.matrix), args.type, no_plot=args.no_plot)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
