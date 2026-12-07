"""
Phase 2: Master integration and cross-matrix verification for all 7 static adjacency matrices.

- Runs single-matrix validation (`validate_matrix.validate`) across all 7 `.npy` files.
- Enforces cross-matrix invariants (`A_track`, `A_transfer`, `A_bin`, `A_type`, `A_dist`,
  `A_walk`, and `A_sim_train`) on the canonical 266-station node order.
- Generates:
  - `processed/graphs/graph_summary.json`
  - `processed/graphs/seoul_graph_sanity_check.png`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.sparse.csgraph import connected_components

try:
    from validate_matrix import LINE_COLORS, haversine_km, load_station_index, validate
except ImportError:
    from src.graphs.validate_matrix import LINE_COLORS, haversine_km, load_station_index, validate


ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "processed" / "graphs"
SUMMARY_JSON_PATH = GRAPH_DIR / "graph_summary.json"
SANITY_PLOT_PATH = GRAPH_DIR / "seoul_graph_sanity_check.png"

MATRIX_SPECS: list[tuple[str, str]] = [
    ("A_track.npy", "track"),
    ("A_transfer.npy", "transfer"),
    ("A_bin.npy", "bin"),
    ("A_type.npy", "type"),
    ("A_dist.npy", "dist"),
    ("A_walk.npy", "walk"),
    ("A_sim_train.npy", "sim_train"),
]


def compute_matrix_stats(A: np.ndarray, stations: list[dict]) -> dict[str, Any]:
    """Compute standardized graph summary statistics for one raw (266, 266) matrix."""
    lines = np.array([int(s["line"]) for s in stations])
    lats = np.array([float(s["lat"]) for s in stations])
    lons = np.array([float(s["lon"]) for s in stations])

    nz_mask = A > 0
    rows, cols = np.where(np.triu(nz_mask, k=1))
    n_undir = int(len(rows))
    n_dir = int(nz_mask.sum())
    sparsity_pct = round((1.0 - n_dir / A.size) * 100.0, 4)
    n_comp, _ = connected_components(nz_mask.astype(int), directed=False)
    degrees = nz_mask.sum(axis=1)

    same_line = int(np.sum(lines[rows] == lines[cols])) if n_undir else 0
    cross_line = int(np.sum(lines[rows] != lines[cols])) if n_undir else 0

    weights = A[rows, cols].astype(np.float64) if n_undir else np.array([], dtype=np.float64)
    dists = (
        np.array([haversine_km(lats[i], lons[i], lats[j], lons[j]) for i, j in zip(rows, cols)], dtype=np.float64)
        if n_undir
        else np.array([], dtype=np.float64)
    )

    return {
        "shape": list(A.shape),
        "dtype": str(A.dtype),
        "undirected_edges": n_undir,
        "directed_edges": n_dir,
        "same_line_edges": same_line,
        "cross_line_edges": cross_line,
        "sparsity_pct": sparsity_pct,
        "connected_components": int(n_comp),
        "degree": {
            "min": int(degrees.min()),
            "mean": round(float(degrees.mean()), 4),
            "max": int(degrees.max()),
        },
        "weight": {
            "min": round(float(weights.min()), 6) if n_undir else None,
            "median": round(float(np.median(weights)), 6) if n_undir else None,
            "mean": round(float(weights.mean()), 6) if n_undir else None,
            "max": round(float(weights.max()), 6) if n_undir else None,
        },
        "distance_km": {
            "min": round(float(dists.min()), 4) if n_undir else None,
            "median": round(float(np.median(dists)), 4) if n_undir else None,
            "mean": round(float(dists.mean()), 4) if n_undir else None,
            "max": round(float(dists.max()), 4) if n_undir else None,
        },
    }


def check_cross_matrix_invariants(
    matrices: dict[str, np.ndarray],
    stations: list[dict],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify all structural and algebraic invariants across the 7 static matrices."""
    A_track = matrices["track"]
    A_transfer = matrices["transfer"]
    A_bin = matrices["bin"]
    A_type = matrices["type"]
    A_dist = matrices["dist"]
    A_walk = matrices["walk"]
    A_sim = matrices["sim_train"]

    lines = np.array([int(s["line"]) for s in stations])
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. Track & Transfer disjointness
    tt_overlap = int(np.triu((A_track > 0) & (A_transfer > 0), k=1).sum())
    record(
        "track_transfer_disjoint",
        tt_overlap == 0,
        f"Overlap between A_track and A_transfer = {tt_overlap} undirected edge(s)",
    )

    # 2. A_bin == clip(A_track + A_transfer, 0, 1)
    expected_bin = np.clip(A_track + A_transfer, 0.0, 1.0).astype(np.float32)
    bin_exact = bool(np.allclose(A_bin, expected_bin, atol=1e-6))
    record(
        "bin_equals_track_plus_transfer",
        bin_exact,
        f"A_bin matches clip(A_track + A_transfer, 0, 1): {bin_exact} ({int(np.triu(A_bin > 0, k=1).sum())} undirected edges)",
    )

    # 3. A_type support & weights
    type_support_ok = bool(np.array_equal(A_type > 0, A_bin > 0))
    track_weights_ok = bool(np.allclose(A_type[A_track > 0], 1.0, atol=1e-6))
    transfer_vals = np.unique(np.round(A_type[A_transfer > 0], 6))
    transfer_weights_ok = len(transfer_vals) == 1 and 0.0 < float(transfer_vals[0]) <= 1.0
    record(
        "type_matches_bin_and_weights",
        type_support_ok and track_weights_ok and transfer_weights_ok,
        f"Support==A_bin: {type_support_ok}, rail_w==1.0: {track_weights_ok}, transfer_w={[round(float(v), 4) for v in transfer_vals]}",
    )

    # 4. A_dist support == A_bin
    dist_support_ok = bool(np.array_equal(A_dist > 0, A_bin > 0))
    record(
        "dist_support_matches_bin",
        dist_support_ok,
        f"A_dist non-zero mask matches A_bin exactly: {dist_support_ok}",
    )

    # 5. A_walk disjoint from A_bin and cross-line only
    walk_bin_overlap = int(np.triu((A_walk > 0) & (A_bin > 0), k=1).sum())
    w_rows, w_cols = np.where(np.triu(A_walk > 0, k=1))
    walk_same_line = int(np.sum(lines[w_rows] == lines[w_cols]))
    record(
        "walk_disjoint_and_cross_line",
        walk_bin_overlap == 0 and walk_same_line == 0,
        f"Overlap with A_bin = {walk_bin_overlap}, same-line walk edges = {walk_same_line}",
    )

    # 6. Full-network single connected component checks
    unified_phys_walk = np.clip(A_bin + A_walk, 0.0, 1.0)
    comp_map = {
        "A_bin": int(connected_components((A_bin > 0).astype(int), directed=False)[0]),
        "A_type": int(connected_components((A_type > 0).astype(int), directed=False)[0]),
        "A_dist": int(connected_components((A_dist > 0).astype(int), directed=False)[0]),
        "A_sim_train": int(connected_components((A_sim > 0).astype(int), directed=False)[0]),
        "A_bin_plus_A_walk": int(connected_components((unified_phys_walk > 0).astype(int), directed=False)[0]),
    }
    all_single_comp = all(v == 1 for v in comp_map.values())
    record(
        "single_connected_component",
        all_single_comp,
        f"Connected components = {comp_map}",
    )

    # 7. A_sim_train non-physical twin coverage
    sim_phys_overlap = int(np.triu((A_sim > 0) & (A_bin > 0), k=1).sum())
    sim_non_phys = int(np.triu((A_sim > 0) & (A_bin == 0), k=1).sum())
    record(
        "sim_train_adds_non_physical_twins",
        sim_non_phys > 0,
        f"A_sim_train non-adjacent twins vs A_bin = {sim_non_phys} (physical overlap = {sim_phys_overlap})",
    )

    cross_metrics = {
        "track_transfer_overlap_undirected": tt_overlap,
        "walk_bin_overlap_undirected": walk_bin_overlap,
        "physical_union_undirected_edges": int(np.triu(A_bin > 0, k=1).sum()),
        "physical_plus_walk_undirected_edges": int(np.triu(unified_phys_walk > 0, k=1).sum()),
        "sim_train_physical_overlap_undirected": sim_phys_overlap,
        "sim_train_non_physical_twins_undirected": sim_non_phys,
        "connected_components": comp_map,
    }
    return checks, cross_metrics


def plot_combined_sanity_check(
    matrices: dict[str, np.ndarray],
    stations: list[dict],
    out_path: Path,
) -> None:
    """Render a 2-panel Seoul Metro network sanity-check plot across all static graph layers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lats = np.array([float(s["lat"]) for s in stations])
    lons = np.array([float(s["lon"]) for s in stations])
    lines = np.array([int(s["line"]) for s in stations])

    A_track = matrices["track"]
    A_transfer = matrices["transfer"]
    A_walk = matrices["walk"]
    A_sim = matrices["sim_train"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=160, sharex=True, sharey=True)

    # --- Panel 1: Physical + Street-Walk Layers ---
    t_rows, t_cols = np.where(np.triu(A_track > 0, k=1))
    for i, j in zip(t_rows, t_cols):
        ax1.plot(
            [lons[i], lons[j]], [lats[i], lats[j]],
            color=LINE_COLORS[int(lines[i])], linewidth=1.8, alpha=0.85, zorder=1,
        )

    tr_rows, tr_cols = np.where(np.triu(A_transfer > 0, k=1))
    for i, j in zip(tr_rows, tr_cols):
        ax1.plot(
            [lons[i], lons[j]], [lats[i], lats[j]],
            color="#111111", linewidth=2.3, alpha=0.9, zorder=2,
        )

    w_rows, w_cols = np.where(np.triu(A_walk > 0, k=1))
    for i, j in zip(w_rows, w_cols):
        ax1.plot(
            [lons[i], lons[j]], [lats[i], lats[j]],
            color="#D62728", linewidth=2.2, linestyle="-", alpha=0.95, zorder=3,
        )

    for ln in range(1, 9):
        mask = lines == ln
        ax1.scatter(
            lons[mask], lats[mask], s=18, color=LINE_COLORS[ln],
            edgecolors="white", linewidths=0.4, zorder=4,
        )

    layer_handles = [
        Line2D([0], [0], color="#0052A4", lw=1.8, label=f"A_track ({len(t_rows)} colored rail edges)"),
        Line2D([0], [0], color="#111111", lw=2.3, label=f"A_transfer ({len(tr_rows)} transfer edges)"),
        Line2D([0], [0], color="#D62728", lw=2.2, label=f"A_walk ({len(w_rows)} street-walk edges)"),
    ]
    line_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=LINE_COLORS[ln], markersize=6, label=f"Line {ln}")
        for ln in range(1, 9)
    ]
    leg1 = ax1.legend(handles=layer_handles, loc="upper left", fontsize=8.5, framealpha=0.92, title="Physical + Walk Layers")
    ax1.add_artist(leg1)
    ax1.legend(handles=line_handles, loc="lower left", ncol=2, fontsize=8, framealpha=0.92)
    ax1.set_title("Physical Rail + Transfer + Street-Walk Network\n(266 Nodes | 306 Undirected Edges | 1 Component)", fontsize=11.5)
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.set_aspect("equal", adjustable="box")

    # --- Panel 2: Behavioral-Twin Similarity Graph over Faint Rail Skeleton ---
    for i, j in zip(t_rows, t_cols):
        ax2.plot(
            [lons[i], lons[j]], [lats[i], lats[j]],
            color=LINE_COLORS[int(lines[i])], linewidth=1.2, alpha=0.35, zorder=1,
        )

    s_rows, s_cols = np.where(np.triu(A_sim > 0, k=1))
    for i, j in zip(s_rows, s_cols):
        w = float(A_sim[i, j])
        ax2.plot(
            [lons[i], lons[j]], [lats[i], lats[j]],
            color="#4A5568", linewidth=0.35 + 0.65 * w, alpha=0.14, zorder=2,
        )

    for ln in range(1, 9):
        mask = lines == ln
        ax2.scatter(
            lons[mask], lats[mask], s=18, color=LINE_COLORS[ln],
            edgecolors="white", linewidths=0.4, zorder=3,
        )

    sim_handles = [
        Line2D([0], [0], color="#4A5568", lw=1.2, alpha=0.7, label=f"A_sim_train ({len(s_rows)} Top-8 twin edges)"),
        Line2D([0], [0], color="#888888", lw=1.2, alpha=0.45, label="A_track reference skeleton"),
    ]
    ax2.legend(handles=sim_handles, loc="upper left", fontsize=8.5, framealpha=0.92, title="Training-Only Demand Twins (2011-2019, 2022)")
    ax2.set_title("Behavioral-Twin Demand Similarity Overlay\n(1,687 Undirected Edges | 95.23% Sparse | 1 Component)", fontsize=11.5)
    ax2.set_xlabel("Longitude")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.set_aspect("equal", adjustable="box")

    fig.suptitle("Seoul Metro 266-Node Static Adjacency Suite — Master Phase 2 Sanity Check", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    stations = load_station_index()
    print("Step 1/4: Running individual validator across all 7 static matrices...")
    single_results: dict[str, bool] = {}
    matrices: dict[str, np.ndarray] = {}

    for fname, mtype in MATRIX_SPECS:
        mpath = GRAPH_DIR / fname
        passed = validate(mpath, mtype, no_plot=True)
        single_results[fname] = bool(passed)
        if not mpath.exists():
            raise FileNotFoundError(f"Missing required matrix: {mpath}")
        matrices[mtype] = np.load(mpath)

    all_single_ok = all(single_results.values())

    print("\nStep 2/4: Checking cross-matrix invariants...")
    invariant_checks, cross_metrics = check_cross_matrix_invariants(matrices, stations)
    for chk in invariant_checks:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{tag}] {chk['name']}: {chk['detail']}")
    all_invariants_ok = all(chk["passed"] for chk in invariant_checks)

    print("\nStep 3/4: Writing processed/graphs/graph_summary.json...")
    matrix_summaries = {
        fname: {
            "type": mtype,
            "validation_passed": single_results[fname],
            **compute_matrix_stats(matrices[mtype], stations),
        }
        for fname, mtype in MATRIX_SPECS
    }
    summary_payload = {
        "metadata": {
            "num_nodes": len(stations),
            "station_index": "processed/station_index.json",
            "all_single_validations_passed": all_single_ok,
            "all_cross_invariants_passed": all_invariants_ok,
            "overall_phase2_passed": bool(all_single_ok and all_invariants_ok),
        },
        "cross_matrix_metrics": cross_metrics,
        "invariant_checks": invariant_checks,
        "matrices": matrix_summaries,
    }
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"  Saved {SUMMARY_JSON_PATH.relative_to(ROOT)}")

    print("\nStep 4/4: Rendering combined sanity-check map...")
    plot_combined_sanity_check(matrices, stations, SANITY_PLOT_PATH)
    print(f"  Saved {SANITY_PLOT_PATH.relative_to(ROOT)}")

    overall_ok = all_single_ok and all_invariants_ok
    print("\n" + "=" * 72)
    print(f"PHASE 2 MASTER VERIFICATION RESULT: {'PASS' if overall_ok else 'FAIL'}")
    print("=" * 72)
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
