"""
Phase 1 (Track 2): Build the cross-line transfer hub adjacency matrix (`A_transfer.npy`).

- Reads the canonical 266-station node order from `processed/station_index.json`.
- Connects cross-line transfer hubs only (same-line track edges stay 0.0):
  1. All 31 exact-name multi-line hubs (including 3-way triangles for DDP and Jongno 3-ga).
  2. Hidden alias: 432 Chongshin Univ. (Isu) <-> 2738 Isu.
  3. Line 2 Sinjeong branch junction: 249 Sinjeongnegeori <-> 2519 Kkachisan.
  4. Line 3<->4 Chungmuro bridge (321 excluded from 266 core): 423 <-> 320 and 423 <-> 322.
- Saves raw, unnormalized binary float32 `(266, 266)` array with zero diagonal to
  `processed/graphs/A_transfer.npy`.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

try:
    from validate_matrix import haversine_km, load_station_index
except ImportError:
    from src.graphs.validate_matrix import haversine_km, load_station_index


ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "processed" / "graphs" / "A_transfer.npy"

SPECIAL_TRANSFERS: list[tuple[int, int, str]] = [
    (432, 2738, "Isu hidden alias (Line 4 Chongshin Univ. <-> Line 7 Isu)"),
    (249, 2519, "Sinjeong branch junction (Line 2 Sinjeongnegeori <-> Line 5 Kkachisan)"),
    (423, 320, "Chungmuro L3<->L4 bridge (321 excluded; Line 4 Chungmuro <-> Line 3 Euljiro 3-ga)"),
    (423, 322, "Chungmuro L3<->L4 bridge (321 excluded; Line 4 Chungmuro <-> Line 3 Dongguk Univ.)"),
]


def add_undirected_edge(
    A: np.ndarray,
    idx_a: int,
    idx_b: int,
    stations: list[dict],
) -> None:
    """Set symmetric binary transfer edge after verifying cross-line constraint."""
    if idx_a == idx_b:
        raise ValueError(f"Self-loop attempted at node_idx={idx_a}")
    line_a = int(stations[idx_a]["line"])
    line_b = int(stations[idx_b]["line"])
    if line_a == line_b:
        raise ValueError(
            f"Transfer edge must cross lines, got same line {line_a}: "
            f"{stations[idx_a]['station_no']} <-> {stations[idx_b]['station_no']}"
        )
    A[idx_a, idx_b] = 1.0
    A[idx_b, idx_a] = 1.0


def build_transfer_matrix(stations: list[dict]) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    """Construct raw (266, 266) float32 transfer adjacency matrix and edge audit log."""
    n = len(stations)
    A = np.zeros((n, n), dtype=np.float32)
    sno_to_idx = {int(s["station_no"]): int(s["node_idx"]) for s in stations}
    edge_log: list[tuple[int, int, str]] = []

    # 1. Exact-name multi-line transfer hubs (grouped by canonical English name)
    by_name: dict[str, list[dict]] = defaultdict(list)
    for st in stations:
        by_name[st["name_en"]].append(st)

    for name_en in sorted(by_name):
        group = by_name[name_en]
        if len(group) < 2:
            continue
        for st_a, st_b in combinations(group, 2):
            i, j = int(st_a["node_idx"]), int(st_b["node_idx"])
            add_undirected_edge(A, i, j, stations)
            edge_log.append((i, j, f"exact-name ({name_en})"))

    # 2. Special topological / alias transfer pairs
    for sno_a, sno_b, reason in SPECIAL_TRANSFERS:
        if sno_a not in sno_to_idx or sno_b not in sno_to_idx:
            raise KeyError(f"Special transfer station missing from station_index.json: {(sno_a, sno_b)}")
        i, j = sno_to_idx[sno_a], sno_to_idx[sno_b]
        if A[i, j] == 0.0:
            add_undirected_edge(A, i, j, stations)
            edge_log.append((i, j, reason))

    return A, edge_log


def main() -> None:
    stations = load_station_index()
    A, edge_log = build_transfer_matrix(stations)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH, A.astype(np.float32))

    dists = [
        haversine_km(
            stations[i]["lat"], stations[i]["lon"],
            stations[j]["lat"], stations[j]["lon"],
        )
        for i, j, _ in edge_log
    ]
    print(f"Built {OUT_PATH.relative_to(ROOT)} | shape={A.shape} | dtype={A.dtype}")
    print(f"Total undirected transfer edges: {len(edge_log)} ({int(np.count_nonzero(A))} directed non-zeros)")
    print(f"Distance range (km): min={min(dists):.3f}, median={float(np.median(dists)):.3f}, max={max(dists):.3f}")
    print("\nEdge audit:")
    for (i, j, tag), dist in zip(edge_log, dists):
        sa, sb = stations[i], stations[j]
        print(
            f"  L{sa['line']} {sa['station_no']} {sa['name_en']} <-> "
            f"L{sb['line']} {sb['station_no']} {sb['name_en']} "
            f"({dist:.3f} km) [{tag}]"
        )


if __name__ == "__main__":
    main()
