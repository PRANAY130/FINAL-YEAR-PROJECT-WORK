"""
Phase 1 (Track 1): Build the same-line rail track adjacency matrix (`A_track.npy`).

- Reads the canonical 266-station node order from `processed/station_index.json`.
- Connects physically consecutive stations on the SAME line only (cross-line
  transfers stay 0.0 and live in `A_transfer.npy`).
- Explicitly encodes verified Seoul Metro topology exceptions:
  1. Line 1: 155 Dongdaemun <-> 159 Dongmyo <-> 156 Sinseol-dong.
  2. Line 2: Circular loop (201..243..201) + Seongsu branch
     (211 <-> 244 <-> 245 <-> 250 Yongdu <-> 246) + Sinjeong branch
     (234 <-> 247 <-> 248 <-> 249).
  3. Line 3: Bridges excluded 321 Chungmuro gap via 320 <-> 322.
  4. Line 5: Forks at 2549 Gangdong into 2550..2554 and 2555..2561.
  5. Line 6: Eungam loop (2611 <-> 2612 <-> 2613 <-> 2614 <-> 2616 <-> 2611,
     bridging excluded 2615) + main trunk (2611 <-> 2617..2648).
  6. Lines 4, 7, 8: Sequential station codes within the 266 core nodes.
- Saves raw, unnormalized binary float32 `(266, 266)` array with zero diagonal to
  `processed/graphs/A_track.npy`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

try:
    from validate_matrix import haversine_km, load_station_index
except ImportError:
    from src.graphs.validate_matrix import haversine_km, load_station_index


ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "processed" / "graphs" / "A_track.npy"


def add_track_edge(
    A: np.ndarray,
    sno_a: int,
    sno_b: int,
    stations: list[dict],
    sno_to_idx: dict[int, int],
    edge_log: list[tuple[int, int, str]],
    reason: str,
) -> None:
    """Set symmetric binary same-line rail edge after verifying constraints."""
    for sno in (sno_a, sno_b):
        if sno not in sno_to_idx:
            raise KeyError(f"Station No {sno} missing from station_index.json")

    idx_a = sno_to_idx[sno_a]
    idx_b = sno_to_idx[sno_b]

    if idx_a == idx_b:
        raise ValueError(f"Self-loop attempted at station_no={sno_a} (node_idx={idx_a})")

    line_a = int(stations[idx_a]["line"])
    line_b = int(stations[idx_b]["line"])
    if line_a != line_b:
        raise ValueError(
            f"Track edge must stay on the same line, got L{line_a} {sno_a} <-> L{line_b} {sno_b}"
        )

    if A[idx_a, idx_b] != 0.0:
        raise ValueError(f"Duplicate track edge attempted: {sno_a} <-> {sno_b}")

    A[idx_a, idx_b] = 1.0
    A[idx_b, idx_a] = 1.0
    edge_log.append((idx_a, idx_b, reason))


def connect_chain(
    A: np.ndarray,
    seq: list[int],
    stations: list[dict],
    sno_to_idx: dict[int, int],
    edge_log: list[tuple[int, int, str]],
    reason: str,
) -> None:
    """Connect consecutive stations along an ordered same-line sequence."""
    for sno_a, sno_b in zip(seq[:-1], seq[1:]):
        add_track_edge(A, sno_a, sno_b, stations, sno_to_idx, edge_log, reason)


def build_track_matrix(stations: list[dict]) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
    """Construct raw (266, 266) float32 same-line track adjacency matrix."""
    n = len(stations)
    A = np.zeros((n, n), dtype=np.float32)
    sno_to_idx = {int(s["station_no"]): int(s["node_idx"]) for s in stations}
    edge_log: list[tuple[int, int, str]] = []

    # Line 1: 159 Dongmyo sits physically between 155 Dongdaemun and 156 Sinseol-dong
    connect_chain(
        A,
        [150, 151, 152, 153, 154, 155, 159, 156, 157, 158],
        stations,
        sno_to_idx,
        edge_log,
        "Line 1 trunk (159 Dongmyo between 155 & 156)",
    )

    # Line 2: Circular main loop (201..243..201) + Seongsu branch + Sinjeong branch
    connect_chain(
        A,
        list(range(201, 244)) + [201],
        stations,
        sno_to_idx,
        edge_log,
        "Line 2 main loop",
    )
    connect_chain(
        A,
        [211, 244, 245, 250, 246],
        stations,
        sno_to_idx,
        edge_log,
        "Line 2 Seongsu branch (250 Yongdu between 245 & 246)",
    )
    connect_chain(
        A,
        [234, 247, 248, 249],
        stations,
        sno_to_idx,
        edge_log,
        "Line 2 Sinjeong branch",
    )

    # Line 3: Bridge excluded 321 gap via 320 Euljiro 3-ga <-> 322 Dongguk Univ.
    connect_chain(
        A,
        list(range(309, 321)) + list(range(322, 343)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 3 trunk (320 <-> 322 bridge across excluded 321)",
    )

    # Line 4: Sequential 409..434
    connect_chain(
        A,
        list(range(409, 435)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 4 trunk",
    )

    # Line 5: Trunk 2511..2549 (Gangdong), then fork into 2550..2554 and 2555..2561
    connect_chain(
        A,
        list(range(2511, 2550)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 5 main trunk",
    )
    connect_chain(
        A,
        [2549] + list(range(2550, 2555)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 5 Sangil branch",
    )
    connect_chain(
        A,
        [2549] + list(range(2555, 2562)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 5 Macheon branch",
    )

    # Line 6: Eungam loop (bridging excluded 2615) + main trunk 2611..2648
    connect_chain(
        A,
        [2611, 2612, 2613, 2614, 2616, 2611],
        stations,
        sno_to_idx,
        edge_log,
        "Line 6 Eungam loop (bridging excluded 2615)",
    )
    connect_chain(
        A,
        [2611] + list(range(2617, 2649)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 6 main trunk",
    )

    # Line 7: Sequential 2711..2752
    connect_chain(
        A,
        list(range(2711, 2753)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 7 trunk",
    )

    # Line 8: Sequential 2811..2827
    connect_chain(
        A,
        list(range(2811, 2828)),
        stations,
        sno_to_idx,
        edge_log,
        "Line 8 trunk",
    )

    # Ensure every single station in station_index.json is connected to at least 1 track edge
    isolated = [
        f"{stations[idx]['station_no']} {stations[idx]['name_en']}"
        for idx in range(n)
        if np.count_nonzero(A[idx]) == 0
    ]
    if isolated:
        raise RuntimeError(f"Found isolated station(s) with 0 track edges: {isolated}")

    return A, edge_log


def main() -> None:
    stations = load_station_index()
    A, edge_log = build_track_matrix(stations)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH, A.astype(np.float32))

    edge_records = [
        (
            i,
            j,
            tag,
            haversine_km(
                stations[i]["lat"],
                stations[i]["lon"],
                stations[j]["lat"],
                stations[j]["lon"],
            ),
        )
        for i, j, tag in edge_log
    ]
    dists = [r[3] for r in edge_records]
    per_line_counts = Counter(int(stations[i]["line"]) for i, _, _ in edge_log)

    print(f"Built {OUT_PATH.relative_to(ROOT)} | shape={A.shape} | dtype={A.dtype}")
    print(f"Total undirected track edges: {len(edge_log)} ({int(np.count_nonzero(A))} directed non-zeros)")
    print(f"Distance range (km): min={min(dists):.3f}, median={float(np.median(dists)):.3f}, max={max(dists):.3f}")
    print("Per-line undirected edges:")
    for ln in range(1, 9):
        print(f"  Line {ln}: {per_line_counts[ln]}")

    print("\nTop 10 longest track edges (sanity check):")
    for i, j, tag, dist in sorted(edge_records, key=lambda x: x[3], reverse=True)[:10]:
        sa, sb = stations[i], stations[j]
        print(
            f"  L{sa['line']} {sa['station_no']} {sa['name_en']} <-> "
            f"{sb['station_no']} {sb['name_en']} ({dist:.3f} km) [{tag}]"
        )


if __name__ == "__main__":
    main()
