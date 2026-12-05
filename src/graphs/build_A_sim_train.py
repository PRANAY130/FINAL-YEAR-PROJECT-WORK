"""
Phase 1 (Track 6): Build the behavioral-twin demand-similarity matrix (`A_sim_train.npy`).

- Reads the canonical 266-station node order from `processed/station_index.json`.
- STRICT NO-LEAKAGE POLICY:
  - Uses ONLY training years `2011-2019` and `2022` (10 years = 3,652 days =
    69,388 canonical 19-slot hourly steps).
  - Excludes peak COVID lockdown years `2020-2021` so lockdown closures do not
    distort normal behavioral twins.
  - NEVER loads `2023` (Validation) or `2024-2025` (Test) CSVs.
- Unifies each year to the canonical 19 hourly slots (`Before 06:00` .. `22:00-23:00`,
  `After 23:00` = `23:00-24:00 + After 24:00`), fixing the 2022-08-31 blank
  `Station No` (`Gwangmyeongsageori` -> `2750`) and filling Jan-May 2022
  post-midnight curfew NaNs with `0.0`.
- Computes pairwise Pearson correlation across standardized hourly boarding series,
  zeroes the diagonal, clips negatives to `0.0`, keeps Top-`k` (`k = 8`)
  strongest twins per row, symmetrizes via `0.5 * (A + A.T)`, and saves raw
  `float32` `(266, 266)` to `processed/graphs/A_sim_train.npy`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

try:
    from validate_matrix import load_station_index
except ImportError:
    from src.graphs.validate_matrix import load_station_index


ROOT = Path(__file__).resolve().parents[2]
TRANSLATED_DIR = ROOT / "Datasets" / "Translated Korean Dataset"
GRAPH_DIR = ROOT / "processed" / "graphs"
BIN_PATH = GRAPH_DIR / "A_bin.npy"
OUT_PATH = GRAPH_DIR / "A_sim_train.npy"

ALLOWED_YEARS: tuple[int, ...] = (2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2022)
FORBIDDEN_LEAKAGE_YEARS: set[int] = {2023, 2024, 2025}
DEFAULT_TOP_K = 8

MIDDLE_HOUR_COLS: list[str] = [f"{h:02d}:00-{h + 1:02d}:00" for h in range(6, 23)]
CANONICAL_SLOT_COLS: list[str] = ["slot_00"] + [f"slot_{i:02d}" for i in range(1, 18)] + ["slot_18"]


def _discover_training_csvs(years: tuple[int, ...]) -> list[tuple[int, Path]]:
    """Resolve training CSV paths while strictly enforcing no-leakage year guards."""
    if not set(years).isdisjoint(FORBIDDEN_LEAKAGE_YEARS):
        bad = sorted(set(years) & FORBIDDEN_LEAKAGE_YEARS)
        raise ValueError(f"NO-LEAKAGE VIOLATION: validation/test years {bad} are strictly forbidden.")
    if any(y < 2011 or y > 2022 for y in years):
        raise ValueError(f"Years must lie in 2011-2022 training window, got {years}")

    resolved: list[tuple[int, Path]] = []
    for yr in years:
        expected = TRANSLATED_DIR / f"Seoul_Metro_{yr}_Daily_Station_Hourly_Boarding_Alighting_Lines_1_8.csv"
        if not expected.exists():
            raise FileNotFoundError(f"Missing expected training CSV for {yr}: {expected}")
        resolved.append((yr, expected))
    return resolved


def _load_year_boarding_series(yr: int, path: Path, core_snos: list[int]) -> tuple[np.ndarray, int]:
    """Load one year's Boarding series aligned to (T_yr, 266) in station_index order."""
    if yr in FORBIDDEN_LEAKAGE_YEARS or yr not in ALLOWED_YEARS:
        raise RuntimeError(f"Blocked attempt to load disallowed year: {yr}")

    header = [c.strip() for c in pd.read_csv(path, nrows=0).columns.tolist()]
    date_col = next(c for c in header if c.lower() in ("date", "transport date"))
    sno_col = next(c for c in header if c.lower() == "station no")
    sname_col = next(c for c in header if c.lower() == "station name")
    type_col = next(c for c in header if c.lower() in ("type", "boarding/alighting"))

    early_col = "Before 06:00" if "Before 06:00" in header else "05:00-06:00"
    late_base_col = "23:00-24:00"
    late_extra_col = "After 24:00" if "After 24:00" in header else "00:00-01:00"

    hourly_src_cols = [early_col] + MIDDLE_HOUR_COLS + [late_base_col, late_extra_col]
    missing_cols = [c for c in hourly_src_cols if c not in header]
    if missing_cols:
        raise ValueError(f"Year {yr} CSV missing expected hourly columns: {missing_cols}")

    usecols = [date_col, sno_col, sname_col, type_col] + hourly_src_cols
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Filter to Boarding rows first
    is_boarding = df[type_col].astype(str).str.strip().str.lower() == "boarding"
    df = df.loc[is_boarding].copy()

    # Resolve Station No (fixing known 2022-08-31 blank Gwangmyeongsageori -> 2750)
    snos = pd.to_numeric(df[sno_col], errors="coerce")
    if yr == 2022:
        fix_mask = snos.isna() & (df[sname_col].astype(str).str.strip() == "Gwangmyeongsageori")
        if int(fix_mask.sum()) != 1:
            raise RuntimeError(f"Expected 1 blank Gwangmyeongsageori row in 2022, found {int(fix_mask.sum())}")
        snos = snos.mask(fix_mask, 2750)
    df["_sno"] = snos

    core_set = set(core_snos)
    df = df[df["_sno"].isin(core_set)].copy()
    df["_sno"] = df["_sno"].astype(int)

    # Parse hourly counts numerically
    for col in hourly_src_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if yr == 2022:
        # Jan 1 - May 31, 2022 post-midnight COVID curfew NaNs in `After 24:00` -> 0.0
        curfew_na = df[late_extra_col].isna()
        if curfew_na.any():
            bad_dates = df.loc[curfew_na, date_col].astype(str)
            if (bad_dates > "2022-05-31").any():
                raise RuntimeError("Found unexpected NaNs in 2022 After 24:00 after 2022-05-31")
            df[late_extra_col] = df[late_extra_col].fillna(0.0)

    if df[hourly_src_cols].isna().any().any():
        bad_counts = df[hourly_src_cols].isna().sum()
        raise RuntimeError(f"Unexpected NaNs in {yr} hourly columns: {bad_counts[bad_counts > 0].to_dict()}")

    # Map to canonical 19 hourly slots
    df["slot_00"] = df[early_col]
    for idx, col in enumerate(MIDDLE_HOUR_COLS, start=1):
        df[f"slot_{idx:02d}"] = df[col]
    df["slot_18"] = df[late_base_col] + df[late_extra_col]

    df[date_col] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    df = df.set_index([date_col, "_sno"])
    if not df.index.is_unique:
        raise RuntimeError(f"Duplicate (date, station_no) Boarding rows found in {yr}")

    dates = sorted(df.index.get_level_values(0).unique().tolist())
    n_days = len(dates)
    expected_days = 366 if (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)) else 365
    if n_days != expected_days:
        raise RuntimeError(f"Year {yr} expected {expected_days} days, got {n_days}")

    full_idx = pd.MultiIndex.from_product([dates, core_snos], names=[date_col, "_sno"])
    values = df[CANONICAL_SLOT_COLS].reindex(full_idx).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError(f"Missing station-day Boarding cells detected after reindexing {yr}")
    if (values < 0.0).any():
        raise RuntimeError(f"Negative Boarding counts detected in {yr}")

    # Reshape (n_days, 266, 19) -> (n_days, 19, 266) -> (n_days * 19, 266)
    n_stations = len(core_snos)
    hourly_matrix = values.reshape(n_days, n_stations, 19).transpose(0, 2, 1).reshape(n_days * 19, n_stations)
    return hourly_matrix, n_days


def build_sim_train_matrix(
    stations: list[dict],
    top_k: int = DEFAULT_TOP_K,
    years: tuple[int, ...] = ALLOWED_YEARS,
) -> tuple[np.ndarray, dict]:
    """Construct raw (266, 266) float32 `A_sim_train` matrix from training years only."""
    n_stations = len(stations)
    if not (1 <= top_k < n_stations):
        raise ValueError(f"top_k must be in [1, {n_stations - 1}], got {top_k}")

    core_snos = [int(s["station_no"]) for s in stations]
    csv_entries = _discover_training_csvs(years)

    yearly_blocks: list[np.ndarray] = []
    total_days = 0
    for yr, csv_path in csv_entries:
        block, n_days = _load_year_boarding_series(yr, csv_path, core_snos)
        yearly_blocks.append(block)
        total_days += n_days
        print(f"  Loaded {yr}: {n_days} days -> {block.shape[0]:,} hourly steps")

    Y = np.vstack(yearly_blocks)  # (T, 266)
    T = Y.shape[0]

    # Standardize each station's hourly series and compute pairwise Pearson correlation
    means = Y.mean(axis=0, keepdims=True)
    stds = Y.std(axis=0, ddof=0, keepdims=True)
    if np.any(stds <= 0.0):
        zero_std_idx = np.where(stds.ravel() <= 0.0)[0].tolist()
        raise RuntimeError(f"Found constant zero-variance station series at indices: {zero_std_idx}")

    Z = (Y - means) / stds
    R = (Z.T @ Z) / float(T)
    R = np.clip(R, -1.0, 1.0)
    np.fill_diagonal(R, 0.0)

    off_diag_mask = ~np.eye(n_stations, dtype=bool)
    raw_off_diag = R[off_diag_mask]

    # Clip negatives to 0.0, keep Top-k strongest positive twins per row
    R_pos = np.maximum(R, 0.0)
    R_topk = np.zeros_like(R_pos)
    for i in range(n_stations):
        row = R_pos[i]
        top_cols = np.argsort(-row, kind="mergesort")[:top_k]
        for j in top_cols:
            if row[j] > 0.0:
                R_topk[i, j] = row[j]

    # Symmetrize via 0.5 * (A + A.T)
    A_sim_f64 = 0.5 * (R_topk + R_topk.T)
    np.fill_diagonal(A_sim_f64, 0.0)
    A_sim = np.clip(A_sim_f64, 0.0, 1.0).astype(np.float32)

    # Check mutual vs one-sided edges before symmetrization
    dir_mask = R_topk > 0.0
    mutual_undir = int(np.triu(dir_mask & dir_mask.T, k=1).sum())
    one_sided_undir = int(np.triu(dir_mask ^ dir_mask.T, k=1).sum())

    if not np.isfinite(A_sim).all():
        raise RuntimeError("A_sim_train contains NaN or Inf values")
    if not np.allclose(A_sim, A_sim.T, atol=1e-6):
        raise RuntimeError("A_sim_train symmetry check failed")
    if float(np.max(np.abs(np.diag(A_sim)))) > 1e-7:
        raise RuntimeError("A_sim_train diagonal must be 0.0")

    stats = {
        "years": list(years),
        "total_days": total_days,
        "total_steps": T,
        "top_k": top_k,
        "raw_corr_min": float(raw_off_diag.min()),
        "raw_corr_median": float(np.median(raw_off_diag)),
        "raw_corr_max": float(raw_off_diag.max()),
        "mutual_undir": mutual_undir,
        "one_sided_undir": one_sided_undir,
    }
    return A_sim, stats


def _print_audit(A_sim: np.ndarray, stations: list[dict], stats: dict) -> None:
    nz_mask = A_sim > 0
    rows, cols = np.where(np.triu(nz_mask, k=1))
    weights = A_sim[rows, cols]
    n_undir = len(rows)
    n_dir = int(nz_mask.sum())
    sparsity = (1.0 - n_dir / A_sim.size) * 100.0
    degrees = nz_mask.sum(axis=1)
    n_comp, _ = connected_components(nz_mask.astype(int), directed=False)

    print(f"\n[A_sim_train.npy] shape={A_sim.shape} | dtype={A_sim.dtype} | top_k={stats['top_k']} | components={n_comp}")
    print(f"  Training span      : years={stats['years']} ({stats['total_days']:,} days = {stats['total_steps']:,} hourly steps)")
    print(
        f"  Raw off-diag corr  : min={stats['raw_corr_min']:.4f}, "
        f"median={stats['raw_corr_median']:.4f}, max={stats['raw_corr_max']:.4f}"
    )
    print(
        f"  Undirected edges   : {n_undir} (mutual={stats['mutual_undir']}, one-sided={stats['one_sided_undir']}) | "
        f"directed={n_dir}"
    )
    print(f"  Sparsity (zeros)   : {sparsity:.2f}%")
    print(f"  Degree (min/avg/max): {int(degrees.min())} / {degrees.mean():.2f} / {int(degrees.max())}")
    print(
        f"  Edge weights       : min={float(weights.min()):.4f}, median={float(np.median(weights)):.4f}, "
        f"mean={float(weights.mean()):.4f}, max={float(weights.max()):.4f}"
    )

    if BIN_PATH.exists():
        A_bin = np.load(BIN_PATH)
        bin_mask = A_bin > 0
        overlap = int(np.triu(nz_mask & bin_mask, k=1).sum())
        non_phys = n_undir - overlap
        print(f"  vs A_bin.npy       : physical_overlap={overlap}, non_adjacent_city_twins={non_phys}")

    # Sample behavioral-twin audit across distinct station archetypes
    sno_to_idx = {int(s["station_no"]): int(s["node_idx"]) for s in stations}
    archetypes = [
        (222, "CBD Office (Gangnam)"),
        (2527, "Finance Hub (Yeouido)"),
        (239, "University/Nightlife (Hongik Univ.)"),
        (2713, "Residential Commuter (Suraksan)"),
        (2513, "Airport Hub (Gimpo Int'l Airport)"),
    ]
    print("\nBehavioral-twin sanity audit (top 5 symmetrized weights):")
    for sno, label in archetypes:
        if sno not in sno_to_idx:
            continue
        idx = sno_to_idx[sno]
        top_nbrs = np.argsort(-A_sim[idx])[:5]
        nbr_str = ", ".join(
            f"L{stations[j]['line']} {stations[j]['station_no']} {stations[j]['name_en']} ({A_sim[idx, j]:.3f})"
            for j in top_nbrs
            if A_sim[idx, j] > 0
        )
        print(f"  {label} [L{stations[idx]['line']} {sno}]: {nbr_str}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build behavioral-twin similarity matrix A_sim_train.npy strictly from 2011-2019 & 2022 training CSVs."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of strongest positive behavioral twins retained per station row (default: {DEFAULT_TOP_K}).",
    )
    args = parser.parse_args()

    stations = load_station_index()
    print(f"Building A_sim_train.npy (top_k={args.top_k}) from training years {list(ALLOWED_YEARS)}...")
    A_sim, stats = build_sim_train_matrix(stations, top_k=args.top_k)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_PATH, A_sim)

    print(f"Saved {OUT_PATH.relative_to(ROOT)}")
    _print_audit(A_sim, stations, stats)


if __name__ == "__main__":
    main()
