"""
Phase 3 (Step 3.1): Build frozen spatio-temporal tensors and train-only scaler stats
from the 15 annual translated Seoul Metro CSVs (2011-2025).

Outputs in `processed/dataset/`:
  Local large arrays (gitignored; auto-rebuilt deterministically on teammates' machines):
    - flows.npy        : (104101, 266, 2) float32  [ch 0 = Boarding, ch 1 = Alighting] (raw counts)
    - time_feats.npy   : (104101, 7)      float32  [hour_sin, hour_cos, dow_sin, dow_cos,
                                                    is_weekend, is_kr_holiday, is_covid_restriction]
    - covid_tier.npy   : (104101,)        int8     [0 = Normal, 1 = Peak COVID 2020-02..2021-12,
                                                    2 = Early-2022 recovery/curfew 2022-01..2022-05]
    - slot_indices.npy : (104101,)        int8     [0..18 canonical hourly operating slot]
    - timestamps.npy   : (104101,)        <U13     ['YYYY-MM-DD|SS']

  Small metadata files (committed to Git for teammates & SHA-256 verification):
    - kr_holidays_2011_2025.json : Cached official South Korea national holidays from Calendarific v2
    - scaler_stats.json          : Global Z-score mean/std fit STRICTLY on Train [0, 83277) (2011-2022)
    - dataset_metadata.json      : Exact split indices, channel names, counts, and SHA-256 checksums

Usage:
    python src/data/build_stgnn_dataset.py
    python src/data/build_stgnn_dataset.py --refresh-holidays   # re-fetch from Calendarific API (.env)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRANSLATED_DIR = ROOT / "Datasets" / "Translated Korean Dataset"
STATION_INDEX_PATH = ROOT / "processed" / "station_index.json"
DATASET_DIR = ROOT / "processed" / "dataset"

HOLIDAYS_CACHE_PATH = DATASET_DIR / "kr_holidays_2011_2025.json"
SCALER_STATS_PATH = DATASET_DIR / "scaler_stats.json"
METADATA_PATH = DATASET_DIR / "dataset_metadata.json"

YEARS = list(range(2011, 2026))
TRAIN_YEARS = set(range(2011, 2023))  # 2011-2022 (12 yrs = 4,383 days = 83,277 steps)
VAL_YEARS = {2023}                    # 2023      ( 1 yr  =   365 days =  6,935 steps)
TEST_YEARS = {2024, 2025}             # 2024-2025 ( 2 yrs =   731 days = 13,889 steps)
FORBIDDEN_SCALER_YEARS = VAL_YEARS | TEST_YEARS

SLOTS_PER_DAY = 19
EXPECTED_TRAIN_STEPS = 83277
EXPECTED_VAL_STEPS = 6935
EXPECTED_TEST_STEPS = 13889
EXPECTED_TOTAL_STEPS = EXPECTED_TRAIN_STEPS + EXPECTED_VAL_STEPS + EXPECTED_TEST_STEPS  # 104,101

MIDDLE_HOUR_COLS = [f"{h:02d}:00-{h + 1:02d}:00" for h in range(6, 23)]  # 17 cols: 06:00-07:00 .. 22:00-23:00

COVID_PEAK_START = "2020-02-01"
COVID_PEAK_END = "2021-12-31"
COVID_RECOVERY_START = "2022-01-01"
COVID_RECOVERY_END = "2022-05-31"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_station_numbers() -> list[int]:
    if not STATION_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Missing {STATION_INDEX_PATH}. Run Phase 0 (`python src/graphs/build_station_index.py`) first."
        )
    with open(STATION_INDEX_PATH, "r", encoding="utf-8") as f:
        stations = json.load(f)["stations"]
    snos = [int(s["station_no"]) for s in stations]
    if len(snos) != 266:
        raise RuntimeError(f"Expected 266 stations in station_index.json, got {len(snos)}")
    return snos


def fetch_or_load_kr_holidays(refresh: bool = False) -> set[str]:
    """
    Load cached South Korea national holidays (2011-2025) from `kr_holidays_2011_2025.json`.
    If missing or `--refresh-holidays` is set, fetches from official Calendarific v2 REST API
    using `CALENDARIFIC_API_KEY` from `.env` / environment (never hardcodes API keys!).
    """
    if HOLIDAYS_CACHE_PATH.exists() and not refresh:
        with open(HOLIDAYS_CACHE_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        dates = set(payload["holiday_dates"])
        if len(dates) == 0:
            raise RuntimeError(f"Cached holiday file {HOLIDAYS_CACHE_PATH} is empty.")
        print(f"  Loaded {len(dates)} cached KR national holiday dates from {HOLIDAYS_CACHE_PATH.relative_to(ROOT)}")
        return dates

    import requests
    try:
        from dotenv import load_dotenv
        env_path = ROOT / ".env"
        if env_path.exists():
            load_dotenv(env_path)
    except ImportError:
        pass

    api_key = os.environ.get("CALENDARIFIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "CALENDARIFIC_API_KEY not found in environment or `.env`, and cached "
            f"`{HOLIDAYS_CACHE_PATH}` does not exist. Set CALENDARIFIC_API_KEY in `.env` and re-run."
        )

    print("  Fetching official South Korea (KR) national holidays for 2011-2025 via Calendarific v2 API...")
    all_records: list[dict[str, Any]] = []
    holiday_dates: set[str] = set()
    per_year_counts: dict[str, int] = {}

    for yr in YEARS:
        resp = requests.get(
            "https://calendarific.com/api/v2/holidays",
            params={
                "api_key": api_key,
                "country": "KR",
                "year": yr,
                "type": "national",
            },
            timeout=20,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Calendarific API error for year {yr}: HTTP {resp.status_code} — {resp.text[:200]}"
            )
        body = resp.json()
        meta_code = body.get("meta", {}).get("code")
        if meta_code != 200:
            raise RuntimeError(f"Calendarific API meta error for year {yr}: {body.get('meta')}")

        hols = body.get("response", {}).get("holidays", [])
        yr_dates = set()
        for h in hols:
            iso = str(h.get("date", {}).get("iso", ""))[:10]
            if len(iso) == 10 and iso.startswith(f"{yr}-"):
                yr_dates.add(iso)
                holiday_dates.add(iso)
                all_records.append(
                    {
                        "date": iso,
                        "name": str(h.get("name", "")),
                        "primary_type": str(h.get("primary_type", "")),
                    }
                )
        per_year_counts[str(yr)] = len(yr_dates)
        if len(yr_dates) < 10:
            raise RuntimeError(f"Unexpectedly few KR national holidays for {yr}: {len(yr_dates)}")

    # Deduplicate records by (date, name) sorted cleanly
    seen = set()
    clean_records = []
    for rec in sorted(all_records, key=lambda r: (r["date"], r["name"])):
        key = (rec["date"], rec["name"])
        if key not in seen:
            seen.add(key)
            clean_records.append(rec)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    cache_payload = {
        "source": "Calendarific API v2 (https://calendarific.com/api/v2/holidays)",
        "country": "KR",
        "type": "national",
        "year_range": f"{YEARS[0]}-{YEARS[-1]}",
        "unique_holiday_dates": len(holiday_dates),
        "per_year_unique_counts": per_year_counts,
        "holiday_dates": sorted(holiday_dates),
        "holidays": clean_records,
    }
    with open(HOLIDAYS_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache_payload, f, ensure_ascii=False, indent=2)
    print(f"  Cached {len(holiday_dates)} unique KR national holiday dates -> {HOLIDAYS_CACHE_PATH.relative_to(ROOT)}")
    return holiday_dates


def resolve_year_csv(yr: int) -> Path:
    if yr == 2025:
        p = TRANSLATED_DIR / "Seoul_Metro_Station_Daily_Hourly_Boarding_Alighting_20251231.csv"
    else:
        p = TRANSLATED_DIR / f"Seoul_Metro_{yr}_Daily_Station_Hourly_Boarding_Alighting_Lines_1_8.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing translated CSV for year {yr}: {p}")
    return p


def load_year_flow_block(yr: int, core_snos: list[int]) -> tuple[np.ndarray, list[str]]:
    """
    Load one year's CSV and return:
      - block: (num_days * 19, 266, 2) float32 [Boarding, Alighting]
      - dates: list of `num_days` sorted ISO date strings ('YYYY-MM-DD')
    """
    path = resolve_year_csv(yr)
    header = [c.strip() for c in pd.read_csv(path, nrows=0).columns.tolist()]
    date_col = next(c for c in header if c.lower() in ("date", "transport date"))
    sno_col = next(c for c in header if c.lower() == "station no")
    sname_col = next(c for c in header if c.lower() == "station name")
    type_col = next(c for c in header if c.lower() in ("type", "boarding/alighting"))

    early_col = "Before 06:00" if "Before 06:00" in header else "05:00-06:00"
    if "After 23:00" in header:
        # 2021 already has canonical 19 slots
        late_cols = ["After 23:00"]
    else:
        late_extra = "After 24:00" if "After 24:00" in header else "00:00-01:00"
        late_cols = ["23:00-24:00", late_extra]

    hourly_src_cols = [early_col] + MIDDLE_HOUR_COLS + late_cols
    missing = [c for c in hourly_src_cols if c not in header]
    if missing:
        raise ValueError(f"Year {yr} CSV missing hourly columns: {missing}")

    usecols = [date_col, sno_col, sname_col, type_col] + hourly_src_cols
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    # Fix known 2022-08-31 blank Station No -> 2750 (Gwangmyeongsageori Boarding)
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
    df["_date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
    df["_type"] = df[type_col].astype(str).str.strip().str.lower()

    # Parse numeric counts & handle Jan 1 - May 31, 2022 post-midnight COVID curfew NaNs
    for col in hourly_src_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if yr == 2022 and len(late_cols) == 2:
        curfew_col = late_cols[1]
        curfew_na = df[curfew_col].isna()
        if curfew_na.any():
            if (df.loc[curfew_na, "_date"] > "2022-05-31").any():
                raise RuntimeError("Found unexpected NaNs in 2022 After 24:00 after 2022-05-31!")
            df[curfew_col] = df[curfew_col].fillna(0.0)

    if df[hourly_src_cols].isna().any().any():
        raise RuntimeError(f"Year {yr} contains unexpected NaN values in hourly counts!")

    # Build canonical 19 slots: [slot_00 .. slot_18]
    slot_cols = [f"slot_{i:02d}" for i in range(SLOTS_PER_DAY)]
    df["slot_00"] = df[early_col]
    for i, col in enumerate(MIDDLE_HOUR_COLS, start=1):
        df[f"slot_{i:02d}"] = df[col]
    if len(late_cols) == 1:
        df["slot_18"] = df[late_cols[0]]
    else:
        df["slot_18"] = df[late_cols[0]] + df[late_cols[1]]

    expected_days = 366 if (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)) else 365
    dates = sorted(df["_date"].unique().tolist())
    if len(dates) != expected_days:
        raise RuntimeError(f"Year {yr}: expected {expected_days} days, got {len(dates)}")

    # Map each row into dense (days, 266, 19) for Boarding and Alighting cleanly
    date_to_idx = {d: i for i, d in enumerate(dates)}
    sno_to_idx = {s: i for i, s in enumerate(core_snos)}

    n_days = len(dates)
    n_nodes = len(core_snos)
    flow_3d = np.full((n_days, SLOTS_PER_DAY, n_nodes, 2), np.nan, dtype=np.float32)

    for ch_idx, flow_type in enumerate(("boarding", "alighting")):
        sub = df[df["_type"] == flow_type]
        if len(sub) != n_days * n_nodes:
            raise RuntimeError(
                f"Year {yr} {flow_type}: expected {n_days * n_nodes} rows, got {len(sub)}"
            )
        d_idx = sub["_date"].map(date_to_idx).to_numpy(dtype=np.int64)
        n_idx = sub["_sno"].map(sno_to_idx).to_numpy(dtype=np.int64)
        vals = sub[slot_cols].to_numpy(dtype=np.float32)  # (rows, 19)
        # flow_3d[d, :, n, ch] = vals
        flow_3d[d_idx, :, n_idx, ch_idx] = vals

    if not np.isfinite(flow_3d).all():
        raise RuntimeError(f"Year {yr}: missing cells detected after reshaping to (days, 19, 266, 2)!")
    if float(flow_3d.min()) < 0.0:
        raise RuntimeError(f"Year {yr}: negative passenger counts detected (min={flow_3d.min()})!")

    # Flatten (n_days, 19, 266, 2) -> (n_days * 19, 266, 2) in strict chronological order
    block = flow_3d.reshape(n_days * SLOTS_PER_DAY, n_nodes, 2)
    return block, dates


def fit_train_only_scaler(flows: np.ndarray, train_end_idx: int, step_years: np.ndarray) -> dict[str, Any]:
    """
    Compute global Z-score mean & std STRICTLY on Train split [0, train_end_idx) (2011-2022).
    Hard leakage guard immediately raises ValueError if any 2023-2025 index is included.
    """
    if train_end_idx != EXPECTED_TRAIN_STEPS:
        raise ValueError(
            f"NO-LEAKAGE GUARD: train_end_idx must be {EXPECTED_TRAIN_STEPS}, got {train_end_idx}."
        )
    included_years = set(int(y) for y in np.unique(step_years[:train_end_idx]))
    leaked = included_years & FORBIDDEN_SCALER_YEARS
    if leaked:
        raise ValueError(f"NO-LEAKAGE VIOLATION: forbidden val/test years {sorted(leaked)} entered scaler!")
    if included_years != TRAIN_YEARS:
        raise ValueError(f"Expected train years {sorted(TRAIN_YEARS)}, got {sorted(included_years)}")

    train_b = flows[:train_end_idx, :, 0].astype(np.float64)
    train_a = flows[:train_end_idx, :, 1].astype(np.float64)

    return {
        "fit_split": "train_2011_2022_only",
        "fit_step_range": [0, train_end_idx],
        "fit_years": sorted(TRAIN_YEARS),
        "scaling_type": "global_zscore",
        "boarding_mean": float(train_b.mean()),
        "boarding_std": float(train_b.std()),
        "alighting_mean": float(train_a.mean()),
        "alighting_std": float(train_a.std()),
    }


def build_dataset(refresh_holidays: bool = False) -> dict[str, Any]:
    print("=" * 72)
    print("Phase 3 (Step 3.1): Building Seoul Metro Spatio-Temporal Tensors (2011-2025)")
    print("=" * 72)

    core_snos = load_station_numbers()
    kr_holidays = fetch_or_load_kr_holidays(refresh=refresh_holidays)

    blocks: list[np.ndarray] = []
    all_dates: list[str] = []
    year_step_counts: dict[str, int] = {}

    for yr in YEARS:
        block, dates = load_year_flow_block(yr, core_snos)
        blocks.append(block)
        all_dates.extend(dates)
        year_step_counts[str(yr)] = int(block.shape[0])
        print(
            f"  Loaded {yr}: {len(dates):3d} days -> {block.shape} | "
            f"boarding mean={block[:, :, 0].mean():7.1f}, max={block[:, :, 0].max():7.0f}"
        )

    flows = np.concatenate(blocks, axis=0).astype(np.float32)  # (104101, 266, 2)
    total_steps = int(flows.shape[0])
    if total_steps != EXPECTED_TOTAL_STEPS:
        raise RuntimeError(f"Expected {EXPECTED_TOTAL_STEPS} total steps, got {total_steps}")

    # Build per-step calendar & COVID arrays (length 104,101)
    dt_index = pd.to_datetime(all_dates)
    dows_day = dt_index.day_of_week.to_numpy(dtype=np.int32)  # Mon=0 .. Sun=6
    years_day = dt_index.year.to_numpy(dtype=np.int32)
    is_weekend_day = (dows_day >= 5).astype(np.float32)
    is_holiday_day = np.array([1.0 if d in kr_holidays else 0.0 for d in all_dates], dtype=np.float32)

    covid_tier_day = np.zeros(len(all_dates), dtype=np.int8)
    for i, d in enumerate(all_dates):
        if COVID_PEAK_START <= d <= COVID_PEAK_END:
            covid_tier_day[i] = 1
        elif COVID_RECOVERY_START <= d <= COVID_RECOVERY_END:
            covid_tier_day[i] = 2

    # Expand day-level arrays to slot-level (each day repeats 19 times)
    slot_indices = np.tile(np.arange(SLOTS_PER_DAY, dtype=np.int8), len(all_dates))
    step_dows = np.repeat(dows_day, SLOTS_PER_DAY)
    step_years = np.repeat(years_day, SLOTS_PER_DAY)
    step_weekend = np.repeat(is_weekend_day, SLOTS_PER_DAY)
    step_holiday = np.repeat(is_holiday_day, SLOTS_PER_DAY)
    covid_tier = np.repeat(covid_tier_day, SLOTS_PER_DAY)
    step_covid_flag = (covid_tier > 0).astype(np.float32)

    hour_angle = 2.0 * math.pi * slot_indices.astype(np.float32) / float(SLOTS_PER_DAY)
    dow_angle = 2.0 * math.pi * step_dows.astype(np.float32) / 7.0

    time_feats = np.stack(
        [
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(dow_angle),
            np.cos(dow_angle),
            step_weekend,
            step_holiday,
            step_covid_flag,
        ],
        axis=1,
    ).astype(np.float32)  # (104101, 7)

    timestamps = np.array(
        [f"{d}|{s:02d}" for d in all_dates for s in range(SLOTS_PER_DAY)],
        dtype="<U13",
    )

    # Fit train-only global Z-score scaler (with hard leakage guard!)
    train_end = EXPECTED_TRAIN_STEPS
    val_end = EXPECTED_TRAIN_STEPS + EXPECTED_VAL_STEPS
    scaler_stats = fit_train_only_scaler(flows, train_end, step_years)

    # Save frozen arrays to processed/dataset/
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    flows_path = DATASET_DIR / "flows.npy"
    time_feats_path = DATASET_DIR / "time_feats.npy"
    covid_tier_path = DATASET_DIR / "covid_tier.npy"
    slot_indices_path = DATASET_DIR / "slot_indices.npy"
    timestamps_path = DATASET_DIR / "timestamps.npy"

    np.save(flows_path, flows)
    np.save(time_feats_path, time_feats)
    np.save(covid_tier_path, covid_tier)
    np.save(slot_indices_path, slot_indices)
    np.save(timestamps_path, timestamps)

    with open(SCALER_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(scaler_stats, f, indent=2)

    checksums = {
        "flows.npy": sha256_file(flows_path),
        "time_feats.npy": sha256_file(time_feats_path),
        "covid_tier.npy": sha256_file(covid_tier_path),
        "slot_indices.npy": sha256_file(slot_indices_path),
    }

    metadata = {
        "num_nodes": len(core_snos),
        "slots_per_day": SLOTS_PER_DAY,
        "year_range": f"{YEARS[0]}-{YEARS[-1]}",
        "total_days": len(all_dates),
        "total_steps": total_steps,
        "splits": {
            "train": {"years": "2011-2022", "start_idx": 0, "end_idx": train_end, "steps": EXPECTED_TRAIN_STEPS},
            "val": {"years": "2023", "start_idx": train_end, "end_idx": val_end, "steps": EXPECTED_VAL_STEPS},
            "test": {"years": "2024-2025", "start_idx": val_end, "end_idx": total_steps, "steps": EXPECTED_TEST_STEPS},
        },
        "flow_channels": ["boarding", "alighting"],
        "time_feature_channels": [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "is_weekend",
            "is_kr_holiday",
            "is_covid_restriction",
        ],
        "covid_tier_legend": {
            "0": "Normal (2011-2019 & 2022-06 onward)",
            "1": f"Peak COVID lockdown ({COVID_PEAK_START} to {COVID_PEAK_END})",
            "2": f"Early-2022 curfew/recovery ({COVID_RECOVERY_START} to {COVID_RECOVERY_END})",
        },
        "covid_tier_step_counts": {
            "tier_0_normal": int((covid_tier == 0).sum()),
            "tier_1_peak_covid": int((covid_tier == 1).sum()),
            "tier_2_recovery_covid": int((covid_tier == 2).sum()),
        },
        "kr_holiday_steps_total": int(step_holiday.sum()),
        "kr_holiday_days_total": int(is_holiday_day.sum()),
        "year_step_counts": year_step_counts,
        "sha256": checksums,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("-" * 72)
    print(f"Saved frozen tensors in {DATASET_DIR.relative_to(ROOT)}:")
    print(f"  flows.npy        : {flows.shape} ({flows_path.stat().st_size / 1e6:.1f} MB)")
    print(f"  time_feats.npy   : {time_feats.shape} ({time_feats_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  covid_tier.npy   : {covid_tier.shape} (tier0={metadata['covid_tier_step_counts']['tier_0_normal']}, tier1={metadata['covid_tier_step_counts']['tier_1_peak_covid']}, tier2={metadata['covid_tier_step_counts']['tier_2_recovery_covid']})")
    print(f"  KR holidays      : {metadata['kr_holiday_days_total']} holiday days ({metadata['kr_holiday_steps_total']} slots)")
    print(f"  Train scaler     : boarding=({scaler_stats['boarding_mean']:.2f} +/- {scaler_stats['boarding_std']:.2f}), "
          f"alighting=({scaler_stats['alighting_mean']:.2f} +/- {scaler_stats['alighting_std']:.2f})")
    print(f"  flows.npy SHA256 : {checksums['flows.npy'][:16]}...")
    print("=" * 72)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 3 Seoul Metro spatio-temporal tensors (2011-2025).")
    parser.add_argument(
        "--refresh-holidays",
        action="store_true",
        help="Force re-fetching 2011-2025 South Korea national holidays from Calendarific v2 API.",
    )
    args = parser.parse_args()
    build_dataset(refresh_holidays=args.refresh_holidays)


if __name__ == "__main__":
    main()
