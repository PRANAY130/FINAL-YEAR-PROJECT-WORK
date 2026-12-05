"""
Phase 0: Build the canonical master station index (`processed/station_index.json` & `.csv`).

- Determines the exact 266 core persistent stations operating 100% of days across 2011-2025
  (Seoul Metro Lines 1-8, excluding 2008-2010 and 7 stations opened in 2020-2024).
- Sorts strictly by ascending `Station No` to lock `node_idx` 0..265 for all teammates.
- Matches 266/266 stations to real (lat, lon) coordinates from
  `Datasets/GeoJSON/seoul_metro_stations_266.geojson` (preferring exact per-line
  `stop_position` nodes, falling back to official `railway=station` nodes).
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRANSLATED_DIR = ROOT / "Datasets" / "Translated Korean Dataset"
RAW_KR_DIR = ROOT / "Datasets" / "Korean DataSet"
GEOJSON_PATH = ROOT / "Datasets" / "GeoJSON" / "seoul_metro_stations_266.geojson"
OUT_JSON = ROOT / "processed" / "station_index.json"
OUT_CSV = ROOT / "processed" / "station_index.csv"

START_YEAR = 2011
END_YEAR = 2025

# Explicit English aliases where translated CSV spelling differs slightly from OSM `name:en`
EN_NAME_ALIASES: dict[str, list[str]] = {
    "jongno3ga": ["jongno3samga", "jongno3ga"],
    "jongno5ga": ["jongno5oga", "jongno5ga"],
    "euljiro1ga": ["euljiro1ilga", "euljiro1ga", "euljiro1gaipgu"],
    "euljiro3ga": ["euljiro3samga", "euljiro3ga"],
    "euljiro4ga": ["euljiro4saga", "euljiro4ga"],
    "chungjeongno": ["chungjeongno", "chungjeongnokyonggiuniv"],
    "seoulnatlunivofeducation": ["seoulnationaluniversityofeducation", "gyodae", "seoulnatlunivofeducation"],
    "seoulnatluniv": ["seoulnationaluniversity", "seoulnatluniv"],
    "sungshinwomensuniv": ["sungshinwomensuniversity", "sungshinwomensuniv"],
    "hansunguniv": ["hansunguniversity", "hansunguniv"],
    "sookmyungwomensuniv": ["sookmyungwomensuniversity", "sookmyungwomensuniv"],
    "ewhawomansuniv": ["ewhawomansuniversity", "ewhawomansuniv"],
    "hanyanguniv": ["hanyanguniversity", "hanyanguniv"],
    "konkukuniv": ["konkukuniversity", "konkukuniv"],
    "hongikuniv": ["hongikuniversity", "hongikuniv"],
    "donggukuniv": ["donggukuniversity", "donggukuniv"],
    "koreauniv": ["koreauniversity", "koreauniv"],
    "soongsiluniv": ["soongsiluniversity", "soongsiluniv"],
    "chongshinuniv": ["chongshinuniversity", "isu", "chongshinunivisu"],
    "isu": ["isu", "chongshinunivisu", "chongshinuniversity"],
    "buramsan": ["buramsan", "danggogae"],
    "jayang": ["jayang", "ttukseomresort", "ttukseompark", "jayangttukseomhangangpark"],
    "gimpointlairport": ["gimpointernationalairport", "gimpointlairport", "gimpoairport"],
    "dongdaemunhistoryculturepark": ["dongdaemunhistoryculturepark", "ddp"],
    "dongmyo": ["dongmyo", "dongmyoap"],
    "childrensgrandpark": ["childrensgrandpark", "sejonguniv"],
    "nationalpolicehospital": ["nationalpolicehospital", "policehospital"],
    "expressbusterminal": ["expressbusterminal"],
    "nambubusterminal": ["nambubusterminal"],
    "worldcupstadium": ["worldcupstadium"],
    "olympicpark": ["olympicpark"],
    "hyochangpark": ["hyochangpark"],
    "sportscomplex": ["sportscomplex"],
    "digitalmediacity": ["digitalmediacity"],
    "gurodigitalcomplex": ["gurodigitalcomplex"],
    "gasandigitalcomplex": ["gasandigitalcomplex"],
    "yongdu": ["yongdu"],
    "sinseoldong": ["sinseoldong"],
    "jamsilsaenae": ["jamsilsaenae", "sincheon"],
    "jamsillaru": ["jamsillaru", "seongnae"],
    "miasageori": ["miasageori", "miasamgeori"],
    "sinjeongnegeori": ["sinjeongnegeori", "sinjeongnegeori"],
    "sindaebangsamgeori": ["sindaebangsamgeori"],
    "gwangmyeongsageori": ["gwangmyeongsageori"],
    "dandaeogeori": ["dandaeogeori"],
    "mongchontoseong": ["mongchontoseong"],
    "namhansanseong": ["namhansanseong", "namhansanseongipgu"],
    "cheongnyangni": ["cheongnyangni"],
    "gongneung": ["gongneung"],
    "hwarangdae": ["hwarangdae"],
    "bonghwasan": ["bonghwasan"],
    "wolgok": ["wolgok"],
    "sangwolgok": ["sangwolgok"],
    "anam": ["anam"],
    "daeheung": ["daeheung"],
    "gwangheungchang": ["gwangheungchang"],
    "jeungsan": ["jeungsan"],
    "saejeol": ["saejeol"],
    "noksapyeong": ["noksapyeong"],
    "yongmasan": ["yongmasan"],
    "sangbong": ["sangbong"],
    "onsu": ["onsu"],
    "gwangnaru": ["gwangnaru"],
    "achasan": ["achasan"],
    "gunja": ["gunja"],
    "cheonho": ["cheonho"],
    "wangsimni": ["wangsimni"],
    "gwanghwamun": ["gwanghwamun"],
    "omokgyo": ["omokgyo"],
    "sinjeong": ["sinjeong"],
    "gubeundari": ["gubeundari"],
    "yeongdeungpoguoffice": ["yeongdeungpoguoffice"],
    "yangcheonguoffice": ["yangcheonguoffice"],
    "gangnamguoffice": ["gangnamguoffice"],
    "gangdongguoffice": ["gangdongguoffice"],
    "mapoguoffice": ["mapoguoffice"],
    "daerim": ["daerim"],
    "guui": ["guui"],
    "gangbyeon": ["gangbyeon"],
    "jamsil": ["jamsil"],
    "samseong": ["samseong"],
    "nakseongdae": ["nakseongdae"],
    "yangjae": ["yangjae"],
    "gyeongbokgung": ["gyeongbokgung"],
    "hoehyeon": ["hoehyeon"],
    "ichon": ["ichon"],
    "dongjak": ["dongjak"],
    "samgakji": ["samgakji"],
    "suyu": ["suyu"],
    "mia": ["mia"],
    "seoulstation": ["seoulstation", "seoul"],
    "cityhall": ["cityhall"],
    "sinchon": ["sinchon"],
    "sinsa": ["sinsa"],
    "gasan": ["gasandigitalcomplex"],
    "dapsimni": ["dapsipri", "dapsimni"],
}


def norm_en(text: str | None) -> str:
    if not text:
        return ""
    s = str(text).lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = s.replace("nat'l", "national").replace("natl", "national")
    s = s.replace("int'l", "international").replace("intl", "international")
    s = s.replace("univ.", "university").replace("univ", "university")
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def norm_en_short(text: str | None) -> str:
    if not text:
        return ""
    s = str(text).lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def norm_kr(text: str | None) -> str:
    if not text:
        return ""
    s = str(text).strip()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\s+", "", s)
    if s.endswith("역") and len(s) > 2:
        s = s[:-1]
    return s


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def infer_line_from_station_no(sno: int) -> int:
    if 150 <= sno <= 159:
        return 1
    if 201 <= sno <= 250:
        return 2
    if 309 <= sno <= 342:
        return 3
    if 409 <= sno <= 434:
        return 4
    if 2511 <= sno <= 2566:
        return 5
    if 2611 <= sno <= 2649:
        return 6
    if 2711 <= sno <= 2761:
        return 7
    if 2810 <= sno <= 2828:
        return 8
    raise ValueError(f"Cannot infer Seoul Metro line for Station No: {sno}")


def get_persistent_266_stations() -> pd.DataFrame:
    """Verify and return the exact 266 core stations complete across 2011-2025."""
    csv_files = sorted(TRANSLATED_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No translated CSVs found in {TRANSLATED_DIR}")

    full_per_year: dict[int, set[int]] = {}
    info_2025: dict[int, dict[str, Any]] = {}

    for path in csv_files:
        m = re.search(r"(20\d{2})", path.name)
        if not m:
            continue
        yr = int(m.group(1))
        if not (START_YEAR <= yr <= END_YEAR):
            continue

        # Read only metadata columns needed for persistence audit (fast!)
        header = pd.read_csv(path, nrows=0).columns.tolist()
        date_col = [c for c in header if "date" in c.lower()][0]
        sno_col = [c for c in header if "station no" in c.lower()][0]
        sname_col = [c for c in header if "station name" in c.lower()][0]
        type_col = [c for c in header if c.lower() in ("type", "boarding/alighting")][0]

        df = pd.read_csv(path, usecols=[date_col, sno_col, sname_col, type_col], low_memory=False)
        snos = pd.to_numeric(df[sno_col], errors="coerce")
        if yr == 2022:
            # Known source quirk: 2022-08-31 Gwangmyeongsageori Boarding has blank Station No (2750)
            snos = snos.mask(snos.isna() & (df[sname_col].astype(str) == "Gwangmyeongsageori"), 2750)
        df["_sno"] = snos

        days_total = df[date_col].nunique()
        b_cnt = df[df[type_col].astype(str).str.lower() == "boarding"].groupby("_sno")[date_col].nunique()
        a_cnt = df[df[type_col].astype(str).str.lower() == "alighting"].groupby("_sno")[date_col].nunique()
        full_b = set(b_cnt[b_cnt == days_total].index.astype(int))
        full_a = set(a_cnt[a_cnt == days_total].index.astype(int))
        full_per_year[yr] = full_b & full_a

        if yr == 2025:
            # Keep latest official name per Station No (handles mid-2025 Buramsan & Samgakji renames)
            latest = df[["_sno", sname_col]].dropna().drop_duplicates(subset=["_sno"], keep="last")
            for _, row in latest.iterrows():
                s = int(row["_sno"])
                info_2025[s] = {"station_no": s, "line": infer_line_from_station_no(s), "name_en": str(row[sname_col])}

    expected_years = set(range(START_YEAR, END_YEAR + 1))
    missing_years = expected_years - set(full_per_year.keys())
    if missing_years:
        raise RuntimeError(f"Missing translated CSVs for years: {sorted(missing_years)}")

    core_snos = sorted(set.intersection(*full_per_year.values()))
    if len(core_snos) != 266:
        raise RuntimeError(f"Expected exactly 266 persistent stations for 2011-2025, got {len(core_snos)}")

    # Optional: load Korean station names from 2025 raw Korean CSV if available locally
    kr_map: dict[int, str] = {}
    kr_candidates = glob.glob(str(RAW_KR_DIR / "*20251231*.csv"))
    if kr_candidates:
        for enc in ("cp949", "euc-kr", "utf-8-sig", "utf-8"):
            try:
                raw = pd.read_csv(kr_candidates[0], encoding=enc, usecols=[3, 4], low_memory=False)
                raw.columns = ["sno", "name_kr"]
                raw["sno"] = pd.to_numeric(raw["sno"], errors="coerce")
                raw = raw.dropna().drop_duplicates(subset=["sno"], keep="last")
                kr_map = {int(r["sno"]): str(r["name_kr"]).strip() for _, r in raw.iterrows()}
                break
            except Exception:
                continue

    rows = []
    for idx, sno in enumerate(core_snos):
        entry = info_2025[sno]
        rows.append(
            {
                "node_idx": idx,
                "station_no": sno,
                "line": entry["line"],
                "name_en": entry["name_en"],
                "name_kr": kr_map.get(sno, ""),
            }
        )
    return pd.DataFrame(rows)


def load_geojson_features() -> list[dict[str, Any]]:
    with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
        gj = json.load(f)

    parsed = []
    for ft in gj.get("features", []):
        geom = ft.get("geometry", {})
        if geom.get("type") != "Point":
            continue
        lon, lat = geom["coordinates"][:2]
        props = ft.get("properties", {})
        rel_lines = set()
        for rel in props.get("@relations", []):
            rref = str(rel.get("reltags", {}).get("ref", "")).strip()
            if rref.isdigit():
                rel_lines.add(int(rref))
        # Also infer line from ref if formatted like 150..434 or 5xx/6xx/7xx/8xx
        ref_str = str(props.get("ref", "")).strip()
        is_stop = props.get("public_transport") == "stop_position" or props.get("railway") == "stop"
        is_station = props.get("railway") == "station"
        parsed.append(
            {
                "lat": float(lat),
                "lon": float(lon),
                "name_kr": str(props.get("name", "") or "").strip(),
                "name_kr_norm": norm_kr(props.get("name")),
                "name_en": str(props.get("name:en", "") or "").strip(),
                "name_en_norm": norm_en(props.get("name:en")),
                "name_en_short": norm_en_short(props.get("name:en")),
                "ref": ref_str,
                "rel_lines": rel_lines,
                "is_stop": is_stop,
                "is_station": is_station,
            }
        )
    return parsed


def station_no_to_osm_refs(sno: int, line: int) -> set[str]:
    """Seoul Metro public passenger codes (used in OSM `ref`) vs internal CSV Station No."""
    refs = {str(sno)}
    # Lines 5-8 internal codes 2511..2828 correspond to public codes 510..827 (offset varies slightly on L5/L7/L8)
    # Exact match on Lines 1-4 (150-159 -> 133..124 on L1, 201-243 exact on L2, 309-342 -> 319..352 on L3, 409-434 exact on L4!)
    if line == 2 and 201 <= sno <= 243:
        refs.add(str(sno))
    if line == 4 and 409 <= sno <= 434:
        refs.add(str(sno))
    return refs


def match_coordinates(df_stations: pd.DataFrame, osm_feats: list[dict[str, Any]]) -> pd.DataFrame:
    lats, lons, sources, matched_krs = [], [], [], []
    unmatched = []

    for _, row in df_stations.iterrows():
        sno = int(row["station_no"])
        line = int(row["line"])
        name_en = row["name_en"]
        name_kr = row["name_kr"]

        en_norm = norm_en(name_en)
        en_short = norm_en_short(name_en)
        kr_norm = norm_kr(name_kr)

        # Build candidate normalized English keys
        en_keys = {en_norm, en_short}
        for alias in EN_NAME_ALIASES.get(en_short, []):
            en_keys.add(alias)
            en_keys.add(norm_en(alias))
        en_keys.discard("")

        # Special Korean alias fixes (e.g., mid-year renames or historical OSM tags)
        kr_keys = {kr_norm} if kr_norm else set()
        if sno == 409:
            kr_keys.update({"불암산", "당고개"})
        elif sno == 2730:
            kr_keys.update({"자양", "뚝섬유원지"})
        elif sno == 432:
            kr_keys.update({"총신대입구", "이수"})
        elif sno == 2738:
            kr_keys.update({"이수", "총신대입구"})
        elif sno == 159 or sno == 2637:
            kr_keys.update({"동묘앞", "동묘"})
        elif sno == 150 or sno == 426:
            kr_keys.update({"서울역", "서울"})

        def matches_kr(ft: dict[str, Any]) -> bool:
            return bool(kr_keys) and ft["name_kr_norm"] in kr_keys

        def matches_en(ft: dict[str, Any]) -> bool:
            return bool(en_keys) and (ft["name_en_norm"] in en_keys or ft["name_en_short"] in en_keys)

        def on_same_line(ft: dict[str, Any]) -> bool:
            return line in ft["rel_lines"]

        # Tiered matching: prefer exact per-line stop_position -> station node -> any stop -> any station
        tiers = [
            ("stop_same_line_kr", [ft for ft in osm_feats if ft["is_stop"] and on_same_line(ft) and matches_kr(ft)]),
            ("stop_same_line_en", [ft for ft in osm_feats if ft["is_stop"] and on_same_line(ft) and matches_en(ft)]),
            ("station_kr", [ft for ft in osm_feats if ft["is_station"] and matches_kr(ft)]),
            ("station_en", [ft for ft in osm_feats if ft["is_station"] and matches_en(ft)]),
            ("stop_any_kr", [ft for ft in osm_feats if ft["is_stop"] and matches_kr(ft)]),
            ("stop_any_en", [ft for ft in osm_feats if ft["is_stop"] and matches_en(ft)]),
        ]

        chosen = None
        chosen_src = ""
        chosen_kr = name_kr
        for tier_name, cands in tiers:
            if cands:
                if len(cands) == 1:
                    chosen = (cands[0]["lat"], cands[0]["lon"])
                    chosen_kr = chosen_kr or cands[0]["name_kr"]
                else:
                    c0 = cands[0]
                    close = [c for c in cands if haversine_km(c0["lat"], c0["lon"], c["lat"], c["lon"]) < 1.5]
                    if len(close) == len(cands):
                        chosen = (
                            sum(c["lat"] for c in cands) / len(cands),
                            sum(c["lon"] for c in cands) / len(cands),
                        )
                        chosen_kr = chosen_kr or c0["name_kr"]
                    else:
                        same_line_cands = [c for c in cands if on_same_line(c)]
                        pick = same_line_cands[0] if same_line_cands else cands[0]
                        chosen = (pick["lat"], pick["lon"])
                        chosen_kr = chosen_kr or pick["name_kr"]
                chosen_src = tier_name
                break

        if chosen is None:
            unmatched.append((sno, line, name_en, name_kr))
            lats.append(float("nan"))
            lons.append(float("nan"))
            sources.append("UNMATCHED")
            matched_krs.append(name_kr)
        else:
            lats.append(round(chosen[0], 6))
            lons.append(round(chosen[1], 6))
            sources.append(chosen_src)
            matched_krs.append(chosen_kr)

    df_out = df_stations.copy()
    df_out["name_kr"] = matched_krs
    df_out["lat"] = lats
    df_out["lon"] = lons
    df_out["coord_source"] = sources

    if unmatched:
        print(f"ERROR: {len(unmatched)} unmatched stations:")
        for u in unmatched:
            print(" ", u)
        raise RuntimeError("Failed to match 266/266 stations to GeoJSON coordinates.")

    return df_out


def verify_coordinates(df: pd.DataFrame) -> None:
    # 1. Bounding box check for Seoul Metro 266 core stations
    bad_bbox = df[
        (df["lat"] < 37.40) | (df["lat"] > 37.72) | (df["lon"] < 126.78) | (df["lon"] > 127.22)
    ]
    if len(bad_bbox) > 0:
        raise RuntimeError(f"Stations outside Seoul bounding box:\n{bad_bbox}")

    # 2. Check consecutive station distances on each line (catch any homonym mismatch like Sinchon/Yangpyeong!)
    # Known jump pairs where Station No + 1 is NOT physically consecutive
    known_jumps = {
        (155, 156), (158, 159), (243, 244), (246, 247), (249, 250),
        (2554, 2555), (2616, 2617),
    }
    warnings = []
    for line, grp in df.groupby("line"):
        grp = grp.sort_values("station_no").reset_index(drop=True)
        for i in range(len(grp) - 1):
            r1, r2 = grp.iloc[i], grp.iloc[i + 1]
            pair = (int(r1["station_no"]), int(r2["station_no"]))
            if pair in known_jumps:
                continue
            d = haversine_km(r1["lat"], r1["lon"], r2["lat"], r2["lon"])
            if d > 4.5:
                warnings.append((line, pair, r1["name_en"], r2["name_en"], round(d, 2)))

    if warnings:
        print("WARNING — Suspicious >4.5 km consecutive station distances (check for homonyms!):")
        for w in warnings:
            print(" ", w)
    else:
        print("Spatial sanity check PASSED: zero suspicious consecutive-station jumps (>4.5 km).")


def main() -> None:
    print("Step 1/3: Auditing 2011-2025 translated CSVs to lock 266 core persistent stations...")
    df_stations = get_persistent_266_stations()
    print(f"  Verified {len(df_stations)} core persistent stations across {START_YEAR}-{END_YEAR}.")

    print("Step 2/3: Matching 266 stations against Overpass GeoJSON coordinates...")
    osm_feats = load_geojson_features()
    df_indexed = match_coordinates(df_stations, osm_feats)
    print(f"  Matched {df_indexed['lat'].notna().sum()}/{len(df_indexed)} stations!")
    print("  Match source breakdown:")
    for src, cnt in df_indexed["coord_source"].value_counts().items():
        print(f"    {src}: {cnt}")

    print("Step 3/3: Running spatial sanity checks & saving canonical index...")
    verify_coordinates(df_indexed)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    records = df_indexed.to_dict(orient="records")
    payload = {
        "metadata": {
            "num_nodes": len(records),
            "year_range": f"{START_YEAR}-{END_YEAR}",
            "train_years": "2011-2022",
            "val_years": "2023",
            "test_years": "2024-2025",
            "forecast_horizon_hours": 19,
            "sorted_by": "station_no (ascending)",
            "geojson_source": str(GEOJSON_PATH.relative_to(ROOT)).replace("\\", "/"),
        },
        "stations": records,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    df_indexed.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\nSUCCESS: Saved {OUT_JSON.relative_to(ROOT)} and {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
