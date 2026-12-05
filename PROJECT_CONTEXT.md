# Shared Project Context — Fleet Minimization / Passenger Onboarding Prediction

> **Purpose**: Living handoff document shared across chats (Dataset Translation Chat <-> STGNN Research & Modeling Chat).
> **Strict Rule**: **NEVER make any changes inside `d:\MY PROJECTS\SIH-2026` (SIH 2k26).** See `GEMINI.md`.

---

## 1. Project Overview & Scope

| Item | SIH-2026 (Frozen / Do Not Modify) | Final Year Project (Active) |
| :--- | :--- | :--- |
| **Directory** | `d:\MY PROJECTS\SIH-2026` (**NO CHANGES ALLOWED**) | `d:\MY PROJECTS\FINAL YEAR PROJECT WORK` |
| **Dataset** | Synthetic dataset | Real Korean public transit dataset (currently being translated in another chat) |
| **Scope** | Passenger demand + cross-route optimization | **Passenger onboarding (boarding demand) prediction only** |
| **Target Model** | — | **STGNN** (Spatio-Temporal Graph Neural Network) |
| **Broader Goal** | Fleet minimization | Fleet minimization (this project delivers the passenger onboarding prediction module) |

### Ignored / Non-Functional Files (Do Not Use)
The following legacy files inside `Project/` are **non-functional** and must be **ignored** for all Final Year Project modeling, baselines, and research (do not execute, import, or build upon them):
- `Project/01_Shared_MLP_Passenger_Prediction.ipynb`
- `Project/02_Shared_GRU_Passenger_Prediction.ipynb`
- `Project/historical_demand_latest.csv`

---

## 2. Active Workstreams (Multi-Chat Sync)

- **Chat 1 — Korean Dataset Translation** (Completed — Full 18-Year Archive: `2008–2025`)
  - Status: Full 18-year translation complete (`0` remaining Korean / non-ASCII bytes across all 18 UTF-8 CSVs).
  - Output: 18 annual translated Seoul Metro CSVs (`2008–2025`) in `Datasets/Translated Korean Dataset/`. Skipped already-translated `2021` (kept existing file untouched) and 3 redundant partial-year `2023/2024` overlap files (`20230630`, `20231031`, `23.11_24.01`).
- **Chat 2 — STGNN Research & Implementation** (This chat)
  - Status: STGNN research & dataset feasibility audit complete (**Highly Feasible**). Ready to design exact graph construction & STGNN pipeline upon user approval.
  - Responsibility: Graph construction, spatio-temporal feature engineering, STGNN modeling, training, and evaluation for passenger onboarding prediction.

---

## 3. Data Checklist for Translation Chat (STGNN Graph Requirements)

Because STGNN requires **graph-structured spatio-temporal data** (nodes, edges, and time-indexed node features), please **preserve** the following if present in the Korean dataset during translation:

- [ ] **Unique Node Identifiers**: Bus stop / station IDs (`stop_id`, `ars_id`, `station_code`, etc.) — keep original numeric/alphanumeric codes exact (do not alter or lose leading zeros).
- [ ] **Spatial / Topology Information** (needed to build the adjacency matrix $A$):
  - Latitude & longitude coordinates of stops/stations.
  - Route IDs (`route_id` / bus line numbers) and **stop sequence / order** along each route (`stop_seq`, direction/inbound-outbound).
  - Transfer hub / administrative district / POI metadata if present.
- [ ] **Temporal Fields**: Date, time/hour/minute interval, day of week, holiday/special-day flags (use consistent ISO / numeric formats).
- [ ] **Target & Flow Counts**: Passenger **onboarding (boarding)** counts (primary prediction target), plus alighting / transfer / OD counts if available (useful as features or flow-based graph edges).
- [ ] **Exogenous Features** (if present): Weather, temperature, precipitation, headway/dispatch count, bus capacity, etc.
- [ ] **Column Mapping Record**: Save a Korean-to-English column dictionary so there is zero ambiguity during STGNN preprocessing.

---

## 4. Handoff Log (Update Here When Milestones Finish)

### Translation Handoff *(Full 18-Year Archive: `2008–2025` Completed 2026-12-04)*
- **Status**: Complete (`0` remaining Korean / non-ASCII bytes across all 18 annual CSVs; verified exact integer sums and full 365/366-day coverage for every year)
- **Translated File Path(s)** (`Datasets/Translated Korean Dataset/`):
  - `Seoul_Metro_{2008..2024}_Daily_Station_Hourly_Boarding_Alighting_Lines_1_8.csv` (17 annual CSVs; `2017–2019` converted from `.xlsx`)
  - `Seoul_Metro_Station_Daily_Hourly_Boarding_Alighting_20251231.csv` (`2025`, previously translated)
- **Spatial Coordinate GeoJSON**:
  - `Datasets/GeoJSON/seoul_metro_stations_266.geojson` (`614` Point features: `283` per-line `stop_position` nodes with `@relations` line refs + `331` `railway=station` nodes; `307` with `ref`, `517` with `name:en`; ~100% coverage of all 266 core stations).
- **Skipped Source Files in `Datasets/Korean DataSet/`**:
  - `서울교통공사 2021년 일별 역별 시간대별 승하차인원(1_8호선).csv` — **already translated** in earlier pass (kept untouched).
  - `서울교통공사_역별 일별 시간대별 승하차인원_20230630.csv` (`2023-01-01`..`2023-06-30`) — 100% duplicate subset of full `2023`.
  - `서울교통공사_역별 일별 시간대별 승하차인원 정보_20231031.csv` (`2023-01-01`..`2023-10-31`) — 100% duplicate subset of full `2023`.
  - `서울교통공사_역별 일별 시간대별 승하차인원 정보_23.11_24.01.csv` (`2023-11-01`..`2024-01-31`) — redundant partial overlap with full `2023` + `2024` (99.88% duplicate; only 58 excluded-station rows like `321`/`2615`/`2649`/`2753`).
- **Date Range**: Continuous 18-year span `2008-01-01` to `2025-12-31` (**6,575 days** — every leap year `2008, 2012, 2016, 2020, 2024` has 366 days; all other years have 365 days; ~3.59M total rows).
- **Schema Variations Across Years (Important for STGNN Unification)**:
  - **2008–2016 (24 cols)**: `Date`, `Station No`, `Station Name`, `Type`, `05:00-06:00` .. `23:00-24:00`, `After 24:00` (no `Line` or `Serial No` column; trailing `(code)` stripped from `Station Name`; thousands commas & extra whitespace cleaned to pure integers).
  - **2017 (27 cols, from `.xlsx`)**: Adds `Day Type` (`Weekday`, `Saturday`, `Holiday/Sunday`, `New Year's Day`, `Lunar New Year`, `Chuseok`), `Line` (`1`–`8`), `05:00-06:00` .. `23:00-24:00`, `00:00-01:00`, `Total`.
  - **2018 (26 cols, from `.xlsx`)**: `Date`, `Line` (`Line 1`–`Line 8`), `Station No`, `Station Name`, `Type`, `05:00-06:00` .. `23:00-24:00`, `00:00-01:00`, `Total`.
  - **2019 (26 cols, from `.xlsx`)**: Same as 2018 but first/last bins are `Before 06:00` and `After 24:00`.
  - **2020 (25 cols)**: `Date`, `Line` (`Line 1`–`Line 8`), `Station No`, `Station Name`, `Type`, `Before 06:00` .. `23:00-24:00`, `After 24:00` (no `Total` or `Serial No`).
  - **2021 (26 cols)**: `Serial No`, `Date`, `Line` (`1`–`8`), `Station No`, `Station Name`, `Type`, `Before 06:00` .. `22:00-23:00`, `After 23:00`, `Total` (**19 hourly bins** — `23:00-24:00` + `After 24:00` merged into `After 23:00`).
  - **2022–2025 (26 cols)**: `Serial No`, `Transport Date` (or `Date` in 2024), `Line` (`1`–`8` in 2022; `Line 1`–`Line 8` in 2023–2025), `Station No`, `Station Name`, `Boarding/Alighting` (or `Type` in 2024), `Before 06:00` .. `23:00-24:00`, `After 24:00` (**20 hourly bins**).
- **Target Column**: `Boarding` rows (hourly counts); `Alighting` rows also available as a strong auxiliary node feature.
- **Notes / Quirks**:
  - **Always key nodes by `Station No`** (historical renames across 2008–2025 include `Dongdaemun Stadium`→`Dongdaemun History & Culture Park (DDP)`, `Seongnae`→`Jamsillaru`, `Miasamgeori`→`Miasageori`, `Sincheon`→`Jamsilsaenae`, `Ttukseom Park`→`Jayang (Ttukseom Hangang Park)`, `Danggogae`→`Buramsan`, and parenthetical subname additions).
  - **2022 Data Quirks (preserved faithfully from source)**:
    1. `After 24:00` is empty (`NaN`) for `2022-01-01` through `2022-05-31` (82,346 rows) because Seoul Metro suspended post-midnight trains during COVID until June 1, 2022.
    2. Single row (`2022-08-31`, Line `7`, `Gwangmyeongsageori`, `Boarding`, row index `132480`) has a blank `Station No` in the original CSV (belongs to `Station No = 2750`).
  - Rail topology requires handling Line 1 `159 Dongmyo`, Line 2 loop + branches, Line 5 fork, Line 6 loop, Line 8 `2828 Namwirye`, and hidden `Isu` transfer alias (`432`/`2738`).

### STGNN Modeling Decisions *(Locked 2026-12-05 — Full Details in `RESEARCH_LOG.md`)*
- **Year Scope**: Exclude `2008–2010`; use **`2011–2025`** (`15` yrs = `5,479` days = `104,101` uniform 19-slot hourly steps).
- **Graph Nodes (`N`)**: **`266` core persistent `(Station No, Line)` nodes** (`233` unique station names) — 100% complete Boarding & Alighting on every day from `2011–2025` (fixing 1 blank `Station No` on `2022-08-31 Gwangmyeongsageori → 2750`).
- **Train / Val / Test Split**: **Train** `2011–2022` (`12` yrs) | **Val** `2023` (`1` yr, clean post-COVID normal) | **Test** `2024–2025` (`2` yrs, untouched post-COVID steady state).
- **COVID-19 Strategy**: Keep COVID years in training with **`is_covid_restriction` flag** (`2020-02` to `2022-05`) and **lower training loss weight** (fill Jan–May 2022 `After 24:00` curfew NaNs with `0`).
- **Graph Benchmark Scope & Storage**: Benchmark **all** adjacency & hybrid approaches — `7` raw static `.npy` matrices (`A_track`, `A_transfer`, `A_bin`, `A_type`, `A_dist`, `A_walk`, `A_sim_train`) stored externally in `processed/graphs/` alongside `station_index.json`; `A_adp`, `A_dyn(t)`, and fusion weights internal in PyTorch.
- **Static Matrix Build Progress** *(Tracked in `GRAPH_IMPLEMENTATION_PLAN.md`)*: **Phase 0 COMPLETE (`2026-12-05`)** — `processed/station_index.json` (`266/266` verified GPS), `processed/station_index.csv`, `src/graphs/build_station_index.py`, `src/graphs/validate_matrix.py`, and `requirements_graphs.txt` ready; **Phase 1 Track 1 (`A_track.npy`) DONE (`2026-12-05`)** (`260` undirected same-line edges, `8` components, `validate_matrix.py` PASS); **Phase 1 Track 2 (`A_transfer.npy`) DONE (`2026-12-05`)** (`39` undirected cross-line edges, `validate_matrix.py` PASS); **Phase 1 Track 3 (`A_bin.npy` & `A_type.npy`) DONE (`2026-12-05`)** (`299` undirected edges, `99.15%` sparse, `1` connected component, `validate_matrix.py` PASS); **Phase 1 Track 4 (`A_dist.npy`) DONE (`2026-12-05`)** (`299` undirected edges matching `A_bin.npy`, `sigma = 1.350 km`, weights `0.0295–1.0000`, `validate_matrix.py` PASS); **Phase 1 Track 5 (`A_walk.npy`) DONE (`2026-12-05`)** (`7` undirected central-Seoul walking edges `<= 0.5 km`, `99.98%` sparse, `0` overlap with `A_bin.npy`, `validate_matrix.py` PASS); **Phase 1 Track 6 (`A_sim_train.npy`) DONE (`2026-12-05`)** (`1,687` undirected edges across `2011–2019` + `2022` `69,388` hourly steps, `95.23%` sparse, `validate_matrix.py` PASS); **Phase 2 (`verify_all_graphs.py`)** ready to start.
- **Input Features → Target**: Historical `[Boarding, Alighting]` + temporal/holiday/`is_covid_restriction` flags → **Direct 1-Day Multi-Step Future `[Predicted Boarding]` (`H = 19` hourly slots, shape `266 × 19`)** so the prototype supports selecting any time slot within the next 1 day.
- **Evaluation Metrics**: Overall **MAE, RMSE, WAPE/sMAPE** + **Peak-Hour MAE/WAPE** (`07:00–09:00` and `17:00–20:00`).
