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

---

## 2. Active Workstreams (Multi-Chat Sync)

- **Chat 1 — Korean Dataset Translation** (Completed)
  - Status: Translation complete (0 untranslated Korean station names remaining in both CSVs).
  - Output: Two translated Seoul Metro CSVs in `Datasets/Translated Korean Dataset/`.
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

### Translation Handoff *(Verified during feasibility audit)*
- **Status**: Complete (0 nulls, 0 negative values, 0 remaining Korean station names)
- **Translated File Path(s)**:
  - `Datasets/Translated Korean Dataset/Seoul_Metro_2021_Daily_Station_Hourly_Boarding_Alighting_Lines_1_8.csv` (204,374 rows × 26 cols)
  - `Datasets/Translated Korean Dataset/Seoul_Metro_Station_Daily_Hourly_Boarding_Alighting_20251231.csv` (199,290 rows × 26 cols)
- **Granularity (Spatial)**: Station-Line level (`Station No` across Seoul Metro Lines 1–8: **273 stations** in 2025, **284** in 2021, **272 common**; 32 multi-line transfer stations in 2025)
- **Granularity (Temporal)**: Hourly operating-day bins — **20 slots/day** in 2025 (`Before 06:00` through `23:00-24:00` + `After 24:00` = 7,300 steps/yr), **19 slots/day** in 2021 (`Before 06:00` through `After 23:00` + `Total` = 6,935 steps/yr)
- **Date Range**: Full year `2021-01-01` to `2021-12-31` (365 days) and full year `2025-01-01` to `2025-12-31` (365 days) — **note 3-year gap (2022–2024 missing)** and +28.7% post-COVID ridership shift
- **Key Columns Available for Graph Construction**: `Line`, sequential `Station No`, `Station Name` (for cross-line transfer links); **no lat/lon columns included** (physical rail + transfer graph + adaptive/correlation graph can be constructed directly; Seoul Metro coordinates optional)
- **Target Column**: `Boarding` rows (hourly counts); `Alighting` rows also available as a strong auxiliary node feature
- **Notes / Quirks**:
  - 2025 is **100% complete** across all 273 `Station No`s × 365 days (mid-year renames for `409` Danggogae→Buramsan and `428`/`2629` Samgakji→Samgakji (War Memorial of Korea) — always key nodes by `Station No`).
  - Minor schema differences between 2021 and 2025 (`Date` vs `Transport Date`, `Type` vs `Boarding/Alighting`, `Line` int vs `'Line X'`, 19 vs 20 hourly bins).
  - Rail topology requires handling Line 2 loop + branches, Line 5 fork, Line 6 loop, and numbering gaps (`321`, `2615`).
  - Very low zero rate (0.85% in 2025, 0.22% in 2021).

### STGNN Modeling Decisions *(to be filled once dataset is inspected)*
- **Graph Definition (Nodes & Edges)**: _TBD after dataset inspection_
- **Selected STGNN Architecture(s)**: _TBD (candidates: STGCN, Graph WaveNet, AGCRN, DCRNN, A3T-GCN)_
- **Train / Val / Test Split Strategy**: _TBD (chronological split to prevent temporal leakage)_
- **Evaluation Metrics**: _TBD (e.g., MAE, RMSE, WAPE / SMAPE)_
