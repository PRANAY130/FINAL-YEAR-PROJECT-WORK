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
- **Chat 2 — STGNN Research & Implementation** (Active — **Phases 0, 1, 2 & 3 COMPLETE; Ready for Phase 4 Model Training!**)
  - Status: All 7 static `266×266` adjacency matrices (`Phases 0–2`) AND the complete spatio-temporal tensor pipeline, auto-build PyTorch DataLoaders, unified graph loader, and evaluation scorecard (`Phase 3`, verified `5/5` gates PASS on CPU & CUDA) are complete.
  - Responsibility: Phase 4 baseline & STGNN model notebooks (`.ipynb`), full graph/hybrid ablation benchmark, and Phase 5 interactive 1-day forecast prototype.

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
- **Static Matrix Build Progress** *(Tracked in `GRAPH_IMPLEMENTATION_PLAN.md`)*: **Phase 0, 1 & 2 COMPLETE (`2026-12-07`)** — all 7 raw `266×266` `.npy` files (`A_track` `260`, `A_transfer` `39`, `A_bin` `299`, `A_type` `299`, `A_dist` `299`, `A_walk` `7`, `A_sim_train` `1,687`) passed all 7 single-matrix checks + all 7 cross-matrix invariants (`graph_summary.json`, `seoul_graph_sanity_check.png`, and interactive 3D notebook `src/graphs/visualize_3d_graphs.ipynb`).
- **Phase 3 Tensor & Pre-Model PyTorch Harness** *(Completed `2026-12-08` by Pranay De — Tracked in `PHASE3_TENSOR_PLAN.md`)*:
  - **Frozen Tensors (`processed/dataset/`, gitignored `.npy` auto-rebuilt locally in ~15–20s & SHA-256 verified)**: `flows.npy` `(104101, 266, 2)`, `time_feats.npy` `(104101, 7)`, `covid_tier.npy` `(104101,)` (`0`=Normal, `1`=Peak COVID `2020-02..2021-12`, `2`=Recovery `2022-01..2022-05`), `slot_indices.npy`, `timestamps.npy`.
  - **Committed Metadata (`processed/dataset/*.json`)**: `kr_holidays_2011_2025.json` (`256` official South Korea national holiday dates fetched via Calendarific v2 REST API; zero API keys committed), `scaler_stats.json` (Train-only `2011–2022` global Z-score: Boarding `882.70 ± 1151.52`, Alighting `882.33 ± 1207.28`; hard leakage guard blocks `2023–2025`), `dataset_metadata.json` (SHA-256 fingerprints), `phase3_verification_report.json`.
  - **Reusable Team Modules (Import directly in Phase 4 `.ipynb` notebooks — CPU & NVIDIA CUDA compatible!)**:
    - `src/data/build_stgnn_dataset.py` — deterministic raw-CSV-to-tensor builder.
    - `src/data/stgnn_dataset.py` — `create_dataloaders(batch_size=64, lookback=19, horizon=19, covid_weight=(0.3, 0.6), use_alighting=True, use_weekly_lag=True, use_target_holiday=True)` with **Option 1 Auto-Build + SHA-256 verification**, in-RAM COVID weight mapping, and **target-aligned 7-day `boarding_last_week` `[t-133..t-115]`** (`Train=83,126` cards / `1,299` batches, `Val=6,917`, `Test=13,871`; shapes `x: (B, 19, 266, 11)`, `y: (B, H, 266)`, `w: (B, H)`).
    - `src/models/graph_loader.py` — `load_graphs(mode=..., norm=..., device=...)` supporting all `10` static/hybrid presets (`none`, `bin`, `type`, `dist`, `sim_train`, `hybrid_dist_sim`, `hybrid_dist_adp`, `hybrid_triple`, `hybrid_dynamic`, `hybrid_multiphys`) and `3` normalizations (`symmetric`, `bidirectional`, `sparse_pyg`; `60/60` CPU+CUDA tests PASS, `0` NaNs).
    - `src/models/metrics.py` — `COVIDWeightedLoss("huber", huber_delta=0.1 | "mae")`, `inverse_scale_boarding(...)`, and `evaluate_predictions(...)` (including `Accuracy_pct = 100 - WAPE%` and `R2_pct`).
    - `src/data/verify_phase3.py` — **5/5 Gates PASS** (`Val 2023` zero-training Seasonal Naive baseline to beat: **Overall `MAE = 97.94`, `RMSE = 327.70`, `WAPE = 11.79%` | Peak Rush `MAE = 152.14`, `WAPE = 11.77%`, `UnderPred = 49.3%`**).
  - **Phase 4 Team Training, Colab & Checkpoint Protocol** *(Locked `2026-12-08` — Full Details in `RESEARCH_LOG.md` Section 7)*:
    - **Autonomy Rule ("Lock the Exam, Free the Model")**: No rigid shared `trainer.py` — every teammate freely builds & tweaks their model and training loop inside **their own separate `.ipynb` notebook** (`1 model = 1 .ipynb` → zero Git merge conflicts), using locked Phase 3 DataLoaders, `load_graphs`, and `metrics.py` (`Val 2023` for tuning; `Test 2024–2025` evaluated ONCE on best checkpoint).
    - **Read-Only Setup Notebook**: `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` (strictly untouched setup & verification only — Colab T4 / Kaggle GPU check, `My Drive/FYP_SeoulMetro/` mount, GitHub clone/pull, Phase 3 auto-build smoke test).
    - **GitHub vs. Lead-Centric `.pt` Delivery**: `.ipynb` notebooks + lightweight `results/<run_name>_scorecard.json` files are tracked in GitHub; `.pt` weights stay gitignored (`checkpoints/**/*.pt`) and teammates send their winning `<model_key>_best.pt` directly to Pranay (Team Lead) along with their clean `nn.Module` class in `src/models/<model_name>.py`.
    - **Clean 2-Level Checkpoint Layout**: `checkpoints/best_models/<model_key>_best.pt` (flat auto-ranked champions — never overwritten by a worse trial) + `checkpoints/other_models/<model_key>/` (`last_resume.pt` for Colab crash recovery + automatically archived non-winning trials `runXX_valYY.YY.pt`), using one standard `.pt` payload dictionary.
    - **Phase 4.0 Lead Setup Kit & Track 0 Baselines *(Completed `2026-12-08 / 2026-12-09` — Tracked in `PHASE4_MODELING_PLAN.md` & `PHASE4_TEAM_README.md`)***: Updated `.gitignore` (`checkpoints/**/*.pt`), built & tested `src/models/checkpoint_manager.py`, built read-only `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` (only notebook containing Colab setup; uses `git fetch --depth 1` + `reset --hard`), saved `results/00_seasonal_naive_scorecard.json` (`Val 2023`: `MAE=97.94, Acc=88.21%, R2=90.57%` | `Test 2024–2025`: `MAE=108.88, Acc=87.34%, R2=88.76%`), upgraded `stgnn_dataset.py` to `F = 11` (`+ target_is_kr_holiday`, 0 disk `.npy` changes, `5/5` gates PASS), and implemented **Track 0 Baselines** (`src/models/mlp.py`, `src/models/gru.py`, `notebooks/01_Shared_MLP.ipynb`, `notebooks/02_Shared_GRU.ipynb`). **STGNN Track 1 (`STGCN`: `src/models/stgcn.py`, `notebooks/03_STGCN.ipynb`)** and **STGNN Track 2 (`A3T-GCN` & `AGCRN`: `src/models/a3tgcn.py`, `src/models/agcrn.py`, `notebooks/04_A3TGCN.ipynb`, `notebooks/06_AGCRN.ipynb` — Thirtharaj)** are built & smoke-tested, ready for GPU training (`18` total `.pt` models / `19` scorecards across all phases)!
- **Input Features → Target**: Historical `[Boarding, Alighting, Boarding_Last_Week]` + cyclical `hour`/`dow` `sin`/`cos` + `is_weekend` + `is_kr_holiday` (past) + `is_covid_restriction` + **`target_is_kr_holiday`** (known future calendar holiday for `t..t+18`, zero leakage) (`F = 11`) → **Direct 1-Day Multi-Step Future `[Predicted Boarding]` (`H = 19` hourly slots, shape `266 × 19`; also supports `H = 3`)**.
- **Evaluation Metrics**: Overall **MAE, RMSE, WAPE, Accuracy (`100 - WAPE%`), $R^2$ (`R2_pct`), sMAPE** + **Multi-Horizon (`+1h..+19h`)** + **Peak-Hour MAE/WAPE/Accuracy & Under-Prediction Rate** (`07:00–09:00` and `17:00–20:00`).
