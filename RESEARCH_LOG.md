# Final Year Project — Research Log & Decision Tracker
## Passenger Onboarding Prediction for Fleet Minimization Using STGNN

> **Author / Researcher**: **Pranay De** *(Git handle: `Alhaitham`)*
> **Workspace**: `d:\MY PROJECTS\FINAL YEAR PROJECT WORK`
> **Last Updated**: `2026-12-10`
> **Project Scope**: **Passenger Onboarding (Boarding Demand) Prediction** on real South Korean transit data (**Seoul Metro Lines 1–8**) using **Spatio-Temporal Graph Neural Networks (STGNNs)**.
> **Strict Boundary**: Completely separate from `SIH-2026` (`d:\MY PROJECTS\SIH-2026`, synthetic dataset + cross-route optimization), which is strictly frozen and untouched.

---

## 1. Research Objective

Accurate station- and line-level passenger onboarding forecasts are the core input for **public transit fleet minimization** — enabling operators to allocate just enough trains per line and hour to serve rush-hour demand without overcrowding or wasted capacity.

Because subway boarding demand exhibits both **strong spatial coupling** (consecutive stops along rail lines, multi-line transfer hubs, and city-wide origin–destination commuter corridors) and **multi-scale temporal periodicity** (immediate surges, daily rush-hour peaks, weekday vs. weekend cycles, and national holidays), this research systematically builds and benchmarks **Spatio-Temporal Graph Neural Networks (STGNNs)** and **weighted/hybrid graph formulations** on 15 years of real Seoul Metro ridership data.

---

## 2. Locked Research Decisions (Accepted — Ready for Final Documentation)

| ID | Decision Area | Final Accepted Decision | Evidence-Backed Justification |
| :---: | :--- | :--- | :--- |
| **D1** | **Historical Start Year** | **Exclude `2008–2010`** | `2515 Magok` opened mid-2008 (`195/366` days), and Line 3's `340 Garak Market`, `341 Nat'l Police Hospital`, and `342 Ogeum` opened Feb 2010. Excluding `2008–2010` prevents severing Line 3↔5 (`Ogeum`) and Line 3↔8 (`Garak Market`) transfer hubs, avoids punching a hole in Line 5 (`Magok`), and avoids pre-Line-9 (2009) city drift. |
| **D2** | **Spatial Graph Nodes (`N`)** | **`266` Core Persistent `(Station No, Line)` Nodes** (`233` unique station names) | **100.0% complete** for both `Boarding` and `Alighting` on every single day from `2011` through `2025` (after fixing 1 blank `Station No` row on `2022-08-31 Gwangmyeongsageori → 2750`). Keeps line-specific predictions at transfer hubs for line-level fleet dispatch. Every static adjacency matrix is **`266 × 266`**. |
| **D3** | **COVID-19 Handling** | **Keep COVID years in training + add `is_covid_restriction` flag + apply lower training loss weight** *(e.g., `0.3–0.5` vs. `1.0`)* | Keeps a gap-free continuous timeline; exposes the model to lower ridership regimes (`~12.6k–14.2k`) so post-COVID `2024–2025` (`~16.1k`) sits inside the learned range rather than extrapolating below pre-COVID (`~17.6k`); prevents lockdown anomalies from overpowering normal years; Jan–May 2022 curfew `After 24:00` NaNs filled as `0`. |
| **D4** | **Chronological Split** | **Train: `2011–2022`** *(12 yrs, `80.0%`)*<br>**Validation: `2023`** *(1 full clean post-COVID year, `6.7%`)*<br>**Test: `2024–2025`** *(2 full untouched post-COVID years, `13.3%`)* | Zero temporal leakage; `5,479` total continuous days (`104,101` uniform 19-slot hourly steps across `266` stations); Training sees pre-COVID (`~17.6k`) + COVID (`~12.6k`) + recovery (`14.2k`); Validation (`2023`, `15,528/day`) is clean post-COVID normal with zero midnight curfew NaNs, aligning early stopping & hyperparameter tuning closely with Test (`2024–2025`, `16,010–16,263/day`). |
| **D5** | **Temporal Slot Schema** | **Canonical 19 Uniform Hourly Operating Slots / Day** (`Before 06:00` .. `22:00-23:00`, `After 23:00`) | Unifies `2021`'s 19-slot schema with `2011–2020` & `2022–2025`'s 20-slot schemas by summing `23:00-24:00 + After 24:00 → After 23:00` (and treating `05:00-06:00` as `Before 06:00` and `00:00-01:00` as `After 24:00`). |
| **D6** | **Auxiliary Input Channel** | **Feed historical `[Boarding, Alighting]` → predict future `[Boarding]`** | Captures the boomerang/accumulation effect (morning arrivals at `Gangnam`/`Yeouido` or concert arrivals at `Sports Complex` predict evening boardings hours later), 2–4h retail return waves, station land-use evolution, and transfer-hub spillover — strictly using past `Alighting` up to time `t` only. |
| **D7** | **Graph & Hybrid Benchmark Scope** | **Evaluate ALL Adjacency Approaches (Unweighted, Weighted, Data-Driven, Adaptive, and All Hybrids)** | Systematic ablation from Non-Graph Baselines → Static Physical (`A_bin`, `A_type`, `A_dist`) → Behavioral Twin (`A_sim_train`) → Learned Adaptive (`A_adp`) → Multi-Graph Hybrids (`Hybrid 1–5`) on identical data splits and metrics. |
| **D8** | **Graph Storage Architecture** | **External raw `.npy` files (`processed/graphs/`) for 7 static matrices + Internal PyTorch `nn.Parameter` / live layers for `A_adp` & `A_dyn(t)`** | Static matrices (`< 2 MB` total) saved raw/unnormalized alongside sacred `station_index.json` so each STGNN applies its own required normalization at load time via `register_buffer`. Learned/dynamic graphs live inside `nn.Module` and save with `model_best.pt`. |
| **D9** | **Forecasting Horizon** | **Direct 1-Day Multi-Step Forecasting (`H = 19` future hourly slots)** | Single forward pass outputs `(266 stations × 19 future hours)` directly from real observed past `[Boarding, Alighting]`. Powers interactive prototype selection of **any time slot within the next 1 day** (`+1h` to `+19h` or full day) with zero autoregressive error snowballing, zero missing-future-`Alighting` issue, and multi-horizon thesis reporting (`1h`, `3h`, `6h`, `12h`, `19h`) from one trained model. |

---

## 3. Rejected / Alternative Approaches & Rationale (For Final Report Justification)

Documenting **what was rejected and why** provides rigorous methodological justification for the final report and viva defense:

| ID | Rejected Option | Why It Was Rejected |
| :---: | :--- | :--- |
| **R1** | **Using All 18 Years (`2008–2025`)** | Drops **4 real stations** (`340 Garak Market`, `341 Nat'l Police Hospital`, `342 Ogeum` opened Feb 2010; `2515 Magok` partial in 2008), severing real Line 3↔8 and Line 3↔5 transfer hubs and punching a hole in Line 5. Also introduces 18-year-old pre-Line-9/pre-Shinbundang city drift into `A_sim` & `A_adp` and slows down ~10 benchmark runs by ~30–40% for negligible gain over 11–12 training years. |
| **R2** | **Training Only on 1 Year (`2025`) or 4 Post-COVID Years (`2022–2025`)** | `2025` alone provides only one seasonal cycle (~7,300 steps); `2022–2025` leaves minimal clean training data once `2024–2025` are reserved for testing (`2022` also has Jan–May COVID curfews). Multi-year `2011/2012–2022` provides 11–12 complete holiday/seasonal cycles. |
| **R3** | **Keeping All `273` (2025) or Union `285` Stations via Zero-Padding / Masking** | `7` stations opened in `2020–2024` (Line 5 Hanam `2562–2566`, `2828 Namwirye`, `2810 Amsa History Park`) and `9` Line 7 stations (`2753–2761`) exited Seoul Metro's dataset ~2022. A station opening in `2024` (`2810`) has **zero training history**, breaking node embeddings (`A_adp`, `AGCRN`) and correlation matrices (`A_sim`). |
| **R4** | **Placing `2021` or `2022` in the Validation Split (`Val = 2021–2022` or `2022–2023`)** | `2021` suffered `-28.3%` peak lockdown distortion and `2022` suffered `-19.2%` rapid recovery + 5 months of post-midnight train curfews (`82,346` NaNs in `After 24:00`). Validating on abnormal curfew/recovery data misleads early stopping and hyperparameter tuning for normal `2024–2025` testing. |
| **R5** | **Completely Deleting `2020–2021` From Training (as Primary Method)** | Breaks temporal continuity and leaves the model seeing only pre-COVID levels (`17.4k–18.0k/day`), risking systematic over-prediction on `2024–2025` (`~16.1k/day`). *(Retained only as an optional secondary thesis ablation to quantify the benefit of D3.)* |
| **R6** | **Merging Transfer Hubs Into `233` Physical Station Nodes** | Downstream fleet minimization requires **line-specific boarding forecasts** (e.g., separate Line 2, Line 4, and Line 5 demand at DDP). Keeping `266` `(Station No, Line)` nodes preserves per-line dispatch granularity while transfer edges share congestion across lines. |
| **R7** | **Naive `Station No ± 1` Physical Graph Construction** | Verified audit + Overpass map proved sequential numbering breaks at `159 Dongmyo` (between `155` & `156`), `250 Yongdu` (between `245` & `246`), Line 2 circular loop + Seongsu/Sinjeong branches, Line 5 Gangdong fork, Line 6 Eungam loop, Line 3 `321` gap, and hidden transfer alias `432 Chongshin Univ. (Isu) ↔ 2738 Isu`. |
| **R8** | **Keying Graph Nodes by `Station Name`** | Stations underwent multiple official renames across `2008–2025` (e.g., `Danggogae → Buramsan`, `Sincheon → Jamsilsaenae`, `Dongdaemun Stadium → DDP`, `Ttukseom Park → Jayang`, `Samgakji → Samgakji (War Memorial of Korea)`). Keying strictly by `Station No` guarantees 100% continuity. |
| **R9** | **Using Future `Alighting(t+1)` as Input Feature** | Strictly invalid due to temporal data leakage; at forecast time `t`, future alighting at `t+1` is unknown. Only historical `Alighting(≤ t)` is permitted. |
| **R10** | **Dense Unsparsified Similarity Matrix / Pre-Normalized `.npy` Files** | Almost all subway stations share 8 AM / midnight cycles (`r ≈ 0.6–0.7`), so unsparsified `A_sim` causes severe over-smoothing (must keep top-`k = 5–10` twins on training years only). Pre-normalizing `.npy` files locks them to one architecture; saving raw matrices lets STGCN (symmetric) and Graph WaveNet (bidirectional row-norm) normalize cleanly at load time. |
| **R11** | **Reusing `SIH-2026` Synthetic Data or Cross-Route Optimization** | Out of scope for this Final Year Project (`SIH-2026` is frozen and read-only). |
| **R12** | **Recursive `1h` Model Looped 19× for 1-Day Prototype Forecasts** | Feeding predicted `1h` outputs back in 19 times causes compounding error drift AND breaks because auxiliary `Alighting` counts for future intermediate hours (`t+1..t+18`) are unavailable unless also predicted. Replaced by direct `H = 19` multi-step output (`D9`). |

---

## 4. Dataset Audit & Verified Evidence (`2008–2025` Seoul Metro Archive)

### Verified Files & Locations
- **Translated Ridership CSVs** (`Datasets/Translated Korean Dataset/`): **18 continuous annual UTF-8 CSVs (`2008–2025`)**, `6,575` total days, `~3.59M` rows, `0` remaining Korean / non-ASCII characters (translated by Translation Chat; skipped 3 redundant partial `2023/2024` overlap files).
- **Spatial Coordinate GeoJSON**: `Datasets/GeoJSON/seoul_metro_stations_266.geojson` (`922 KB`, **`614` Point features**: `283` per-line `stop_position` nodes carrying `@relations` line refs + `331` `railway=station` nodes; `307` with official `ref`, `517` with `name:en`; verified `265/266` rough English match, ~100% with Korean/`ref` match).

### Annual Ridership & COVID-19 Regime Curve (Verified Across All 18 Years)

| Year | Days | Stations (`100%` Full) | Avg Daily Boarding / Stn | Change vs. 2019 | Total Annual Boarding | Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2008` | 366 | `263` (`262`) | `17,428.4` | `-1.1%` | `1,674,646,825` | Excluded *(Magok partial; L3 ext. absent)* |
| `2009` | 365 | `263` (`263`) | `17,467.7` | `-0.9%` | `1,676,809,918` | Excluded *(L3 Ogeum ext. absent)* |
| `2010` | 365 | `266` (`263`) | `17,526.2` | `-0.5%` | `1,700,756,048` | Excluded *(L3 ext. opened Feb 2010)* |
| `2011` | 365 | `266` (`266`) | `17,850.1` | `+1.3%` | `1,733,062,112` | **Train — Pre-COVID Plateau** |
| `2012` | 366 | `275` (`266`) | `17,819.5` | `+1.1%` | `1,745,469,526` | **Train — Pre-COVID Plateau** |
| `2013` | 365 | `275` (`275`) | `17,693.3` | `+0.4%` | `1,775,961,898` | **Train — Pre-COVID Plateau** |
| `2014` | 365 | `275` (`275`) | `17,962.3` | `+1.9%` | `1,802,963,462` | **Train — Pre-COVID Plateau** |
| `2015` | 365 | `275` (`275`) | `17,645.1` | `+0.1%` | `1,771,124,839` | **Train — Pre-COVID Plateau** |
| `2016` | 366 | `275` (`275`) | `17,559.1` | `-0.3%` | `1,767,327,445` | **Train — Pre-COVID Plateau** |
| `2017` | 365 | `275` (`275`) | `17,378.3` | `-1.4%` | `1,744,350,934` | **Train — Pre-COVID Plateau** |
| `2018` | 365 | `275` (`275`) | `17,450.2` | `-1.0%` | `1,751,566,339` | **Train — Pre-COVID Plateau** |
| `2019` | 365 | `277` (`275`) | `17,619.7` | `+0.0%` | `1,769,057,411` | **Train — Pre-COVID Baseline** |
| `2020` | 366 | `280` (`275`) | `12,676.3` | **`-28.1%`** | `1,282,084,664` | **Train — COVID Flagged (Lower Weight)** |
| `2021` | 365 | `284` (`277`) | `12,638.4` | **`-28.3%`** | `1,291,481,383` | **Train — COVID Flagged (Lower Weight)** |
| `2022` | 365 | `279` (`272`) | `14,232.8` | **`-19.2%`** | `1,416,734,071` | **Train — COVID Recovery (`Jan–May` curfew flagged)** |
| `2023` | 365 | `282` (`272`) | `15,528.1` | `-11.9%` | `1,547,141,920` | **Validation — Clean Post-COVID Normal** |
| `2024` | 366 | `273` (`272`) | `16,009.7` | `-9.1%` | `1,596,247,904` | **Test — Post-COVID Steady State** |
| `2025` | 365 | `273` (`273`) | `16,262.5` | `-7.7%` | `1,620,478,867` | **Test — Post-COVID Steady State** |

### Per-Line Breakdown of Locked `266` Core Stations (`233` Unique Physical Names)
- **Line 1**: `10` (`150–159`)
- **Line 2**: `50` (`201–250`: Main circular loop `201–243` + Seongsu branch `244–246, 250` + Sinjeong branch `247–249`)
- **Line 3**: `33` (`309–342`, excluding `321` gap)
- **Line 4**: `26` (`409–434`)
- **Line 5**: `51` (`2511–2561`: Main trunk + Sangil-dong + Macheon branch; excludes 2020–2021 Hanam `2562–2566`)
- **Line 6**: `37` (`2611–2648`: Eungam loop + main line; excludes `2615` gap & `2649 Sinnae`)
- **Line 7**: `42` (`2711–2752`: Jangam ↔ Onsu; excludes `2753–2761` Incheon transfer)
- **Line 8**: `17` (`2811–2827`: Amsa ↔ Moran; excludes `2810 Amsa History Park` & `2828 Namwirye`)
- **Verified Topology Exceptions (Must Be Handled Explicitly in `A_track` / `A_transfer`)**:
  - `159 Dongmyo` sits physically between `155 Dongdaemun` and `156 Sinseol-dong`.
  - Line 2 closes `201 City Hall ↔ 243 Chungjeongno`; Seongsu branch runs `211 ↔ 244 ↔ 245 ↔ 250 Yongdu ↔ 246 Sinseol-dong`; Sinjeong branch runs `234 Sindorim ↔ 247 ↔ 248 ↔ 249 Sinjeongnegeori ↔ 2519 Kkachisan` (Line 5).
  - Line 3 bridges gap `321` via `320 Euljiro 3-ga ↔ 423 Chungmuro ↔ 322 Dongguk Univ.`.
  - Line 5 forks at `2549 Gangdong` into `2550–2554` and `2555–2561`.
  - Line 6 Eungam loop (`2611–2616`, gap `2615`) connects into main trunk `2611 Eungam ↔ 2617 Saejeol`.
  - Hidden transfer alias: `432 Chongshin Univ. (Isu)` (Line 4) ↔ `2738 Isu` (Line 7).

### Source Data Cleaning Notes (To Apply During Preprocessing)
1. **Schema unification across `2011–2025`**: Derive `Line` from `Station No` for `2011–2016`; standardize date column (`Date`/`Transport Date`), type column (`Type`/`Boarding/Alighting`), and map all hourly columns to the canonical 19 slots (`Before 06:00` .. `22:00-23:00`, `After 23:00`).
2. **2022 quirks**: Fill `After 24:00` NaNs (`2022-01-01` to `2022-05-31`, `82,346` rows) with `0` before summing into `After 23:00`; fill the single blank `Station No` (`2022-08-31`, `Gwangmyeongsageori`, `Boarding`) with `2750`.

---

## 5. STGNN Architecture, Adjacency Matrix & Hybrid Graph Taxonomy

### Candidate STGNN Architectures

| Architecture | Spatial Mechanism | Temporal Mechanism | Adjacency Requirement | Role in Benchmark |
| :--- | :--- | :--- | :--- | :--- |
| **Non-Graph Baselines** | None (stations independent) | Historical Weekly Avg / MLP / GRU / LightGBM | None | Stage 1 baseline proving spatial graph value. |
| **STGCN** | Spectral GCN (ChebConv) | Gated 1D Causal Conv (TCN) | Static pre-defined `A` (symmetric norm) | Fast static-graph benchmark (`A_bin`, `A_type`, `A_dist`). |
| **A3T-GCN** | GCN | GRU + Temporal Attention | Static pre-defined `A` (symmetric norm) | Periodic peak-focused static-graph baseline. |
| **DCRNN** | Bidirectional Diffusion Conv | Seq2Seq GRU | Directed / bidirectional `P_fwd, P_bwd` | Directional corridor propagation benchmark. |
| **Graph WaveNet** | Diffusion Graph Conv | Dilated Causal 1D Conv | **Hybrid (`P_fwd, P_bwd` + Self-Adaptive `A_adp`)** | Primary champion candidate (fast parallel temporal conv + hybrid graphs). |
| **AGCRN** | Node-Adaptive GCN | GRU | **Fully Adaptive (`A_adp`)** | Tests purely data-driven graph without manual topology. |
| **ASTGCN / Spatial Attn** | Spatial Attention + GCN | Temporal Attention + Conv | **Static + Dynamic `A_dyn(t)`** | Tests hour-by-hour dynamic graph weights. |

### The 7 External Static Matrices (`processed/graphs/*.npy`, each `266 × 266`, raw `float32`, `< 2 MB` total)

1. **`A_track.npy`** (`{0, 1}`): Physically consecutive stops on the same line (exact Seoul Metro topology).
2. **`A_transfer.npy`** (`{0, 1}`): Cross-line transfer hub edges (~32 hubs, including `Isu` & `Kkachisan`).
3. **`A_bin.npy`** (`{0, 1}`): Unweighted physical graph (`A_track + A_transfer`).
4. **`A_type.npy`** (`{0, 0.6, 1.0}`): Connection-type weighted (`1.0` same-line rail, `0.6–0.7` cross-line transfers).
5. **`A_dist.npy`** (`[0, 1]`): Haversine Gaussian distance-weighted physical graph using `seoul_metro_stations_266.geojson` (`σ ≈ 1.2–1.5 km`).
6. **`A_walk.npy`** (`[0, 1]`): Connects **different-line** stations that are *not* official underground transfers when they lie within **`400–500 m`** street-walking distance (computed from `seoul_metro_stations_266.geojson` coordinates). In dense central Seoul, two stations on separate lines often sit one city block apart above ground; if one line gets crowded or delayed, commuters walk ~5 minutes to the nearby line, allowing the STGNN to share that spillover *(clarified by Srinjinee Mitra)*.
7. **`A_sim_train.npy`** (`[0, 1]`): Demand-similarity ("Behavioral Twin") top-`k` (`k ≈ 8`) hourly boarding correlation graph computed **strictly on training years only** (excluding peak COVID lockdown `2020–2021` so lockdown closures don't distort behavioral twins).

*(Mandatory prep at model load time: add self-loops `Ã = A + I`, apply symmetric normalization `D̃^-1/2 Ã D̃^-1/2` or row normalization `D^-1 A`, attach via PyTorch `register_buffer`, and verify `connected_components == 1` + visual map edge plot before training.)*

### Internal Matrices (Inside PyTorch `nn.Module`, Saved in `model_best.pt`)
- **`A_adp`**: Learned end-to-end via trainable node embeddings `E1, E2` (`N × d`, e.g., `266 × 10`): `Softmax(ReLU(E1 E2^T))` — asymmetric/directional; exportable post-training for interpretability plots.
- **`A_dyn(t)`**: Recomputed per batch/hour via Spatial Attention to capture time-varying rush-hour vs. nightlife corridors.

### All 5 Hybrid Graph Combinations & 3 Fusion Mechanisms

| Hybrid Combination | Components | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Hybrid 1: Physical + Similarity** | `A_dist + A_sim_train` | 100% interpretable; zero extra trainable graph params; captures city-wide shocks without weather feed. | Static & undirected; requires tuning `top-k`. |
| **Hybrid 2: Physical + Adaptive** | `A_dist (P_fwd, P_bwd) + A_adp` | Usually #1 accuracy; captures directional origin→destination flows; minimal manual tuning. | Learned `A_adp` less directly transparent (requires post-hoc edge inspection). |
| **Hybrid 3: Triple-View** | `A_dist + A_sim_train + A_adp` | Maximum expressiveness; strong capstone showcase. | ~`3×` spatial conv compute; potential overlap between `A_sim` and `A_adp`. |
| **Hybrid 4: Static + Dynamic** | `A_dist + A_dyn(t)` | Captures shifting hourly corridors (8 AM commute vs. 10 PM nightlife) + hourly attention heatmaps. | Heaviest GPU memory & slowest training on ~80k+ training steps. |
| **Hybrid 5: Multi-Physical** | `A_track + A_transfer + A_walk` | Zero hand-guessing of rail vs. transfer vs. walk weights; clean & physically faithful. | Strictly local unless paired with `A_sim` or `A_adp`. |

- **3 Fusion Mechanisms**: (1) *Early Static Blending* (`α·A1 + (1-α)·A2`, fastest/fixed ratio), (2) *Parallel Multi-Graph Conv* (`W1·(A1·X) + W2·(A2·X)`, recommended Graph WaveNet standard), (3) *Gated / Attention Fusion* (dynamic per-node/per-hour weighting, highest complexity).

### Evaluation Metrics (Aligned to Fleet Minimization)
- **Overall**: **MAE**, **RMSE**, **WAPE**, **Accuracy (`100 - WAPE%`)**, **$R^2$ (`R2_pct`)**, **sMAPE** (avoid raw MAPE due to occasional zeros).
- **Peak-Hour Metrics**: Dedicated **Rush-Hour MAE & WAPE** (`07:00–09:00` and `17:00–20:00`) + under-prediction rate, since missing rush-hour surges directly causes insufficient fleet dispatch.

### Verified Static Matrix Suite Summary (Phase 0–2 Completed & Code-Reviewed `2026-12-07`)

All 7 static `266 × 266` raw `float32` matrices (`processed/graphs/*.npy`) passed **7/7 individual validations** (`validate_matrix.py`) and **7/7 cross-matrix invariants** (`verify_all_graphs.py`), archived in `processed/graphs/graph_summary.json` and visually verified in `processed/graphs/seoul_graph_sanity_check.png` and `src/graphs/visualize_3d_graphs.ipynb`:

| Matrix File | Undirected Edges | Sparsity (%) | Min–Max (nz) | Connected Comps | Key Verified Property |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`A_track.npy`** | `260` | `99.27%` | `1.0000 – 1.0000` | `8` (1/line) | Same-line tracks only (`0.557–2.533 km`, median `0.948 km`) |
| **`A_transfer.npy`** | `39` | `99.89%` | `1.0000 – 1.0000` | `229` | Cross-line hubs only (`0` overlap with `A_track`; median `0.130 km`) |
| **`A_bin.npy`** | `299` | `99.15%` | `1.0000 – 1.0000` | **`1`** | Exact `clip(A_track + A_transfer, 0, 1)` |
| **`A_type.npy`** | `299` | `99.15%` | `0.6000 – 1.0000` | **`1`** | Exact `1.0` rail / `0.6` transfer on `A_bin` support |
| **`A_dist.npy`** | `299` | `99.15%` | `0.0295 – 1.0000` | **`1`** | Gaussian RBF (`σ = 1.35 km`, median `0.6279`) on exact `A_bin` support |
| **`A_walk.npy`** | `7` | `99.98%` | `0.3784 – 0.6486` | `259` | Central-Seoul different-line walk `0.329–0.493 km` (`0` overlap with `A_bin`) |
| **`A_sim_train.npy`** | `1,687` | `95.23%` | `0.1571 – 0.9943` | **`1`** | Top-8 training twins (`1,581` non-physical links; hard leakage guard on `2023–2025`) |

*(Minor non-blocking repo hygiene items noted during Phase 2 review: untrack committed `src/graphs/__pycache__/*.pyc` files via `.gitignore`, optionally convert two hardcoded subplot title counts in `verify_all_graphs.py` L262/L295 to dynamic f-strings, and check off the Phase 0 push checkbox in `GRAPH_IMPLEMENTATION_PLAN.md`; Track 3 Rudranil Das & Track 4 Shreya Paladhi owner credits updated `2026-12-09`.)*

---

## 6. Deep-Dive Reference: Phase 3 Spatio-Temporal Data Pipeline & Training Mechanics

> **Purpose of This Section**: A complete, self-contained **intuitive + technical reference** explaining every detail of how our 15 raw annual CSVs (`2011–2025`) and 7 static `.npy` graphs turn into live PyTorch mini-batches for STGNN training — written so any team member can re-read it months later (or before the Final Year Project viva) and recall every shape, formula, and concept without missing a single detail.

### 6.1 What Phase 3 Is & Why It Comes Next
- **Intuitive Analogy ("Kitchen Prep & Referee")**:
  - **Groceries** = 15 annual translated Seoul Metro CSVs (`2011–2025`).
  - **Spatial Blueprints** = 7 verified `266 × 266` static `.npy` adjacency matrices (`processed/graphs/`).
  - **Phase 3** prepares **three shared PyTorch foundation modules** before any teammate trains a single model:
    1. **`src/data/build_stgnn_dataset.py`** — stitches all 15 CSVs into leakage-free tensors, computes temporal/calendar features, fits train-only scalers, and exposes a lazy PyTorch sliding-window `Dataset`/`DataLoader`.
    2. **`src/models/graph_loader.py`** — the universal adapter plug that loads any raw `.npy` matrix (or hybrid combination), adds self-loops, applies the exact normalization each STGNN architecture requires, and registers them on GPU as frozen buffers.
    3. **`src/models/metrics.py`** — the shared COVID-weighted training loss + real-passenger Fleet-Minimization evaluation scorecard so every teammate's model is graded fairly on identical metrics.

---

### 6.2 Canonical 19-Slot Operating Day & Complete Timeline Arithmetic

#### Why `19` Slots = `1` Operating Day (Not 24 Hours)
Seoul Metro suspends passenger trains overnight (~`01:00–05:00`) for maintenance. Across `2011–2025`, merging the late-night columns `23:00-24:00 + After 24:00 → After 23:00` (matching `2021`'s existing 19-slot format) gives every single day across all 15 years the **exact same 19 uniform hourly operating slots**:

| Slot Index | Time Window | Operational Significance |
| :---: | :--- | :--- |
| `0` | `Before 06:00` *(maps `05:00-06:00` in 2011–2018)* | First opening trains |
| `1` | `06:00 - 07:00` | Early commute ramp-up |
| **`2 – 3`** | **`07:00 - 09:00`** | **Morning Peak Rush Hour (Fleet-Critical)** |
| `4 – 11` | `09:00 - 17:00` | Midday & afternoon baseline |
| **`12 – 14`** | **`17:00 - 20:00`** | **Evening Peak Rush Hour (Fleet-Critical)** |
| `15 – 17` | `20:00 - 23:00` | Evening & nightlife wind-down |
| `18` | `After 23:00` *(`23:00-24:00 + After 24:00` / `00:00-01:00`)* | Closing trains before overnight shutdown |

- **Time Unit Conversions**:
  - `1 slot` = **1 hour**
  - `3 slots` = **3 hours**
  - `19 slots` = **1 full operating day**
  - `133 slots` (`7 × 19`) = **1 full week**

#### Complete Exact Day & Time-Step Arithmetic (`2011–2025`)

| Split | Years | Leap Years Included | Exact Calendar Days | × 19 Slots/Day = Time Steps | Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `2011–2022` (12 yrs) | `2012, 2016, 2020` (`3` leap + `9` normal) | `9×365 + 3×366 =` **`4,383` days** | **`83,277`** (`t = 0 .. 83,276`) | `80.0%` |
| **Validation** | `2023` (1 yr) | None (`0` leap) | **`365` days** | **`6,935`** (`t = 83,277 .. 90,211`) | `6.7%` |
| **Test** | `2024–2025` (2 yrs) | `2024` (`1` leap + `1` normal) | `366 + 365 =` **`731` days** | **`13,889`** (`t = 90,212 .. 104,100`) | `13.3%` |
| **Total** | **`2011–2025` (15 yrs)** | `4` leap years | **`5,479` days** | **`104,101`** (`t = 0 .. 104,100`) | `100.0%` |

---

### 6.3 Step 1A — Stitching 15 Wide CSVs Into the 3D "Flipbook" Tensor `(104101, 266, 2)`

#### Easy Mental Picture ("The 104,101-Page Flipbook")
- **"1 time step `t`" = "1 snapshot" = "1 page"** of a giant chronological flipbook.
- Every single page captures **ONE specific `(Date, Hour Slot)`** across **ALL `266` Seoul Metro stations** (sorted strictly in `processed/station_index.json` order `0..265`), storing two numbers per station: `[Boarding, Alighting]`.
- Pages are stacked **strictly chronologically — all 19 slots of Day 1, then all 19 slots of Day 2, …, through Day 5,479**:
  ```text
  Page 0       -> 2011-01-01, Slot 0  (Before 06:00)  -> all 266 stations' [Boarding, Alighting]
  Page 1       -> 2011-01-01, Slot 1  (06:00-07:00)   -> all 266 stations' [Boarding, Alighting]
  Page 2       -> 2011-01-01, Slot 2  (07:00-08:00)   -> all 266 stations' [Boarding, Alighting]
    ...
  Page 18      -> 2011-01-01, Slot 18 (After 23:00)   -> all 266 stations' [Boarding, Alighting]
  Page 19      -> 2011-01-02, Slot 0  (Before 06:00)  -> all 266 stations' [Boarding, Alighting]
    ...
  Page 104,100 -> 2025-12-31, Slot 18 (After 23:00)   -> all 266 stations' [Boarding, Alighting]
  ```
- **Why this exact ordering?** Moving `+1` along Axis `0` literally moves `+1` hour forward in real time, so grabbing `flows[t-19 : t]` automatically gives the exact past 19 consecutive hours across all 266 stations!

#### Concrete 2-Station × 2-Slot Transformation Example
- **Raw Wide CSV (1 row = 1 station × 1 full day across 19 columns)**:
  - `2011-01-01 | Seoul Station (idx 0) | Boarding  | Before 06:00 = 86 | 06:00-07:00 = 111 | ...`
  - `2011-01-01 | Seoul Station (idx 0) | Alighting | Before 06:00 = 85 | 06:00-07:00 = 355 | ...`
  - `2011-01-01 | City Hall (idx 1)     | Boarding  | Before 06:00 = 43 | 06:00-07:00 =  45 | ...`
  - `2011-01-01 | City Hall (idx 1)     | Alighting | Before 06:00 = 40 | 06:00-07:00 = 145 | ...`
- **After Stitching Into `flows.npy` of shape `(104101, 266, 2)`**:
  - `Page 0 (2011-01-01, Before 06:00)` → `flows[0, 0, :] = [86, 85]`, `flows[0, 1, :] = [43, 40]`, …
  - `Page 1 (2011-01-01, 06:00-07:00)`  → `flows[1, 0, :] = [111, 355]`, `flows[1, 1, :] = [45, 145]`, …

#### Exact 4-Step Python Stitching Recipe
1. Loop through the 15 annual translated CSVs strictly in chronological order `2011 → 2025`.
2. For each year: standardize column names (`Date`/`Transport Date`, `Type`/`Boarding/Alighting`), apply both `2022` source fixes (`2022-08-31 Gwangmyeongsageori → 2750`; Jan–May `2022` curfew `After 24:00` NaNs → `0.0`), and merge `23:00-24:00 + After 24:00 → After 23:00` into 19 uniform columns (`slot 0..18`).
3. Filter to the exact `266` stations ordered strictly by `station_index.json` (`0..265`). Pivot/reshape `Boarding` from `(days, 266, 19)` → `(days × 19, 266)` and `Alighting` → `(days × 19, 266)`, then stack along Axis 2 → `(days × 19, 266, 2)` (e.g., `(6935, 266, 2)` for a 365-day year).
4. Concatenate all 15 yearly blocks along Axis 0 → **`flows.npy`** of exact shape **`(104101, 266, 2)`** (`float32`, **`~221.5 MB`**).

#### Memory-Efficiency Architecture (Why Saved Disk Footprint Stays ~`225 MB`, Not `1.1 GB`)
Calendar/regime features (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`, `is_kr_holiday`, `is_covid_restriction`) are **identical across all 266 stations** at any time step `t`. Instead of duplicating them `266×` on disk:
- Save `processed/dataset/flows.npy` → `(104101, 266, 2)` `float32` (`~221.5 MB`)
- Save `processed/dataset/time_feats.npy` → `(104101, 7)` `float32` (`~2.9 MB`)
- Save `processed/dataset/covid_tier.npy` → `(104101,)` `int8` (`~102 KB`: `0`=Normal, `1`=Peak COVID, `2`=Early-2022 Recovery — mapped to `float32` loss weights in RAM so disk files never change!)
- Save `processed/dataset/slot_indices.npy` (`~102 KB`) & `timestamps.npy` (`~5.2 MB`) for rush-hour grading & plotting
- Broadcast `time_feats` across all `266` nodes **on the fly inside PyTorch's `__getitem__`** → total disk footprint stays **`~225 MB`** (fits easily on any laptop, Colab, or Kaggle!).

---

### 6.4 Step 1B — Complete Feature Channels (`F = 11` Inputs Per Station Per Hour)

| # | Channel Name | Plain-English Role | Technical Encoding |
| :-: | :--- | :--- | :--- |
| 1 | **`boarding`** | Past passengers getting ON at station `i` | Z-score standardized `float32` (train stats only) |
| 2 | **`alighting`** | Past passengers getting OFF at station `i` — **"input clue, NOT output"**: counts how many people entered an office district (`Gangnam`/`Yeouido`) or event venue (`Sports Complex`) who must later return and board! *(Will also be ablated against `[Boarding only]`.)* | Z-score standardized `float32` (train stats only) |
| 3 | **`boarding_last_week`** | Exact same station & hour **7 days before target `y[k]` (`[t − 133 .. t − 115]`, 6–7 full days strictly in the past — zero leakage!)**. Matches Monday→Last Monday & Saturday→Last Saturday 1-to-1 and doubles as a ready-made residual anchor (`x[:, :H, :, 2]`)! | Z-score standardized `float32` |
| 4–5 | **`hour_sin`, `hour_cos`** | Cyclical time-of-day on a circle so closing `Slot 18` sits smoothly adjacent to opening `Slot 0` (unlike raw integers `0..18`, which create an artificial jump `18 → 0`). | $\sin\left(\frac{2\pi \cdot \text{slot}}{19}\right),\ \cos\left(\frac{2\pi \cdot \text{slot}}{19}\right)$ |
| 6–7 | **`dow_sin`, `dow_cos`** | Cyclical day-of-week so Sunday (`6`) sits smoothly adjacent to Monday (`0`). | $\sin\left(\frac{2\pi \cdot \text{dow}}{7}\right),\ \cos\left(\frac{2\pi \cdot \text{dow}}{7}\right)$ |
| 8 | **`is_weekend`** | Saturday or Sunday flag (major demand shape shift in Seoul Metro). | Binary `0.0` / `1.0` |
| 9 | **`is_kr_holiday`** | South Korean public holidays (`2011–2025`: Seollal, Chuseok, Children's Day, National Foundation Day, etc., which empty office hubs and surge intercity hubs). | Binary `0.0` / `1.0` |
| 10 | **`is_covid_restriction`** | Flags social-distancing & midnight-curfew period (`2020-02-01` through `2022-05-31`). | Binary `0.0` / `1.0` |
| 11 | **`target_is_kr_holiday`** | Known calendar public-holiday flag for the **target 19 hours (`t .. t+18`)** — sliced in RAM from `time_feats.npy` (zero `.npy` rebuild, zero leakage since holidays are known years ahead). Fixes holiday-morning blind spots on fixed, lunar (Seollal/Chuseok/Buddha's Birthday), and substitute holidays! *(Note: `target_is_weekend` intentionally omitted as 100% redundant with `dow_sin`/`dow_cos`.)* | Binary `0.0` / `1.0` |

---

### 6.5 Step 1C — Leakage-Free Standardization & Hard Leakage Guards

- **What Data Leakage Is**: Accidentally allowing Validation (`2023`) or Test (`2024–2025`) values to influence preprocessing, graph correlations, or scaling — equivalent to peeking at exam answers before taking the test.
- **What a Hard Leakage Guard Is**: Code-level assertions that **immediately crash with an exception** if any forbidden year (`{2023, 2024, 2025}`) or out-of-range index (`t >= 83,277`) is passed to training-only routines (modeled after `build_A_sim_train.py`'s `FORBIDDEN_LEAKAGE_YEARS = {2023, 2024, 2025}`).
- **Global Z-Score Standardization**:
  - Neural networks become unstable on raw counts spanning `10` (late night) to `26,951` (Gangnam rush hour).
  - Compute `μ_train` and `σ_train` **strictly on Train indices `0 .. 83,276` (`2011–2022` ONLY)** for `Boarding` and `Alighting`, save to `processed/dataset/scaler_stats.json`, and normalize:
    $$x_{\text{norm}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
  - **Why Global Scaling (Not Per-Station Scaling)?** Preserves true relative station magnitude (`Gangnam` > small suburban stop) when Graph Convolution layers aggregate neighboring nodes.
  - **Inverse Transform for Real Metrics & Prototype**:
    $$\hat{y}_{\text{passengers}} = \max\!\big(0,\ \hat{y}_{\text{norm}} \cdot \sigma_{\text{train}} + \mu_{\text{train}}\big)$$

---

### 6.6 Step 1D — Sliding Windows, Flashcard Deck Model, Batch Size, Shuffling & Epochs

#### Two-Stage Mental Model (Zero Confusion Between Window, Card, Batch & Epoch)

1. **Stage 1 — Creating the Deck of Flashcards (1-Hour Sliding Window — Systematic, NOT Random)**:
   - Slide a ruler of width `38` consecutive pages (`19` past input pages + `19` future answer pages) forward **1 single hour at a time** across each split:
     ```text
     Card for t = 152    : Front (Input) = pages [133 .. 151] (+ weekly lag [0 .. 18]) | Back (Answer) = pages [152 .. 170]
     Card for t = 153    : Front (Input) = pages [134 .. 152] (+ weekly lag [1 .. 19]) | Back (Answer) = pages [153 .. 171]
     Card for t = 154    : Front (Input) = pages [135 .. 153] (+ weekly lag [2 .. 20]) | Back (Answer) = pages [154 .. 172]
       ...
     Card for t = 83,258 : Front (Input) = pages [83239..83257] (+ weekly lag [83106..83124]) | Back (Answer) = pages [83258..83276]
     ```
   - **Inside every single card**: the `19` input pages (`t-19 .. t-1`) and `19` future answer pages (`t .. t+18`) are **ALWAYS strictly consecutive** — NEVER shuffled inside a card!
   - **Why slide by 1 hour instead of 1 day?**
     1. Gives **19× more training examples** (`~83,126` cards instead of `4,382`).
     2. Teaches the STGNN to forecast the next 19 hours starting from **ANY hour of the day** (`6 AM`, `10 AM`, `2 PM`, `9 PM`), which is essential for the interactive prototype!
   - **Strict Split-Boundary Lock**: Zero cards ever cross `2022-12-31 → 2023-01-01` or `2023-12-31 → 2024-01-01`.
   - **Exact Deck Sizes (with `L = 19`, `H = 19`, and `133`-slot weekly lag)**:
     - **Train (`2011–2022`)**: `83,277 − (19 + 133) − 19 + 1 =` **`83,107` flashcards** *(starts at `t = 152` so the 19-hour input `[133..151]` has a full valid 19-hour weekly lag `[0..18]`; or `83,240` without weekly lag)*
     - **Validation (`2023`)**: **`6,917` flashcards** *(uses final 8 days of `2022` strictly as historical `< t` lookback for Jan 1–8, 2023 inputs while keeping targets strictly in `2023` — zero leakage! Optional `strict_self_contained=True` yields `6,765` cards.)*
     - **Test (`2024–2025`)**: **`13,871` flashcards** *(uses Dec 24–31, 2023 strictly as historical `< t` lookback for Jan 1–8, 2024 inputs; optional `strict_self_contained=True` yields `13,719` cards.)*

2. **Stage 2 — Shuffling & Dealing Mini-Batches (`batch_size = 64`)**:
   - **What `batch_size = 64` ACTUALLY means**: It is **how many flashcards are dealt in ONE hand** (NOT `1 day = 1 batch`, and NOT `64` batches total!).
   - **During Training (`shuffle=True`)**:
     - PyTorch shuffles all **`83,107` flashcards** at the start of every epoch and deals **`64` random `(Date, Hour)` cards at a time** (without replacement) until the entire deck is empty.
     - Therefore, **where each picked card starts (`t`) IS random** (e.g., Card 1 = `2014-03-12 08:00`, Card 2 = `2019-11-05 14:00`, Card 3 = `2011-07-09 21:00`, …), while the `19` input hours and `19` future target hours **inside** each card stay strictly sequential!
     - Two adjacent windows (`Sept 17 06:00` and `Sept 17 07:00`) are separate cards and land in **different random batches**.
     - **Why shuffle during training?** Prevents gradient oscillation across seasons/COVID (without shuffling, the model would train on 100 batches of freezing Jan 2011 in a row, then 300 batches of COVID 2020 in a row, forgetting prior regimes). Every shuffled batch of `64` blends winter, summer, weekdays, weekends, rush hours, and off-peak hours cleanly!
   - **During Validation & Test (`shuffle=False`)**: No weights are updated; cards are evaluated cleanly in chronological order.

#### Exact Batch, Update & Memory Math
- **Batches per Training Epoch (`batch_size = 64`)**: `83,107 ÷ 64 =` **`1,299` batches** (`1,298` batches of `64` + `1` final batch of `35`) = **`1,299` gradient weight updates per epoch**.
- **Across `50` Epochs**: `50 × 1,299 =` **`64,950` total weight updates** (with early stopping watching `2023` Validation MAE).
- **GPU VRAM Flexibility**: If any heavier model (e.g., Hybrid 4 Dynamic Attention) hits `CUDA Out of Memory`, simply reduce `batch_size` from `64 → 32` or `16`. At **live prototype inference**, `batch_size = 1` → input shape `(1, 19, 266, 11)`.
- **Lazy Slicing (Zero RAM Explosion)**: Pre-saving all `83,107` overlapping `(19, 266, 11)` windows to disk would require `~44 GB`. Instead, PyTorch's `Dataset.__getitem__(idx)` slices `flows[t-19 : t]`, `flows[t : t+19, :, 0]`, and `target_is_kr_holiday` (`time_feats[t : t+19, 5]`) in microseconds directly from RAM (`< 300 MB` total!).

#### Exact PyTorch Batch Tensor Shapes Entering & Exiting the Model

| Tensor | Exact Shape (`B=64, H=19`) | Meaning |
| :--- | :---: | :--- |
| **Input `X`** | **`(64, 19, 266, 11)`** | `64` random windows × `19` past sequential hours × `266` stations × `11` features *(includes `target_is_kr_holiday`; some Conv2d STGNNs permute to `(64, 11, 266, 19)` internally)* |
| **Static Graph `A`** | **`(266, 266)`** | Normalized static adjacency matrix (or list of matrices for Hybrids), frozen on GPU via `register_buffer` |
| **Model Output `Ŷ`** | **`(64, 19, 266)`** | Predicted `Boarding` for the exact next `19` future hours across all `266` stations |
| **True Target `Y`** | **`(64, 19, 266)`** | True future `Boarding` counts ONLY (`Alighting` is never in `Y`) |
| **COVID Loss Weight `W`** | **`(64, 19)`** | `0.3–0.5` on COVID lockdown target hours (`2020-02`–`2022-05`), `1.0` on normal hours |

---

### 6.7 Horizon Flexibility: `H = 19` (Full Day) vs. `H = 3` (Short-Term 3 Hours)

Because `horizon` (`H`) is simply **one integer argument** in our lazy PyTorch `Dataset`, **Phase 3 supports BOTH `H = 19` and `H = 3` from the exact same preprocessed files on disk (`flows.npy`, `time_feats.npy`, `scaler_stats.json`, all 7 `.npy` graphs) with ZERO data rebuilding**:

| Aspect | **`H = 3` (Next 3 Hours)** | **`H = 19` (Full Operating Day — Locked Primary `D9`)** |
| :--- | :--- | :--- |
| **What Stays Identical** | All 7 `.npy` matrices, `flows.npy`, `time_feats.npy`, `scaler_stats.json`, Lookback `X (B, 19, 266, 11)`, entire STGNN backbone | Identical! |
| **Target `Y` & Output Head** | `(B, 3, 266)` — final layer projects to `3` slots | `(B, 19, 266)` — final layer projects to `19` slots |
| **Accuracy Profile** | Lower average error (100% capacity focused on `+1h..+3h`) | Slightly higher error at `+10h..+19h`, strong at `+1h..+3h` |
| **Prototype Capability** | Limited to `+1h..+3h` ahead | User can freely pick **ANY hour or range within the next 1 full day** (`+1h` to `+19h`) |
| **Thesis Reporting** | `+1h, +2h, +3h, 3h Avg` | **`+1h, +3h, +6h, +12h, +19h, Full-Day Avg`** from one model! |

---

### 6.8 Part 2 & Part 3 of Phase 3 — `graph_loader.py`, `metrics.py` & End-to-End Training Step

#### Unified Graph Loader (`src/models/graph_loader.py`)
Loads raw `.npy` matrices from `processed/graphs/` and formats them for any STGNN architecture:
- **`symmetric`** *(STGCN / A3T-GCN)*: Adds self-loops $\tilde{A} = A + I$, computes $\hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$.
- **`bidirectional`** *(Graph WaveNet / DCRNN)*: Forward $P_{\text{fwd}} = D_{\text{out}}^{-1} A$ and backward $P_{\text{bwd}} = D_{\text{in}}^{-1} A^T$ with safe zero-division handling (so zero-degree nodes in `A_transfer` or `A_walk` stay `0.0` instead of `NaN`).
- **`sparse_pyg`** *(PyTorch Geometric)*: Converts dense `(266, 266)` → `(edge_index [2, E], edge_weight [E])`.
- **1-Word `graph_mode` Config**: `"none"` (baselines), `"bin"`, `"type"`, `"dist"`, `"sim_train"`, `"hybrid_dist_sim"` (Hybrid 1), `"hybrid_dist_adp"` (Hybrid 2), `"hybrid_triple"` (Hybrid 3), `"hybrid_dynamic"` (Hybrid 4), `"hybrid_multiphys"` (Hybrid 5).

#### Weighted Training Loss & Fleet-Minimization Scorecard (`src/models/metrics.py`)
- **Training Loss (COVID-Weighted MAE / Huber)**:
  $$\mathcal{L} = \frac{\sum_{b, h, n} W_{b, h} \cdot \left|\hat{Y}_{b, h, n} - Y_{b, h, n}\right|}{\sum_{b, h, n} W_{b, h}}$$
  *(MAE or SmoothL1/Huber prevents giant Gangnam outliers from exploding gradients unlike raw MSE.)*
- **Evaluation Scorecard (Real Passenger Counts After Inverse Transform & Clamping `≥ 0`)**:
  1. **Overall**: `MAE`, `RMSE`, `WAPE` ($\frac{\sum |y - \hat{y}|}{\sum |y|} \times 100\%$, safe around zeros), **`Accuracy_pct`** ($\max(0, 100 - \text{WAPE\%})$), **`R2_pct`** ($R^2 \times 100\%$), `sMAPE`.
  2. **Multi-Horizon Breakdown**: `+1h`, `+3h`, `+6h`, `+12h`, `+19h`, and Full-Day Average.
  3. **Fleet-Minimization Rush-Hour Metrics**: Morning Rush (`Slots 2–3`, `07:00–09:00`) & Evening Rush (`Slots 12–14`, `17:00–20:00`) `MAE`, `WAPE`, and **Under-Prediction Rate (%)**.

#### End-to-End Flow Into Phase 4 Model Training
```text
[Phase 3: DataLoader]                     [Phase 3: graph_loader.py]
X: (64, 19, 266, 11)  ──┐                 Normalized static graphs (266, 266)
Y: (64, 19, 266)        │                 frozen on GPU via register_buffer
W: (64, 19)             │                               │
                        ▼                               ▼
               ┌─────────────────────────────────────────────────┐
               │         Phase 4: STGNN Model (on GPU)           │
               │ • Temporal layers slide across 19 past hours    │
               │ • Spatial Graph Conv mixes 266 stations via A   │
               │   (+ internal A_adp / A_dyn(t) if hybrid)       │
               │ • Output head projects to 19 future hours       │
               └───────────────────────┬─────────────────────────┘
                                       ▼
                        ŷ_norm: (64, 19, 266)
                                       │
                  Inverse-scale via scaler_stats.json (>= 0)
                                       ▼
                     ŷ_passengers: (64, 19, 266)
                                       │
              [Phase 3: metrics.py — Loss & Grading]
              • Train: COVID-weighted MAE/Huber -> loss.backward()
              • After every epoch: grade on Val (2023) -> save model_best.pt
              • After training ends: grade ONCE on untouched Test (2024–2025)
                -> write standardized JSON scorecard for comparison table!
```

---

## 7. Phase 4 Pre-Modeling Architecture, STGNN Taxonomy & Team Workflow Decisions *(Locked 2026-12-08)*

### 7.1 Complete STGNN Literature Taxonomy (For Final Report & Viva Defense)
Our benchmark systematically spans **3 of the 4 major temporal STGNN families** and **all 4 spatial graph mechanisms** in transit forecasting literature:

- **By Temporal Engine**:
  1. **CNN / TCN-Based** *(1D Causal / Dilated Convolutions — parallel & fast)*: `STGCN`, `Graph WaveNet` *(included)*
  2. **RNN-Based** *(GRU / LSTM with Graph Conv — sequential memory)*: `DCRNN`, `A3T-GCN`, `AGCRN` *(included)*
  3. **Attention / Transformer-Based** *(Spatial & Temporal Self-Attention)*: `ASTGCN / Spatial Attn` *(included)*
  4. **Neural ODE-Based** *(Continuous-time $\frac{dh}{dt}$ solvers, e.g., STGODE)*: Excluded as unnecessary for discrete 1-hour operating slots.
- **By Spatial Graph Mechanism**:
  1. **Static Pre-Defined** (`STGCN`, `A3T-GCN`, `DCRNN` on `A_bin`, `A_type`, `A_dist`, `A_sim_train`)
  2. **Purely Adaptive** (`AGCRN` learning `A_adp` from scratch with zero manual map)
  3. **Hybrid / Multi-Graph** (`Graph WaveNet` across **Hybrids 1, 2, 3, and 5**)
  4. **Dynamic Time-Varying** (`ASTGCN / Spatial Attn` recomputing `A_dyn(t)` per hour — **Hybrid 4**)
- **By Graph Convolution Flavor**: Spectral Chebyshev GCN (`symmetric`), Bidirectional Random-Walk Diffusion (`bidirectional`: $P_{\text{fwd}}, P_{\text{bwd}}$), and Spatial Attention (`A_dyn(t)`).

### 7.2 Complete Model Roster, Requirements & Training Difficulty Ladder

| # | Model | STGNN? | Graph Input (`graph_loader.py`) | Training Difficulty & Main Bottleneck | Recommended Hardware |
| :-: | :--- | :---: | :--- | :--- | :--- |
| **1** | **Seasonal Naive** *(7-day lag)* | No | `"none"` | Done in Phase 3 (`Val 2023 MAE=97.94`, `Peak=152.14`) | CPU (1s) |
| **2** | **Shared MLP** | No | `"none"` | Easiest / fastest (nonlinear feature floor, no sequence memory) | Laptop CPU / GPU |
| **3** | **Shared GRU** | No | `"none"` | Easy (crucial temporal-only baseline isolating spatial graph value) | Laptop GPU / Colab |
| **4** | **STGCN** | **Yes** | `symmetric` (`bin`, `type`, `dist`, `sim_train`) | Easy / fast (100% parallel 1D Conv; head-to-head static graph selector) | Laptop GPU / Colab |
| **5** | **Graph WaveNet** *(Champion)* | **Yes** | `bidirectional` (`hybrid_dist_sim`, `hybrid_dist_adp`, `hybrid_triple`, `hybrid_multiphys`) | Easy–Medium (parallel dilated 1D Conv; `Hybrid 3` ~`3×` spatial convs) | Laptop GPU / Colab |
| **6** | **A3T-GCN** | **Yes** | `symmetric` (`dist`) | Medium (recurrent GRU + temporal rush-hour attention) | Laptop GPU / Colab |
| **7** | **AGCRN** | **Yes** | `"none"` + internal `A_adp` | Medium (recurrent node-adaptive GRU learning graph from scratch) | Laptop GPU / Colab |
| **8** | **ASTGCN / Spatial Attn** | **Yes** | `symmetric` (`hybrid_dynamic`) | **Hardest VRAM**: `(B, 19, 266, 266)` dynamic attention tensors | **Colab T4 (`15 GB`) / Kaggle** (`bs=32/64`) |
| **9** | **DCRNN** | **Yes** | `bidirectional` (`dist`) | **Slowest runtime (`5–10×`)**: 38 sequential recurrent diffusion steps + scheduled sampling | **Colab T4 / Kaggle** |

### 7.3 Why Past `Alighting` Is Included as Input (Viva Summary & Ablation Proof)
- **Strict Non-Leakage Rule**: Only **past observed `Alighting` (`≤ t`)** enters input `X`; prediction target `Y` is **strictly future `Boarding` ONLY**.
- **4 Transit Mechanisms**: (1) **Boomerang / Office Accumulation** (morning arrivals at `Gangnam`/`Yeouido` determine evening departure boardings), (2) **Unscheduled Concerts/Events** (pre-event arrivals at `Sports Complex` warn of post-event boarding surges invisible to calendar features), (3) **2–4h Retail/Tourism Waves** (`Hongik Univ.`/`Myeongdong`), and (4) **Transfer-Hub & Neighbor Spillover**.
- **Scientific Proof**: Phase 4 will run a clean 1-line ablation (`use_alighting=True` vs. `use_alighting=False`) on the champion model to quantify the exact MAE improvement.

### 7.4 Phase 4 Team Autonomy, Colab Setup & Checkpoint Architecture (Locked Decisions)
1. **"Lock the Exam, Free the Model" Rule (No Rigid `trainer.py`)**:
   - **Locked (Phase 3)**: Identical `create_dataloaders(...)` splits (`Train 2011–2022`, `Val 2023`, `Test 2024–2025`), `scaler_stats.json`, `load_graphs(...)`, and `evaluate_predictions(...)` scorecard.
   - **Free (Per-Teammate `.ipynb`)**: Every teammate writes and freely tweaks their own model architecture, optimizer, learning rate, scheduler, `batch_size`, epochs, and custom training tricks (e.g., DCRNN scheduled sampling) inside **their own separate model `.ipynb`** (`1 model = 1 .ipynb` → zero Git merge conflicts).
   - **Strict Evaluation Discipline**: Tune exclusively on **`Val (2023)`**; run **`Test (2024–2025)` ONCE** on the final best checkpoint.
2. **Hardware & Google Colab / Kaggle Strategy**:
   - Teammates without local NVIDIA GPUs train on **Google Colab Free T4 (`15 GB` VRAM)** or **Kaggle (`30 hrs/wk` T4/P100)**. Option 1 Auto-Build regenerates local `.npy` tensors in ~15–20s inside Colab with zero manual uploads and zero API key needed.
   - Pranay's local **RTX 3050 Ti (`4 GB` VRAM)** handles fast debugging, smoke tests, and lightweight models (`MLP`, `GRU`, `STGCN`, `Graph WaveNet`).
3. **Dedicated Read-Only Initial Setup Notebook (`notebooks/00_Team_Setup_and_Colab_Starter.ipynb`)**:
   - Strictly **read-only / untouched reference setup** (nobody trains models inside this file). Covers GPU check, Google Drive mount (`My Drive/FYP_SeoulMetro/`), GitHub clone/pull, safe package install (without overwriting Colab CUDA PyTorch), Phase 3 auto-build & smoke test, and copyable top cells for teammates' separate model notebooks.
4. **Direct-to-`main` Zero-Conflict Workflow & Total Model Count**:
   - **Tracks**: Separate **Track 0 Baselines** (`01_Shared_MLP`, `02_Shared_GRU` — already implemented!) + **5 Independent Simultaneous STGNN Tracks**: **Track 1** (`STGCN` × 4 static graphs), **Track 2** (`A3T-GCN` + `AGCRN`), **Track 3** (`DCRNN` solo), **Track 4** (`Graph WaveNet` split into 2 notebooks sharing 1 `graph_wavenet.py`: Part 1 `07a_GraphWaveNet_H1_H2.ipynb` + Part 2 `07b_GraphWaveNet_H3_H5.ipynb`), **Track 5** (`ASTGCN` Hybrid 4 solo).
   - **Grand Total Across All Phases**: **`18` trained neural `.pt` models** (`14` core + `4` Stage 4 champion ablations, from `8` unique `.py` model classes) + `1` Seasonal Naive rule baseline = **`19` JSON scorecards** in `results/`.
   - **Tracked in GitHub (Direct to `main` via `git pull --rebase origin main`)**: All `.ipynb` model notebooks (pure Cells 1–7, zero duplicate Colab setup block — only `00_Team_Setup_and_Colab_Starter.ipynb` holds Colab setup!) + `src/models/<model>.py` + standardized `results/<run_name>_scorecard.json` files. Each track owns 100% disjoint files (`0%` merge conflicts).
   - **Gitignored (`checkpoints/**/*.pt`)**: Heavy `.pt` weights stay out of GitHub. Teammates train in Colab (auto-saving into their Google Drive `My Drive/FYP_SeoulMetro/checkpoints/`) or locally, and **send their final `<model_key>_best.pt` directly to Pranay (Team Lead)** to place into his master folder.
5. **Clean 2-Level Checkpoint Layout (Auto-Ranking + Colab Resume)**:
   - Combines **multi-run auto-ranking** (e.g., across 5 hyperparameter tweaks where Run #3 is best, Run #3 automatically stays in `best_models/` while Runs #1, #2, #4, #5 are archived in `other_models/<model_key>/`) with a **single overwritten Colab crash-recovery file** (`last_resume.pt`) — avoiding unnecessary 1-file nested subfolders:
     ```text
     checkpoints/
     ├── best_models/                     # Flat! 1 click = all winning champions, clear filenames
     │   ├── shared_gru_best.pt
     │   ├── stgcn_dist_best.pt
     │   └── gwnet_hybrid_dist_adp_best.pt
     └── other_models/                    # 1 folder per model (holds resume + non-winning trials)
         └── stgcn_dist/
             ├── last_resume.pt           # Single overwritten resume checkpoint (Colab disconnect safety)
             ├── run01_val72.40.pt        # Non-winning trials automatically archived
             ├── run02_val70.10.pt
             └── run04_val68.50.pt
     ```
   - **Standard `.pt` Dictionary Payload** (so Pranay can load ANY teammate's `.pt` seamlessly): `{"run_name", "model_name", "model_kwargs", "graph_mode", "graph_norm", "epoch", "val_mae", "scaler_stats", "model_state_dict"}` + clean final `nn.Module` class exported to `src/models/<model_name>.py`.

---

## 8. Remaining Open Decisions (Before Phase 4 Execution)

- [x] **Author Full Name**: **Pranay De** (locked).
- [x] **Final Training Start Year Tie-Breaker**: **`2011–2022`** (`12` train yrs / `2023` val / `2024–2025` test; `15` total years = `5,479` days = `104,101` hourly steps across `266` stations).
- [x] **Forecasting Horizon (Input → Output)**: **Direct 1-Day (`H = 19` future hourly slots)** — outputs `(266 × 19)` in one shot so the prototype supports selecting any hour/range within 1 day ahead (locked; Phase 3 dataset also supports `H = 3` via a single parameter).
- [x] **Static Graph Suite (Phase 0–2)**: All 7 static `266 × 266` `.npy` matrices built, cross-verified (`7/7` single + `7/7` cross invariants PASS), and 3D explorer built.
- [x] **COVID Training Loss Weight**: Default **Tiered `(0.3, 0.6)`** (`0.3` peak lockdown `2020-02..2021-12`, `0.6` early-2022 recovery `2022-01..2022-05`, `1.0` normal) mapped dynamically **in RAM** from frozen `covid_tier.npy` (`0/1/2`) — 1-line overrideable in Phase 4 notebooks with zero disk edits!
- [x] **Weekly-Lag & Target-Holiday Features**: Confirmed `use_weekly_lag=True` (`t − 133`) and `use_target_holiday=True` (`target_is_kr_holiday` for `t..t+18`, **`F = 11`** features total; `target_is_weekend` intentionally omitted as redundant with `dow_sin`/`dow_cos`).
- [x] **Phase 3 Pre-Model Tensor & PyTorch Harness**: Completed, verified (`5/5` gates PASS on CPU & RTX 3050 Ti CUDA, including `idx=0` boundary test; `PHASE3_TENSOR_PLAN.md`), and pushed to `origin/main` (`514437a`).
- [x] **Phase 4 Team Autonomy, Colab & Checkpoint Architecture**: Locked **"Lock the Exam, Free the Model"** (independent `.ipynb` tweaking per teammate, read-only `notebooks/00_Team_Setup_and_Colab_Starter.ipynb`, lead-centric `.pt` handoff, and 2-level `best_models/` + `other_models/<model_key>/` auto-ranking & `last_resume.pt` layout).
- [x] **Phase 4.0 Lead Setup Kit**: Completed & verified (`2026-12-08`) — `.gitignore` (`checkpoints/**/*.pt`), `src/models/checkpoint_manager.py` (5-run auto-ranking + `last_resume.pt` + `save_scorecard`), read-only `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` (Section 1 local tensors first; Section 2 optional Colab/Kaggle setup), `PHASE4_MODELING_PLAN.md`, and `results/00_seasonal_naive_scorecard.json` (`Val 2023 MAE=97.94`, `Test 2024–2025 MAE=108.88`).
- [ ] **Phase 4 Stages 1–5 Model Execution**: Assign team names to Stages 1–3 in `PHASE4_MODELING_PLAN.md` and train Baselines, Static STGNNs, Adaptive/Hybrid STGNNs, and Champion Ablations.

---

## 9. Chronological Research Log

| Date | Milestone / Topic | Key Outcomes |
| :--- | :--- | :--- |
| **2026-12-03** | Scope Lock & Workspace Rules | Established `GEMINI.md` (strictly protecting `SIH-2026` as read-only) and `PROJECT_CONTEXT.md` for cross-chat synchronization. |
| **2026-12-03** | STGNN Background Research | Surveyed graph construction methods (route, distance, functional/OD, adaptive) and core STGNN architectures (STGCN, A3T-GCN, DCRNN, Graph WaveNet, AGCRN) for public transit boarding prediction. |
| **2026-12-03** | Initial Korean Dataset Feasibility Audit | Inspected translated `2021` & `2025` Seoul Metro Lines 1–8 samples. Confirmed high STGNN feasibility (`273` nodes in 2025, `100%` complete, `<1%` zeros, sequential station codes + `32` transfer hubs + `Alighting` auxiliary signal). |
| **2026-12-03** | Full Station Audit & Overpass Visualization | Extracted all `285` union unique stations; uncovered out-of-order station codes (`159 Dongmyo`, `250 Yongdu`, `2828 Namwirye`), Line 2/5/6 loops & branches, and hidden `Isu` transfer alias; rendered official color-coded Seoul Metro Lines 1–8 map on Overpass Turbo. |
| **2026-12-04** | Full 18-Year Korean Archive Translation (`2008–2025`) | Translation Chat completed translating all 18 continuous years (`2008–2025`, `6,575` days, `0` non-ASCII bytes) into `Datasets/Translated Korean Dataset/`, documenting `2022` COVID curfew NaNs and the single blank `Station No` (`2022-08-31 Gwangmyeongsageori = 2750`). |
| **2026-12-04** | Adjacency Matrix, `Alighting` Feature & Hybrid Taxonomy | Renamed research tracker to `RESEARCH_LOG.md`. Documented all 5 matrix types, 5 Hybrid combinations + pros/cons, 3 fusion mechanisms, and the 4 mechanisms by which past `Alighting` boosts `Boarding` forecasts. |
| **2026-12-05** | 18-Year Persistence Audit, COVID Curve & GeoJSON Staging | Audited all 18 CSVs: quantified annual boarding trend (`2008–2019` ~17.6k → `2020–2021` `-28%` → `2022` `-19%` → `2023` `-12%` → `2024–2025` `-8%`); verified `266` 100%-complete stations across `2011–2025`; moved Overpass GeoJSON to `Datasets/GeoJSON/seoul_metro_stations_266.geojson` (`614` Point features). |
| **2026-12-05** | Core Experimental Decisions Locked (D1–D8 & R1–R11) | Formally locked: exclude `2008–2010`, fixed `N = 266` graph, COVID flagged & down-weighted in training, chronological split (`Train 2011/2012–2022`, `Val 2023`, `Test 2024–2025`), full static+hybrid benchmark, and external/internal storage design. Documented all 11 rejected alternatives (`R1–R11`) for final report reference. |
| **2026-12-05** | Author, Start Year & Forecasting Horizon Locked (D9 & R12) | Recorded researcher name (**Pranay De**), locked **`2011–2022`** Train (`12` yrs / `104,101` total 19-slot steps across `2011–2025`), and locked **Direct 1-Day Multi-Step Forecasting (`H = 19` hourly slots)** (`D9`) to power arbitrary within-day prototype queries without recursive `1h` drift or missing-`Alighting` bottlenecks (`R12`). |
| **2026-12-05** | Team Graph Plan & Phase 0 Foundation Completed | Created `GRAPH_IMPLEMENTATION_PLAN.md` (team dashboard tracking Phase 0 → Phase 1 Tracks 1–6 → Phase 2), `requirements_graphs.txt`, `src/graphs/build_station_index.py`, and `src/graphs/validate_matrix.py`. Generated canonical `processed/station_index.json` & `.csv` with **266 / 266 (100%)** verified GPS & Korean/English matches (`0` spatial jumps >4.5 km, max transfer spread `0.520 km`, `Isu` `432↔2738` = `0.189 km`). |
| **2026-12-05** | Interactive 3D Jupyter Graph Explorer Created | Built & verified `src/graphs/visualize_3d_graphs.ipynb` (Plotly + `ipywidgets`) auto-loading all 7 `266 × 266` static matrices (`A_track`..`A_sim_train`) with 3D Line Layers (`1–8` + glowing vertical transfer pillars), Weighted Strength/Degree elevation, Multi-Layer legend toggles, Single-Station Ego-Network inspector, and standalone HTML export (`processed/graphs/plots/seoul_metro_3d_interactive.html`). Added `plotly`/`nbformat`/`ipywidgets`/`ipykernel` to `requirements_graphs.txt`. |
| **2026-12-05** | Street-Walking Matrix (`A_walk.npy`) Clarification *(Srinjinee Mitra)* | Expanded `A_walk.npy` in Section 5 to specify connecting **non-transfer, different-line** stations within `400–500 m` street-walking distance (via `seoul_metro_stations_266.geojson`), capturing ~5-minute above-ground crowding/delay spillover between nearby lines in dense central Seoul. |
| **2026-12-05** | Phase 1 Track 2 Completed (`A_transfer.npy`) *(Srinjinee Mitra)* | Implemented `src/graphs/build_A_transfer.py` and generated `processed/graphs/A_transfer.npy` (`266 × 266` raw `float32`, `39` undirected cross-line edges = `35` across `31` exact-name hubs including `DDP` & `Jongno 3-ga` 3-way triangles + `432↔2738` Isu alias + `249↔2519` Sinjeong–Kkachisan + `423↔320`/`423↔322` Chungmuro L3↔L4 bridge). Passed `validate_matrix.py --type transfer` (`0` same-line edges, `99.89%` sparse, degree `0/0.29/2`, distance `0.000–1.461 km`, median `0.130 km`). |
| **2026-12-05** | Phase 1 Track 1 Completed (`A_track.npy`) *(Thirtharaj)* | Implemented `src/graphs/build_A_track.py` and generated `processed/graphs/A_track.npy` (`266 × 266` raw `float32`, `260` undirected / `520` directed same-line edges across Lines 1–8: `9+50+32+25+50+37+41+16`, handling `159 Dongmyo`, Line 2 loop + Seongsu/Sinjeong branches, `320↔322` bridge across excluded `321`, Line 5 `2549 Gangdong` fork, and Line 6 Eungam loop bridging excluded `2615`). Passed `validate_matrix.py --type track` (`0` cross-line edges, `99.27%` sparse, degree `1/1.95/3`, `8` connected components, distance `0.557–2.533 km`, median `0.948 km`); verified `0` overlap & `1` combined connected component (`299` undirected edges) with `A_transfer.npy`. |
| **2026-12-05** | Phase 1 Track 3 Completed (`A_bin.npy` & `A_type.npy`) *(Rudranil Das)* | Implemented `src/graphs/build_A_bin_and_type.py` and generated raw `float32` `(266 × 266)` matrices `processed/graphs/A_bin.npy` (`{0.0, 1.0}`) and `processed/graphs/A_type.npy` (`{0.0, 0.6, 1.0}`). Verified strict disjointness of `A_track.npy` and `A_transfer.npy` (`0` overlap) and identical combined edge support (`299` undirected / `598` directed edges: `260` same-line + `39` cross-line). Both passed `validate_matrix.py` (`99.15%` sparse, degree `1/2.25/4`, `1` single connected component across all `266` nodes, distance `0.000–2.533 km`, median `0.921 km`), unblocking Phase 1 Tracks 4 (`A_dist.npy`) and 5 (`A_walk.npy`). |
| **2026-12-05** | Phase 1 Track 4 Completed (`A_dist.npy`) *(Shreya Paladhi)* | Implemented `src/graphs/build_A_dist.py` and generated raw `float32` `(266 × 266)` matrix `processed/graphs/A_dist.npy` using Gaussian RBF `exp(-(d / sigma)^2)` over `A_bin.npy` with `sigma = 1.350 km` (chosen over raw edge `std = 0.440 km`, which collapses long Han River/outer spans to `~0`, while `1.350 km` places the kernel inflection point `σ/√2 ≈ 0.955 km` at the `0.948 km` median rail hop). Verified exact support match with `A_bin.npy` (`299` undirected edges, `99.15%` sparse, `1` connected component, weights `0.0295–1.0000`, median `0.6279`, mean `0.6034`, `7` zero-distance transfers at `1.0000`). Passed `validate_matrix.py --type dist`. |
| **2026-12-05** | Phase 1 Track 6 Completed (`A_sim_train.npy`) *(Thirtharaj)* | Implemented `src/graphs/build_A_sim_train.py` strictly on training years `2011–2019` + `2022` (`3,652` days = `69,388` canonical 19-slot hourly steps; zero `2023–2025` val/test leakage; excluded `2020–2021` COVID lockdowns; fixed 2022 curfew NaNs & `2750` blank `Station No`). Computed standardized Pearson correlations (`raw off-diag median = 0.6032`, confirming `R10` over-smoothing risk without pruning), retained row-wise Top-`8` positive twins, and symmetrized via `0.5*(A+A.T)`. Generated `processed/graphs/A_sim_train.npy` (`1,687` undirected edges = `441` mutual + `1,246` one-sided, `95.23%` sparse, degree `8/12.68/31`, `1` connected component, weights `0.1571–0.9943`, `1,581` non-adjacent city twins vs `A_bin.npy`). Verified domain-accurate twins (e.g., `Gangnam↔Sinsa/Jonggak`, `Yeouido↔Gasan Digital/Euljiro 3-ga`, `Hongik Univ.↔Sangsu/Itaewon/Sinchon`, `Gimpo Int'l Airport↔Express Bus Terminal`) and passed `validate_matrix.py --type sim_train`. |
| **2026-12-05** | Phase 1 Track 5 Completed (`A_walk.npy`) *(Srinjinee Mitra)* | Implemented `src/graphs/build_A_walk.py` and generated raw `float32` `(266 × 266)` matrix `processed/graphs/A_walk.npy` (`max_dist = 0.500 km`, `sigma = 0.500 km`). Discovered `7` undirected (`14` directed) non-transfer different-line central-Seoul street-walking links (`0.329–0.493 km`, median `0.478 km`, weights `0.3784–0.6486`, `99.98%` sparse, degree `0/0.05/3`): `155↔2637` (`0.329 km`), `242↔2531` (`0.450 km`), `153↔320` (`0.465 km`), `204↔320` (`0.478 km`), `151↔202` (`0.484 km`), `152↔202` (`0.491 km`), `320↔2536` (`0.493 km`). Verified `0` same-line edges & `0` overlap with `A_bin.npy`; passed `validate_matrix.py --type walk`. |
| **2026-12-07** | Phase 2 Master Graph Verification Completed *(Srinjinee Mitra)* | Implemented `src/graphs/verify_all_graphs.py` and verified all `7` static `266 × 266` `float32` matrices (`A_track`, `A_transfer`, `A_bin`, `A_type`, `A_dist`, `A_walk`, `A_sim_train`). All `7` single-matrix checks and all `7` cross-matrix invariants passed (`0` `track↔transfer` overlap; `A_bin == clip(A_track + A_transfer)`; `A_type` & `A_dist` support `== A_bin`; `0` `walk↔bin` overlap; `1` connected component across `A_bin`, `A_type`, `A_dist`, `A_sim_train`, and `A_bin + A_walk` = `306` undirected edges; `1,581` non-physical twins in `A_sim_train`). Generated `processed/graphs/graph_summary.json` and `processed/graphs/seoul_graph_sanity_check.png`. |
| **2026-12-07** | Phase 2 Code Review & Deep-Dive Phase 3 Architecture Reference *(Pranay De)* | Independently ran `verify_all_graphs.py` (`PASS`), visually inspected `seoul_graph_sanity_check.png` (`0` stray edges), and audited `build_A_sim_train.py` hard leakage guards. Added complete intuitive + technical **Section 6** to `RESEARCH_LOG.md` documenting every Phase 3 detail: 19-slot operating day, exact `2011–2025` arithmetic (`4,383 / 365 / 731` days = `83,277 / 6,935 / 13,889` steps = `104,101` total), flipbook tensor stitching `(104101, 266, 2)`, memory-efficient feature layout (`~225 MB`), all `10` input channels, global train-only z-score scaling & hard leakage guards, 1-hour sliding-window flashcard deck (`83,107` cards → `1,299` batches of `64`/epoch), `H = 19` vs. `H = 3` compatibility, `graph_loader.py`, `metrics.py`, and end-to-end GPU training flow. |
| **2026-12-08** | Phase 3 Tensors & Pre-Model PyTorch Harness Completed *(Pranay De)* | Updated `.gitignore` (GitHub 100 MB safety + untracked `.pyc`), created `requirements_modeling.txt` & `PHASE3_TENSOR_PLAN.md`, fetched & cached `256` official KR national holiday dates (`2011–2025`) via Calendarific v2 REST API (replaced Python-2-only `python-calendarific` wrapper; API key kept strictly in gitignored `.env`), built frozen tensors (`flows.npy` `(104101,266,2)` `211.3 MiB`, `time_feats.npy`, `covid_tier.npy` `0/1/2`, `slot_indices.npy`, `timestamps.npy`, train-only `scaler_stats.json`: Boarding `882.70 ± 1151.52`, Alighting `882.33 ± 1207.28`), fixed `idx=0..18` weekly-lag boundary (`min_past = lookback + 133 = 152` → `83,107` train cards) with edge-card assertions in `verify_phase3.py`, and pushed cleanly to `origin/main` (`514437a`, **5/5 Gates PASS**). First Val `2023` Seasonal Naive benchmark to beat: **Overall `MAE = 97.94`, `RMSE = 327.70`, `WAPE = 11.79%` | Peak Rush `MAE = 152.14`, `WAPE = 11.77%`, `UnderPred = 49.3%`**. |
| **2026-12-08** | Phase 4.0 Lead Setup Kit Completed & Verified *(Pranay De)* | Created `PHASE4_MODELING_PLAN.md` (15 core runs + 4 champion ablations across Stages 1–5) & `PHASE4_TEAM_README.md`, upgraded `.gitignore` to nested `checkpoints/**/*.pt|*.pth|*.ckpt`, built & unit-tested `src/models/checkpoint_manager.py`, built read-only `notebooks/00_Team_Setup_and_Colab_Starter.ipynb`, added `Accuracy_pct` & `R2_pct` to `metrics.py`, exported `results/00_seasonal_naive_scorecard.json`, and implemented Track 0 baselines (`mlp.py`, `gru.py`, `01_Shared_MLP.ipynb`, `02_Shared_GRU.ipynb`). |
| **2026-12-09** | `target_is_kr_holiday` Feature Upgrade (`F = 10 → 11`) *(Pranay De)* | Identified via `2024-05-15` (Buddha's Birthday) diagnostic that `is_kr_holiday` in `x` only covered past hours (`t-19..t-1`). Added known-future calendar channel **`target_is_kr_holiday`** (`t..t+18`) purely in RAM inside `stgnn_dataset.py` (**0 bytes changed on disk `.npy` tensors**, identical SHA-256; intentionally skipped redundant `target_is_weekend` since `dow_sin`/`dow_cos` already determines tomorrow's weekend deterministically). Re-verified **5/5 Gates PASS** in `verify_phase3.py` with explicit `2024-05-15` Buddha's Birthday assertion. |
| **2026-12-10** | Peer Diagnostic Audit: 7-Day Weekly-Lag Alignment & Huber Scale Fix *(Thirtharaj & Pranay De)* | Peer code audit surfaced 5 high-impact insights: (1) Fixed `boarding_last_week` in `stgnn_dataset.py` from `[t-152..t-133]` (8 days before target — giving Last Sunday when predicting Monday!) to exact **7 days before target `[t-133..t-115]`** (strictly `< t`, 0 disk `.npy` changes, `Train=83,126`, verified in `verify_phase3.py` Gate 3 — **5/5 PASS**); (2) Fixed `COVIDWeightedLoss` default `huber_delta` from `1.0` (`1,152` pax = effectively pure MSE!) to **`0.1` (`~115` pax)** and documented `"mae"` option; (3) Documented Track-level STGNN best practices (residual forecasting around aligned 7-day anchor `x[:, :H, :, 2]`, ego/self residual skips to prevent over-smoothing mega-hubs like Gangnam under global Z-score scaling, and per-horizon cross-attention + `target_is_kr_holiday` bypass); (4) Split Track 4 (`Graph WaveNet`) into 2 notebooks sharing 1 `graph_wavenet.py` (`07a_GraphWaveNet_H1_H2.ipynb` & `07b_GraphWaveNet_H3_H5.ipynb`). |
| **2026-12-10** | STGNN Track 2 Implemented (`A3T-GCN` & `AGCRN`) *(Thirtharaj)* | Implemented Track 2A (`src/models/a3tgcn.py`, `notebooks/04_A3TGCN.ipynb`, `model_key="a3tgcn_dist"`, `mode="dist"`, `norm="symmetric"`, 2-layer Spatial GCN + `_TGCNCell` + Global Temporal Soft Attention + temporal attention plot) and Track 2B (`src/models/agcrn.py`, `notebooks/06_AGCRN.ipynb`, `model_key="agcrn_adp"`, `mode="none"`, DAGG `Softmax(ReLU(E E^T))` + NAPL Chebyshev `_AVWGCN` + 2-layer `_AGCRNCell` + learned `A_adp` map/overlap plot). Verified both models (`H=19` & `H=3`, `checkpoint_manager` reload, notebook `ast.parse`, and real `F=11` DataLoader 1-batch train step with `COVIDWeightedLoss`: `A3TGCN` loss `0.3396`, `AGCRN` loss `0.3181`); ready for GPU training. |
| **2026-12-10** | STGNN Track 1 Implemented & Sub-Model 1 (`STGCN A_bin`) Completed *(Rudranil)* | Implemented `src/models/stgcn.py` (`STGCN`: 2 causal GLU-TCN + K-hop symmetric spectral GCN sandwich blocks, `16`-d station embedding, direct `H=19` head, AMP-safe `einsum`, buffer reload compatibility) and sequential per-model `notebooks/03_STGCN.ipynb` (`A_bin`, `A_type`, `A_dist`, `A_sim_train` + 4-model comparison). Trained Sub-Model 1 (`stgcn_bin`, `mode="bin"`, `norm="symmetric"`, `batch_size=64`, `lr=1e-3`, Huber loss) on Colab Tesla T4 (`47` epochs + resumed `48–60`; best epoch `59` saved in `stgcn_bin_best.pt`) and exported `results/03a_stgcn_bin_scorecard.json`: **Val (`2023`)** `MAE = 66.58`, `RMSE = 141.77`, `Acc = 91.98%`, `R2 = 98.24%`, `WAPE = 8.02%`, `Peak Rush MAE = 87.43` (`Acc = 93.24%`) | **Test (`2024–2025`)** `MAE = 73.74`, `RMSE = 167.74`, `Acc = 91.43%`, `R2 = 97.65%`, `WAPE = 8.57%`, `Peak Rush MAE = 97.22` (`Acc = 92.64%`, `+1h=70.03`, `+3h=69.95`, `+6h=71.70`, `+12h=74.87`, `+19h=81.41`) — cutting Test MAE by `32.3%` and Test Peak Rush MAE by `45.4%` vs. `SeasonalNaive_7d` (`108.88` / `178.20`). |
| **2026-12-10** | STGNN Track 1 Sub-Model 2 (`STGCN A_type`) & Zero-Loss Speedups *(Rudranil)* | Completed Sub-Model 2 (`stgcn_type`, `mode="type"`, `norm="symmetric"`, `batch_size=64`, `lr=1e-3`) on Kaggle Tesla T4 (best epoch `23`, early stopped at `33`; `stgcn_type_best.pt` & `03b_stgcn_type_scorecard.json`): **Val (`2023`)** `MAE = 67.99`, `RMSE = 144.18`, `Acc = 91.81%`, `R2 = 98.18%`, `WAPE = 8.19%`, `Peak Rush MAE = 88.68` (`Acc = 93.14%`) | **Test (`2024–2025`)** `MAE = 75.22`, `RMSE = 169.61`, `Acc = 91.26%`, `R2 = 97.60%`, `WAPE = 8.74%`, `Peak Rush MAE = 98.89` (`Acc = 92.51%`, `+1h=72.01`, `+3h=71.78`, `+6h=72.58`, `+12h=76.44`, `+19h=82.67`). To eliminate the `~212–232s/epoch` bottleneck before `A_dist` & `A_sim_train` with **0% accuracy loss** and **100% backward compatibility** with `stgcn_bin_best.pt` & `stgcn_type_best.pt`, upgraded `stgcn.py` (`torch.einsum` → contiguous `torch.matmul` keeping identical `state_dict` shapes) and `03_STGCN.ipynb` (`cudnn.benchmark=True`, `set_float32_matmul_precision("high")`, GPU-resident `_GPUDatasetCache` + `_FastSplitLoader` ~`211.3 MiB` parity-verified `atol=1e-6`, GPU-side `evaluate_fast_val` parity-verified against `evaluate_predictions`, and `resume=True` fallback guard). |
