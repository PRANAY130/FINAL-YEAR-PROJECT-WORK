# Final Year Project — Research Log & Decision Tracker
## Passenger Onboarding Prediction for Fleet Minimization Using STGNN

> **Author / Researcher**: **Pranay De** *(Git handle: `Alhaitham`)*
> **Workspace**: `d:\MY PROJECTS\FINAL YEAR PROJECT WORK`
> **Last Updated**: `2026-12-05`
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
- **Overall**: **MAE**, **RMSE**, **WAPE / sMAPE** (avoid raw MAPE due to occasional zeros).
- **Peak-Hour Metrics**: Dedicated **Rush-Hour MAE & WAPE** (`07:00–09:00` and `17:00–20:00`) + under-prediction rate, since missing rush-hour surges directly causes insufficient fleet dispatch.

---

## 6. Remaining Open Decisions (Small Items Before Coding)

- [x] **Author Full Name**: **Pranay De** (locked).
- [x] **Final Training Start Year Tie-Breaker**: **`2011–2022`** (`12` train yrs / `2023` val / `2024–2025` test; `15` total years = `5,479` days = `104,101` hourly steps across `266` stations).
- [x] **Forecasting Horizon (Input → Output)**: **Direct 1-Day (`H = 19` future hourly slots)** — outputs `(266 × 19)` in one shot so the prototype supports selecting any hour/range within 1 day ahead (locked).
- [ ] **COVID Loss Weight & `A_sim_train` Policy**: To be finalized later (defaults: COVID weight `0.3–0.5`, `A_sim_train` excluding peak lockdown `2020–2021`).
- [ ] **Static Graph Defaults & Training Hardware**: To be finalized later (`A_type` transfer=`0.6`, `A_walk`=`500 m`, `A_sim_train` `top-k=8`; GPU environment).

---

## 7. Chronological Research Log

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
| **2026-12-05** | Phase 1 Track 3 Completed (`A_bin.npy` & `A_type.npy`) *(Pranay De)* | Implemented `src/graphs/build_A_bin_and_type.py` and generated raw `float32` `(266 × 266)` matrices `processed/graphs/A_bin.npy` (`{0.0, 1.0}`) and `processed/graphs/A_type.npy` (`{0.0, 0.6, 1.0}`). Verified strict disjointness of `A_track.npy` and `A_transfer.npy` (`0` overlap) and identical combined edge support (`299` undirected / `598` directed edges: `260` same-line + `39` cross-line). Both passed `validate_matrix.py` (`99.15%` sparse, degree `1/2.25/4`, `1` single connected component across all `266` nodes, distance `0.000–2.533 km`, median `0.921 km`), unblocking Phase 1 Tracks 4 (`A_dist.npy`) and 5 (`A_walk.npy`). |
| **2026-12-05** | Phase 1 Track 4 Completed (`A_dist.npy`) | Implemented `src/graphs/build_A_dist.py` and generated raw `float32` `(266 × 266)` matrix `processed/graphs/A_dist.npy` using Gaussian RBF `exp(-(d / sigma)^2)` over `A_bin.npy` with `sigma = 1.350 km` (chosen over raw edge `std = 0.440 km`, which collapses long Han River/outer spans to `~0`, while `1.350 km` places the kernel inflection point `σ/√2 ≈ 0.955 km` at the `0.948 km` median rail hop). Verified exact support match with `A_bin.npy` (`299` undirected edges, `99.15%` sparse, `1` connected component, weights `0.0295–1.0000`, median `0.6279`, mean `0.6034`, `7` zero-distance transfers at `1.0000`). Passed `validate_matrix.py --type dist`. |
| **2026-12-05** | Phase 1 Track 6 Completed (`A_sim_train.npy`) *(Thirtharaj)* | Implemented `src/graphs/build_A_sim_train.py` strictly on training years `2011–2019` + `2022` (`3,652` days = `69,388` canonical 19-slot hourly steps; zero `2023–2025` val/test leakage; excluded `2020–2021` COVID lockdowns; fixed 2022 curfew NaNs & `2750` blank `Station No`). Computed standardized Pearson correlations (`raw off-diag median = 0.6032`, confirming `R10` over-smoothing risk without pruning), retained row-wise Top-`8` positive twins, and symmetrized via `0.5*(A+A.T)`. Generated `processed/graphs/A_sim_train.npy` (`1,687` undirected edges = `441` mutual + `1,246` one-sided, `95.23%` sparse, degree `8/12.68/31`, `1` connected component, weights `0.1571–0.9943`, `1,581` non-adjacent city twins vs `A_bin.npy`). Verified domain-accurate twins (e.g., `Gangnam↔Sinsa/Jonggak`, `Yeouido↔Gasan Digital/Euljiro 3-ga`, `Hongik Univ.↔Sangsu/Itaewon/Sinchon`, `Gimpo Int'l Airport↔Express Bus Terminal`) and passed `validate_matrix.py --type sim_train`. |
| **2026-12-05** | Phase 1 Track 5 Completed (`A_walk.npy`) *(Srinjinee Mitra)* | Implemented `src/graphs/build_A_walk.py` and generated raw `float32` `(266 × 266)` matrix `processed/graphs/A_walk.npy` (`max_dist = 0.500 km`, `sigma = 0.500 km`). Discovered `7` undirected (`14` directed) non-transfer different-line central-Seoul street-walking links (`0.329–0.493 km`, median `0.478 km`, weights `0.3784–0.6486`, `99.98%` sparse, degree `0/0.05/3`): `155↔2637` (`0.329 km`), `242↔2531` (`0.450 km`), `153↔320` (`0.465 km`), `204↔320` (`0.478 km`), `151↔202` (`0.484 km`), `152↔202` (`0.491 km`), `320↔2536` (`0.493 km`). Verified `0` same-line edges & `0` overlap with `A_bin.npy`; passed `validate_matrix.py --type walk`. |
| **2026-12-07** | Phase 2 Master Graph Verification Completed *(Srinjinee Mitra)* | Implemented `src/graphs/verify_all_graphs.py` and verified all `7` static `266 × 266` `float32` matrices (`A_track`, `A_transfer`, `A_bin`, `A_type`, `A_dist`, `A_walk`, `A_sim_train`). All `7` single-matrix checks and all `7` cross-matrix invariants passed (`0` `track↔transfer` overlap; `A_bin == clip(A_track + A_transfer)`; `A_type` & `A_dist` support `== A_bin`; `0` `walk↔bin` overlap; `1` connected component across `A_bin`, `A_type`, `A_dist`, `A_sim_train`, and `A_bin + A_walk` = `306` undirected edges; `1,581` non-physical twins in `A_sim_train`). Generated `processed/graphs/graph_summary.json` and `processed/graphs/seoul_graph_sanity_check.png`. |
