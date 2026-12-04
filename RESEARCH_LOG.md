# Final Year Project — Passenger Onboarding Prediction using STGNN

> **Domain**: Public Transit Fleet Minimization
> **Project Scope**: **Passenger Onboarding (Boarding Demand) Prediction** using real South Korean transit data (**Seoul Metro Lines 1–8**) and **Spatio-Temporal Graph Neural Networks (STGNNs)**.
> **Boundary Note**: Separate from the earlier `SIH-2026` project (which used a synthetic dataset and included cross-route optimization). `SIH-2026` is completely frozen and untouched.

---

## 1. Research Objective

Accurate station- and line-level passenger onboarding forecasts are the core input for **fleet minimization** (allocating just enough trains/vehicles per line and hour to serve peak demand without overcrowding or wasted capacity).

Because subway passenger demand exhibits both **strong spatial coupling** (adjacent stations along lines, multi-line transfer hubs, and city-wide origin–destination commuter corridors) and **multi-scale temporal periodicity** (recent surges, daily rush hours, weekly patterns, and national holidays), this research investigates **Spatio-Temporal Graph Neural Networks (STGNNs)** on real Seoul Metro ridership records.

---

## 2. Dataset Research & Feasibility Findings

### Source Overview
- **Source**: Seoul Metro daily station-level hourly boarding & alighting records (Lines 1–8).
- **Full Archive Availability**: ~14+ years of historical data available starting from **2008** (currently `2021` and `2025` have been downloaded and translated as sample files for feasibility validation).
- **Verified Translated Sample Files**:
  - `Datasets/Translated Korean Dataset/Seoul_Metro_2021_Daily_Station_Hourly_Boarding_Alighting_Lines_1_8.csv` (`204,374` rows × `26` cols)
  - `Datasets/Translated Korean Dataset/Seoul_Metro_Station_Daily_Hourly_Boarding_Alighting_20251231.csv` (`199,290` rows × `26` cols)

### Feasibility Audit Summary (Verdict: **Highly Feasible for STGNN**)

| Property | 2021 Sample | 2025 Sample | STGNN Implication |
| :--- | :--- | :--- | :--- |
| **Date Range** | `2021-01-01` – `2021-12-31` (365 days) | `2025-01-01` – `2025-12-31` (365 days) | Full annual seasonal cycles |
| **Spatial Nodes (`Station No`)** | `284` station-line nodes (`249` names) | `273` station-line nodes (`242` names) | Ideal STGNN benchmark scale (comparable to METR-LA 207 / PeMS-BAY 325) |
| **Transfer Hubs** | Multi-line stations across Lines 1–8 | `32` shared stations across 2–3 lines | Connects Lines 1–8 into a single network graph |
| **Temporal Granularity** | `19` hourly operating slots/day (`6,935` steps) | `20` hourly operating slots/day (`7,300` steps) | Dense operating-day time series (`Before 06:00` → `After 24:00`) |
| **Completeness** | `277/284` stations have all 365 days | **`273/273` stations have 365/365 days (100%)** | Zero missing days/nulls in 2025 |
| **Zero Rate (Boarding)** | `0.22%` | `0.85%` | Clean, non-sparse regression target (no severe zero-inflation) |
| **Avg Daily Boarding / Node** | `12,638` | `16,263` (**+28.7% post-COVID shift**) | Strong regime shift between COVID (2021) and post-COVID (2025) |
| **Auxiliary Flow Data** | Includes `Alighting` counts | Includes `Alighting` counts | Valuable auxiliary input channel for predicting `Boarding` |
| **Coordinates (`lat`/`lon`)** | Not included in CSV | Not included in CSV | Not a blocker — rail topology + transfers + adaptive graphs work directly |

### Critical Data Findings & Pitfalls Identified
1. **Multi-Year Archive Selection (2008–2025)**:
   - Blindly pooling all 14+ years is risky due to **physical graph drift** (newly opened stations/extensions, operator transfers such as Line 7 `2753–2761`, competing lines like Line 9 / GTX-A), **COVID-19 regime shift (2020–2022)**, and **schema drift** (e.g., `19` vs `20` hourly columns, `Date` vs `Transport Date`, `Line` int vs string).
   - **Recommended window**: **3–4 consecutive recent post-COVID years** (e.g., `2022–2025` or `2023–2025`, giving ~22k–29k continuous hourly steps with stable stations and stationary demand). Earlier pre-COVID years (e.g., `2017–2019`) can optionally serve as a separate regime-shift study rather than being mixed into training.
2. **Always Key Nodes by `Station No`, Not `Station Name`**:
   - Stations are renamed mid-year (e.g., in 2025: `409` `Danggogae` → `Buramsan`; `428`/`2629` `Samgakji` → `Samgakji (War Memorial of Korea)`). Keying by `Station No` preserves exact 100% continuity.
3. **Real Seoul Metro Topology Quirks (Verified Against Station Codes)**:
   - Physical adjacency must NOT naively wire `station_no ± 1` everywhere — verified exact exceptions:
     - **Line 1**: `159 Dongmyo` sits physically **between `155 Dongdaemun` and `156 Sinseol-dong`** (not after `158 Cheongnyangni`).
     - **Line 2**: Circular loop (`201 City Hall` ↔ `243 Chungjeongno`) + **Seongsu Branch** (`211 Seongsu` ↔ `244` ↔ `245` ↔ `250 Yongdu` ↔ `246 Sinseol-dong`) + **Sinjeong Branch** (`234 Sindorim` ↔ `247` ↔ `248` ↔ `249 Sinjeongnegeori` ↔ Line 5 `2519 Kkachisan`).
     - **Line 3**: Numbering gap at `321 Chungmuro` (2021 only; connects via Line 4 `423 Chungmuro`).
     - **Line 5**: Forks at `2549 Gangdong` into **Hanam branch** (`2550–2554` → `2562–2566`) and **Macheon branch** (`2555–2561`).
     - **Line 6**: Eungam loop (`2611–2616`, with gap `2615 Yeonsinnae` in 2025) joining main trunk at `2611 Eungam` → `2617 Saejeol`..`2648 Bonghwasan`.
     - **Line 8**: `2828 Namwirye` sits physically **between `2821 Bokjeong` and `2822 Sanseong`** (not after `2827 Moran`).
   - **Hidden Transfer Match**: `432 Chongshin Univ. (Isu)` (Line 4) and `2738 Isu` (Line 7) are the **same physical transfer hub** despite different names (bringing 2025 inter-line transfers to `31` exact-name + `1` Isu alias + `1` Kkachisan branch junction = `33` transfer links).
4. **Overnight Operating Gap**:
   - Data covers 20 operating-hour slots (`Before 06:00` through `After 24:00`), not 24 uniform hours; models should explicitly encode the slot index (`0..19`) so the overnight shutdown boundary is clear.

---

## 3. STGNN Literature & Architecture Research

### Turning Tabular Transit Data into Graph Inputs
- **Feature Tensor `X` of shape `(T, N, F)`**: `T` time slots, `N` graph nodes, `F` node features (historical boarding, historical alighting, cyclical time-of-day, day-of-week, weekend/Korean holiday flags).
- **Adjacency Matrix `A` of shape `(N, N)`** — four construction paradigms:
  1. **Route / Rail Connectivity**: Edges between physically consecutive stations on each line.
  2. **Geographic Distance (if coordinates added)**: Haversine distance with thresholded Gaussian kernel:
     $$A_{ij} = \exp\left(-\frac{\text{dist}(i, j)^2}{\sigma^2}\right) \quad \text{if } \text{dist}(i, j) \le \tau$$
  3. **Functional / Correlation / OD Graph**: Edges weighted by historical OD transfers or training-set demand correlation between stations with matching commuter profiles.
  4. **Self-Adaptive / Learned Graph**: Learned end-to-end via trainable node embeddings `E1`, `E2`:
     $$A_{\text{adp}} = \text{Softmax}\big(\text{ReLU}(E_1 E_2^T)\big)$$

### Candidate STGNN Architectures

| Architecture | Spatial Mechanism | Temporal Mechanism | Adjacency Requirement | Why Relevant Here |
| :--- | :--- | :--- | :--- | :--- |
| **STGCN** | Spectral GCN (ChebConv) | Gated 1D Causal Conv (TCN) | Static pre-defined `A` | Fast, clean static-graph baseline on Seoul Metro topology. |
| **A3T-GCN** | GCN | GRU + Temporal Attention | Static pre-defined `A` | Strong on periodic rush-hour peaks; easy baseline in PyG-Temporal. |
| **DCRNN** | Bidirectional Diffusion Conv | Seq2Seq GRU | Directed `A` | Models directional passenger wave propagation along rail corridors. |
| **Graph WaveNet** | Diffusion Graph Conv | Dilated Causal 1D Conv | **Hybrid (Physical + Self-Adaptive)** | Strong candidate: combines real subway map with learned long-range commuter links. |
| **AGCRN** | Node-Adaptive GCN | GRU | **Fully Adaptive** | Captures unique station-specific behaviors even without manual graph engineering. |

---

## 4. Proposed Modeling Approach (Conceptual Strategy)

1. **Node Granularity**: Keep **`(Station No, Line)`** as individual nodes (`273` nodes in 2025; `~260` persistent nodes on a 14-year span) rather than merging transfer stations. Fleet dispatch is line-specific, so predicting boarding per line at interchange hubs directly supports fleet minimization.
2. **Adjacency Matrix Design, Weighting & Hybrid Graph Approaches**:
   - **Universal Matrix Properties**: Square `N × N` matrix indexed strictly by sorted `Station No` matching tensor `X` axis `1`; **~99.1% sparse** for physical track+transfer graphs (`~600–650` non-zero directed edges on `273` nodes; degree `1` termini, `2` regular stops, `4–8` transfer hubs); **1 single connected component** sanity check.
   - **Mandatory Prep Steps (Before Feeding ANY Static Matrix Into an STGNN)**:
     1. *Add Self-Loops (`Ã = A + I`)*: Diagonal set to `1` so every station combines its own past boarding with neighbors' counts.
     2. *Normalize Weights (`[0, 1]`)*: Prevents degree-6–8 hubs from exploding relative to degree-1 endpoints — either **Row Normalization** (`P = D^-1 A`, each row sums to `1.0`, used in DCRNN / Graph WaveNet) or **Symmetric Normalization** (`D̃^-1/2 Ã D̃^-1/2`, used in STGCN / A3T-GCN).
   - **Individual Adjacency Matrix Types**:
     1. **Type 1 — Binary Physical (`A_bin`)**: `{0, 1}` on real Seoul Metro rail tracks + transfer hubs (zero external data; clean baseline, ignores distance & transfer friction).
     2. **Type 2 — Connection-Type Weighted (`A_type`, Approach 1)**: Same-line consecutive stops = `1.0`, cross-line transfer hubs = `0.6–0.7`, optional lower branch weight = `0.8`, else `0` (zero external data; tunable transfer friction).
     3. **Type 3 — Geographic Distance-Weighted (`A_dist`, Approach 2)**: Uses `(lat, lon)` from Overpass GeoJSON via Haversine Gaussian decay (`σ ≈ 1.2–1.5 km`) — closer downtown stops get `~0.75–0.95`, farther suburban hops get `~0.1–0.4`; optional Variant 3B adds short street-walking links (`~400–600 m`) between nearby lines.
     4. **Type 4 — Demand-Similarity / "Behavioral Twin" (`A_sim`, Approach 3)**: Pairwise hourly boarding similarity computed **strictly on training years only** and sparsified to **top `k = 5–10` twins per station** (~97% sparse; prevents dense over-smoothing from shared 8 AM / midnight cycles). Provides:
        - *City-wide early warning* for rain, snow, holidays, or early departures across distant hubs (`Yeouido` / `Gwanghwamun` → `Gangnam`), compensating for missing weather feeds.
        - *Land-use-matched neighbors* for unusual stations (`Gimpo Int'l Airport`, `Hongik Univ.` → `Konkuk Univ.`/`Sinchon`/`Myeong-dong`).
        - *Single-station noise smoothing* via city-wide consensus.
     5. **Type 5 — Learned / Adaptive (`A_adp`, Approach 4)**: End-to-end trainable via node embeddings `E1, E2` (`Softmax(ReLU(E1 E2^T))`, row-normalized & **asymmetric/directional**); discovers hidden origin→destination links automatically (**Graph WaveNet** / **AGCRN**).
   - **Hybrid / Multi-Graph Approaches (What to Combine + Pros & Cons)**:
     1. **Hybrid 1 — Physical + Demand-Similarity (`A_phys + A_sim`)**: Combines real tracks/distances with top-`k` behavioral twins. *Pros*: 100% interpretable, zero extra learnable graph parameters, low overfitting risk. *Cons*: Static & undirected (cannot capture one-way rush-hour asymmetry), requires tuning `k`/cutoff.
     2. **Hybrid 2 — Physical + Learned Adaptive (`A_phys + A_adp`, Graph WaveNet style)**: Combines real subway tracks (often forward `P_fwd` + backward `P_bwd`) with learned directional `A_adp`. *Pros*: Usually highest forecasting accuracy, captures asymmetric origin→destination flows, minimal manual graph tuning. *Cons*: Learned `A_adp` is less directly interpretable (black-box edges), adds trainable embedding parameters.
     3. **Hybrid 3 — Triple-View (`A_phys + A_sim + A_adp`)**: Physical map + explicit behavioral twins + learned adaptive residual. *Pros*: Maximum expressiveness and strong capstone showcase. *Cons*: Highest graph-layer compute (`~3×` graph convs), potential redundancy between `A_sim` and `A_adp` (diminishing returns).
     4. **Hybrid 4 — Static Physical + Dynamic Time-Varying (`A_phys + A_dyn(t)`, Spatial Attention / ASTGCN style)**: Fixed subway map + edge weights recomputed **every hour** based on live crowd state (morning commute vs. evening outflow vs. weekend nightlife). *Pros*: Most realistic modeling of shifting hourly corridors + interpretable hour-by-hour attention maps. *Cons*: Heaviest GPU memory & training time (`N × N` attention per time step across multi-year batches), harder hyperparameter tuning.
     5. **Hybrid 5 — Multi-Physical (`A_track + A_transfer + A_walk`)**: Keeps same-line rail, underground transfers, and street-walking radius as 3 separate physical graphs so the model learns relative weights automatically. *Pros*: Clean, physically faithful, avoids hand-guessing transfer weights. *Cons*: Still purely local (misses distant city-wide links unless combined with `A_sim` or `A_adp`).
   - **How Hybrid Matrices Are Fused Inside an STGNN (3 Mechanisms)**:
     - *Early Static Blending* (`α·A1 + (1-α)·A2`): One blended matrix before training — works with any basic single-graph STGNN, fastest, but fixed ratio everywhere.
     - *Parallel Multi-Graph Convolution* (`W1·(A1·X) + W2·(A2·X)`): Separate graph conv per matrix combined with learnable weights per layer (standard in Graph WaveNet / Multi-Graph STGCN — best balance of accuracy & simplicity).
     - *Gated / Attention Fusion*: Dynamic per-node, per-hour gate deciding how much to trust physical vs. similarity/adaptive graphs — most expressive, most complex to tune.
   - **Recommended Thesis Ablation Ladder**: No Graph (GRU/MLP) → `A_bin`/`A_type` → `A_dist` (Overpass) → **Hybrid 1 (`A_dist + A_sim`)** vs. **Hybrid 2 (`A_dist + A_adp`)**.
3. **Feature & Temporal Design**:
   - **Why Feed Past `Alighting` (Leaving) to Predict Future `Boarding`**:
     - *Boomerang / Accumulation Effect*: People who alight at office hubs (`Gangnam`, `Yeouido`) at 8–10 AM or event venues (`Sports Complex`, `World Cup Stadium`) at 5–6 PM are the exact crowd who will board there hours later — even on unusual days (holidays, rain, concerts) when `Boarding` alone gives zero advance warning.
     - *Short-Term Return Loops*: At shopping/dining/airport hubs (`Hongik Univ.`, `Myeong-dong`, `Gimpo Int'l Airport`), an alighting wave predicts a boarding wave `2–4` hours later.
     - *Station Role & Multi-Year Evolution*: The Boarding-vs-Alighting balance distinguishes residential, office, and mixed transfer hubs — and tracks neighborhood land-use shifts across a 10-year training span.
     - *Cross-Line Spillover (STGNN Synergy)*: Alighting surges at interchange/intercity hubs (`Seoul Station`, `Express Bus Terminal`, `Jamsil`) propagate across transfer edges to forecast boarding on connected lines.
     - *Strict No-Leakage Rule*: Only **historical `Alighting` up to time `t`** (never future `t+1` alighting) is fed as a second input channel `[Boarding, Alighting]` → output `[Predicted Boarding]`.
   - Model **three temporal rhythms**: recent hours (immediate dynamics), daily lag (rush-hour shape), and weekly lag (weekday vs. weekend structure).
   - Enrich with **calendar & South Korean holiday indicators** (especially Seollal & Chuseok).
4. **Experimental Progression (Thesis Narrative)**:
   - **Stage 1 — Non-Graph Temporal Baselines**: Historical weekly average, MLP / GRU / LSTM (stations modeled independently).
   - **Stage 2 — Physical-Graph STGNN**: STGCN / DCRNN using Seoul Metro rail + transfer graph → validates that spatial graph structure improves prediction.
   - **Stage 3 — Hybrid Physical + Adaptive STGNN**: Graph WaveNet / AGCRN → validates gains from combining real subway topology with learned commuter correlations.
5. **Validation & Fleet-Aligned Metrics**:
   - Strict **chronological train / validation / test splits** (no temporal leakage; scalers and correlation matrices fit on training split only).
   - **Proposed Multi-Year Split (Under Discussion)**: **10 years Train / 4 years Validation + Test** (e.g., `10 / 2 / 2` = `71.4% / 14.3% / 14.3%`, ~70k training hourly snapshots across ~260+ nodes). To make a 14-year STGNN split succeed, four specific safeguards are needed:
     - **Fixed Graph Consistency**: Use the **core persistent station intersection** (stations operating across all 14 years) to avoid cold-start node-embedding failures on newly opened stations (e.g., Hanam extension, Amsa History Park) and dropped Line 7 stations.
     - **COVID-19 Regime Handling**: Account for the `2020–2022` pandemic dip/recovery (via a regime flag, recent-lag anchoring / rolling normalization, and/or an ablation comparing *with* vs. *without* pandemic years in training).
     - **Canonical Hourly Schema**: Unify historical column & bin differences across 14 years into one standard grid (e.g., 19 hourly slots, aggregating `23:00-24:00 + After 24:00` → `After 23:00`).
     - **Compute-Friendly Architecture**: Prefer parallel temporal architectures (**STGCN**, **Graph WaveNet**) alongside recurrent baselines since ~70k time steps is ~10× heavier than single-year training.
   - Evaluate overall **MAE, RMSE, WAPE/sMAPE** *plus* **Peak-Hour MAE/WAPE** (`07:00–09:00` and `17:00–20:00`), since under-predicting rush-hour surges has the highest fleet impact.

---

## 5. Open Research Decisions

- [ ] **Exact 14-Year Calendar Window**: Confirm the exact 14 years being downloaded (e.g., `2012–2025` → `2012–2021` train / `2022–2023` val / `2024–2025` test, vs. `2008–2021`) and how `2020–2021` COVID years will be handled.
- [ ] **Adjacency Weighting Selection**: Finalize exact graph variants to benchmark (e.g., Approach 1 connection-type vs. Approach 2 Overpass distance-weighted vs. Multi-Graph combining Physical + Approach 3 Demand-Similarity / Approach 4 Learned Adaptive).
- [ ] **Forecasting Horizon**: Decide between short-term dynamic dispatch forecasting (e.g., next **1–3 hours**) vs. day-ahead fleet scheduling (**full next-day hourly profile**), or evaluate both.
- [ ] **Optional External Data**: Save Overpass Turbo `GeoJSON` export for exact station coordinates (Approach 2); decide whether to add Seoul historical weather data.
- [ ] **Model Lineup**: Finalize exact baseline + STGNN models to benchmark.

---

## 6. Research Log

| Date | Milestone / Topic | Key Outcomes |
| :--- | :--- | :--- |
| **2026-12-03** | Scope Lock & Workspace Rules | Established `GEMINI.md` (strictly protecting `SIH-2026` as read-only) and `PROJECT_CONTEXT.md` for cross-chat synchronization. |
| **2026-12-03** | STGNN Background Research | Surveyed graph construction methods (route, distance, functional/OD, adaptive) and core STGNN architectures (STGCN, A3T-GCN, DCRNN, Graph WaveNet, AGCRN) for public transit boarding prediction. |
| **2026-12-03** | Korean Dataset Feasibility Audit | Inspected translated 2021 & 2025 Seoul Metro Lines 1–8 hourly datasets. Confirmed high STGNN feasibility (`273` nodes, `100%` completeness in 2025, `<1%` zeros, sequential station codes + `32` transfer hubs + `Alighting` auxiliary signal). Flagged COVID shift, mid-year station renames, and Seoul Metro loop/branch topology quirks. |
| **2026-12-03** | Approach & Archive Strategy | Noted full 14+ year archive (from 2008) exists; outlined multi-view graph strategy (`(Station, Line)` nodes, rail + transfer + adaptive views), `Alighting` input channel, 3-timescale temporal strategy, and multi-year selection trade-offs. |
| **2026-12-03** | 10-Year Train / 4-Year Val+Test Split Discussion | Proposed `10 / 4` chronological split (~71/14/14 if `10 / 2 / 2`). Logged key STGNN requirements for a 14-year span: persistent-station graph intersection, COVID-19 drift mitigation/ablation, canonical 19-slot schema unification, and compute scaling (~70k steps). |
| **2026-12-03** | Full Station Audit & Overpass Map Visualization | Extracted all `285` union (`273` in 2025, `284` in 2021) unique station-line entries across Lines 1–8; uncovered critical out-of-order `Station No` positions (`159 Dongmyo`, `250 Yongdu`, `2828 Namwirye`, Line 2/5 branches) and hidden `Isu` transfer alias; rendered all 8 official color-coded Seoul Metro lines via Overpass Turbo (`11` relations, `178` track ways, `295` stops) and verified PNG & GeoJSON export workflow. |
| **2026-12-04** | Adjacency Matrix & Weighted Graph Strategy | Renamed research tracker to `RESEARCH_LOG.md`. Documented adjacency matrix properties (`N × N`, ~99% sparse, self-loops, normalization, single component), compared all 4 weighting approaches (Connection-Type, Distance-Based via Overpass GeoJSON, Demand-Similarity Behavioral Twins, Learned Adaptive), and analyzed how Approach 3 complements the physical track graph for city-wide shock detection and land-use matching. |
| **2026-12-04** | Role of `Alighting` (Leaving) as Input Feature | Documented how past `Alighting` counts boost `Boarding` prediction (boomerang/accumulation effect for workdays & events, 2–4h retail return waves, station land-use identity over 10 years, transfer-hub spillover) with strict no-leakage framing (past alighting only as input channel). |
| **2026-12-04** | Full 18-Year Korean Archive Translation (`2008–2025`) | Audited all 20 files in `Datasets/Korean DataSet/`; skipped already-translated `2021` and 3 redundant partial `2023/2024` overlap CSVs (`20230630`, `20231031`, `23.11_24.01`); translated remaining 16 annual files (`2008–2020`, `2022–2024`, converting `2017–2019` `.xlsx` to CSV) into `Datasets/Translated Korean Dataset/`. Verified `0` non-ASCII bytes across all 18 continuous years (`2008–2025`, `6,575` days), normalized 2008–2016 thousands commas/whitespace/trailing `(code)` suffixes, and documented schema evolution + 2022 `After 24:00` COVID-suspension nulls and 1 blank `Station No` (`2022-08-31 Gwangmyeongsageori` = `2750`). |
| **2026-12-04** | Detailed Adjacency Matrix & Hybrid Graph Taxonomy | Documented full specs for all 5 matrix types (`A_bin`, `A_type`, `A_dist`, `A_sim`, `A_adp`), mandatory prep steps (self-loops + normalization), all 5 Hybrid combinations (`A_phys+A_sim`, `A_phys+A_adp`, Triple-View, Static+Dynamic `A_dyn(t)`, Multi-Physical) with pros/cons, and 3 fusion mechanisms (Early Blending, Parallel Multi-Graph Conv, Gated Fusion). |
