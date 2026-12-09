# Comprehensive Technical Documentation: Graphs, STGNN Architectures & Input Features

> **Project**: Passenger Onboarding (Boarding Demand) Prediction for Fleet Minimization Using Spatio-Temporal Graph Neural Networks (STGNNs)  
> **Dataset**: Real South Korean Public Transit Archive — Seoul Metro Lines 1–8 (`2011–2025`, 15 Years)  
> **Author / Lead**: Pranay De *(with Static Graph Tracks contributed by Thirtharaj, Srinjinee Mitra, Rudranil Das & Shreya Paladhi)*  
> **Workspace Root**: `d:\MY PROJECTS\FINAL YEAR PROJECT WORK`  
> **Document Version**: `1.0` (`2026-12-09`) — Aligned with Verified Phase 0–3 & Phase 4.0 Codebase  

---

## Table of Contents

1. [Executive Overview & End-to-End Pipeline](#1-executive-overview--end-to-end-pipeline)
2. [Part I: The 7 Static Graphs (+ Internal & Hybrid Graph Formulations)](#2-part-i-the-7-static-graphs--internal--hybrid-graph-formulations)
   - [2.1 Node Universe (`N = 266`) & On-Disk Storage Contract](#21-node-universe-n--266--on-disk-storage-contract)
   - [2.2 Master Comparative Summary of All 7 Static Matrices](#22-master-comparative-summary-of-all-7-static-matrices)
   - [2.3 Graph 1: `A_track.npy` — Same-Line Rail Track Graph](#23-graph-1-a_tracknpy--same-line-rail-track-graph)
   - [2.4 Graph 2: `A_transfer.npy` — Cross-Line Transfer Hub Graph](#24-graph-2-a_transfernpy--cross-line-transfer-hub-graph)
   - [2.5 Graph 3: `A_bin.npy` — Unweighted Combined Physical Graph](#25-graph-3-a_binnpy--unweighted-combined-physical-graph)
   - [2.6 Graph 4: `A_type.npy` — Connection-Type Weighted Physical Graph](#26-graph-4-a_typenpy--connection-type-weighted-physical-graph)
   - [2.7 Graph 5: `A_dist.npy` — Haversine Gaussian Distance-Weighted Graph](#27-graph-5-a_distnpy--haversine-gaussian-distance-weighted-graph)
   - [2.8 Graph 6: `A_walk.npy` — Above-Ground Street-Walking Spillover Graph](#28-graph-6-a_walknpy--above-ground-street-walking-spillover-graph)
   - [2.9 Graph 7: `A_sim_train.npy` — Behavioral-Twin Demand-Similarity Graph](#29-graph-7-a_sim_trainnpy--behavioral-twin-demand-similarity-graph)
   - [2.10 Phase 2 Automated Verification & Cross-Matrix Invariants](#210-phase-2-automated-verification--cross-matrix-invariants)
   - [2.11 Runtime Normalization, Internal Learned Graphs (`A_adp`, `A_dyn(t)`) & All 5 Hybrid Formulations](#211-runtime-normalization-internal-learned-graphs-a_adp-a_dynt--all-5-hybrid-formulations)
3. [Part II: All STGNN Models & Benchmark Baselines](#3-part-ii-all-stgnn-models--benchmark-baselines)
   - [3.1 Complete 3-Axis STGNN Taxonomy & Model Interface Contract](#31-complete-3-axis-stgnn-taxonomy--model-interface-contract)
   - [3.2 Targeted 19-Run Experimental Roadmap](#32-targeted-19-run-experimental-roadmap)
   - [3.3 Track 0: Non-Graph Baselines (Seasonal Naive, Shared MLP, Shared GRU)](#33-track-0-non-graph-baselines-seasonal-naive-shared-mlp-shared-gru)
   - [3.4 STGNN Type 1: STGCN (Spatio-Temporal Graph Convolutional Network)](#34-stgnn-type-1-stgcn-spatio-temporal-graph-convolutional-network)
   - [3.5 STGNN Type 2: A3T-GCN (Attention Temporal Graph Convolutional Network)](#35-stgnn-type-2-a3t-gcn-attention-temporal-graph-convolutional-network)
   - [3.6 STGNN Type 3: DCRNN (Diffusion Convolutional Recurrent Neural Network)](#36-stgnn-type-3-dcrnn-diffusion-convolutional-recurrent-neural-network)
   - [3.7 STGNN Type 4: AGCRN (Adaptive Graph Convolutional Recurrent Network)](#37-stgnn-type-4-agcrn-adaptive-graph-convolutional-recurrent-network)
   - [3.8 STGNN Type 5: Graph WaveNet (Multi-Graph Hybrid Champion Suite)](#38-stgnn-type-5-graph-wavenet-multi-graph-hybrid-champion-suite)
   - [3.9 STGNN Type 6: ASTGCN / Dynamic Spatial-Temporal Attention (Hybrid 4)](#39-stgnn-type-6-astgcn--dynamic-spatial-temporal-attention-hybrid-4)
   - [3.10 Training Loss, Evaluation Scorecard & Scientific Ablation Protocol](#310-training-loss-evaluation-scorecard--scientific-ablation-protocol)
4. [Part III: All 10 Input Features (Channel-by-Channel Deep Dive)](#4-part-iii-all-10-input-features-channel-by-channel-deep-dive)
   - [4.1 Canonical 19-Slot Operating Day, Splits & Memory-Efficient Storage](#41-canonical-19-slot-operating-day-splits--memory-efficient-storage)
   - [4.2 Master Summary Table of All 10 Input Feature Channels](#42-master-summary-table-of-all-10-input-feature-channels)
   - [4.3 Group A — Station-Specific Historical Flow Features (Channels 0–2)](#43-group-a--station-specific-historical-flow-features-channels-02)
   - [4.4 Group B — Cyclical Periodic Time Encodings (Channels 3–6)](#44-group-b--cyclical-periodic-time-encodings-channels-36)
   - [4.5 Group C — Calendar & Structural Regime Flags (Channels 7–9)](#45-group-c--calendar--structural-regime-flags-channels-79)
   - [4.6 Sliding-Window Tensor Assembly, Boundary Safety & Feature Toggles](#46-sliding-window-tensor-assembly-boundary-safety--feature-toggles)
5. [Part IV: End-to-End Cross-Mapping & Viva Defense Reference](#5-part-iv-end-to-end-cross-mapping--viva-defense-reference)

---

## 1. Executive Overview & End-to-End Pipeline

Accurate station- and line-level **passenger onboarding (boarding demand)** prediction is the core upstream input required for **public transit fleet minimization**: knowing how many passengers will board each metro line at each station over the upcoming operating day enables transit operators to schedule the minimum required train fleet without causing dangerous rush-hour overcrowding.

This project formulates Seoul Metro boarding prediction as a **multi-step spatio-temporal graph forecasting problem**:
- **Spatial Domain (`N = 266` nodes)**: All `266` core persistent `(Station No, Line)` stations across **Seoul Metro Lines 1–8** (`233` unique physical station names) with `100.0%` complete daily Boarding and Alighting records across the entire 15-year study window.
- **Temporal Domain (`T = 104,101` steps)**: `15` continuous years (`2011–2025` = `5,479` calendar days × `19` canonical hourly operating slots/day).
- **Strict Chronological Split (Zero Temporal Leakage)**:
  - **Train**: `2011–2022` (`12` years, `4,383` days, `83,277` hourly steps → **`83,107` sliding windows** / `1,299` batches at `batch_size = 64`)
  - **Validation**: `2023` (`1` clean post-COVID year, `365` days, `6,935` hourly steps → **`6,917` sliding windows**)
  - **Test**: `2024–2025` (`2` untouched post-COVID steady-state years, `731` days, `13,889` hourly steps → **`13,871` sliding windows**)
- **Forecasting Formulation (Direct 1-Day Multi-Step Forecasting)**:
  Given the past `L = 19` consecutive operating hours (1 full operating day) across all `266` stations with `F = 10` engineered features per station-hour, every model predicts the next `H = 19` future hours of **Boarding ONLY** in a single forward pass:
  $$f_\theta:\ \left(X \in \mathbb{R}^{B \times 19 \times 266 \times 10},\ \mathcal{G}\right) \longrightarrow \hat{Y} \in \mathbb{R}^{B \times 19 \times 266}$$
  *(The same dataset and model contract also supports short-term `H = 3` forecasting by changing one integer argument `horizon=3`.)*

```mermaid
flowchart LR
    subgraph DATA["Raw Verified Sources (2011-2025)"]
        CSV["15 Annual Translated CSVs\n(Seoul Metro Lines 1-8)"]
        GEO["GeoJSON Coordinates\n(266 Stations GPS)"]
        HOL["Calendarific API v2\n(256 KR National Holidays)"]
    end

    subgraph GRAPHS["Part I: Spatial Graph Suite (266 x 266)"]
        G7["7 Static Raw .npy Matrices\nA_track, A_transfer, A_bin, A_type,\nA_dist, A_walk, A_sim_train"]
        GL["graph_loader.py\nsymmetric | bidirectional | sparse_pyg\n+ 10 Static & Hybrid Presets"]
        GINT["Internal PyTorch Graphs\nA_adp (Learned) & A_dyn(t) (Attention)"]
    end

    subgraph FEATS["Part III: 10-Feature Tensor Pipeline"]
        TEN["Frozen Tensors (~225 MB)\nflows.npy + time_feats.npy + covid_tier.npy"]
        DL["SeoulMetroDataset (Lazy Slicing)\nX: (B, 19, 266, 10) | Y: (B, 19, 266) | W: (B, 19)"]
    end

    subgraph MODELS["Part II: 9 Benchmark Models"]
        BASE["Track 0 Baselines\nSeasonal Naive · Shared MLP · Shared GRU"]
        STGNN["6 STGNN Families (Tracks 1-5)\nSTGCN · A3T-GCN · DCRNN\nAGCRN · Graph WaveNet · ASTGCN"]
    end

    subgraph EVAL["Fleet-Minimization Grading"]
        LOSS["COVIDWeightedLoss (Huber/MAE)\nTiered Weights (0.3, 0.6) in RAM"]
        SCORE["metrics.py Scorecard\nOverall + Multi-Horizon (+1h..+19h)\n+ Rush-Hour MAE & UnderPred%"]
    end

    GEO --> G7
    CSV --> G7
    G7 --> GL
    CSV --> TEN
    HOL --> TEN
    TEN --> DL
    GL --> STGNN
    GINT --> STGNN
    DL --> BASE
    DL --> STGNN
    BASE --> SCORE
    STGNN --> LOSS
    LOSS --> SCORE
```

---

## 2. Part I: The 7 Static Graphs (+ Internal & Hybrid Graph Formulations)

### 2.1 Node Universe (`N = 266`) & On-Disk Storage Contract

#### Why `N = 266` `(Station No, Line)` Nodes?
1. **Strict Temporal Persistence (`2011–2025`)**: Across the 18-year archive (`2008–2025`), `2008–2010` was excluded because `2515 Magok` opened mid-2008 and Line 3's southern extension (`340 Garak Market`, `341 Nat'l Police Hospital`, `342 Ogeum`) opened in Feb 2010. Excluding `2008–2010` preserves all major Line 3↔5 (`Ogeum`) and Line 3↔8 (`Garak Market`) interchanges while excluding stations that opened late (`2020–2024`: Line 5 Hanam `2562–2566`, `2828 Namwirye`, `2810 Amsa History Park`) or left Seoul Metro operation (`2753–2761`). The resulting **`266` core stations** have `100.0%` non-missing Boarding & Alighting data on every single day from `2011-01-01` to `2025-12-31`.
2. **Line-Specific Nodes at Transfer Hubs (`266` Nodes vs. `233` Physical Names)**: Merging transfer hubs into `233` combined nodes would collapse Line 2, Line 4, and Line 5 demand at Dongdaemun History & Culture Park (DDP) into a single number — making line-level fleet dispatch impossible. Keeping each `(Station No, Line)` pair as its own node preserves exact per-line boarding forecasts while explicit transfer edges (`A_transfer`) share congestion across intersecting lines.
3. **Keyed Strictly by `Station No` (Never by `Station Name`)**: Multiple stations were officially renamed across 2011–2025 (e.g., `Danggogae → Buramsan`, `Sincheon → Jamsilsaenae`, `Dongdaemun Stadium → DDP`, `Ttukseom Park → Jayang`). Node indices `0..265` are frozen in ascending `Station No` order inside `processed/station_index.json` (generated by `src/graphs/build_station_index.py` with `266/266` verified GPS matches from `Datasets/GeoJSON/seoul_metro_stations_266.geojson`).

#### Per-Line Node Distribution (`266` Core Stations)

| Seoul Metro Line | Station Count | Station Code Range | Topological Characteristics |
| :---: | :---: | :--- | :--- |
| **Line 1** | `10` | `150–159` | Linear central trunk; out-of-order infill station `159 Dongmyo` sits between `155` and `156`. |
| **Line 2** | `50` | `201–250` | Closed main circular loop (`201–243`) + Seongsu branch (`244–246, 250`) + Sinjeong branch (`247–249`). |
| **Line 3** | `33` | `309–342` *(excl. `321`)* | Linear trunk; `321 Chungmuro` is absent from core records (bridged via `320 ↔ 322` + L4 `423`). |
| **Line 4** | `26` | `409–434` | Sequential north–south trunk (`Buramsan` to `Namtaeryeong`). |
| **Line 5** | `51` | `2511–2561` | West–east trunk (`Banghwa` to `2549 Gangdong`), then Y-fork into Sangil (`2550–2554`) and Macheon (`2555–2561`) branches. |
| **Line 6** | `37` | `2611–2648` *(excl. `2615`)* | One-way/terminal Eungam loop (`2611–2616`, bridging excluded `2615`) + main trunk (`2611 ↔ 2617..2648`). |
| **Line 7** | `42` | `2711–2752` | Sequential north–southwest trunk (`Jangam` to `Onsu`). |
| **Line 8** | `17` | `2811–2827` | Sequential eastern trunk (`Amsa` to `Moran`). |
| **Total** | **`266`** | **Canonical `0..265`** | **`233` unique station names (`31` exact-name multi-line hubs + special junctions).** |

#### Mandatory On-Disk Storage Contract (All 7 Static `.npy` Matrices)
Every static graph stored in `processed/graphs/*.npy` adheres to **5 strict invariants** enforced by `src/graphs/validate_matrix.py`:
1. **Exact Shape & Precision**: `(266, 266)`, `float32` (`283,152` bytes per file; `< 2 MB` for all 7 matrices combined).
2. **Exact Node Alignment**: Rows and columns `0..265` strictly match `processed/station_index.json`.
3. **Raw & Unnormalized**: **Zero normalization baked into disk files** and **strictly zero diagonal** ($\text{diag}(A) = 0$). Why? Because different STGNN families require incompatible normalizations — STGCN/A3T-GCN need symmetric normalization $\tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2}$, whereas Graph WaveNet/DCRNN need bidirectional random-walk matrices $[D_{\text{out}}^{-1} A,\ D_{\text{in}}^{-1} A^T]$. Keeping raw matrices on disk lets `src/models/graph_loader.py` apply the exact architecture-specific normalization at model load time.
4. **Strict Symmetry & Bounds**: $A = A^T$ (within `1e-6`), all weights strictly in $[0.0, 1.0]$, zero `NaN`/`Inf`.
5. **Automated Single + Cross-Matrix Validation**: Must pass `validate_matrix.py` and `verify_all_graphs.py`.

```mermaid
flowchart TD
    P0["Phase 0: Shared Contract\nstation_index.json (266 GPS-verified nodes)\n+ validate_matrix.py"]
    G1["Graph 1: A_track.npy\n260 same-line rail edges\n(8 line components)"]
    G2["Graph 2: A_transfer.npy\n39 cross-line hub edges\n(31 hubs + 4 special)"]
    G7["Graph 7: A_sim_train.npy\n1,687 top-8 behavioral twins\n(2011-2019 & 2022 ONLY)"]
    G34["Graphs 3 & 4: A_bin.npy & A_type.npy\n299 physical edges (1 component)\nBinary {0,1} & Type {0, 0.6, 1.0}"]
    G5["Graph 5: A_dist.npy\n299 Haversine Gaussian edges\n(sigma = 1.35 km)"]
    G6["Graph 6: A_walk.npy\n7 central-Seoul walking edges\n(diff line, <= 500 m, disjoint)"]
    P2["Phase 2: Master Verification\nverify_all_graphs.py\n7/7 Single + 7/7 Cross Invariants PASS"]

    P0 --> G1
    P0 --> G2
    P0 --> G7
    G1 --> G34
    G2 --> G34
    G34 --> G5
    G34 --> G6
    G5 --> P2
    G6 --> P2
    G7 --> P2
```

---

### 2.2 Master Comparative Summary of All 7 Static Matrices

All statistics below are verified directly from `processed/graphs/graph_summary.json` (`overall_phase2_passed: true`):

| # | Matrix File | Graph Category | Undirected Edges | Directed Non-Zeros | Same-Line / Cross-Line | Sparsity (%) | Degree (Min / Mean / Max) | Non-Zero Weight (Min / Median / Mean / Max) | Edge Distance km (Min / Median / Mean / Max) | Connected Comps | Builder Script |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | **`A_track.npy`** | Physical (Rail Only) | `260` | `520` | `260 / 0` | `99.27%` | `1 / 1.95 / 3` | `1.0000 / 1.0000 / 1.0000 / 1.0000` | `0.557 / 0.948 / 1.061 / 2.533` | `8` | `src/graphs/build_A_track.py` |
| **2** | **`A_transfer.npy`** | Physical (Hubs Only) | `39` | `78` | `0 / 39` | `99.89%` | `0 / 0.29 / 2` | `1.0000 / 1.0000 / 1.0000 / 1.0000` | `0.000 / 0.130 / 0.206 / 1.461` | `229` | `src/graphs/build_A_transfer.py` |
| **3** | **`A_bin.npy`** | Physical (Unweighted) | `299` | `598` | `260 / 39` | `99.15%` | `1 / 2.25 / 4` | `1.0000 / 1.0000 / 1.0000 / 1.0000` | `0.000 / 0.921 / 0.950 / 2.533` | **`1`** | `src/graphs/build_A_bin_and_type.py` |
| **4** | **`A_type.npy`** | Physical (Type-Weighted) | `299` | `598` | `260 / 39` | `99.15%` | `1 / 2.25 / 4` | `0.6000 / 1.0000 / 0.9478 / 1.0000` | `0.000 / 0.921 / 0.950 / 2.533` | **`1`** | `src/graphs/build_A_bin_and_type.py` |
| **5** | **`A_dist.npy`** | Physical (Distance RBF) | `299` | `598` | `260 / 39` | `99.15%` | `1 / 2.25 / 4` | `0.0295 / 0.6279 / 0.6034 / 1.0000` | `0.000 / 0.921 / 0.950 / 2.533` | **`1`** | `src/graphs/build_A_dist.py` |
| **6** | **`A_walk.npy`** | Physical (Street Walk) | `7` | `14` | `0 / 7` | `99.98%` | `0 / 0.05 / 3` | `0.3784 / 0.4007 / 0.4382 / 0.6486` | `0.329 / 0.478 / 0.456 / 0.493` | `259` | `src/graphs/build_A_walk.py` |
| **7** | **`A_sim_train.npy`** | Data-Driven (Behavioral) | `1,687` | `3,374` | `337 / 1,350` | `95.23%` | `8 / 12.68 / 31` | `0.1571 / 0.4764 / 0.5769 / 0.9943` | `0.000 / 8.243 / 9.445 / 33.872` | **`1`** | `src/graphs/build_A_sim_train.py` |

---

### 2.3 Graph 1: `A_track.npy` — Same-Line Rail Track Graph

- **File Path**: `processed/graphs/A_track.npy` | **Script**: `src/graphs/build_A_track.py` | **Owner**: Thirtharaj
- **Purpose**: Captures pure **intra-line rail connectivity** — connecting physically consecutive subway stations served by the exact same train line, with all cross-line transfers excluded (`0.0`).

#### Mathematical Definition
$$A_{\text{track}}[i, j] = \begin{cases} 1.0 & \text{if } \text{line}(i) = \text{line}(j) \text{ and stations } (i, j) \text{ are physically consecutive on that line} \\ 0.0 & \text{otherwise} \end{cases}$$

#### Real Seoul Metro Topology Exceptions Explicitly Encoded
A naive rule connecting `Station No ± 1` fails catastrophically on Seoul Metro due to infill stations, circular loops, branch forks, and excluded station-code gaps. `build_A_track.py` explicitly constructs exact real-world chains for all 8 lines:

| Line | Nodes | Undirected Edges | Exact Encoded Track Topology |
| :---: | :---: | :---: | :--- |
| **Line 1** | `10` | `9` | `150 ↔ 151 ↔ 152 ↔ 153 ↔ 154 ↔ 155 ↔ 159 (Dongmyo) ↔ 156 ↔ 157 ↔ 158` *(infill station `159` sits physically between `155 Dongdaemun` and `156 Sinseol-dong`)* |
| **Line 2** | `50` | `50` | **Main Circular Loop**: `201 ↔ 202 ↔ ... ↔ 243 ↔ 201` (`43` edges closing `City Hall ↔ Chungjeongno`)<br>**Seongsu Branch**: `211 ↔ 244 ↔ 245 ↔ 250 (Yongdu) ↔ 246` (`4` edges; `250` sits between `245` and `246`)<br>**Sinjeong Branch**: `234 ↔ 247 ↔ 248 ↔ 249` (`3` edges) |
| **Line 3** | `33` | `32` | `309 ↔ ... ↔ 320 (Euljiro 3-ga) ↔ 322 (Dongguk Univ.) ↔ ... ↔ 342` *(bridges excluded `321 Chungmuro`)* |
| **Line 4** | `26` | `25` | Sequential chain `409 ↔ 410 ↔ ... ↔ 434` |
| **Line 5** | `51` | `50` | **Main Trunk**: `2511 ↔ ... ↔ 2549 (Gangdong)` (`38` edges)<br>**Sangil Branch Fork**: `2549 ↔ 2550 ↔ ... ↔ 2554` (`5` edges)<br>**Macheon Branch Fork**: `2549 ↔ 2555 ↔ ... ↔ 2561` (`7` edges) |
| **Line 6** | `37` | `37` | **Eungam Loop**: `2611 ↔ 2612 ↔ 2613 ↔ 2614 ↔ 2616 ↔ 2611` (`5` edges, bridging excluded `2615`)<br>**Main Trunk**: `2611 ↔ 2617 ↔ ... ↔ 2648` (`32` edges) |
| **Line 7** | `42` | `41` | Sequential chain `2711 ↔ 2712 ↔ ... ↔ 2752` |
| **Line 8** | `17` | `16` | Sequential chain `2811 ↔ 2812 ↔ ... ↔ 2827` |
| **Total** | **`266`** | **`260`** | **`8` connected components (exact 1 per metro line); zero isolated stations.** |

*(Graph-theoretic sanity check: Lines 2 and 6 each contain exactly 1 cycle so $|E| = |V|$; the remaining 6 lines are acyclic trees/paths so $|E| = |V| - 1$, yielding $266 - 6 = 260$ undirected edges.)*

#### Verified Statistics & Real Edge Examples
- **Edges & Sparsity**: `260` undirected (`520` directed), `99.27%` sparse, `0` cross-line edges.
- **Degree Distribution**: `min = 1` (line termini), `mean = 1.9549`, `max = 3` (branch junctions: `211 Seongsu`, `234 Sindorim`, `2549 Gangdong`, `2611 Eungam`).
- **Haversine Span Range**: `0.557 km` to `2.533 km` (median `0.948 km`, mean `1.061 km`):
  - *Shortest rail hops*: `L4 423 Chungmuro ↔ 424 Myeong-dong` (`0.557 km`), `L1 155 Dongdaemun ↔ 159 Dongmyo` (`0.560 km`), `L7 2747 Namguro ↔ 2748 Gasan Digital Complex` (`0.593 km`).
  - *Longest rail hops (outer / Han River crossings)*: `L8 2821 Bokjeong ↔ 2822 Sanseong` (`2.533 km`), `L4 430 Ichon ↔ 431 Dongjak` (`2.367 km`, Dongjak Bridge over Han River), `L7 2736 Express Bus Terminal ↔ 2737 Naebang` (`2.182 km`), `L2 237 Dangsan ↔ 238 Hapjeong` (`2.091 km`, Dangsan Railway Bridge).
- **Modeling Role**: Core rail-propagation foundation for `A_bin`, `A_type`, `A_dist`, and the **1st dedicated spatial view in Hybrid 5 (`hybrid_multiphys`)**.

---

### 2.4 Graph 2: `A_transfer.npy` — Cross-Line Transfer Hub Graph

- **File Path**: `processed/graphs/A_transfer.npy` | **Script**: `src/graphs/build_A_transfer.py` | **Owner**: Srinjinee Mitra
- **Purpose**: Captures **inter-line passenger transfer coupling** at multi-line underground interchange stations so congestion or surges arriving on one line propagate cleanly to intersecting lines at the same physical hub.

#### Mathematical Definition
$$A_{\text{transfer}}[i, j] = \begin{cases} 1.0 & \text{if } \text{line}(i) \neq \text{line}(j) \text{ and } (i, j) \text{ form an official multi-line interchange or topological transfer bridge} \\ 0.0 & \text{otherwise} \end{cases}$$

#### Exact Decomposition of All `39` Undirected Transfer Edges
1. **`35` Exact-Name Multi-Line Hub Edges (`31` Physical Interchange Stations)**:
   - **`29` Two-Line Transfer Hubs** → $29 \times \binom{2}{2} = 29$ undirected edges (e.g., `Seoul Station` L1↔L4, `City Hall` L1↔L2, `Euljiro 3-ga` L2↔L3, `Sindang` L2↔L6, `Hapjeong` L2↔L6, `Sadang` L2↔L4, `Express Bus Terminal` L3↔L7, `Ogeum` L3↔L5, `Garak Market` L3↔L8, `Dongmyo` L1↔L6, etc.).
   - **`2` Three-Line Mega-Hubs (Complete $K_3$ Triangles)** → $2 \times \binom{3}{2} = 6$ undirected edges:
     - **Dongdaemun History & Culture Park (DDP)**: `{L2 205, L4 422, L5 2537}` (3 edges)
     - **Jongno 3-ga**: `{L1 153, L3 319, L5 2535}` (3 edges)
2. **`4` Special Topological / Hidden-Alias Transfer Pairs**:
   - **Hidden Alias**: `L4 432 Chongshin Univ. (Isu)` ↔ `L7 2738 Isu` (`0.189 km`) — same underground transfer complex carrying different station names on Lines 4 and 7.
   - **Line 2 Sinjeong Branch Terminus Junction**: `L2 249 Sinjeongnegeori` ↔ `L5 2519 Kkachisan` (`1.461 km`) — connects the Sinjeong branch terminus directly into Line 5 `Kkachisan` (the real cross-platform transfer hub where Line 2 branch trains terminate).
   - **Line 3↔4 Chungmuro Bridge (2 edges)**: Because `321 Chungmuro` (Line 3) is absent from the `266` persistent core, `L4 423 Chungmuro` is bridged directly to both adjacent Line 3 stations: `L3 320 Euljiro 3-ga` (`0.589 km`) and `L3 322 Dongguk Univ.` (`1.182 km`).

#### Verified Statistics & Engineering Nuances
- **Edges & Sparsity**: `39` undirected (`78` directed), `99.89%` sparse, `0` same-line edges, `0` overlap with `A_track`.
- **Connected Components & Zero-Degree Safety**: `229` connected components (`min degree = 0`, `mean = 0.2932`, `max = 2` at the 3-line mega-hubs and Chungmuro). Because most stations are non-transfer stops with degree `0` in `A_transfer`, `graph_loader.py` implements explicit zero-division masking (`inv_row[nz] = 1.0 / row_sum[nz]`, leaving degree-0 rows at `0.0` rather than `NaN`).
- **Haversine Span Range**: `0.000 km` to `1.461 km` (median `0.130 km`, mean `0.206 km`), with `7` transfer pairs sharing identical GeoJSON coordinates (`0.000 km`).
- **Modeling Role**: Combined with `A_track` to unify the 8 metro lines into 1 network (`A_bin`), and used as the **2nd independent spatial view in Hybrid 5 (`hybrid_multiphys`)**.

---

### 2.5 Graph 3: `A_bin.npy` — Unweighted Combined Physical Graph

- **File Path**: `processed/graphs/A_bin.npy` | **Script**: `src/graphs/build_A_bin_and_type.py` | **Owner**: Rudranil Das
- **Purpose**: The canonical **unweighted binary topological graph** uniting all 8 Seoul Metro lines and all 39 transfer links into a single connected network (`1` component).

#### Mathematical Definition
$$A_{\text{bin}} = \text{clip}\!\left(A_{\text{track}} + A_{\text{transfer}},\ 0.0,\ 1.0\right), \qquad \text{diag}(A_{\text{bin}}) = 0$$
Because `A_track` and `A_transfer` are verified to have `0` overlapping edges, $A_{\text{bin}} = A_{\text{track}} + A_{\text{transfer}}$ exactly.

#### Verified Statistics
- **Edges & Sparsity**: `299` undirected (`598` directed) = `260` same-line + `39` cross-line; `99.15%` sparse.
- **Connectivity**: **`1` single connected component** covering all `266` nodes (every station is reachable from every other station).
- **Degree Distribution**: `min = 1` (outer termini), `mean = 2.2481`, `max = 4` (exactly `8` degree-4 mega-hub nodes: `L1 153 / L3 319 / L5 2535 Jongno 3-ga`, `L2 205 / L4 422 / L5 2537 DDP`, `L3 320 Euljiro 3-ga`, and `L4 423 Chungmuro`).
- **Strengths & Limitations**: Clean, parameter-free structural baseline (`mode="bin"` in STGCN Track 1). However, it assigns identical weight (`1.0`) to a `2.53 km` suburban span and a `0.13 km` platform transfer, and ignores transfer-corridor friction.
- **Modeling Role**: Baseline topological graph in the Track 1 STGCN static shootout AND canonical edge support mask for `A_type`, `A_dist`, and disjointness validation of `A_walk`.

---

### 2.6 Graph 4: `A_type.npy` — Connection-Type Weighted Physical Graph

- **File Path**: `processed/graphs/A_type.npy` | **Script**: `src/graphs/build_A_bin_and_type.py` | **Owner**: Rudranil Das
- **Purpose**: Introduces **transit-mode impedance weighting** on the exact `A_bin` physical skeleton, distinguishing continuous same-line rail travel from cross-line underground walking transfers.

#### Mathematical Definition
$$A_{\text{type}} = \max\!\left(1.0 \cdot A_{\text{track}},\ w_{\text{transfer}} \cdot A_{\text{transfer}}\right), \qquad w_{\text{transfer}} = 0.6$$
Equivalently:
$$A_{\text{type}}[i, j] = \begin{cases} 1.0 & \text{if } A_{\text{track}}[i, j] = 1 \\ 0.6 & \text{if } A_{\text{transfer}}[i, j] = 1 \\ 0.0 & \text{otherwise} \end{cases}$$

#### Domain Rationale & Verified Statistics
- **Why `1.0` vs. `0.6`?** A passenger already onboard a train reaches the next stop on the same line with zero transfer overhead (`1.0`). Switching lines at a hub incurs underground corridor walking, stairs/escalators, and waiting for a second line's headway (`0.6` coupling impedance).
- **Verified Stats**: Exact `A_bin` support (`299` undirected edges, `99.15%` sparse, `1` connected component, degree `1 / 2.25 / 4`); non-zero weights strictly in `{0.6, 1.0}` with exact mean $(260 \times 1.0 + 39 \times 0.6) / 299 = 0.947826$ and median `1.0000`.
- **Modeling Role**: Tests whether simple domain-prior edge typing improves static GCN performance over unweighted `A_bin` (`mode="type"` in STGCN Track 1).

---

### 2.7 Graph 5: `A_dist.npy` — Haversine Gaussian Distance-Weighted Graph

- **File Path**: `processed/graphs/A_dist.npy` | **Script**: `src/graphs/build_A_dist.py` | **Owner**: Shreya Paladhi
- **Purpose**: Replaces discrete edge weights with **continuous physical proximity decay** computed from real GPS coordinates (`station_index.json`), giving stronger message passing to closely spaced downtown stops and tight transfers while smoothly attenuating long outer-suburban or river spans.

#### Mathematical Definition
For every physically connected edge $(i, j)$ where $A_{\text{bin}}[i, j] = 1$, we compute exact spherical **Haversine distance** ($R = 6371.0088\text{ km}$) and apply a **Gaussian Radial Basis Function (RBF) kernel**:
$$d_{\text{hav}}(i, j) = 2R \arcsin\!\left(\sqrt{\sin^2\!\left(\frac{\phi_j - \phi_i}{2}\right) + \cos(\phi_i)\cos(\phi_j)\sin^2\!\left(\frac{\lambda_j - \lambda_i}{2}\right)}\right)$$
$$A_{\text{dist}}[i, j] = \begin{cases} \exp\!\left(-\left(\dfrac{d_{\text{hav}}(i, j)}{\sigma}\right)^2\right) & \text{if } A_{\text{bin}}[i, j] = 1 \\ 0.0 & \text{if } A_{\text{bin}}[i, j] = 0 \end{cases}, \qquad \sigma = 1.35\text{ km}$$

> [!IMPORTANT]
> **Why $\sigma = 1.35\text{ km}$ (Instead of Raw Edge Distance Std `0.440 km`)?**  
> Standard traffic literature (e.g., DCRNN on METR-LA highways) often sets $\sigma$ to the empirical standard deviation of edge distances. On Seoul Metro, the empirical standard deviation across the `299` edges is only `0.440 km`. Using $\sigma = 0.440\text{ km}$ would yield $\exp(-(2.533 / 0.440)^2) \approx 4 \times 10^{-15}$, numerically **severing** long Han River crossings (`Ichon ↔ Dongjak` `2.367 km`, `Dangsan ↔ Hapjeong` `2.091 km`) and suburban links (`Bokjeong ↔ Sanseong` `2.533 km`)! Choosing $\sigma = 1.35\text{ km}$ places the Gaussian inflection point ($\sigma / \sqrt{2} \approx 0.955\text{ km}$) directly on top of the median rail hop (`0.948 km`), preserving `100%` of the `299` edges with smooth dynamic range `[0.0295, 1.0000]`.

#### Verified Statistics & Weight Spectrum
- **Support & Connectivity**: Exact `A_bin` support (`299` undirected edges, `99.15%` sparse, `1` connected component, degree `1 / 2.25 / 4`).
- **Weight Distribution**: `min = 0.0295` (`2821 Bokjeong ↔ 2822 Sanseong`, `2.533 km`), `median = 0.6279`, `mean = 0.6034`, `max = 1.0000` (`7` co-located zero-distance transfer edges).
- **Representative Examples**:
  - `L1 159 Dongmyo ↔ L6 2637 Dongmyo` (`0.331 km` transfer) → **`w = 0.9415`**
  - `L4 423 Chungmuro ↔ L4 424 Myeong-dong` (`0.557 km` downtown rail) → **`w = 0.8436`**
  - `L3 322 Dongguk Univ. ↔ L4 423 Chungmuro` (`1.182 km` bridge) → **`w = 0.4644`**
  - `L4 430 Ichon ↔ L4 431 Dongjak` (`2.367 km` Han River crossing) → **`w = 0.0463`**
- **Modeling Role**: Primary physical spatial graph across static models (`STGCN`, `A3T-GCN`, `DCRNN`) and physical anchor in **Hybrids 1, 2, 3, and 4**.

---

### 2.8 Graph 6: `A_walk.npy` — Above-Ground Street-Walking Spillover Graph

- **File Path**: `processed/graphs/A_walk.npy` | **Script**: `src/graphs/build_A_walk.py` | **Owner**: Srinjinee Mitra
- **Purpose**: Captures **informal above-ground pedestrian diversion** between *different-line* stations that are **not** official underground transfers, yet sit within a ~5-minute city-block walk (`≤ 500 m`) in dense historic central Seoul. When one line experiences severe rush-hour crowding or service disruption, commuters frequently walk one block to board the nearby parallel line.

#### Mathematical Definition
For every unordered station pair $(i, j)$ satisfying **three strict conditions**:
1. Different metro lines: $\text{line}(i) \neq \text{line}(j)$,
2. Not already connected physically by rail or official transfer: $A_{\text{bin}}[i, j] = 0$,
3. Within `500 m` street-walking threshold: $d_{\text{hav}}(i, j) \le 0.5\text{ km}$:

$$A_{\text{walk}}[i, j] = \exp\!\left(-\left(\frac{d_{\text{hav}}(i, j)}{0.5}\right)^2\right)$$
and `0.0` for all other pairs.

#### Complete Audit of All `7` Discovered Central-Seoul Walking Edges

| # | Station A | Station B | Haversine Distance | Gaussian Weight ($\sigma = 0.5\text{ km}$) | Central Seoul Urban Context |
| :-: | :--- | :--- | :---: | :---: | :--- |
| **1** | `L1 155 Dongdaemun` | `L6 2637 Dongmyo` | `0.329 km` | **`0.6486`** | ~4 min walk along Jong-ro / Dongdaemun market corridor |
| **2** | `L2 242 Ahyeon` | `L5 2531 Aeogae` | `0.450 km` | **`0.4451`** | Parallel east–west arterial blocks in Mapo / Seodaemun |
| **3** | `L1 153 Jongno 3-ga` | `L3 320 Euljiro 3-ga` | `0.465 km` | **`0.4218`** | One-block north–south walk across Jongno ↔ Euljiro CBD |
| **4** | `L2 204 Euljiro 4-ga` | `L3 320 Euljiro 3-ga` | `0.478 km` | **`0.4007`** | Adjacent Euljiro commercial blocks between Lines 2 & 3 |
| **5** | `L1 151 City Hall` | `L2 202 Euljiro 1-ga` | `0.484 km` | **`0.3922`** | Underground arcade / street walk linking City Hall & Myeongdong CBD |
| **6** | `L1 152 Jonggak` | `L2 202 Euljiro 1-ga` | `0.491 km` | **`0.3807`** | Core financial/office corridor (Cheonggyecheon crossing) |
| **7** | `L3 320 Euljiro 3-ga` | `L5 2536 Euljiro 4-ga` | `0.493 km` | **`0.3784`** | Adjacent Euljiro grid linking Lines 3 & 5 |

#### Verified Statistics & Modeling Role
- **Edges & Sparsity**: `7` undirected (`14` directed) edges, `0` same-line edges, **`0` overlap with `A_bin`**, `99.98%` sparse, `259` components.
- **Degree**: `min = 0`, `mean = 0.0526`, `max = 3` (`L3 320 Euljiro 3-ga` acts as the central pedestrian spillover hub connecting to Lines 1, 2, and 5!).
- **Modeling Role**: Never used alone (disconnected); serves as the **3rd orthogonal physical view in Hybrid 5 (`hybrid_multiphys = [A_track, A_transfer, A_walk]`)**, allowing Graph WaveNet to learn separate diffusion weights for rail, underground transfers, and surface walking without manual tuning.

---

### 2.9 Graph 7: `A_sim_train.npy` — Behavioral-Twin Demand-Similarity Graph

- **File Path**: `processed/graphs/A_sim_train.npy` | **Script**: `src/graphs/build_A_sim_train.py` | **Owner**: Thirtharaj
- **Purpose**: Physical graphs (`A_bin`, `A_dist`, `A_walk`) are strictly local (max edge `2.53 km`), blind to **city-wide functional corridors**. Two CBD office centers (`Gangnam` and `Jonggak`), two nightlife districts (`Hongik Univ.` and `Itaewon`), or two intercity gateways (`Gimpo Airport` and `Express Bus Terminal`) are 5–30 km apart yet experience synchronized ridership surges during weekday rushes, rainstorms, or holidays. `A_sim_train` connects each station to its strongest **behavioral twins** purely from historical boarding rhythm.

#### Strict No-Leakage & COVID-Exclusion Data Policy
- **Allowed Training Years Only**: `ALLOWED_YEARS = (2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2022)` = `10` years = `3,652` days = **`69,388` canonical 19-slot hourly steps** (`Boarding` rows only, with the `2022-08-31 → 2750` fix and Jan–May 2022 curfew NaN→`0` fix).
- **Hard Leakage Guard**: `FORBIDDEN_LEAKAGE_YEARS = {2023, 2024, 2025}` — passing any Validation (`2023`) or Test (`2024–2025`) year triggers an immediate `ValueError`/`RuntimeError`.
- **Why Exclude `2020–2021` Peak COVID Years?** Severe lockdown closures (`-28%`) disproportionately depressed university/nightlife districts (`Hongdae`, `Itaewon`) relative to essential residential stops, which would distort normal-regime behavioral twin correlations.

#### Step-by-Step Mathematical Construction
1. **Series Standardization**: Let $Y \in \mathbb{R}^{69388 \times 266}$ be the training-only hourly boarding matrix. Standardize each station $i$ across time:
   $$Z_{t, i} = \frac{Y_{t, i} - \mu_i}{\sigma_i}$$
2. **Pairwise Pearson Correlation Matrix**:
   $$R = \frac{1}{T} Z^T Z \in [-1, 1]^{266 \times 266}, \qquad \text{diag}(R) \leftarrow 0$$
3. **Why Top-$k$ Sparsification Is Essential (`R10`)**:
   Because nearly every Seoul subway station shares the macro diurnal cycle (busy at 08:00/18:00, quiet at midnight), the **raw off-diagonal median correlation across all 70,490 station pairs is `0.6032`**! Feeding raw $R$ into a GNN causes severe **over-smoothing** (every node averages almost the entire city).
4. **Positive Clipping & Row-Wise Top-$k$ Pruning (`k = 8`)**:
   $$R_{\text{pos}} = \max(R, 0), \qquad R_{\text{top8}}[i, j] = \begin{cases} R_{\text{pos}}[i, j] & \text{if } j \in \text{Top-8}(R_{\text{pos}}[i, :]) \\ 0 & \text{otherwise} \end{cases}$$
5. **Symmetrization & Mutual vs. One-Sided Edge Weighting**:
   $$A_{\text{sim\_train}} = \frac{1}{2}\left(R_{\text{top8}} + R_{\text{top8}}^T\right)$$
   - **Mathematical Insight (Mutual vs. One-Sided Twins)**: Every node selects `8` outgoing twins ($266 \times 8 = 2,128$ directed top-$k$ selections). Among these, **`441` pairs are mutual** ($j \in \text{Top-8}(i)$ AND $i \in \text{Top-8}(j)$) and retain their full correlation weight (`~0.80–0.99`), while **`1,246` pairs are one-sided** (only one lies in the other's Top-8) and naturally receive half weight $0.5 \cdot r_{ij}$ (`~0.40–0.49`)! Notice the exact identity: $2 \times 441 + 1,246 = 2,128 = 266 \times 8$, giving $441 + 1,246 = 1,687$ undirected edges.

#### Verified Statistics & Domain-Validated Behavioral Archetypes
- **Edges & Sparsity**: `1,687` undirected (`3,374` directed) = `337` same-line + `1,350` cross-line; `95.23%` sparse; **`1` single connected component**.
- **Comparison Against Physical Network (`A_bin`)**: Only `106` edges overlap with physical neighbors (`A_bin`), while **`1,581` edges (`93.7%`) discover non-adjacent city-wide behavioral twins** spanning up to `33.87 km` (median `8.24 km`, mean `9.44 km`)!
- **Degree & Weight Distribution**: Degree `min = 8 / mean = 12.68 / max = 31`; weights `0.1571 – 0.9943` (median `0.4764`, mean `0.5769`).

| Urban Land-Use Archetype | Anchor Station | Top 5 Symmetrized Behavioral Twins in `A_sim_train.npy` (Weight) |
| :--- | :--- | :--- |
| **CBD Office Hub** | `L2 222 Gangnam` | `L3 327 Sinsa (0.958)`, `L1 152 Jonggak (0.949)`, `L7 2734 Nonhyeon (0.465)`, `L2 202 Euljiro 1-ga (0.458)`, `L2 223 SNU of Education (0.458)` |
| **Financial District** | `L5 2527 Yeouido` | `L7 2748 Gasan Digital Complex (0.964)`, `L2 203 Euljiro 3-ga (0.957)`, `L4 429 Sinyongsan (0.950)`, `L2 221 Yeoksam (0.479)`, `L2 201 City Hall (0.475)` |
| **University & Nightlife** | `L2 239 Hongik Univ.` | `L6 2624 Sangsu (0.937)`, `L6 2631 Itaewon (0.857)`, `L2 240 Sinchon (0.824)`, `L6 2630 Noksapyeong (0.807)`, `L6 2632 Hangangjin (0.784)` |
| **Residential Commuter** | `L7 2713 Suraksan` | `L4 412 Chang-dong (0.975)`, `L4 409 Buramsan (0.974)`, `L7 2712 Dobongsan (0.970)`, `L4 410 Sanggye (0.485)`, `L6 2614 Dokbawi (0.484)` |
| **Intercity / Airport** | `L5 2513 Gimpo Int'l Airport` | `L7 2736 Express Bus Terminal (0.876)`, `L3 329 Express Bus Terminal (0.873)`, `L5 2535 Jongno 3-ga (0.425)`, `L4 422 DDP (0.424)`, `L2 205 DDP (0.421)` |

- **Modeling Role**: Evaluated standalone in Track 1 (`stgcn_sim_train`) and paired with physical distance in **Hybrid 1 (`hybrid_dist_sim`)** and **Hybrid 3 (`hybrid_triple`)**.

---

### 2.10 Phase 2 Automated Verification & Cross-Matrix Invariants

Before any neural network training began, `src/graphs/verify_all_graphs.py` verified **all 7 single-matrix validations** and **all 7 cross-matrix mathematical invariants** (results archived in `processed/graphs/graph_summary.json` and visually audited in `processed/graphs/seoul_graph_sanity_check.png` and `src/graphs/visualize_3d_graphs.ipynb`):

| # | Cross-Matrix Invariant | Verified Result | Status |
| :-: | :--- | :--- | :---: |
| **1** | `track_transfer_disjoint` | Overlap between `A_track` and `A_transfer` = **`0`** undirected edges | **PASS** |
| **2** | `bin_equals_track_plus_transfer` | `A_bin == clip(A_track + A_transfer, 0, 1)` exactly (**`299`** undirected edges) | **PASS** |
| **3** | `type_matches_bin_and_weights` | Support `== A_bin`, rail weights `== 1.0`, transfer weights `== [0.6]` | **PASS** |
| **4** | `dist_support_matches_bin` | `A_dist > 0` mask equals `A_bin > 0` mask identically (`0` underflowed edges) | **PASS** |
| **5** | `walk_disjoint_and_cross_line` | Overlap with `A_bin` = **`0`**, same-line walk edges = **`0`** | **PASS** |
| **6** | `single_connected_component` | Connected components = **`1`** across `A_bin`, `A_type`, `A_dist`, `A_sim_train`, and `A_bin + A_walk` (`306` edges) | **PASS** |
| **7** | `sim_train_adds_non_physical_twins` | `A_sim_train` adds **`1,581`** non-adjacent city twins (`106` physical overlap) | **PASS** |

---

### 2.11 Runtime Normalization, Internal Learned Graphs (`A_adp`, `A_dyn(t)`) & All 5 Hybrid Formulations

#### Architecture-Specific Normalization (`src/models/graph_loader.py`)
Verified across `60/60` CPU + NVIDIA CUDA test combinations (`0` NaNs):

| `norm` Mode | Mathematical Formula | Target Architectures | Zero-Degree Handling |
| :--- | :--- | :--- | :--- |
| **`symmetric`** | $\tilde{A} = A + I,\quad \hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ | `STGCN`, `A3T-GCN`, `ASTGCN` | Safe mask (`deg > 0`); self-loops added by default (`add_self_loops=True`). |
| **`bidirectional`** | $P_{\text{fwd}} = D_{\text{out}}^{-1} A,\quad P_{\text{bwd}} = D_{\text{in}}^{-1} A^T$ | `Graph WaveNet`, `DCRNN` | Safe mask (`row_sum > 0`); zero-degree rows in `A_transfer`/`A_walk` stay `0.0` (never `NaN`). Self-loops off by default (`False`). |
| **`sparse_pyg`** | `(edge_index [2, E], edge_weight [E])` | PyTorch Geometric layers | Self-loops added by default (`True`); sparse COO tensor format. |

#### Internal PyTorch Graphs (Not Saved in `processed/graphs/`, Saved Inside `model_best.pt`)
1. **Self-Adaptive Graph (`A_adp`)** *(used in `Graph WaveNet` Hybrids 2 & 3, and `AGCRN`)*:
   - Parameterized by trainable low-rank node embeddings $E_1, E_2 \in \mathbb{R}^{266 \times d}$ (default $d = 10$ in Graph WaveNet; symmetric $E \in \mathbb{R}^{266 \times d}$ in AGCRN):
     $$A_{\text{adp}} = \text{Softmax}\!\left(\text{ReLU}\!\left(E_1 E_2^T\right)\right) \in [0, 1]^{266 \times 266}$$
   - **Key Advantage**: Unlike our 7 symmetric static matrices, $E_1 E_2^T$ is **asymmetric (directed)** — it can learn directional residential-origin → CBD-destination commuter dependencies end-to-end purely from boarding prediction gradients!
2. **Dynamic Time-Varying Spatial Attention Graph (`A_dyn(t)`)** *(used in `ASTGCN` Hybrid 4)*:
   - Recomputed dynamically for each mini-batch/window from live node activations $X$:
     $$S = V_s \cdot \sigma\!\left((X W_1) W_2 (W_3 X)^T + b_s\right), \qquad A_{\text{dyn}}(t) = \text{Softmax}(S)$$
   - **Key Advantage**: Adapts spatial edge importance hour-by-hour (e.g., emphasizing residential→office corridors at 08:00 AM vs. nightlife/entertainment corridors at 10:00 PM).

#### All `10` Graph Presets in `graph_loader.py` (Including All `5` Hybrids)

| Preset (`mode`) | Static `.npy` Files Loaded | Internal Graph Flag | Hybrid ID & Design Concept |
| :--- | :--- | :---: | :--- |
| **`none`** | `[]` | None | Non-graph baselines (`MLP`, `GRU`) or purely adaptive `AGCRN` |
| **`bin`** | `[A_bin]` | None | Unweighted physical baseline |
| **`type`** | `[A_type]` | None | Rail (`1.0`) vs. transfer (`0.6`) impedance graph |
| **`dist`** | `[A_dist]` | None | Primary Haversine Gaussian physical graph |
| **`sim_train`** | `[A_sim_train]` | None | Purely data-driven behavioral-twin graph |
| **`hybrid_dist_sim`** | `[A_dist, A_sim_train]` | None | **Hybrid 1 (Physical + Similarity)**: 100% interpretable local rail + city-wide functional twins; zero extra graph parameters. |
| **`hybrid_dist_adp`** | `[A_dist]` | `use_adaptive=True` | **Hybrid 2 (Physical + Adaptive)**: Anchors real Seoul topology with learned asymmetric OD flows (`Graph WaveNet` primary champion candidate). |
| **`hybrid_triple`** | `[A_dist, A_sim_train]` | `use_adaptive=True` | **Hybrid 3 (Triple-View)**: Combines physical proximity + explicit training twins + learned adaptive residuals (`~3×` spatial conv cost). |
| **`hybrid_dynamic`** | `[A_dist]` | `use_dynamic_attention=True` | **Hybrid 4 (Static + Dynamic Attention)**: Modulates `A_dist` with hour-by-hour `A_dyn(t)` attention maps (`ASTGCN`). |
| **`hybrid_multiphys`** | `[A_track, A_transfer, A_walk]` | None | **Hybrid 5 (Multi-Physical Decomposition)**: Separates rail, underground transfer, and surface walking into 3 parallel views with learned fusion weights (zero hand-guessed ratios!). |

#### Multi-Graph Fusion Mechanisms Supported Across Hybrids
1. **Early Static Blending**: $A_{\text{mix}} = \alpha A_1 + (1 - \alpha) A_2$ — simplest/fastest, fixed global mixing ratio.
2. **Parallel Multi-Graph Diffusion Convolution *(Primary Standard in Graph WaveNet Hybrids 1, 2, 3, 5)***: Applies separate learnable filter weights $W_{p, k}$ to each support matrix $P_p$ and sums the resulting representations: $\sum_{p} \sum_{k=0}^{K} P_p^k X W_{p, k}$.
3. **Attention / Gated Dynamic Modulation *(Used in ASTGCN Hybrid 4)***: Element-wise Hadamard modulation of Chebyshev spatial bases by dynamic attention $T_k(\tilde{L}) \odot A_{\text{dyn}}(t)$.

---

## 3. Part II: All STGNN Models & Benchmark Baselines

### 3.1 Complete 3-Axis STGNN Taxonomy & Model Interface Contract

Our modeling suite systematically covers **3 of the 4 major temporal STGNN paradigms** and **all 4 spatial graph paradigms** in spatio-temporal transit forecasting literature:

| Taxonomy Axis | Categories Included in Our Benchmark | Models Representing Each Category |
| :--- | :--- | :--- |
| **1. Temporal Engine** | **CNN / TCN-Based** *(parallel 1D causal / dilated convs)*<br>**RNN-Based** *(sequential GRU memory)*<br>**Attention / Transformer-Based** *(temporal + spatial attention)*<br>*(Neural ODEs e.g. STGODE excluded: discrete 1-hour bins make continuous ODE solvers unnecessary)* | `STGCN`, `Graph WaveNet`<br>`DCRNN`, `A3T-GCN`, `AGCRN`<br>`ASTGCN` |
| **2. Spatial Graph Mechanism** | **No Graph** *(independent stations)*<br>**Static Pre-Defined** *(physical or behavioral `.npy`)*<br>**Purely Adaptive** *(learned from scratch, zero map)*<br>**Hybrid Multi-Graph** *(static + similarity / adaptive / multi-physical)*<br>**Dynamic Time-Varying** *(recomputed per window)* | `Seasonal Naive`, `Shared MLP`, `Shared GRU`<br>`STGCN`, `A3T-GCN`, `DCRNN`<br>`AGCRN`<br>`Graph WaveNet` (`Hybrids 1, 2, 3, 5`)<br>`ASTGCN` (`Hybrid 4`) |
| **3. Graph Convolution Operator** | **Spectral / Symmetric GCN** (`norm="symmetric"`)<br>**Bidirectional Random-Walk Diffusion** (`norm="bidirectional"`)<br>**Attention-Modulated Spectral Conv** (`symmetric + A_dyn(t)`) | `STGCN`, `A3T-GCN`, `AGCRN`<br>`DCRNN`, `Graph WaveNet`<br>`ASTGCN` |

#### Mandatory Unified `nn.Module` Interface Contract
Every model class inside `src/models/<model_name>.py` obeys an identical tensor contract so all 9 architectures are trained and graded on the exact same Phase 3 DataLoaders and `metrics.py` scorecard ("Lock the Exam, Free the Model"):
- **Input `x`**: `torch.Tensor` of shape `(B, L=19, N=266, F=10)` (`F=9` during `use_alighting=False` ablation).
- **Static Supports**: Passed into `__init__` from `load_graphs(...)` and registered on GPU/CPU via `self.register_buffer(...)`.
- **Output `y_hat`**: `torch.Tensor` of shape `(B, H=19, N=266)` representing normalized future **Boarding** counts ONLY (accepts `horizon` in `model_kwargs` so `H=3` works seamlessly).

---

### 3.2 Targeted 19-Run Experimental Roadmap

Rather than brute-forcing `9 models × 10 graphs = 90` redundant runs, `PHASE4_MODELING_PLAN.md` executes a clean **15 Core Runs + 4 Champion Ablations = 19 Targeted Runs** across 6 parallel tracks:

| Track | Model Architecture | STGNN? | Graph Preset(s) & Norm | Run Count | `model_key`s | Hardware Profile |
| :---: | :--- | :---: | :--- | :---: | :--- | :--- |
| **0** | **Seasonal Naive (`7d`)** | No | `none` | `1` *(Done)* | `00_seasonal_naive` | CPU (`1s`) |
| **0** | **Shared MLP** (`src/models/mlp.py`) | No | `none` | `1` | `shared_mlp` | Laptop CPU/GPU |
| **0** | **Shared GRU** (`src/models/gru.py`) | No | `none` | `1` | `shared_gru` | Laptop GPU / Colab |
| **1** | **STGCN** | **Yes** | `bin`, `type`, `dist`, `sim_train` (`symmetric`) | `4` | `stgcn_bin`, `stgcn_type`, `stgcn_dist`, `stgcn_sim_train` | Laptop GPU / Colab |
| **2** | **A3T-GCN** + **AGCRN** | **Yes** | `dist` (`symmetric`) + `none` (`A_adp`) | `2` | `a3tgcn_dist`, `agcrn_adp` | Laptop GPU / Colab |
| **3** | **DCRNN** | **Yes** | `dist` (`bidirectional`) | `1` | `dcrnn_dist` | **Colab T4 / Kaggle** *(slowest)* |
| **4** | **Graph WaveNet** *(Champion Suite)* | **Yes** | `hybrid_dist_sim`, `hybrid_dist_adp`, `hybrid_triple`, `hybrid_multiphys` (`bidirectional`) | `4` | `gwnet_hybrid1`, `gwnet_hybrid2`, `gwnet_hybrid3`, `gwnet_hybrid5` | Laptop RTX 3050 Ti / Colab T4 |
| **5** | **ASTGCN** *(Hybrid 4)* | **Yes** | `hybrid_dynamic` (`symmetric` + `A_dyn(t)`) | `1` | `astgcn_hybrid4` | **Colab T4 (`15 GB`) / Kaggle** *(highest VRAM)* |
| **Stage 4** | **Champion Scientific Ablations** | **Yes** | Run on `#1` Winner (`No-Alighting`, `COVID w=1.0`, `COVID w=0.0`, `H=3`) | `4` | `09a..09d` | Laptop GPU / Colab |

---

### 3.3 Track 0: Non-Graph Baselines (Seasonal Naive, Shared MLP, Shared GRU)

#### Baseline 0: Seasonal Naive (`SeasonalNaive_7d`) — Verified Floor (`DONE`)
- **Rule**: Predicts the exact same station and operating slot from 7 days earlier: $\hat{Y}_{t+h, n} = Y_{t+h-133, n}$. Zero trainable parameters.
- **Verified Benchmark Floor (`results/00_seasonal_naive_scorecard.json`)**:

| Split | Windows | Overall MAE | Overall RMSE | Overall WAPE | Overall Accuracy (`100−WAPE`) | Overall $R^2$ | Overall sMAPE | Peak Rush MAE (`07–09` & `17–20`) | Peak Rush WAPE | Peak Under-Pred Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Val (`2023`)** | `6,917` | **`97.94`** | `327.70` | `11.79%` | `88.21%` | `90.57%` | `14.36%` | **`152.14`** | `11.77%` | `49.34%` |
| **Test (`2024–2025`)** | `13,871` | **`108.88`** | `367.03` | `12.66%` | `87.34%` | `88.76%` | `14.96%` | **`178.20`** | `13.49%` | `49.12%` |

*(Every learned baseline and STGNN must substantially beat `Val MAE = 97.94` / `Test MAE = 108.88`, especially during holidays and rush hours where 7-day-ago copy fails dramatically!)*

#### Baseline 1: Shared Residual MLP (`src/models/mlp.py` — `SharedMLP`)
- **Architecture**: Treats all `266` stations independently (`0` graph edges).
  1. Permutes & flattens each station's 19-hour history: `(B, 19, 266, 10) → (B, 266, 190)`.
  2. Concatenates a lightweight learnable per-station identity embedding `nn.Embedding(266, 16)` → `(B, 266, 206)` so the shared MLP knows each station's baseline scale without spatial message passing.
  3. Input projection: `Linear(206 → 256) → LayerNorm → GELU → Dropout(0.15)`.
  4. `2` Residual MLP Blocks: $h \leftarrow \text{GELU}(h + \text{LN}(\text{Linear}(\text{Dropout}(\text{GELU}(\text{LN}(\text{Linear}(h)))))))$.
  5. Direct multi-step head: `Linear(256 → 128) → LayerNorm → GELU → Dropout(0.15) → Linear(128 → 19)` → permuted to `(B, 19, 266)`.
- **Benchmark Role**: Establishes the non-sequential, non-graph deep learning accuracy floor.

#### Baseline 2: Shared Multi-Layer GRU (`src/models/gru.py` — `SharedGRU`)
- **Architecture**: Temporal-only recurrent baseline (`0` cross-station graph edges) sharing weights across all `266` stations.
  1. Concatenates per-station embedding `nn.Embedding(266, 16)` at every lookback step: `(B, 266, 19, 26)`.
  2. Flattens batch and node axes into `(B * 266, 19, 26)` and passes through a **2-layer `nn.GRU(input_size=26, hidden_size=128, dropout=0.15)`**.
  3. Extracts final hidden state `h_last` of shape `(B * 266, 128)`.
  4. Projects directly to all `19` future hours: `LayerNorm(128) → Linear(128 → 128) → GELU → Dropout(0.15) → Linear(128 → 19)` → reshaped to `(B, 19, 266)`.
- **Benchmark Role**: The **single most important scientific control**. Because `SharedGRU` captures full nonlinear temporal sequences per station with zero spatial edges, the error reduction from `SharedGRU` → STGNN isolates the **exact value added by graph structure**.

---

### 3.4 STGNN Type 1: STGCN (Spatio-Temporal Graph Convolutional Network)

- **Reference**: Yu et al., *Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting* (IJCAI 2018).
- **Assigned Track**: **STGNN Track 1** (`notebooks/03_STGCN.ipynb`, `src/models/stgcn.py`).
- **Core Paradigm**: **100% Convolutional (CNN + Spectral GCN)** — eliminates recurrent loops entirely so all `19` time steps are processed in parallel on GPU, making STGCN the fastest STGNN for controlled static-graph comparisons.

#### Mathematical Mechanics
STGCN stacks `2` **ST-Conv "Sandwich" Blocks**, each composed of:
$$\text{Temporal Gated Conv} \longrightarrow \text{Spatial Graph Conv} \longrightarrow \text{Temporal Gated Conv} + \text{Residual} + \text{LayerNorm/BatchNorm}$$

1. **Temporal Gated 1D Convolution (GLU-TCN)**:
   Slides a causal 1D convolution kernel of width $K_t$ (e.g., $K_t = 3$) along the `L = 19` time axis independently for every node, outputting $2C$ channels split into $[P, Q]$:
   $$\Gamma_{\mathcal{T}}(X) = (P + X_{\text{res}}) \odot \sigma(Q)$$
   where $\sigma(\cdot)$ is the sigmoid gate controlling which temporal patterns (e.g., rapid morning ramp-up vs. midday plateau) pass forward.
2. **Spatial Graph Convolution (Spectral / 1st-Order Chebyshev GCN)**:
   Operates across the `266` stations at each time step using symmetrically normalized static adjacency $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$ (or $K$-order Chebyshev polynomial $\sum_{k=0}^{K-1} T_k(\tilde{L}) H \Theta_k$):
   $$\Gamma_{\mathcal{S}}(H) = \text{ReLU}\!\left(\hat{A} H W_s + b_s\right)$$
3. **Output Projection Head**:
   Collapses the remaining temporal dimension into a station representation and projects directly via `1×1` Conv / Linear layers to `H = 19` future boarding slots: `(B, 19, 266)`.

#### Role in Our Benchmark (4-Way Static Graph Shootout)
Because STGCN is fast, deterministic, and purely reliant on a single pre-defined static graph (`norm="symmetric"`), it runs **4 controlled head-to-head experiments** (`stgcn_bin`, `stgcn_type`, `stgcn_dist`, `stgcn_sim_train`) to answer:
> *Among unweighted physical topology (`A_bin`), rail-vs-transfer impedance (`A_type`), Haversine distance decay (`A_dist`), and data-driven behavioral twins (`A_sim_train`), which single static graph yields the lowest Seoul Metro forecasting error?*

- **Strengths**: Ultra-fast parallel training, low VRAM (`< 2 GB`), stable gradients, ideal static ablation engine.
- **Limitations**: Fixed undirected spatial graph; cannot model asymmetric directional flows or time-varying rush-hour corridors.

---

### 3.5 STGNN Type 2: A3T-GCN (Attention Temporal Graph Convolutional Network)

- **Reference**: Bai et al., *A3T-GCN: Attention Temporal Graph Convolutional Network for Traffic Forecasting* (ISPRS IJGI 2021).
- **Assigned Track**: **STGNN Track 2A** (`notebooks/04_A3TGCN.ipynb`, `src/models/a3tgcn.py`).
- **Core Paradigm**: **Spatial GCN + Recurrent GRU + Global Temporal Soft Attention**.

#### Mathematical Mechanics
1. **Per-Step Spatial GCN Encoding**:
   At each historical time step $\tau \in \{1, \dots, 19\}$, a multi-layer GCN aggregates neighborhood features over symmetrically normalized `A_dist` ($\hat{A}_{\text{dist}}$):
   $$f(\hat{A}_{\text{dist}}, X_\tau) = \sigma\!\left(\hat{A}_{\text{dist}}\ \text{ReLU}(\hat{A}_{\text{dist}} X_\tau W_0) W_1\right)$$
2. **Graph-Conditioned GRU Recurrence (T-GCN Cell)**:
   Updates each station's hidden temporal state $h_\tau$ sequentially using graph-convolved inputs:
   $$u_\tau = \sigma\!\left(W_u [f(\hat{A}_{\text{dist}}, X_\tau), h_{\tau-1}] + b_u\right)$$
   $$r_\tau = \sigma\!\left(W_r [f(\hat{A}_{\text{dist}}, X_\tau), h_{\tau-1}] + b_r\right)$$
   $$c_\tau = \tanh\!\left(W_c [f(\hat{A}_{\text{dist}}, X_\tau), (r_\tau \odot h_{\tau-1})] + b_c\right)$$
   $$h_\tau = u_\tau \odot h_{\tau-1} + (1 - u_\tau) \odot c_\tau$$
3. **Global Temporal Attention Mechanism**:
   Instead of relying solely on the final hidden state $h_{19}$ (which can lose sharpness about morning peak arrivals 10 hours earlier), A3T-GCN scores all `19` historical hidden states $H = [h_1, \dots, h_{19}]$:
   $$e_\tau = w_a^T \tanh(W_a h_\tau + b_a), \qquad \alpha_\tau = \frac{\exp(e_\tau)}{\sum_{k=1}^{19} \exp(e_k)}, \qquad c_{\text{att}} = \sum_{\tau=1}^{19} \alpha_\tau h_\tau$$
   The attention-weighted context $c_{\text{att}} \in \mathbb{R}^{B \times 266 \times C}$ is projected directly to `(B, 19, 266)`.

#### Role in Our Benchmark
- **Run**: `a3tgcn_dist` (`mode="dist"`, `norm="symmetric"`).
- **Research Question**: Does combining RNN memory with global temporal attention over all 19 past hours significantly reduce **Peak Rush-Hour MAE** (e.g., attending back to 08:00 AM alighting spikes when forecasting 18:00 PM outbound boardings)?
- **Strengths**: Explicit temporal interpretability (attention weights $\alpha_\tau$ show which past hours drive rush-hour forecasts); directly addresses long-range within-day boomerang effects.
- **Limitations**: Slower than CNN-based STGCN due to 19 sequential GRU steps; spatial graph remains static and undirected (`A_dist`).

---

### 3.6 STGNN Type 3: DCRNN (Diffusion Convolutional Recurrent Neural Network)

- **Reference**: Li et al., *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting* (ICLR 2018).
- **Assigned Track**: **STGNN Track 3 (Dedicated)** (`notebooks/05_DCRNN.ipynb`, `src/models/dcrnn.py`).
- **Core Paradigm**: **Bidirectional Random-Walk Graph Diffusion + Seq2Seq (Encoder–Decoder) GRU with Scheduled Sampling**.

#### Mathematical Mechanics
1. **Bidirectional $K$-Step Diffusion Convolution**:
   Models transit flow as a bidirectional random walk over the metro graph using `graph_loader.py`'s `norm="bidirectional"` supports $P_{\text{fwd}} = D_{\text{out}}^{-1} A_{\text{dist}}$ (downstream transition) and $P_{\text{bwd}} = D_{\text{in}}^{-1} A_{\text{dist}}^T$ (upstream transition):
   $$X \star_{\mathcal{G}} f_\theta = \sum_{k=0}^{K-1} \left(\theta_{k, 1} P_{\text{fwd}}^k + \theta_{k, 2} P_{\text{bwd}}^k\right) X$$
   Even when raw $A_{\text{dist}}$ is symmetric, $P_{\text{fwd}}$ and $P_{\text{bwd}}$ learn **separate parameter tensors** ($\theta_{k,1} \neq \theta_{k,2}$) across multi-hop diffusion orders $k = 0, 1, \dots, K-1$ (typically $K = 2$), allowing asymmetric directional flow weighting along commuter corridors!
2. **Diffusion Convolutional GRU (DCGRU)**:
   Replaces every standard linear transformation inside GRU gates with Diffusion Convolution ($\star_{\mathcal{G}}$):
   $$r^{(t)} = \sigma\!\left(\Theta_r \star_{\mathcal{G}} [X^{(t)}, H^{(t-1)}] + b_r\right)$$
   $$u^{(t)} = \sigma\!\left(\Theta_u \star_{\mathcal{G}} [X^{(t)}, H^{(t-1)}] + b_u\right)$$
   $$C^{(t)} = \tanh\!\left(\Theta_C \star_{\mathcal{G}} [X^{(t)}, (r^{(t)} \odot H^{(t-1)})] + b_C\right)$$
   $$H^{(t)} = u^{(t)} \odot H^{(t-1)} + (1 - u^{(t)}) \odot C^{(t)}$$
3. **Encoder–Decoder Seq2Seq + Scheduled Sampling**:
   - **Encoder**: Processes all `L = 19` historical hours into a final spatio-temporal context state.
   - **Decoder**: Generates `H = 19` future hours step-by-step (`38` total sequential DCGRU steps per batch). During training, **Scheduled Sampling** feeds the true target $Y_{t+h-1}$ with decaying probability $\epsilon_i = \frac{\tau}{\tau + \exp(i / \tau)}$ and the model's own prediction $\hat{Y}_{t+h-1}$ with probability $1 - \epsilon_i$, bridging train–inference mismatch.

#### Role in Our Benchmark
- **Run**: `dcrnn_dist` (`mode="dist"`, `norm="bidirectional"`).
- **Hardware & Runtime Profile**: **Slowest model in the entire benchmark (`~5–10×` slower per epoch than STGCN / Graph WaveNet)** due to 38 sequential multi-hop diffusion steps inside PyTorch loops → assigned its own dedicated track on **Colab T4 / Kaggle GPU** with `fp16` AMP and gradient clipping (`max_norm=5.0`).
- **Research Question**: Does classic directional Seq2Seq diffusion outperform direct parallel multi-step architectures (`STGCN`, `Graph WaveNet`), or does 19-step autoregressive decoding suffer more horizon drift at `+12h..+19h`?

---

### 3.7 STGNN Type 4: AGCRN (Adaptive Graph Convolutional Recurrent Network)

- **Reference**: Bai et al., *Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting* (NeurIPS 2020).
- **Assigned Track**: **STGNN Track 2B** (`notebooks/06_AGCRN.ipynb`, `src/models/agcrn.py`).
- **Core Paradigm**: **Zero-Manual-Topology Purely Adaptive STGNN** combining **Data-Adaptive Graph Generation (DAGG)** and **Node-Adaptive Parameter Learning (NAPL)** inside a recurrent GRU.

#### Mathematical Mechanics
AGCRN receives **`mode="none"`** (zero static `.npy` matrices!) and introduces a trainable node embedding dictionary $E \in \mathbb{R}^{266 \times d}$ (e.g., $d = 10$):

1. **Data-Adaptive Graph Generation (DAGG)**:
   Infers the normalized spatial graph directly from inner products of learned station embeddings:
   $$\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} \approx \text{Softmax}\!\left(\text{ReLU}\!\left(E E^T\right)\right)$$
   This automatically discovers both physical neighborhoods and hidden functional twins end-to-end without manual rail maps.
2. **Node-Adaptive Parameter Learning (NAPL)**:
   Standard GCNs force all `266` stations to share a single transformation matrix $W \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$, even though `Gangnam` (massive evening boarding hub) and `Suraksan` (morning residential origin) have opposite temporal–spatial patterns. Giving every node its own unconstrained $W_n$ would explode parameters ($266 \times C_{\text{in}} \times C_{\text{out}}$) and overfit. NAPL solves this via low-rank factorization using the same station embedding $E$:
   $$W_{\mathcal{G}} = E \cdot W_{\text{pool}} \in \mathbb{R}^{266 \times C_{\text{in}} \times C_{\text{out}}}, \qquad b_{\mathcal{G}} = E \cdot b_{\text{pool}} \in \mathbb{R}^{266 \times C_{\text{out}}}$$
   where $W_{\text{pool}} \in \mathbb{R}^{d \times C_{\text{in}} \times C_{\text{out}}}$ is a shared basis pool of $d$ latent patterns. The resulting Node-Adaptive Graph Convolution is:
   $$Z = \left(I_N + \text{Softmax}(\text{ReLU}(E E^T))\right) X (E \cdot W_{\text{pool}}) + E \cdot b_{\text{pool}}$$
3. **Recurrent Encoder + Direct Multi-Step Head**:
   Embeds DAGG + NAPL inside stacked GRU layers across the `19` lookback hours, then projects the final hidden representation via `1×1` Conv directly to `H = 19` future hours (`(B, 19, 266)`).

#### Role in Our Benchmark
- **Run**: `agcrn_adp` (`mode="none"` + internal learned `A_adp`).
- **Research Question**: *How close can a completely map-free, purely learned STGNN get to models given exact Seoul Metro physical maps (`A_dist`, `A_track`, `A_transfer`)?* Its learned $E E^T$ matrix can also be exported post-training to inspect which real Seoul corridors the model discovered purely from ridership data!

---

### 3.8 STGNN Type 5: Graph WaveNet (Multi-Graph Hybrid Champion Suite)

- **Reference**: Wu et al., *Graph WaveNet for Deep Spatial-Temporal Graph Modeling* (IJCAI 2019).
- **Assigned Track**: **STGNN Track 4 — Primary Champion Candidate Suite** (`notebooks/07_GraphWaveNet.ipynb`, `src/models/graph_wavenet.py`).
- **Core Paradigm**: **Parallel Dilated Causal 1D TCN (WaveNet) + Multi-Support Bidirectional Diffusion + Asymmetric Self-Adaptive Graph (`A_adp`)**.

#### Architectural & Mathematical Mechanics
```mermaid
flowchart LR
    IN["Input X\n(B, 19, 266, 10)"] --> PROJ["Permute & 1x1 Start Conv\n(B, C, 266, 19)"]
    PROJ --> BLK["Stacked ST-WaveNet Layers (4 Blocks x 2 Layers)\nDilation d = 1, 2, 1, 2, 1, 2, 4"]

    subgraph LAYER["Inside Each ST-WaveNet Layer"]
        TCN["Gated Dilated Causal 1D Conv\ntanh(Conv_f(X)) * sigmoid(Conv_g(X))"]
        GCN["Parallel Multi-Graph Diffusion\nSum over static supports P_fwd, P_bwd\n+ Asymmetric A_adp = Softmax(ReLU(E1 E2^T))"]
        RES["Residual Add + BatchNorm"]
        TCN --> GCN --> RES
    end

    BLK --> SKIP["Skip Connections (1x1 Conv)\nSummed Across All Layers"]
    SKIP --> HEAD["ReLU -> 1x1 Conv -> ReLU -> 1x1 Conv\nDirect 19-Slot Projection"]
    HEAD --> OUT["Output Y_hat\n(B, 19, 266) Boarding"]
```

1. **Gated Dilated Causal 1D Temporal Convolution (WaveNet TCN)**:
   Replaces slow RNNs with stacked causal 1D convolutions using exponentially growing dilation factors $d \in \{1, 2, 1, 2, 1, 2, 4\}$ (so the receptive field spans the entire `L = 19` operating day in ~7–8 parallel layers):
   $$h = \tanh\!\left(\Theta_f \star_d X + b_f\right) \odot \sigma\!\left(\Theta_g \star_d X + b_g\right)$$
   - `tanh` acts as the temporal feature filter; `sigmoid` acts as the information gate.
   - 100% parallel across all 19 time steps → fast training even on a `4 GB` RTX 3050 Ti or Colab T4!
2. **Parallel Multi-Graph Diffusion + Asymmetric Self-Adaptive Matrix (`A_adp`)**:
   At every layer, Graph WaveNet executes $K$-order diffusion (typically $K = 2$) simultaneously over **every support matrix** $P \in \mathcal{P}$:
   $$Z = \sum_{P \in \mathcal{P}} \sum_{k=0}^{K} P^k H W_{P, k}$$
   When `graphs["use_adaptive"] == True`, Graph WaveNet dynamically appends an asymmetric learned graph:
   $$A_{\text{adp}} = \text{Softmax}\!\left(\text{ReLU}\!\left(E_1 E_2^T\right)\right), \qquad E_1, E_2 \in \mathbb{R}^{266 \times 10}$$
   Because $E_1 \neq E_2$, $A_{\text{adp}}[i, j] \neq A_{\text{adp}}[j, i]$ — explicitly capturing directional **Origin → Destination commuter flows**!
3. **Multi-Scale Skip Aggregation & Direct 1-Day Head**:
   Every layer emits a `1×1` skip tensor into an accumulator $\sum_\ell S_\ell$, combining short-range (`1–2h` immediate momentum) and full-day (`19h` morning-to-evening boomerang) features simultaneously, followed by `ReLU → Conv2d(skip → end) → ReLU → Conv2d(end → 19)` → `(B, 19, 266)` with zero autoregressive drift.

#### All `4` Hybrid Experiments Run on Graph WaveNet (Track 4)

| Run Key | Hybrid Name | `graph_mode` (`norm="bidirectional"`) | Total Supports in $\mathcal{P}$ | Scientific Hypothesis Tested |
| :--- | :--- | :--- | :---: | :--- |
| **`gwnet_hybrid1`** | **Hybrid 1: Physical + Similarity** | `hybrid_dist_sim` (`A_dist` + `A_sim_train`) | `4` (`P_fwd, P_bwd` × 2) | Does combining local rail proximity with static training-only behavioral twins outperform single static graphs while remaining 100% interpretable? |
| **`gwnet_hybrid2`** | **Hybrid 2: Physical + Adaptive** *(Favorite)* | `hybrid_dist_adp` (`A_dist` + learned `A_adp`) | `3` (`P_fwd, P_bwd` + `A_adp`) | Does pairing exact Seoul Metro physical topology with end-to-end asymmetric `A_adp` deliver #1 overall & rush-hour accuracy? |
| **`gwnet_hybrid3`** | **Hybrid 3: Triple-View** | `hybrid_triple` (`A_dist` + `A_sim_train` + `A_adp`) | `5` (`P_fwd, P_bwd` × 2 + `A_adp`) | Does fusing all three views maximize accuracy, or does `A_adp` absorb `A_sim_train` redundantly at `~3×` spatial compute cost? |
| **`gwnet_hybrid5`** | **Hybrid 5: Multi-Physical** | `hybrid_multiphys` (`A_track` + `A_transfer` + `A_walk`) | `6` (`P_fwd, P_bwd` × 3) | Does decomposing physical transit into separate rail, underground transfer, and 500 m street-walk diffusion channels beat hand-weighted `A_type`/`A_dist`? |

---

### 3.9 STGNN Type 6: ASTGCN / Dynamic Spatial-Temporal Attention (Hybrid 4)

- **Reference**: Guo et al., *Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting* (AAAI 2019).
- **Assigned Track**: **STGNN Track 5 (Dedicated)** (`notebooks/08_ASTGCN_Dynamic.ipynb`, `src/models/astgcn.py`).
- **Core Paradigm**: **Static Physical Topology + Dynamic Time-Varying Spatial Attention (`A_dyn(t)`) + Temporal Attention + Chebyshev GCN**.

#### Mathematical Mechanics
Each ASTGCN block applies **four sequential mechanisms**:

1. **Dynamic Spatial Attention (`A_dyn(t)`)**:
   Computes a live `266 × 266` attention matrix $S'$ conditioned on the current input window's station features $X \in \mathbb{R}^{B \times N \times C \times L}$:
   $$S = V_s \cdot \sigma\!\left((X W_1) W_2 (W_3 X)^T + b_s\right), \qquad S'_{i, j} = \frac{\exp(S_{i, j})}{\sum_{k=1}^{N} \exp(S_{i, k})}$$
   Unlike static `A_dist` or fixed `A_adp`, $S'$ **changes dynamically for every sample/hour** — learning different spatial interaction graphs for 08:00 AM weekday commutes, 18:00 PM outbound rushes, and 22:00 PM Friday nightlife.
2. **Temporal Self-Attention**:
   Computes a `19 × 19` temporal correlation matrix $E'$ across the lookback slots so each hour dynamically attends to relevant prior hours within the day:
   $$E = V_e \cdot \sigma\!\left((X^T U_1) U_2 (U_3 X) + b_e\right), \qquad E'_{i, j} = \frac{\exp(E_{i, j})}{\sum_{k=1}^{L} \exp(E_{i, k})}$$
3. **Attention-Modulated Chebyshev Graph Convolution (`Hybrid 4: A_dist + A_dyn(t)`)**:
   Modulates the $K$-order Chebyshev polynomial basis of the symmetrically normalized physical graph `A_dist` ($\tilde{L}$) element-wise by the dynamic spatial attention map $S'$:
   $$g_\theta \star_{\mathcal{G}} X = \sum_{k=0}^{K-1} \theta_k \left(T_k(\tilde{L}) \odot S'\right) X$$
   This guarantees that spatial aggregation respects real Seoul Metro connectivity while dynamically reweighting edges per hour!
4. **Standard Temporal Convolution + Residual + Direct 19-Slot Head**:
   Applies 2D/1D temporal convolution along the time axis with residual connection and projects directly to `(B, 19, 266)`.

#### Role in Our Benchmark & Hardware Profile
- **Run**: `astgcn_hybrid4` (`mode="hybrid_dynamic"`, `norm="symmetric"`).
- **Hardware & VRAM Bottleneck**: Constructing per-sample/per-step `266 × 266` attention matrices (`(B, 19, 266, 266)` / `(B, 266, 266)`) consumes the **highest GPU VRAM** of all models → dedicated Track 5 trained on **Colab T4 (`15 GB` VRAM) / Kaggle** using `batch_size = 32`, `lr = 5e-4`, and `fp16` AMP.
- **Research Question**: Does hour-by-hour dynamic graph reweighting (`Hybrid 4`) improve accuracy over statically-adaptive `Graph WaveNet` (`Hybrid 2`), and what temporal regime shifts do the learned attention heatmaps reveal?

---

### 3.10 Training Loss, Evaluation Scorecard & Scientific Ablation Protocol

#### Shared COVID-Weighted Training Loss (`src/models/metrics.py` — `COVIDWeightedLoss`)
All models minimize a COVID-weighted **Huber Loss** (default `huber_delta = 1.0`; `"mae"` also supported) on normalized boarding predictions $\hat{Y}_{\text{norm}}, Y_{\text{norm}} \in \mathbb{R}^{B \times H \times 266}$:
$$\mathcal{L} = \frac{\sum_{b=1}^{B} \sum_{h=1}^{H} \sum_{n=1}^{266} W_{b, h} \cdot \ell_{\delta}\!\left(\hat{Y}_{b, h, n} - Y_{b, h, n}\right)}{\max\!\left(\epsilon,\ \sum_{b=1}^{B} \sum_{h=1}^{H} \sum_{n=1}^{266} W_{b, h}\right)}$$
where $\ell_{\delta}(e) = \frac{1}{2}e^2$ if $|e| \le \delta$ else $\delta(|e| - \frac{1}{2}\delta)$, and $W_{b, h}$ maps frozen `covid_tier.npy` in RAM (`0 → 1.0` Normal, `1 → 0.3` Peak COVID `2020-02..2021-12`, `2 → 0.6` Early-2022 Recovery `2022-01..2022-05`).
- **Why Huber Loss?** Smooth quadratic gradients near zero yield crisp convergence, while linear penalty on large errors prevents massive `Gangnam` rush-hour outliers (`~26,951/hr`) from exploding gradients like raw MSE.

#### Inverse Scaling & Complete Fleet-Minimization Scorecard (`evaluate_predictions`)
Before computing any evaluation metric, predictions are converted back to **real passenger counts** and clamped non-negative (`inverse_scale_boarding`):
$$\hat{y}_{\text{passengers}} = \max\!\left(0,\ \hat{y}_{\text{norm}} \cdot 1151.5229 + 882.6975\right)$$

Every model exports a standardized JSON scorecard (`results/<run>_scorecard.json`) reporting **7 metrics across 3 operational views**:
1. **7 Core Metrics**:
   - **MAE** (Mean Absolute Error, real passengers/station/hour) — *Primary early-stopping & champion selection metric on Val (2023)*
   - **RMSE** (Root Mean Squared Error, penalizes severe rush-hour misses)
   - **WAPE (%)** (Weighted Absolute Percentage Error): $\frac{\sum |y - \hat{y}|}{\sum |y|} \times 100\%$ *(safe around late-night zeros unlike raw MAPE)*
   - **Accuracy (%)**: $\max(0,\ 100 - \text{WAPE}\%)$
   - **$R^2$ (%)**: Coefficient of determination $(1 - \frac{\sum (y - \hat{y})^2}{\sum (y - \bar{y})^2}) \times 100\%$
   - **sMAPE (%)**: Symmetric Mean Absolute Percentage Error $\frac{100}{M} \sum \frac{2|y - \hat{y}|}{|y| + |\hat{y}| + 10^{-6}}$
   - **Under-Prediction Rate (%)**: $\text{mean}(\hat{y} < y) \times 100\%$ *(fleet-critical safety indicator: under-predicting rush hour causes train overcrowding)*
2. **Multi-Horizon Breakdown**: `+1h`, `+2h`, `+3h`, `+6h`, `+12h`, `+19h`, and Full-Day Overall Average (computed from one trained model).
3. **Fleet-Critical Rush-Hour Breakdown**:
   - **Morning Rush**: Canonical Slots `2–3` (`07:00–09:00`)
   - **Evening Rush**: Canonical Slots `12–14` (`17:00–20:00`)
   - **Combined Peak Rush**: Slots `{2, 3, 12, 13, 14}`

#### Stage 4 Scientific Ablations (Executed on the `#1` Champion Model)

| Ablation ID | Toggle Changed in `create_dataloaders(...)` | Decision Validated | Scientific Claim Proven |
| :---: | :--- | :---: | :--- |
| **Abl 1** | `use_alighting=False` (`F=9`) vs. `True` (`F=10`) | **D6** | Exact boarding MAE & rush-hour gain contributed by past `Alighting`. |
| **Abl 2** | `covid_weight=1.0` (unweighted) vs. `(0.3, 0.6)` | **D3** | Proves down-weighting COVID lockdowns prevents distortion of normal `2024–2025` forecasts. |
| **Abl 3** | `covid_weight=0.0` (hard-dropped COVID loss) vs. `(0.3, 0.6)` | **D3 / R5** | Proves partial retention (`0.3, 0.6`) beats complete deletion by exposing lower-ridership regimes. |
| **Abl 4** | `horizon=3` (`3h` specialist) vs. `horizon=19` (1-day direct) | **D9** | Quantifies accuracy tradeoff on `+1h..+3h` vs. full-day direct forecasting capability. |

---

## 4. Part III: All 10 Input Features (Channel-by-Channel Deep Dive)

### 4.1 Canonical 19-Slot Operating Day, Splits & Memory-Efficient Storage

#### Why `19` Canonical Operating Slots Per Day (Not `24`)?
Seoul Metro suspends regular passenger service overnight (~`01:00–05:00`) for track maintenance. Across `2011–2025`, the raw translated CSVs exhibit minor boundary naming differences (`05:00-06:00` vs. `Before 06:00`, `00:00-01:00` vs. `After 24:00`, and `2021` already having `19` bins where `23:00-24:00` + `After 24:00` were merged into `After 23:00`). `src/data/build_stgnn_dataset.py` unifies every year (`2011–2025`) into the exact same **19 uniform hourly operating slots**:

| Slot Index | Canonical Time Window | Raw CSV Mapping Across `2011–2025` | Operational Regime |
| :---: | :--- | :--- | :--- |
| **`0`** | `Before 06:00` | `05:00-06:00` (`2011–2018`) or `Before 06:00` (`2019–2025`) | First opening trains |
| **`1`** | `06:00–07:00` | `06:00-07:00` | Early commuter ramp-up |
| **`2`** | **`07:00–08:00`** | `07:00-08:00` | **Morning Peak Rush Hour (Fleet-Critical)** |
| **`3`** | **`08:00–09:00`** | `08:00-09:00` | **Morning Peak Rush Hour (Fleet-Critical)** |
| **`4 – 11`** | `09:00–17:00` *(8 hourly slots)* | `09:00-10:00` .. `16:00-17:00` | Midday, lunch & afternoon baseline |
| **`12`** | **`17:00–18:00`** | `17:00-18:00` | **Evening Peak Rush Hour (Fleet-Critical)** |
| **`13`** | **`18:00–19:00`** | `18:00-19:00` | **Evening Peak Rush Hour (Fleet-Critical)** |
| **`14`** | **`19:00–20:00`** | `19:00-20:00` | **Evening Peak Rush Hour (Fleet-Critical)** |
| **`15 – 17`** | `20:00–23:00` *(3 hourly slots)* | `20:00-21:00` .. `22:00-23:00` | Evening leisure & nightlife wind-down |
| **`18`** | `After 23:00` | `After 23:00` (`2021`) OR `23:00-24:00 + After 24:00` (`2011–2016, 2019–2020, 2022–2025`) OR `23:00-24:00 + 00:00-01:00` (`2017–2018`) | Closing trains before overnight shutdown *(Jan–May `2022` curfew NaNs filled as `0.0`)* |

- **Exact Time-Unit Conversions**: `1 slot = 1 hour` | `19 slots = 1 operating day` | `133 slots = 7 × 19 = 1 full week`.
- **Exact Chronological Split Arithmetic**:
  - **Train (`2011–2022`)**: `9×365 + 3×366` (`2012, 2016, 2020` leap) = **`4,383` days** × `19` = **`83,277` steps** (`t = 0 .. 83,276`, `80.0%`)
  - **Validation (`2023`)**: **`365` days** × `19` = **`6,935` steps** (`t = 83,277 .. 90,211`, `6.7%`)
  - **Test (`2024–2025`)**: `366 + 365` (`2024` leap) = **`731` days** × `19` = **`13,889` steps** (`t = 90,212 .. 104,100`, `13.3%`)
  - **Total (`2011–2025`)**: **`5,479` days** = **`104,101` steps** (`t = 0 .. 104,100`).

#### Memory-Efficient Split Tensor Storage vs. Lazy On-the-Fly Broadcasting
Pre-materializing all `10` features across all `104,101 × 266` station-hours (or pre-saving overlapping sliding windows) would consume `~1.1 GB` to `~40 GB` on disk. Instead, Phase 3 stores compact frozen arrays in `processed/dataset/` (`~225 MB` total) and broadcasts the `7` shared calendar/regime channels across all `266` nodes on the fly inside `SeoulMetroDataset.__getitem__`:

| Stored Artifact | Shape & Dtype | Disk Size | SHA-256 Verified? | Contents |
| :--- | :--- | :---: | :---: | :--- |
| `flows.npy` | `(104101, 266, 2)` `float32` | `221.5 MB` | Yes | Raw `[Boarding, Alighting]` passenger counts (Z-scored in RAM via `scaler_stats.json`) |
| `time_feats.npy` | `(104101, 7)` `float32` | `2.9 MB` | Yes | `[hour_sin, hour_cos, dow_sin, dow_cos, is_weekend, is_kr_holiday, is_covid_restriction]` |
| `covid_tier.npy` | `(104101,)` `int8` | `104 KB` | Yes | Calendar regime tiers (`0`=Normal, `1`=Peak COVID, `2`=Early-2022 Recovery) |
| `slot_indices.npy` | `(104101,)` `int8` | `104 KB` | Yes | Canonical slot index `0..18` for rush-hour evaluation |
| `timestamps.npy` | `(104101,)` `<U13` | `5.4 MB` | — | Human-readable `'YYYY-MM-DD|SS'` labels for diagnostic plots |

---

### 4.2 Master Summary Table of All 10 Input Feature Channels

Every input window `x` delivered by `create_dataloaders(...)` has exact shape **`(B, L=19, N=266, F=10)`** (`float32`), with channels ordered strictly `0` through `9`:

| Feature # | Tensor Index | Exact Channel Name | Feature Group | Varies by Station? | Normalization / Encoding | Value Range / Key Verified Stats | Source File(s) | Optional Toggle |
| :-: | :-: | :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| **1** | **`0`** | **`boarding`** | Historical Flow | **Yes** (`266`) | Global Train-only Z-score | $\mu = 882.70,\ \sigma = 1151.52$ (raw `[0, ~26,951]`) | `flows.npy[:, :, 0]` | Always ON |
| **2** | **`1`** | **`alighting`** | Historical Flow (Aux) | **Yes** (`266`) | Global Train-only Z-score | $\mu = 882.33,\ \sigma = 1207.28$ (past `≤ t−1` ONLY) | `flows.npy[:, :, 1]` | `use_alighting` |
| **3** | **`2`** | **`boarding_last_week`** | Weekly Lag Flow | **Yes** (`266`) | Global Train-only Z-score (`t−133`) | Same scaling as Ch `0`; exact slot 7 days earlier | `flows.npy[s-133, :, 0]` | `use_weekly_lag` |
| **4** | **`3`** | **`hour_sin`** | Cyclical Time | Broadcast | $\sin(2\pi \cdot \text{slot} / 19)$ | `[-0.9966, +0.9966]` (`19`-slot circle) | `time_feats.npy[:, 0]` | Always ON |
| **5** | **`4`** | **`hour_cos`** | Cyclical Time | Broadcast | $\cos(2\pi \cdot \text{slot} / 19)$ | `[-0.9864, +1.0000]` (`19`-slot circle) | `time_feats.npy[:, 1]` | Always ON |
| **6** | **`5`** | **`dow_sin`** | Cyclical Time | Broadcast | $\sin(2\pi \cdot \text{dow} / 7)$ | `[-0.9749, +0.9749]` (`7`-day circle) | `time_feats.npy[:, 2]` | Always ON |
| **7** | **`6`** | **`dow_cos`** | Cyclical Time | Broadcast | $\cos(2\pi \cdot \text{dow} / 7)$ | `[-0.9010, +1.0000]` (`7`-day circle) | `time_feats.npy[:, 3]` | Always ON |
| **8** | **`7`** | **`is_weekend`** | Calendar Regime | Broadcast | Binary indicator (`dow >= 5`) | `{0.0, 1.0}` (`Sat/Sun = 1.0`, `~28.6%` of steps) | `time_feats.npy[:, 4]` | Always ON |
| **9** | **`8`** | **`is_kr_holiday`** | Calendar Regime | Broadcast | Binary indicator (Calendarific KR) | `{0.0, 1.0}` (`256` days = `4,864` slots = `4.67%`) | `time_feats.npy[:, 5]` | Always ON |
| **10** | **`9`** | **`is_covid_restriction`** | Structural Regime | Broadcast | Binary indicator (`covid_tier > 0`) | `{0.0, 1.0}` (`851` days = `16,169` slots = `15.53%`) | `time_feats.npy[:, 6]` | Always ON |

---

### 4.3 Group A — Station-Specific Historical Flow Features (Channels 0–2)

#### Feature 1 (Channel `0`): `boarding` — Past Observed Passenger Onboarding Counts
- **What It Measures**: The actual number of passengers tapping in and boarding subway trains at station $n \in \{0..265\}$ during each of the `19` consecutive past operating hours $\tau \in \{t-19, \dots, t-1\}$.
- **Data Cleaning Applied**:
  - Unified across all 15 annual CSVs (`2011–2025`), strictly filtering `Type == "boarding"` and aligning to `station_index.json`.
  - Repaired the single blank `Station No` row (`2022-08-31`, `Gwangmyeongsageori`, `Boarding` → `Station No = 2750`).
  - Filled Jan 1 – May 31, `2022` post-midnight COVID curfew NaNs in `After 24:00` (`82,346` rows across Boarding+Alighting) with `0.0` before summing into `slot_18` (`After 23:00`).
  - Asserted zero remaining `NaN`s, zero negative counts, and exact day counts for every normal (`365`) and leap (`366`) year.
- **Exact Scaling Formula (Leakage-Free Global Z-Score)**:
  $$x^{(0)}_{\tau, n} = \frac{\text{Boarding}_{\tau, n} - \mu_B}{\sigma_B}, \qquad \mu_B = 882.697473,\quad \sigma_B = 1151.522851$$
  Computed strictly on Train slice `flows[0 : 83277, :, 0]` (`2011–2022` ONLY) in `fit_train_only_scaler(...)` with a hard leakage guard raising `ValueError` if any `2023–2025` step enters.
- **Why Global Standardization (Not Per-Station Z-Score)?**
  Raw hourly boardings span over 3 orders of magnitude (`~10` late night at outer stops to `~26,951` evening rush at `Gangnam`). Per-station normalization would erase station importance, making a `+1σ` jump at a tiny station look mathematically identical to a `+1σ` jump at `Gangnam` during graph convolution! Global Z-score stabilizes neural gradients while preserving true relative station ridership magnitudes across neighbors.
- **Role in Prediction**: Primary autoregressive signal describing immediate momentum (last 1–3 hours) and full-day trajectory (last 19 hours). Future values of Channel `0` (`flows_norm[t : t+19, :, 0]`) constitute the **sole ground-truth target `Y`**.

---

#### Feature 2 (Channel `1`): `alighting` — Past Observed Passenger Alighting Counts (Auxiliary Signal)
- **What It Measures**: The actual number of passengers exiting subway trains at station $n$ during past operating hours $\tau \in \{t-19, \dots, t-1\}$.
- **Strict Non-Leakage Rule (`R9`)**: Only **historical observed `Alighting` (`≤ t−1`)** enters input `X`. Future `Alighting` (`≥ t`) is **never** used as an input and is **never** predicted in `Y` — eliminating recursive forecasting failure (`R12`) while preserving 100% real-time deployability.
- **Exact Scaling Formula (Global Train-Only Z-Score)**:
  $$x^{(1)}_{\tau, n} = \frac{\text{Alighting}_{\tau, n} - \mu_A}{\sigma_A}, \qquad \mu_A = 882.332320,\quad \sigma_A = 1207.280005$$
  *(Domain sanity insight: $\mu_A \approx \mu_B$ (`882.33` vs. `882.70`) reflects macro conservation of subway trips inside Lines 1–8, while $\sigma_A > \sigma_B$ (`1207.28` vs. `1151.52`) reflects sharper spatial concentration of morning arrivals into central employment districts compared to dispersed residential departures!)*
- **4 Physical Transit Mechanisms Explaining Why Past Alighting Boosts Future Boarding**:
  1. **Boomerang / Office Accumulation Effect**: Almost every commuter who *alights* at `Gangnam`, `Yeouido`, `Gasan Digital Complex`, or `Jonggak` between `07:00–09:00` becomes a guaranteed *boarding* passenger at that exact station 8–10 hours later (`17:00–20:00`). Measuring morning inflow directly estimates the office population waiting to leave!
  2. **Unscheduled Event & Concert Radar**: Calendar features (`is_weekend`, `is_kr_holiday`) cannot anticipate an unscheduled K-pop concert, baseball game, or protest at `Sports Complex`, `World Cup Stadium`, or `City Hall`. A sudden abnormal `Alighting` surge 2–3 hours prior acts as an instantaneous early-warning sensor for the massive post-event `Boarding` spike.
  3. **2–4 Hour Retail & Leisure Return Waves**: Visitors alighting at `Hongik Univ.`, `Myeong-dong`, or `Jamsil` typically spend 2–4 hours shopping/dining before boarding outbound trains.
  4. **Transfer-Hub & Corridor Spillover**: Heavy alighting on Line 2 at `DDP` or `Sindorim` feeds cross-line boarding surges on intersecting lines via `A_transfer` and `A_dist`.
- **Ablation Support**: Toggled via `use_alighting=True/False` (`F=10` vs. `F=9`) for Stage 4 **Ablation 1 (`D6`)**.

---

#### Feature 3 (Channel `2`): `boarding_last_week` — 7-Day Weekly Lag Boarding (`t − 133`)
- **What It Measures**: Normalized `Boarding` count at the **exact same station $n$ and exact same operating slot exactly 7 calendar days earlier** (`WEEKLY_LAG_STEPS = 7 × 19 = 133` slots prior).
- **Exact Formula & Slicing**:
  For a forecast starting at time $t$ with past lookback window $[s_0, s_1) = [t - 19, t)$, Channel `2` slices:
  $$x^{(2)}_{\tau, n} = x^{(0)}_{\tau - 133, n} = \frac{\text{Boarding}_{\tau - 133, n} - \mu_B}{\sigma_B}, \qquad \tau \in \{t-19, \dots, t-1\}$$
  i.e., `flows_norm[t - 152 : t - 133, :, 0:1]`.
- **Why Weekly Lag Is Indispensable**:
  1. **Cross-Regime Day Transitions**: A 19-hour lookback (`L = 19`) only observes *yesterday*. When forecasting Saturday morning (`t`), yesterday was Friday (a massive weekday rush!), so Channel `0` looks completely different from today's upcoming demand. Channel `2` immediately hands the STGNN **last Saturday's exact station-by-station hourly curve**!
  2. **Automatic Drift & Seasonality Anchor**: Seoul Metro ridership drifts across seasons (winter cold, spring cherry blossoms, summer monsoon) and multi-year post-COVID recovery (`15.5k → 16.0k → 16.3k/day`). Anchoring each prediction to 7 days ago automatically tracks current ridership scale without needing a non-generalizing year index.
  3. **Residual Learning Over Seasonal Naive**: Because `SeasonalNaive_7d` already achieves `88.21%` accuracy (`Val MAE = 97.94`), placing `boarding_last_week` directly into the input tensor allows every STGNN to learn **precise spatial-temporal residual adjustments** (for holidays, sudden surges, and trend changes) on top of the weekly baseline!
- **Boundary & Leakage Safety**:
  - In `SeoulMetroDataset`, enabling `use_weekly_lag=True` enforces `min_past = lookback + 133 = 152` so the earliest Train window begins at `t = 152` (lookback `[133..151]`, weekly lag `[0..18]`), preventing Python negative wrap-around indexing (`verified by Phase 3 Gate 3 idx=0 assertion`).
  - Strictly historical (`< t`) for all splits (`Val 2023` & `Test 2024–2025` read only the final 8 past days of Dec of the preceding year so Jan 1–8 are evaluated without leakage). Toggled via `use_weekly_lag=True/False`.

---

### 4.4 Group B — Cyclical Periodic Time Encodings (Channels 3–6)

#### Features 4 & 5 (Channels `3` & `4`): `hour_sin` and `hour_cos` — Cyclical Operating-Slot Encoding
- **Exact Formulas**:
  $$x^{(3)}_{\tau} = \sin\!\left(\frac{2\pi \cdot \text{slot}(\tau)}{19}\right), \qquad x^{(4)}_{\tau} = \cos\!\left(\frac{2\pi \cdot \text{slot}(\tau)}{19}\right), \qquad \text{slot}(\tau) \in \{0, 1, \dots, 18\}$$
- **Why Period = `19` (Not `24`)?**
  Because overnight shutdown hours (`01:00–05:00`) do not exist in the `19`-slot flipbook tensor, `Slot 18` (`After 23:00`) sits directly adjacent to `Slot 0` (`Before 06:00`) of the next operating day. Dividing by `19` places all 19 canonical operating slots uniformly around the unit circle $S^1$ at angular spacing $\Delta \theta = \frac{2\pi}{19} \approx 18.95^\circ$.
- **Why Both `sin` AND `cos`?**
  1. **Eliminates Boundary Discontinuity**: Raw integer `slot ∈ {0..18}` creates a massive artificial jump of `18` between closing train (`18`) and opening train (`0`). On the unit circle, the Euclidean distance between `Slot 18` and `Slot 0` is `0.3292` — **identically equal** to the distance between `Slot 0` and `Slot 1` (`0.3292`)!
  2. **Guarantees Bijective Uniqueness**: Using only `sin` is ambiguous ($\sin(\theta) = \sin(\pi - \theta)$ collapses morning and afternoon onto identical values). The 2D pair `(hour_sin, hour_cos)` uniquely identifies every single operating hour while staying naturally normalized in `[-1.0, +1.0]`.
- **Verified Coordinate Table (Key Operating Slots)**:

| Slot | Time Window | Operational Role | `hour_sin` (Ch `3`) | `hour_cos` (Ch `4`) |
| :-: | :--- | :--- | :---: | :---: |
| `0` | `Before 06:00` | Opening trains | `+0.0000` | `+1.0000` |
| `1` | `06:00–07:00` | Early ramp-up | `+0.3247` | `+0.9458` |
| **`2`** | **`07:00–08:00`** | **Morning Peak Rush** | **`+0.6142`** | **`+0.7891`** |
| **`3`** | **`08:00–09:00`** | **Morning Peak Rush** | **`+0.8372`** | **`+0.5469`** |
| `6` | `11:00–12:00` | Late morning | `+0.9158` | `-0.4017` |
| `9` | `14:00–15:00` | Mid-afternoon | `+0.1646` | `-0.9864` |
| **`12`** | **`17:00–18:00`** | **Evening Peak Rush** | **`-0.7357`** | **`-0.6773`** |
| **`13`** | **`18:00–19:00`** | **Evening Peak Rush** | **`-0.9158`** | **`-0.4017`** |
| **`14`** | **`19:00–20:00`** | **Evening Peak Rush** | **`-0.9966`** | **`-0.0826`** |
| `17` | `22:00–23:00` | Late evening | `-0.6142` | `+0.7891` |
| `18` | `After 23:00` | Closing trains *(adjacent to Slot 0!)* | `-0.3247` | `+0.9458` |

---

#### Features 6 & 7 (Channels `5` & `6`): `dow_sin` and `dow_cos` — Cyclical Day-of-Week Encoding
- **Exact Formulas**:
  $$x^{(5)}_{\tau} = \sin\!\left(\frac{2\pi \cdot \text{dow}(\tau)}{7}\right), \qquad x^{(6)}_{\tau} = \cos\!\left(\frac{2\pi \cdot \text{dow}(\tau)}{7}\right), \qquad \text{dow}(\tau) \in \{0\text{ (Mon)}, \dots, 6\text{ (Sun)}\}$$
- **Why Needed Even When `is_weekend` Is Already Provided**:
  Seoul Metro ridership is **not** simply a 2-state "weekday vs. weekend" system:
  - **Friday (`dow = 4`)** has dramatically elevated late-evening and post-21:00 boarding in entertainment hubs (`Hongik Univ.`, `Gangnam`, `Itaewon`, `Jongno`) compared to Monday–Wednesday.
  - **Monday (`dow = 0`)** exhibits distinct early-morning commute onset following Sunday evening.
  - **Saturday (`dow = 5`)** sees substantially higher shopping, dining, and tourist ridership than **Sunday (`dow = 6`)**, when transit demand reaches its weekly minimum.
  Encoding all 7 days on the unit circle preserves smooth wrap-around continuity from Sunday (`6`) back to Monday (`0`).
- **Complete Verified 7-Day Coordinate Table**:

| `dow` | Day of Week | `dow_sin` (Ch `5`) | `dow_cos` (Ch `6`) | `is_weekend` (Ch `7`) |
| :-: | :--- | :---: | :---: | :---: |
| `0` | **Monday** | `+0.0000` | `+1.0000` | `0.0` |
| `1` | **Tuesday** | `+0.7818` | `+0.6235` | `0.0` |
| `2` | **Wednesday** | `+0.9749` | `-0.2225` | `0.0` |
| `3` | **Thursday** | `+0.4339` | `-0.9010` | `0.0` |
| `4` | **Friday** | `-0.4339` | `-0.9010` | `0.0` |
| `5` | **Saturday** | `-0.9749` | `-0.2225` | **`1.0`** |
| `6` | **Sunday** | `-0.7818` | `+0.6235` | **`1.0`** |

---

### 4.5 Group C — Calendar & Structural Regime Flags (Channels 7–9)

#### Feature 8 (Channel `7`): `is_weekend` — Binary Weekend Indicator
- **Exact Formula**:
  $$x^{(7)}_{\tau} = \mathbb{I}\!\left[\text{dow}(\tau) \ge 5\right] \in \{0.0, 1.0\}$$
  Constant across all 19 slots of any given calendar day (`1.0` on Saturdays and Sundays; `0.0` on Mondays through Fridays).
- **Why Kept Alongside `(dow_sin, dow_cos)`**:
  Weekday subway demand is sharply **bimodal** (intense 08:00 AM and 18:00 PM commuter peaks), whereas weekend demand is smoothly **unimodal** (broad midday/afternoon hump). Providing an explicit binary indicator lets linear projections and gated 1D/graph convolutions switch instantaneously between commuter-mode and leisure-mode feature branches without expending network capacity to approximate a step function out of sine/cosine coordinates.

---

#### Feature 9 (Channel `8`): `is_kr_holiday` — Official South Korea National Public Holiday Flag
- **Exact Formula**:
  $$x^{(8)}_{\tau} = \mathbb{I}\!\left[\text{date}(\tau) \in \mathcal{H}_{\text{KR, 2011–2025}}\right] \in \{0.0, 1.0\}$$
- **Verified Authoritative Source & Caching**:
  - Fetched from the official **Calendarific API v2** (`https://calendarific.com/api/v2/holidays`, parameters `country=KR`, `type=national`, years `2011–2025`) and cached permanently inside the Git-tracked JSON file `processed/dataset/kr_holidays_2011_2025.json` so teammates rebuild identical tensors with **zero API keys required**.
  - Covers **`256` unique official South Korean national holiday dates** (`14–20` dates per year across 2011–2025) = **`4,864` hourly slots (`4.67%` of all `104,101` steps)**.
- **Per-Year Verified Holiday Counts**:
  - `2011`: 14 | `2012`: 14 | `2013`: 15 | `2014`: 16 | `2015`: 17 | `2016`: 17 | `2017`: 16 | `2018`: 18 | `2019`: 16 | `2020`: 17 | `2021`: 18 | `2022`: 20 | `2023`: 19 | `2024`: 19 | `2025`: 20.
- **Major Korean Transit Shock Events Captured**:
  - **Movable Lunar Holidays** (impossible to infer from fixed calendar dates!): **Seollal (Lunar New Year, 3+ days)**, **Chuseok (Korean Thanksgiving, 3+ days)**, **Buddha's Birthday**.
  - **Fixed & Substitute National Holidays**: New Year's Day (Jan 1), Independence Movement Day (Mar 1), Children's Day (May 5), Memorial Day (Jun 6), Liberation Day (Aug 15), National Foundation Day (Oct 3), Hangeul Day (Oct 9), Christmas Day (Dec 25), plus official substitute public holidays.
- **Why Crucial for Forecasting Accuracy**:
  A weekday holiday completely inverts Seoul's spatial ridership map — CBD office hubs (`Gangnam`, `Yeouido`, `Gasan Digital Complex`) plummet by 50–70% while intercity gateways (`Seoul Station`, `Express Bus Terminal`, `Gimpo Int'l Airport`) and family parks surge! Moreover, `is_kr_holiday` alerts the model whenever `boarding_last_week` (Channel `2`) was distorted by a holiday 7 days prior (preventing false holiday echoes a week later!).

---

#### Feature 10 (Channel `9`): `is_covid_restriction` — Pandemic Structural-Regime Flag
- **Exact Formula**:
  $$x^{(9)}_{\tau} = \mathbb{I}\!\left[\text{2020-02-01} \le \text{date}(\tau) \le \text{2022-05-31}\right] = \mathbb{I}\!\left[\text{covid\_tier}(\tau) > 0\right] \in \{0.0, 1.0\}$$
- **Exact Calendar Coverage & Coupling With `covid_tier.npy` (`D3`)**:

| Tier (`covid_tier.npy`) | Date Span | Exact Days | Exact Hourly Slots | Share of Total (`104,101`) | Channel `9` Flag | Default Train Loss Weight | Observed Ridership vs. `2019` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`0` (Normal)** | `2011-01-01 .. 2020-01-31` & `2022-06-01 .. 2025-12-31` | `4,628` | `87,932` | `84.47%` | **`0.0`** | **`1.0`** | Baseline (`~17.6k/day` pre; `~15.5k–16.3k/day` post) |
| **`1` (Peak COVID)** | `2020-02-01 .. 2021-12-31` | `700` | `13,300` | `12.78%` | **`1.0`** | **`0.3`** | **`-28.1%` to `-28.3%`** (`~12.6k/day`) |
| **`2` (Early-2022 Recovery & Curfew)** | `2022-01-01 .. 2022-05-31` | `151` | `2,869` | `2.76%` | **`1.0`** | **`0.6`** | **`-19.2%`** (`~14.2k/day`) + post-midnight train suspension |
| **Total Flagged (`Tier 1 + 2`)** | `2020-02-01 .. 2022-05-31` | **`851`** | **`16,169`** | **`15.53%`** | **`1.0`** | Tiered `(0.3, 0.6)` | `19.42%` of Train; **`0.00%` of Val (`2023`) & Test (`2024–2025`)** |

- **Why We Keep COVID Years + Flag + Down-Weight (Rather Than Deleting `2020–2022`)**:
  1. **Eliminates Out-of-Distribution Extrapolation**: Post-COVID `2024–2025` steady-state ridership (`~16.0k–16.3k/day`) sits *below* pre-COVID `2011–2019` (`~17.4k–18.0k/day`). Retaining `2020–2022` exposes the model to lower ridership regimes (`12.6k–14.2k/day`) so `2024–2025` lies safely inside the learned interpolation range.
  2. **Explicit Regime Separation**: Channel `9` lets the STGNN isolate pandemic-specific anomalies (especially near-zero `After 23:00` curfews and collapsed nightlife peaks) from normal operation. During `Val (2023)` and `Test (2024–2025)`, Channel `9` is cleanly `0.0`.
  3. **Gradient Protection via RAM-Mapped Tiered Loss Weights**: Down-weighting Tier 1 (`0.3`) and Tier 2 (`0.6`) prevents pandemic shocks from dominating normal-era weight updates while preserving a gap-free continuous 12-year timeline.

---

### 4.6 Sliding-Window Tensor Assembly, Boundary Safety & Feature Toggles

Inside `src/data/stgnn_dataset.py`, `SeoulMetroDataset.__getitem__(idx)` lazily assembles each training/evaluation "flashcard" in microseconds without duplicating data in RAM (`< 300 MB` total):
- For forecast anchor time $t = \text{valid\_starts}[\text{idx}]$:
  - **Input `x`**: `(19, 266, 10)` — strictly consecutive past hours `[t - 19 .. t - 1]`, concatenating:
    1. `flows_norm[t-19 : t, :, 0:1]` *(Ch 0: `boarding`)*
    2. `flows_norm[t-19 : t, :, 1:2]` *(Ch 1: `alighting`, if `use_alighting=True`)*
    3. `flows_norm[t-152 : t-133, :, 0:1]` *(Ch 2: `boarding_last_week`, if `use_weekly_lag=True`)*
    4. `broadcast_to(time_feats[t-19 : t, None, :], (19, 266, 7))` *(Ch 3–9: cyclical time + calendar + COVID)*
  - **Target `y`**: `(19, 266)` — strictly future normalized `Boarding` ONLY (`flows_norm[t : t+19, :, 0]`).
  - **Weights `w`**: `(19,)` — per-target-hour COVID loss weights (`loss_weights[t : t+19]`).
  - **Target Slots `target_slots`**: `(19,)` — canonical slot indices `0..18` (`slot_indices[t : t+19]`) used by `evaluate_predictions(...)` to isolate Morning & Evening Rush Hours.

#### Feature Configuration Matrix (Supported Out-of-the-Box by `create_dataloaders`)

| Configuration | `use_alighting` | `use_weekly_lag` | Feature Count `F` | Train Windows (`H=19`) | Use Case |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Default Full Suite** | `True` | `True` | **`10`** | **`83,107`** | All Phase 4 Track 0–5 Benchmark Runs |
| **No-Alighting Ablation (`D6`)** | `False` | `True` | **`9`** | `83,107` | Stage 4 Ablation 1 (quantifying `alighting` gain) |
| **No-Weekly-Lag Variant** | `True` | `False` | **`9`** | `83,240` | Optional short-lookback ablation |
| **Minimal Boarding + Time** | `False` | `False` | **`8`** | `83,240` | Minimalist reference control |

- **Batching & Shuffling**: During training (`shuffle=True`), PyTorch shuffles the **`83,107` flashcards** every epoch and deals `1,299` mini-batches of `batch_size = 64` (so every batch blends diverse years, seasons, weekdays, weekends, and hours — preventing seasonal gradient oscillation — while keeping the `19` input hours and `19` future hours inside each card strictly sequential!). Validation (`6,917` cards) and Test (`13,871` cards) run chronologically with `shuffle=False`.
- **Verification Status**: All 5 Phase 3 verification gates (`src/data/verify_phase3.py` → `processed/dataset/phase3_verification_report.json`) **PASSED** on both CPU and NVIDIA CUDA (`inverse_scale_max_err = 0.000244` passengers; `60/60` graph loader checks passed; hard leakage guards verified).

---

## 5. Part IV: End-to-End Cross-Mapping & Viva Defense Reference

### 5.1 Complete Cross-Reference: Graphs × Models × Features × Files

| Component | Exact Project Artifacts & Code Paths | Verified Key Metrics / Properties |
| :--- | :--- | :--- |
| **Canonical Nodes** | `processed/station_index.json`, `src/graphs/build_station_index.py`, `Datasets/GeoJSON/seoul_metro_stations_266.geojson` | `266` `(Station No, Line)` nodes (`233` unique names), `100%` GPS matched, `0` spatial anomalies |
| **7 Static Graphs** | `processed/graphs/A_{track,transfer,bin,type,dist,walk,sim_train}.npy`, `src/graphs/build_A_*.py`, `src/graphs/verify_all_graphs.py`, `processed/graphs/graph_summary.json` | All `266×266` raw `float32`, symmetric, zero-diag, `[0,1]`; **`7/7` single + `7/7` cross invariants PASS** |
| **Graph Loader & Hybrids** | `src/models/graph_loader.py` | `10` presets (incl. **Hybrids 1–5**), `3` norms (`symmetric`, `bidirectional`, `sparse_pyg`), `60/60` CPU+CUDA tests PASS |
| **10-Feature Pipeline** | `src/data/build_stgnn_dataset.py`, `src/data/stgnn_dataset.py`, `src/data/verify_phase3.py`, `processed/dataset/{scaler_stats,dataset_metadata,kr_holidays_2011_2025,phase3_verification_report}.json` | `104,101` steps (`2011–2025`), `10` features, Train-only Z-score (`882.70 ± 1151.52`), `256` KR holidays, SHA-256 locked, **`5/5` Gates PASS** |
| **Loss, Metrics & Checkpoints** | `src/models/metrics.py`, `src/models/checkpoint_manager.py`, `results/00_seasonal_naive_scorecard.json` | COVID-weighted Huber/MAE, Overall + Multi-Horizon + Rush-Hour Scorecard, auto-ranking `best_models/` + Colab `last_resume.pt` |
| **Models (Tracks 0–5)** | `src/models/{mlp,gru,stgcn,a3tgcn,dcrnn,agcrn,graph_wavenet,astgcn}.py`, `notebooks/00..10_*.ipynb`, `PHASE4_MODELING_PLAN.md` | `3` Baselines + `6` STGNN Families (`15` core runs + `4` Stage 4 scientific ablations = `19` runs) |

### 5.2 Key Methodological Defenses (Viva Quick-Recall)

1. **Why 7 Static Graphs instead of just 1?** Each graph isolates a distinct transit hypothesis: pure rail (`A_track`), cross-line hubs (`A_transfer`), unweighted topology (`A_bin`), transfer impedance (`A_type`), geographic decay (`A_dist`), surface diversion (`A_walk`), and long-range city-wide functional twins (`A_sim_train`) — and they serve as modular building blocks for all **5 Hybrid architectures**.
2. **Why `σ = 1.35 km` in `A_dist` instead of empirical `std = 0.44 km`?** Empirical `std` collapses long Han River bridges (`2.09–2.37 km`) and outer spans (`2.53 km`) to `~0`, severing the physical graph; `σ = 1.35 km` puts the Gaussian inflection point (`0.955 km`) right at the median rail hop (`0.948 km`) and keeps all `299` edges active (`min weight = 0.0295`).
3. **Why Top-`8` sparsification in `A_sim_train`?** Raw pairwise boarding correlation has a median of `0.6032` across all stations due to universal 8 AM / midnight rhythms; unsparsified correlation matrices cause severe GNN over-smoothing (`R10`). Top-`8` yields `95.23%` sparsity while discovering `1,581` non-adjacent city twins with zero Val/Test leakage.
4. **Why include 6 STGNN families?** They span all 3 discrete-time temporal engines (**Parallel CNN/TCN**, **Recurrent RNN/GRU**, **Self-Attention**) and all 4 spatial graph mechanisms (**Static**, **Purely Adaptive**, **Multi-Graph Hybrid**, **Dynamic Time-Varying**), anchored against non-graph **Seasonal Naive**, **Shared MLP**, and **Shared GRU** controls.
5. **Why include past `Alighting` (Ch `1`) when predicting only `Boarding`?** Strictly past `Alighting` (`≤ t−1`) causes zero temporal leakage while capturing morning-to-evening CBD boomerang accumulation, unscheduled concert/sports surges, 2–4h retail return waves, and transfer spillover — scientifically verified via Stage 4 Ablation 1.
6. **Why Direct 1-Day (`H = 19`) instead of Recursive `1h` looping?** One forward pass outputs `(266 × 19)` with zero autoregressive compounding drift, avoids missing future `Alighting` inputs (`R12`), enables selecting any hour/range in the next day for the prototype, and reports `+1h, +3h, +6h, +12h, +19h` from a single trained model.
