# Static Adjacency Matrices — Team Implementation Plan & Progress Tracker

> **Owner / Lead**: Pranay De · **Target Graph Size**: **`266 × 266`** (`2011–2025` core persistent stations, Seoul Metro Lines 1–8)
> **Dataset Split**: Train `2011–2022` (COVID flagged & lower weight) | Val `2023` | Test `2024–2025` | Horizon `H = 19` (1 full operating day)
> **Strict Workspace Rules**:
> - **NEVER** modify anything in `d:\MY PROJECTS\SIH-2026`.
> - **IGNORE** legacy non-functional files in `Project/` (`01_Shared_MLP...`, `02_Shared_GRU...`, `historical_demand_latest.csv`).
> - **NEVER** overwrite raw/translated CSVs inside `Datasets/`.

---

## Live Phase Status Dashboard

| Phase / Track | Deliverable(s) | Depends On | Owner | Status |
| :--- | :--- | :---: | :--- | :---: |
| **Phase 0: Shared Foundation** | `requirements_graphs.txt`, `processed/station_index.json`, `processed/station_index.csv`, `src/graphs/validate_matrix.py` | — | Lead (Pranay) | `[x] DONE (2026-12-05)` |
| **Phase 1 — Track 1** | `src/graphs/build_A_track.py` → `processed/graphs/A_track.npy` | Phase 0 | Thirtharaj | `[x] DONE (2026-12-05)` |
| **Phase 1 — Track 2** | `src/graphs/build_A_transfer.py` → `processed/graphs/A_transfer.npy` | Phase 0 | Srinjinee Mitra | `[x] DONE (2026-12-05)` |
| **Phase 1 — Track 3** | `src/graphs/build_A_bin_and_type.py` → `A_bin.npy`, `A_type.npy` | Track 1 & 2 | Lead (Pranay) | `[x] DONE (2026-12-05)` |
| **Phase 1 — Track 4** | `src/graphs/build_A_dist.py` → `processed/graphs/A_dist.npy` | Track 3 | _Assign teammate_ | `[x] DONE (2026-12-05)` |
| **Phase 1 — Track 5** | `src/graphs/build_A_walk.py` → `processed/graphs/A_walk.npy` | Track 3 | Srinjinee Mitra | `[x] DONE (2026-12-05)` |
| **Phase 1 — Track 6** | `src/graphs/build_A_sim_train.py` → `processed/graphs/A_sim_train.npy` | Phase 0 | Thirtharaj | `[x] DONE (2026-12-05)` |
| **Phase 2: Integration** | `src/graphs/verify_all_graphs.py` → `graph_summary.json`, `seoul_graph_sanity_check.png` | All Phase 1 Tracks | Srinjinee Mitra (with Lead Pranay) | `[x] DONE (2026-12-07)` |

> **Parallel Start Rule**: Once **Phase 0** is marked `DONE` and pushed to `main`, **Tracks 1, 2, and 6** can start immediately in parallel! Once Tracks 1 & 2 merge to `main`, **Track 3** runs and immediately unlocks **Tracks 4 and 5** in parallel.

---

## Dependency Flow

```mermaid
flowchart TD
    P0["Phase 0: Shared Contract\nstation_index.json + validate_matrix.py"]
    T1["Track 1: A_track.npy\n(Same-line tracks)"]
    T2["Track 2: A_transfer.npy\n(Cross-line transfers)"]
    T6["Track 6: A_sim_train.npy\n(Top-8 twins, 2011-2022 Train ONLY)"]
    T3["Track 3: A_bin.npy & A_type.npy\n(Track + Transfer)"]
    T4["Track 4: A_dist.npy\n(Haversine distance weights)"]
    T5["Track 5: A_walk.npy\n(Different-line walk <= 500m)"]
    P2["Phase 2: Master Integration\nverify_all_graphs.py"]

    P0 --> T1
    P0 --> T2
    P0 --> T6
    T1 --> T3
    T2 --> T3
    T3 --> T4
    T3 --> T5
    T4 --> P2
    T5 --> P2
    T6 --> P2
```

---

## Prerequisites (Every Teammate Must Complete Before Coding)

1. **Pull latest `main`** (must include Phase 0 files):
   ```bash
   git pull origin main
   ```
2. **Install Python dependencies** (`Python 3.10+`):
   ```bash
   pip install -r requirements_graphs.txt
   ```
3. **Create your own feature branch** (prevents merge conflicts):
   ```bash
   git checkout -b feat/matrix-<your-track>
   ```
4. **Follow the 3 Non-Negotiable Matrix Standards**:
   - **Always load node order from `processed/station_index.json`** (`node_idx` `0..265` sorted by `Station No`). **Never** build your own station list or sort alphabetically!
   - **Save raw, unnormalized `float32` `(266, 266)` NumPy arrays**:
     - Diagonal **must be `0.0`** (self-loops are added later inside the STGNN loader).
     - **No row/symmetric normalization** baked into `.npy` (each STGNN architecture normalizes differently at load time).
     - All entries strictly in **`[0.0, 1.0]`**, symmetric (`A == A.T`), zero `NaN` / `Inf`.
   - **Must pass automated validation before opening a PR**:
     ```bash
     python src/graphs/validate_matrix.py --matrix processed/graphs/<your_file>.npy --type <track|transfer|bin|type|dist|walk|sim_train>
     ```

---

## Detailed Phase & Track Checklist

### Phase 0 — Shared Foundation *(Lead)* — **COMPLETED (`2026-12-05`)**
- [x] Create `requirements_graphs.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`)
- [x] Create & run `src/graphs/build_station_index.py` → outputs `processed/station_index.json` & `processed/station_index.csv` with **266 / 266** verified GPS coordinates (`0` missing Korean names, `0` spatial anomalies, max transfer spread `0.520 km`)
- [x] Create `src/graphs/validate_matrix.py` (shared automated validator + Seoul edge map plotter)
- [ ] Push Phase 0 to `main` so teammates can pull & begin Tracks 1, 2, and 6

---

### Phase 1 — Parallel Teammate Matrix Tracks

#### Track 1 — `A_track.npy` (Same-Line Rail Tracks Only)
- [x] Create `src/graphs/build_A_track.py` → outputs `processed/graphs/A_track.npy` (`260` undirected same-line edges, `99.27%` sparse, `8` components, `0.557–2.533 km`, `validate_matrix.py` PASS)
- **Spec**: Binary `{0.0, 1.0}` connecting physically consecutive stops on the **same line only** (cross-line transfers stay `0.0`).
- **Required real Seoul Metro topology exceptions** (do NOT blindly use `Station No ± 1`):
  - **Line 1**: `150–155 → 159 (Dongmyo) → 156 → 157 → 158`
  - **Line 2**: Closed main loop (`201 City Hall ↔ 243 Chungjeongno`) + **Seongsu branch** (`211 ↔ 244 ↔ 245 ↔ 250 (Yongdu) ↔ 246`) + **Sinjeong branch** (`234 ↔ 247 ↔ 248 ↔ 249`)
  - **Line 3**: `309..320` and `322..342`, bridging the missing `321` gap with `320 ↔ 322`
  - **Line 4**: Sequential `409..434`
  - **Line 5**: `2511..2549 (Gangdong)`, then **fork**: `2549 → 2550..2554` AND `2549 → 2555..2561`
  - **Line 6**: Eungam loop (`2611 ↔ 2612 ↔ 2613 ↔ 2614 ↔ 2616 ↔ 2611`, bridging gap `2615`) + main trunk (`2611 ↔ 2617..2648`)
  - **Line 7**: Sequential `2711..2752`
  - **Line 8**: Sequential `2811..2827`
- **Validate**: `python src/graphs/validate_matrix.py --matrix processed/graphs/A_track.npy --type track` *(must report **8** connected components, 1 per line)*

#### Track 2 — `A_transfer.npy` (Cross-Line Transfer Hubs Only)
- [x] Create `src/graphs/build_A_transfer.py` → outputs `processed/graphs/A_transfer.npy` (`39` undirected cross-line edges, `99.89%` sparse, max `1.461 km`, `validate_matrix.py` PASS)
- **Spec**: Binary `{0.0, 1.0}` connecting the **same physical hub across different lines only** (same-line edges stay `0.0`).
- **Required transfer pairs**:
  - All `31` exact-name multi-line hubs (including full 3-way triangles for **DDP** `{205, 422, 2537}` and **Jongno 3-ga** `{153, 319, 2535}`)
  - Hidden alias: **`432 Chongshin Univ. (Isu)` ↔ `2738 Isu`**
  - Line 2 Sinjeong branch junction: **`249 Sinjeongnegeori` ↔ `2519 Kkachisan`**
  - Line 3↔4 Chungmuro bridge (since `321` isn't in the `266` nodes): **`423 Chungmuro` ↔ `320 Euljiro 3-ga`** and **`423 Chungmuro` ↔ `322 Dongguk Univ.`**
- **Validate**: `python src/graphs/validate_matrix.py --matrix processed/graphs/A_transfer.npy --type transfer`

#### Track 3 — `A_bin.npy` & `A_type.npy` (Combined Physical Matrices)
- [x] Create `src/graphs/build_A_bin_and_type.py` → outputs `processed/graphs/A_bin.npy` and `processed/graphs/A_type.npy` (`299` undirected edges = `260` track + `39` transfer, `99.15%` sparse, `1` connected component, degree `1/2.25/4`, `validate_matrix.py` PASS for both `--type bin` and `--type type`)
- **Depends on**: Track 1 (`A_track.npy`) + Track 2 (`A_transfer.npy`) merged on `main`.
- **Spec**:
  - `A_bin = np.clip(A_track + A_transfer, 0.0, 1.0)`
  - `A_type = np.maximum(1.0 * A_track, 0.6 * A_transfer)`
- **Validate**:
  - `python src/graphs/validate_matrix.py --matrix processed/graphs/A_bin.npy --type bin` *(must report **1** connected component!)*
  - `python src/graphs/validate_matrix.py --matrix processed/graphs/A_type.npy --type type` *(must report **1** connected component!)*

#### Track 4 — `A_dist.npy` (Geographic Distance-Weighted Physical Matrix)
- [x] Create `src/graphs/build_A_dist.py` → outputs `processed/graphs/A_dist.npy` (`299` undirected edges matching `A_bin.npy`, `99.15%` sparse, `1` connected component, `sigma = 1.350 km`, weights `0.0295–1.0000`, median `0.6279`, `validate_matrix.py` PASS)
- **Depends on**: Phase 0 (`station_index.json`) + Track 3 (`A_bin.npy`).
- **Spec**:
  - For every edge where `A_bin[i, j] == 1`, compute real Haversine distance `d(i, j)` in km using `(lat, lon)` from `station_index.json`.
  - Set `A_dist[i, j] = exp(-(d(i, j) / sigma)^2)` using default `sigma = 1.35 km` (inside the `1.2–1.5 km` spec; raw edge `std = 0.440 km` collapses long rail/river spans to `~0`, whereas `1.35 km` places `sigma / sqrt(2) ~= 0.955 km` at the `0.948 km` median track hop). Keep all non-edges `0.0`.
- **Validate**: `python src/graphs/validate_matrix.py --matrix processed/graphs/A_dist.npy --type dist` *(must report **1** connected component!)*

#### Track 5 — `A_walk.npy` (Nearby Street-Walking Matrix)
- [x] Create `src/graphs/build_A_walk.py` → outputs `processed/graphs/A_walk.npy` (`7` undirected central-Seoul walking edges, `99.98%` sparse, `0.329–0.493 km`, weights `0.3784–0.6486`, `0` overlap with `A_bin.npy`, `validate_matrix.py` PASS)
- **Depends on**: Phase 0 (`station_index.json`) + Track 3 (`A_bin.npy`).
- **Spec**:
  - For all pairs `(i, j)` on **different lines** where `A_bin[i, j] == 0` AND Haversine distance `d(i, j) <= 0.5 km` (`500 m`), set `A_walk[i, j] = exp(-(d(i, j) / 0.5)^2)`.
  - Must have **zero overlap** with `A_bin.npy` (`(A_walk > 0) & (A_bin > 0)` is empty).
- **Validate**: `python src/graphs/validate_matrix.py --matrix processed/graphs/A_walk.npy --type walk`

#### Track 6 — `A_sim_train.npy` (Behavioral-Twin Demand-Similarity Matrix)
- [x] Create `src/graphs/build_A_sim_train.py` → outputs `processed/graphs/A_sim_train.npy` (`1,687` undirected edges = `441` mutual + `1,246` one-sided, `95.23%` sparse, `1` connected component, weights `0.1571–0.9943`, `1,581` non-adjacent city twins vs `A_bin.npy`, `validate_matrix.py` PASS)
- **Depends on**: Phase 0 (`station_index.json`) + `Datasets/Translated Korean Dataset/` (`2011–2022` CSVs ONLY).
- **STRICT NO-LEAKAGE RULE**: **NEVER** load `2023`, `2024`, or `2025` CSVs!
- **Spec**:
  - Load `2011–2019` + `2022` CSVs (excluding peak COVID lockdown `2020–2021` so empty lockdown nightlife doesn't skew normal behavioral twins).
  - Unify each year to the canonical **19 hourly slots/day** (`Before 06:00` .. `22:00-23:00`, `After 23:00` = `23:00-24:00 + After 24:00`), fixing `2022-08-31` blank `Station No` (`Gwangmyeongsageori` → `2750`) and filling Jan–May 2022 `After 24:00` NaNs with `0`.
  - Filter to the `266` stations in `station_index.json` order (`Boarding` rows), compute pairwise Pearson correlation across standardized hourly boarding series, set diagonal to `0.0`, keep **Top `k = 8`** strongest twins per row, clip negatives to `0.0`, and symmetrize `0.5 * (A + A.T)`.
- **Validate**: `python src/graphs/validate_matrix.py --matrix processed/graphs/A_sim_train.npy --type sim_train`

---

### Phase 2 — Master Integration & Final Verification *(Completed `2026-12-07`)*
- [x] Create & run `src/graphs/verify_all_graphs.py` once all 7 `.npy` files are merged to `main`
- [x] Verify all cross-matrix invariants (`A_bin == clip(A_track + A_transfer)`, `A_dist` non-zero mask `== A_bin`, `A_walk` disjoint from `A_bin`, `connected_components == 1`)
- [x] Generate `processed/graphs/graph_summary.json` & combined `processed/graphs/seoul_graph_sanity_check.png`
- [x] Update `RESEARCH_LOG.md` with verified final matrix stats
