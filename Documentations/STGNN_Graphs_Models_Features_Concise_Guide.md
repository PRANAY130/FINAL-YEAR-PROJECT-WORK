# Seoul Metro STGNN Forecasting — Concise Technical Guide
> **Scope**: Passenger Onboarding (Boarding Demand) Prediction on Real Seoul Metro Lines 1–8 (`2011–2025`, `N = 266` Stations, `104,101` Hourly Slots, Horizon `H = 19`)  
> **Lead**: Pranay De | **Static Graph Contributors**: Thirtharaj (Tracks 1, 6), Srinjinee Mitra (Tracks 2, 5, Phase 2), Rudranil Das (Track 3), Shreya Paladhi (Track 4)  

---

## 1. The 7 Static Graphs (+ Internal & Hybrid Formulations)

### 1.1 Graph Setup & Storage Design
- **Nodes (`N = 266`)**: Core persistent `(Station No, Line)` stations with `100%` complete daily Boarding and Alighting records across `2011–2025` (`233` unique physical names; `100%` GPS-matched in `processed/station_index.json`). Keeping line-specific nodes at transfer hubs preserves per-line boarding predictions needed for fleet dispatch (`L1: 10`, `L2: 50`, `L3: 33`, `L4: 26`, `L5: 51`, `L6: 37`, `L7: 42`, `L8: 17`).
- **On-Disk Format**: All 7 static graphs live in `processed/graphs/*.npy` as raw, unnormalized, symmetric (`A = A^T`), zero-diagonal `float32` `(266 × 266)` arrays with values strictly in `[0.0, 1.0]` (`< 2 MB` total). Self-loops and architecture-specific normalizations are applied at load time by `src/models/graph_loader.py` so every STGNN gets its exact required operator.

### 1.2 Summary of All 7 Static Adjacency Matrices (`14/14` Checks PASS)

| # | Matrix (`processed/graphs/`) | Owner | Edges (Undir.) | Sparsity | Weights (Min–Max) | Comps | Core Purpose |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **`A_track.npy`** | Thirtharaj | `260` | `99.27%` | `1.000` (binary) | `8` | Physically consecutive stops on the same metro line |
| **2** | **`A_transfer.npy`** | Srinjinee Mitra | `39` | `99.89%` | `1.000` (binary) | `229` | Cross-line underground transfer hubs (`0` overlap w/ track) |
| **3** | **`A_bin.npy`** | Rudranil Das | `299` | `99.15%` | `1.000` (binary) | **`1`** | Unweighted union `A_track + A_transfer` (physical skeleton) |
| **4** | **`A_type.npy`** | Rudranil Das | `299` | `99.15%` | `0.600 – 1.000` | **`1`** | Connection-type impedance (`1.0` rail vs. `0.6` transfer) |
| **5** | **`A_dist.npy`** | Shreya Paladhi | `299` | `99.15%` | `0.030 – 1.000` | **`1`** | Haversine Gaussian RBF (`σ = 1.35 km`) on `A_bin` edges |
| **6** | **`A_walk.npy`** | Srinjinee Mitra | `7` | `99.98%` | `0.378 – 0.649` | `259` | Different-line surface walking `≤ 500 m` (disjoint from `A_bin`) |
| **7** | **`A_sim_train.npy`** | Thirtharaj | `1,687` | `95.23%` | `0.157 – 0.994` | **`1`** | Top-8 training-only boarding-correlation behavioral twins |

### 1.3 Detailed Breakdown of Each Graph

#### 1. `A_track.npy` — Same-Line Rail Track Graph *(Thirtharaj)*
Connects consecutive stops on the same metro line (`0` cross-line edges; `260` undirected edges; `0.557–2.533 km`, median `0.948 km`; degree `1 / 1.95 / 3`; `8` components — 1 per line). Rather than naive `Station No ± 1`, it encodes all real Seoul Metro topology exceptions:
- **Line 1**: Infill station `159 Dongmyo` sits between `155 Dongdaemun` and `156 Sinseol-dong` (`9` edges).
- **Line 2**: Closed main loop `201..243..201` (`43`) + Seongsu branch `211–244–245–250 (Yongdu)–246` (`4`) + Sinjeong branch `234–247–248–249` (`3`) = `50` edges.
- **Line 3 & Line 6**: Bridges excluded core gaps via `320 ↔ 322` (`32` edges) and Line 6's Eungam loop `2611–2612–2613–2614–2616–2611` + trunk `2611–2617..2648` (`37` edges).
- **Line 5**: Trunk `2511..2549 (Gangdong)` forking into Sangil (`2550..2554`) and Macheon (`2555..2561`) branches (`50` edges). Lines 4 (`25`), 7 (`41`), and 8 (`16`) are sequential.

#### 2. `A_transfer.npy` — Cross-Line Transfer Hub Graph *(Srinjinee Mitra)*
Connects the same physical interchange hub across **different lines** (`39` undirected cross-line edges; `0` overlap with `A_track`; median `0.130 km`, max `1.461 km`; `229` components since non-transfer stations have degree `0`):
- **`35` exact-name hub edges** across `31` interchange hubs (`29` two-line hubs + two 3-line $K_3$ triangles: **DDP** `{205, 422, 2537}` and **Jongno 3-ga** `{153, 319, 2535}`).
- **`4` special topological pairs**: hidden alias `L4 432 Chongshin Univ. (Isu) ↔ L7 2738 Isu` (`0.189 km`), Sinjeong terminus junction `L2 249 Sinjeongnegeori ↔ L5 2519 Kkachisan` (`1.461 km`), and the Chungmuro L3↔L4 bridge (`L4 423 ↔ L3 320` & `L4 423 ↔ L3 322`, compensating for excluded `321`).

#### 3. `A_bin.npy` — Unweighted Combined Physical Graph *(Rudranil Das)*
$$A_{\text{bin}} = \text{clip}(A_{\text{track}} + A_{\text{transfer}},\ 0.0,\ 1.0), \qquad \text{diag}(A_{\text{bin}}) = 0$$
Unites all 8 lines into **`1` single connected component** (`299` undirected edges = `260` rail + `39` transfer; `99.15%` sparse; degree `1 / 2.25 / 4`, with degree-4 hubs at `Jongno 3-ga`, `DDP`, `Euljiro 3-ga`, and `Chungmuro`). Serves as the parameter-free topological baseline (`mode="bin"`) and canonical edge mask for `A_type` and `A_dist`.

#### 4. `A_type.npy` — Connection-Type Weighted Physical Graph *(Rudranil Das)*
$$A_{\text{type}} = \max(1.0 \cdot A_{\text{track}},\ 0.6 \cdot A_{\text{transfer}})$$
Preserves exact `A_bin` support (`299` edges, `1` component, mean weight `0.9478`) while penalizing cross-line transfers (`0.6`) relative to seamless same-train rail hops (`1.0`) to reflect underground walking corridors and second-line wait impedance.

#### 5. `A_dist.npy` — Haversine Gaussian Distance-Weighted Graph *(Shreya Paladhi)*
For every physical edge where $A_{\text{bin}}[i, j] = 1$, assigns continuous geographic decay using spherical Haversine distance ($R = 6371.0088\text{ km}$):
$$A_{\text{dist}}[i, j] = \exp\!\left(-\left(\frac{d_{\text{hav}}(i, j)}{\sigma}\right)^2\right), \qquad \sigma = 1.35\text{ km}$$
- **Why $\sigma = 1.35\text{ km}$?** Empirical edge distance standard deviation (`0.440 km`) causes Gaussian underflow (`~4e-15`) that severs Han River bridges (`Ichon ↔ Dongjak` `2.367 km`, `Dangsan ↔ Hapjeong` `2.091 km`) and outer spans (`Bokjeong ↔ Sanseong` `2.533 km`). Setting $\sigma = 1.35\text{ km}$ places the inflection point ($\sigma/\sqrt{2} \approx 0.955\text{ km}$) right at the median rail hop (`0.948 km`), keeping all `299` edges smoothly active (`weights: 0.0295 – 1.0000`, median `0.6279`). Primary physical graph across static and hybrid STGNNs.

#### 6. `A_walk.npy` — Above-Ground Street-Walking Spillover Graph *(Srinjinee Mitra)*
Connects **different-line** stations that are *not* official underground transfers ($A_{\text{bin}}[i, j] = 0$) yet sit within `≤ 500 m` (~5 min street walk) in dense central Seoul, using Gaussian weights $A_{\text{walk}}[i, j] = \exp(-(d_{\text{hav}}(i, j) / 0.5)^2)$ (`0` overlap with `A_bin`, `99.98%` sparse, used as the 3rd parallel view in **Hybrid 5**):

| # | Station A | Station B | Distance | Weight ($\sigma=0.5\text{ km}$) |
| :-: | :--- | :--- | :---: | :---: |
| 1 | `L1 155 Dongdaemun` | `L6 2637 Dongmyo` | `0.329 km` | `0.6486` |
| 2 | `L2 242 Ahyeon` | `L5 2531 Aeogae` | `0.450 km` | `0.4451` |
| 3 | `L1 153 Jongno 3-ga` | `L3 320 Euljiro 3-ga` | `0.465 km` | `0.4218` |
| 4 | `L2 204 Euljiro 4-ga` | `L3 320 Euljiro 3-ga` | `0.478 km` | `0.4007` |
| 5 | `L1 151 City Hall` | `L2 202 Euljiro 1-ga` | `0.484 km` | `0.3922` |
| 6 | `L1 152 Jonggak` | `L2 202 Euljiro 1-ga` | `0.491 km` | `0.3807` |
| 7 | `L3 320 Euljiro 3-ga` | `L5 2536 Euljiro 4-ga` | `0.493 km` | `0.3784` |

#### 7. `A_sim_train.npy` — Behavioral-Twin Demand-Similarity Graph *(Thirtharaj)*
Captures long-range city-wide functional corridors missed by local physical edges (e.g., CBD office twins or nightlife hubs 10–30 km apart).
- **Strict No-Leakage Window**: Built exclusively from **training years `2011–2019` & `2022`** (`69,388` hourly steps; hard leakage guard blocks `2023–2025`; excludes `2020–2021` peak COVID lockdowns so closures don't corrupt twins).
- **Formulation**: Computes standardized pairwise Pearson correlation $R = \frac{1}{T} Z^T Z$ (zero diagonal; raw off-diagonal median is `0.6032`, which would cause severe GNN over-smoothing if left dense). Clips negatives, retains row-wise **Top-8** twins ($R_{\text{top8}}$), and symmetrizes:
$$A_{\text{sim\_train}} = \frac{1}{2}\left(R_{\text{top8}} + R_{\text{top8}}^T\right)$$
- **Verified Structure**: `1,687` undirected edges (`441` mutual pairs at `~0.80–0.99` + `1,246` one-sided pairs at half-weight `~0.40–0.49`; `95.23%` sparse; `1` connected component). Discovers **`1,581` non-adjacent city twins** spanning up to `33.87 km`:

| Station Archetype | Anchor Station | Top Behavioral Twins in `A_sim_train.npy` (Weight) |
| :--- | :--- | :--- |
| **CBD Office** | `L2 222 Gangnam` | `Sinsa (0.958)`, `Jonggak (0.949)`, `Nonhyeon (0.465)`, `Euljiro 1-ga (0.458)` |
| **Financial Hub** | `L5 2527 Yeouido` | `Gasan Digital (0.964)`, `Euljiro 3-ga (0.957)`, `Sinyongsan (0.950)` |
| **University / Nightlife** | `L2 239 Hongik Univ.` | `Sangsu (0.937)`, `Itaewon (0.857)`, `Sinchon (0.824)`, `Noksapyeong (0.807)` |
| **Residential Commuter** | `L7 2713 Suraksan` | `Chang-dong (0.975)`, `Buramsan (0.974)`, `Dobongsan (0.970)` |
| **Intercity / Airport** | `L5 2513 Gimpo Airport` | `Express Bus Terminal L7 (0.876)`, `Express Bus Terminal L3 (0.873)`, `DDP (0.424)` |

[FIG_SANITY_MAP]

### 1.4 Runtime Normalizations, Internal Graphs & The 5 Hybrid Formulations
- **Load-Time Normalizations (`src/models/graph_loader.py`)**:
  - `symmetric` *(STGCN, A3T-GCN, ASTGCN)*: $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$
  - `bidirectional` *(Graph WaveNet, DCRNN)*: $P_{\text{fwd}} = D_{\text{out}}^{-1} A,\ P_{\text{bwd}} = D_{\text{in}}^{-1} A^T$ *(zero-degree safe for `A_transfer` & `A_walk`)*
  - `sparse_pyg`: COO `(edge_index, edge_weight)` for PyTorch Geometric.
- **Internal Learned/Dynamic Graphs** *(inside PyTorch `nn.Module`, saved with `model_best.pt`)*:
  - **Self-Adaptive (`A_adp`)**: $A_{\text{adp}} = \text{Softmax}(\text{ReLU}(E_1 E_2^T))$ with trainable $E_1, E_2 \in \mathbb{R}^{266 \times d}$ — learns **asymmetric/directional** Origin→Destination flows end-to-end.
  - **Dynamic Attention (`A_dyn(t)`)**: Recomputed per window via spatial attention so edge weights adapt hour-by-hour (8 AM commutes vs. 10 PM nightlife).

| Hybrid Preset (`graph_loader.py`) | Graph Components Combined | Fusion Strategy & Key Strength |
| :--- | :--- | :--- |
| **Hybrid 1 (`hybrid_dist_sim`)** | `A_dist` + `A_sim_train` | Parallel diffusion; 100% interpretable local rail + city-wide functional twins; zero extra graph params |
| **Hybrid 2 (`hybrid_dist_adp`)** | `A_dist` + Learned `A_adp` | Parallel diffusion; real physical map + asymmetric learned OD flows *(primary champion favorite)* |
| **Hybrid 3 (`hybrid_triple`)** | `A_dist` + `A_sim_train` + `A_adp` | Triple-view parallel diffusion; maximum expressiveness (`~3×` spatial compute) |
| **Hybrid 4 (`hybrid_dynamic`)** | `A_dist` + Dynamic `A_dyn(t)` | Hadamard attention-modulated Chebyshev GCN; captures hourly shifting corridors + attention heatmaps |
| **Hybrid 5 (`hybrid_multiphys`)** | `A_track` + `A_transfer` + `A_walk` | 3-view parallel physical diffusion; learns rail vs. transfer vs. street-walk weights automatically |

---

## 2. All STGNN Models & Benchmark Baselines

[FIG_PIPELINE]

### 2.1 Complete Benchmark Suite (3 Baselines + 6 STGNN Architectures)
Every model obeys one shared PyTorch interface: input `X: (B, 19, 266, 10)` → direct 1-day output `Ŷ: (B, 19, 266)` (**Boarding ONLY**; also supports `H = 3`). Our `19`-run matrix spans **3 temporal paradigms** (Parallel CNN/TCN, Recurrent RNN/GRU, Self-Attention) and **all 4 spatial paradigms** (Static, Purely Adaptive, Multi-Graph Hybrid, Dynamic Time-Varying):

| Track | Model | Temporal Engine | Spatial Mechanism & Graph Preset(s) | Runs | Hardware Target |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **0** | **Seasonal Naive (`7d`)** | 7-day lag copy | None (`none`) — *Verified Floor: Val MAE `97.94`, Test `108.88`* | `1` | CPU (`1s`) |
| **0** | **Shared MLP** | Flattened feed-forward | None (`none`) + `16`-d station embedding (`src/models/mlp.py`) | `1` | Laptop CPU/GPU |
| **0** | **Shared GRU** | 2-layer Recurrent GRU | None (`none`) + `16`-d station embedding (`src/models/gru.py`) | `1` | Laptop GPU / Colab |
| **1** | **STGCN** | Gated 1D Causal Conv | Static Spectral GCN (`symmetric`: `bin`, `type`, `dist`, `sim_train`) | `4` | Laptop GPU / Colab |
| **2A** | **A3T-GCN** | GRU + Temporal Attn | Static GCN (`symmetric`: `dist`) | `1` | Laptop GPU / Colab |
| **2B** | **AGCRN** | Node-Adaptive GRU | Purely Adaptive (`none` + internal `A_adp` from scratch) | `1` | Laptop GPU / Colab |
| **3** | **DCRNN** | Seq2Seq GRU + Sched. Samp. | Bidirectional Diffusion (`bidirectional`: `dist`) | `1` | **Colab T4 / Kaggle** *(slowest)* |
| **4** | **Graph WaveNet** | Dilated Causal 1D TCN | Parallel Hybrid Diffusion (`Hybrids 1, 2, 3, 5` + `A_adp`) | `4` | Laptop RTX / Colab T4 |
| **5** | **ASTGCN** | Temporal Attn + Conv | Static + Dynamic Spatial Attn (**Hybrid 4**: `A_dist + A_dyn(t)`) | `1` | **Colab T4 (`15 GB`)** *(high VRAM)* |
| **Stg 4** | **Champion Ablations** | Best Stage 3 Model | `No-Alighting (D6)`, `COVID w=1.0 & w=0.0 (D3)`, `H=3 (D9)` | `4` | Laptop GPU / Colab |

### 2.2 Track 0: Non-Graph Baselines (Proving Spatial Graph Value)
- **Seasonal Naive (`SeasonalNaive_7d`)**: Predicts exact boarding 7 days earlier ($\hat{Y}_{t+h} = Y_{t+h-133}$). Verified floor: **Val (`2023`)** `MAE = 97.94`, `RMSE = 327.70`, `WAPE = 11.79%`, `Peak Rush MAE = 152.14` | **Test (`2024–2025`)** `MAE = 108.88`, `RMSE = 367.03`, `WAPE = 12.66%`, `Peak Rush MAE = 178.20`.
- **Shared MLP (`src/models/mlp.py`)**: Flattens each station's `(19 × 10)` window + `16`-dim station embedding through `2` residual MLP blocks (`dim = 256`, LayerNorm, GELU, Dropout `0.15`) → projects to `19` future hours. Establishes the non-sequential, non-graph floor.
- **Shared GRU (`src/models/gru.py`)**: Runs a shared `2`-layer GRU (`hidden_size = 128`) independently over each station's `19`-step sequence + `16`-dim embedding → projects final hidden state to `19` future hours. **Crucial control**: any gain of an STGNN over `SharedGRU` directly isolates the benefit of graph message passing.

### 2.3 Detailed Breakdown of All 6 STGNN Model Types

#### Type 1: STGCN (Spatio-Temporal Graph Convolutional Network — Track 1)
- **Core Design**: 100% convolutional ("sandwich" ST-Conv blocks: *Temporal Gated Conv → Spatial GCN → Temporal Gated Conv + Residual*). Processes all 19 time steps in parallel with zero RNN loops.
- **Equations**: Gated 1D causal conv $\Gamma_{\mathcal{T}}(X) = (P + X_{\text{res}}) \odot \sigma(Q)$ interleaved with symmetric spectral GCN $\Gamma_{\mathcal{S}}(H) = \text{ReLU}(\hat{A} H W_s + b_s)$ where $\hat{A} = \tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2}$.
- **Benchmark Role**: Ultra-fast head-to-head **4-way static graph shootout** (`stgcn_bin`, `stgcn_type`, `stgcn_dist`, `stgcn_sim_train`) to determine the strongest single static adjacency matrix.

#### Type 2: A3T-GCN (Attention Temporal Graph Convolutional Network — Track 2A)
- **Core Design**: Combines per-step spatial GCN on `A_dist` (`norm="symmetric"`) inside a recurrent GRU cell with **Global Temporal Soft Attention** over all 19 past hidden states:
$$e_\tau = w_a^T \tanh(W_a h_\tau + b_a), \qquad \alpha_\tau = \frac{\exp(e_\tau)}{\sum_{k=1}^{19} \exp(e_k)}, \qquad c_{\text{att}} = \sum_{\tau=1}^{19} \alpha_\tau h_\tau$$
- **Benchmark Role**: Tests whether attending explicitly to critical earlier slots (e.g., 08:00 AM office arrivals predicting 18:00 PM outbound boardings) lowers **Peak Rush-Hour MAE** compared to plain recurrent states.

#### Type 3: DCRNN (Diffusion Convolutional Recurrent Neural Network — Track 3)
- **Core Design**: Models metro flow as a **bidirectional $K$-step random walk** over `A_dist` (`norm="bidirectional"`):
$$X \star_{\mathcal{G}} f_\theta = \sum_{k=0}^{K-1} \left(\theta_{k,1} P_{\text{fwd}}^k + \theta_{k,2} P_{\text{bwd}}^k\right) X$$
  embedded inside every gate of an **Encoder–Decoder Seq2Seq GRU (DCGRU)** (`19` encoder + `19` decoder steps = `38` sequential diffusion steps/batch), trained with **Scheduled Sampling** to gradually replace ground-truth decoder inputs with the model's own predictions.
- **Benchmark Role**: Classic directional traffic diffusion benchmark; slowest per epoch (`~5–10×` slower than CNN STGNNs), run on Colab T4 / Kaggle GPU with `fp16` AMP.

#### Type 4: AGCRN (Adaptive Graph Convolutional Recurrent Network — Track 2B)
- **Core Design**: Takes **zero manual maps (`mode="none"`)** and learns a trainable node embedding $E \in \mathbb{R}^{266 \times d}$ powering two mechanisms inside a GRU:
  1. **Data-Adaptive Graph Generation (DAGG)**: Infers the adjacency directly via $\text{Softmax}(\text{ReLU}(E E^T))$.
  2. **Node-Adaptive Parameter Learning (NAPL)**: Factorizes station-specific weights ($W_{\mathcal{G}} = E \cdot W_{\text{pool}},\ b_{\mathcal{G}} = E \cdot b_{\text{pool}}$) so `Gangnam` and suburban `Suraksan` don't share identical GCN filters without exploding parameter count:
$$Z = \left(I_N + \text{Softmax}(\text{ReLU}(E E^T))\right) X (E \cdot W_{\text{pool}}) + E \cdot b_{\text{pool}}$$
- **Benchmark Role**: Tests whether a completely map-free, data-driven STGNN can rival physically grounded and hybrid graphs.

#### Type 5: Graph WaveNet (Multi-Graph Hybrid Champion Suite — Track 4)
- **Core Design**: Stacks exponentially dilated causal 1D **Gated TCN** layers ($d \in \{1, 2, 1, 2, 1, 2, 4\}$ covering the full `19`-slot day in parallel):
$$h = \tanh(\Theta_f \star_d X + b_f) \odot \sigma(\Theta_g \star_d X + b_g)$$
  paired with **Parallel Multi-Graph Diffusion** across static bidirectional supports AND an asymmetric end-to-end **Self-Adaptive Matrix** $A_{\text{adp}} = \text{Softmax}(\text{ReLU}(E_1 E_2^T))$ ($E_1, E_2 \in \mathbb{R}^{266 \times 10}$):
$$Z = \sum_{P \in \mathcal{P}} \sum_{k=0}^{K} P^k H W_{P, k}$$
  Skip connections from every layer sum into a direct `1×1` Conv head projecting `(B, 19, 266)` in one shot.

[FIG_GWNET]

- **Benchmark Role**: Primary champion suite evaluating **4 Hybrid Formulations** on one identical backbone: **Hybrid 1** (`hybrid_dist_sim`), **Hybrid 2** (`hybrid_dist_adp` — favorite), **Hybrid 3** (`hybrid_triple`), and **Hybrid 5** (`hybrid_multiphys`: `A_track + A_transfer + A_walk`).

#### Type 6: ASTGCN / Dynamic Spatial-Temporal Attention (Hybrid 4 — Track 5)
- **Core Design**: Recomputes an input-conditioned **`266 × 266` Dynamic Spatial Attention** map $S'$ and a **`19 × 19` Temporal Attention** map $E'$ for every window, then modulates Chebyshev graph convolutions over static `A_dist` via element-wise Hadamard product:
$$S = V_s \cdot \sigma\!\left((X W_1) W_2 (W_3 X)^T + b_s\right), \qquad g_\theta \star_{\mathcal{G}} X = \sum_{k=0}^{K-1} \theta_k \left(T_k(\tilde{L}) \odot \text{Softmax}(S)\right) X$$
- **Benchmark Role**: Evaluates **Hybrid 4 (`hybrid_dynamic`)**, testing whether hour-by-hour shifting graph attention beats statically-adaptive `Graph WaveNet` (`Hybrid 2`). Highest VRAM footprint (`(B, 19, 266, 266)` tensors) → trained on Colab T4 (`15 GB`, `bs = 32`, `lr = 5e-4`, `fp16` AMP).

### 2.4 Shared Loss, Scorecard & Training Protocol
- **Loss (`COVIDWeightedLoss`)**: COVID-weighted **Huber Loss** (`delta = 1.0`, or `"mae"`) on normalized Boarding predictions using RAM-mapped tiered weights $W_{b,h}$ (`1.0` Normal, `0.3` Peak COVID, `0.6` Early-2022 Recovery):
$$\mathcal{L} = \frac{\sum_{b, h, n} W_{b, h} \cdot \ell_{\delta}(\hat{Y}_{b, h, n} - Y_{b, h, n})}{\max(\epsilon,\ \sum_{b, h, n} W_{b, h})}$$
- **Evaluation (`metrics.py`)**: Predictions are inverse-scaled ($\hat{y} = \max(0, \hat{y}_{\text{norm}} \cdot 1151.52 + 882.70)$) and scored on **MAE, RMSE, WAPE (%), Accuracy (`100 − WAPE`), $R^2$ (%), sMAPE (%), and Under-Prediction Rate (%)** across **Overall**, **Multi-Horizon (`+1h, +3h, +6h, +12h, +19h`)**, and **Fleet Rush Hours** (Morning `07:00–09:00`, Evening `17:00–20:00`). Models tune strictly on **`Val (2023)`** and run **`Test (2024–2025)` ONCE** on their best checkpoint (`AdamW`, `ReduceLROnPlateau`, `grad_clip=5.0`, early stopping patience `10`).

---

## 3. All 10 Input Features (Channel-by-Channel Details)

### 3.1 Canonical 19-Slot Timeline, Splits & Lazy Tensor Layout
Seoul Metro closes overnight (~`01:00–05:00`), so all 15 annual CSVs (`2011–2025`) are unified into **`19` uniform hourly operating slots/day**:

| Slot(s) | Time Window | Operational Role |
| :---: | :--- | :--- |
| `0` | `Before 06:00` *(maps `05:00-06:00` in 2011–2018)* | First opening trains |
| `1` | `06:00–07:00` | Early commuter ramp-up |
| **`2 – 3`** | **`07:00–09:00`** | **Morning Peak Rush Hour (Fleet-Critical)** |
| `4 – 11` | `09:00–17:00` | Midday & afternoon baseline |
| **`12 – 14`** | **`17:00–20:00`** | **Evening Peak Rush Hour (Fleet-Critical)** |
| `15 – 17` | `20:00–23:00` | Evening & nightlife wind-down |
| `18` | `After 23:00` *(`23:00–24:00 + After 24:00`)* | Closing trains before overnight shutdown |

- **Chronological Splits (`5,479` days = `104,101` steps)**:
  - **Train (`2011–2022`)**: `4,383` days = `83,277` steps → **`83,107` sliding windows** (`1,299` batches @ `bs=64`, shuffled per epoch)
  - **Validation (`2023`)**: `365` days = `6,935` steps → **`6,917` windows** (chronological, clean post-COVID normal)
  - **Test (`2024–2025`)**: `731` days = `13,889` steps → **`13,871` windows** (chronological, untouched steady state)
- **Memory-Efficient Assembly**: Station flows live in `flows.npy` `(104101, 266, 2)` (`221.5 MB`), while the `7` station-invariant calendar/regime features live in `time_feats.npy` `(104101, 7)` (`2.9 MB`) and are broadcast to `(19, 266, 7)` lazily inside PyTorch's `__getitem__` — yielding `X: (B, 19, 266, 10)` in `< 300 MB` RAM.

### 3.2 Summary Table of All 10 Input Feature Channels

| Ch | Feature Name | Category | Varies by Node? | Scaling / Formula | Key Verified Stats / Coverage |
| :-: | :--- | :--- | :---: | :--- | :--- |
| **`0`** | **`boarding`** | Historical Flow | **Yes** | Global Train-only Z-score | $\mu = 882.70,\ \sigma = 1151.52$ (raw `0 – ~26,951`) |
| **`1`** | **`alighting`** | Aux Flow (`≤ t−1`) | **Yes** | Global Train-only Z-score | $\mu = 882.33,\ \sigma = 1207.28$ *(toggle: `use_alighting`)* |
| **`2`** | **`boarding_last_week`** | 7-Day Lag Flow | **Yes** | Global Z-score at `t − 133` | Exact slot 7 days earlier *(toggle: `use_weekly_lag`)* |
| **`3`** | **`hour_sin`** | Cyclical Time | Broadcast | $\sin(2\pi \cdot \text{slot} / 19)$ | `[-0.9966, +0.9966]` (`19`-slot unit circle) |
| **`4`** | **`hour_cos`** | Cyclical Time | Broadcast | $\cos(2\pi \cdot \text{slot} / 19)$ | `[-0.9864, +1.0000]` (`19`-slot unit circle) |
| **`5`** | **`dow_sin`** | Cyclical Time | Broadcast | $\sin(2\pi \cdot \text{dow} / 7)$ | `[-0.9749, +0.9749]` (`7`-day unit circle) |
| **`6`** | **`dow_cos`** | Cyclical Time | Broadcast | $\cos(2\pi \cdot \text{dow} / 7)$ | `[-0.9010, +1.0000]` (`7`-day unit circle) |
| **`7`** | **`is_weekend`** | Calendar Flag | Broadcast | $\mathbb{I}[\text{dow} \ge 5]$ | `{0.0, 1.0}` (Sat & Sun = `1.0`, `~28.6%` of steps) |
| **`8`** | **`is_kr_holiday`** | Calendar Flag | Broadcast | Official KR holiday set | `{0.0, 1.0}` (`256` dates = `4,864` slots = `4.67%`) |
| **`9`** | **`is_covid_restriction`** | Regime Flag | Broadcast | $\mathbb{I}[\text{covid\_tier} > 0]$ | `{0.0, 1.0}` (`851` days = `16,169` slots = `15.53%`) |

### 3.3 Detailed Specification of Each Feature

#### Channels `0–2`: Station-Specific Historical Passenger Flows
1. **Channel `0` — `boarding` (Past Observed Onboarding Counts)**:
   - Primary autoregressive input across past slots `[t−19 .. t−1]` after fixing the single blank `2022-08-31` `Station No` (`Gwangmyeongsageori → 2750`) and filling Jan–May `2022` post-midnight curfew NaNs with `0.0`.
   - Standardized using **Global Train-Only Z-score** (fit strictly on `2011–2022` steps `[0, 83277)` with hard leakage guards blocking `2023–2025`):
$$x^{(0)}_{\tau, n} = \frac{\text{Boarding}_{\tau, n} - 882.6975}{1151.5229}$$
   - **Why global (not per-station) scaling?** Preserves true relative station magnitude (`Gangnam` vs. quiet suburban stop) during Graph Convolution neighborhood aggregation. Future values of Channel `0` (`[t .. t+18]`) form the sole prediction target `Y`.

2. **Channel `1` — `alighting` (Past Observed Alighting Counts — Auxiliary Input Clue)**:
   - Standardized via Train-only Z-score: $x^{(1)}_{\tau, n} = (\text{Alighting}_{\tau, n} - 882.3323) / 1207.2800$. (Higher $\sigma_A$ reflects sharper concentration of morning arrivals into CBD hubs.)
   - **Strictly historical (`≤ t−1`) — NEVER used in future steps or target `Y` (zero leakage).** Boosts boarding accuracy through **4 transit mechanisms**:
     - *Boomerang / Office Accumulation*: Morning arrivals at `Gangnam` / `Yeouido` directly determine evening outbound boarding volume 8–10h later.
     - *Unscheduled Events Radar*: Abnormal pre-event alighting at `Sports Complex` or `World Cup Stadium` warns of post-event boarding surges invisible to calendars.
     - *2–4h Retail/Leisure Return Waves*: Shoppers alighting at `Hongik Univ.` / `Myeong-dong` return to board hours later.
     - *Transfer-Hub Spillover*: Heavy alighting at interchanges pushes demand onto intersecting lines via `A_transfer`.
   - Quantitatively tested in Stage 4 Ablation 1 (`use_alighting=False` vs. `True`).

3. **Channel `2` — `boarding_last_week` (7-Day Weekly Lag Boarding at `t − 133`)**:
   - Exact normalized `Boarding` for the same station and hour **7 calendar days earlier** (`7 × 19 = 133` slots prior): $x^{(2)}_{\tau, n} = x^{(0)}_{\tau - 133, n}$ (slices `[t−152 .. t−133]`).
   - **Why critical?** A `19`-slot lookback only sees *yesterday* — on Saturday morning, yesterday was Friday (weekday rush!), whereas Channel `2` supplies last Saturday's exact station rhythm, automatically anchors multi-year ridership drift, and lets STGNNs learn precise residual improvements on top of the strong `SeasonalNaive_7d` floor. Boundary-guarded (`min_past = 152` → zero negative-index wrap-around).

#### Channels `3–6`: Cyclical Periodic Time Encodings
4. **Channels `3` & `4` — `hour_sin` and `hour_cos` (Operating-Slot Unit Circle, Period = `19`)**:
$$x^{(3)}_\tau = \sin\!\left(\frac{2\pi \cdot \text{slot}(\tau)}{19}\right), \qquad x^{(4)}_\tau = \cos\!\left(\frac{2\pi \cdot \text{slot}(\tau)}{19}\right)$$
   - Maps all 19 operating slots uniformly around the unit circle so closing `Slot 18` (`After 23:00`) sits smoothly adjacent to opening `Slot 0` (`Before 06:00`) at identical Euclidean distance (`0.3292`) without the artificial `18 → 0` jump of raw integers. Pairing `sin` + `cos` ensures every slot has a unique 2D coordinate bounded in `[-1, 1]`.

5. **Channels `5` & `6` — `dow_sin` and `dow_cos` (Day-of-Week Unit Circle, Period = `7`)**:
$$x^{(5)}_\tau = \sin\!\left(\frac{2\pi \cdot \text{dow}(\tau)}{7}\right), \qquad x^{(6)}_\tau = \cos\!\left(\frac{2\pi \cdot \text{dow}(\tau)}{7}\right)$$
   - Captures fine weekday/weekend nuances beyond a binary weekend flag: **Friday evenings (`dow=4`)** surge in nightlife hubs (`Hongdae`, `Gangnam`, `Itaewon`), **Monday mornings (`dow=0`)** exhibit distinct commute ramp-up, and **Saturdays (`dow=5`)** run significantly busier than **Sundays (`dow=6`)**, while keeping Sunday smoothly adjacent to Monday.

#### Channels `7–9`: Calendar & Structural Regime Indicator Flags
6. **Channel `7` — `is_weekend` (Binary Weekend Flag)**:
   - $x^{(7)}_\tau = \mathbb{I}[\text{dow}(\tau) \ge 5] \in \{0.0, 1.0\}$ (`1.0` on Saturday/Sunday, `0.0` Monday–Friday). Allows shallow/linear layers to switch immediately between sharp bimodal weekday rush curves and smooth unimodal weekend curves.

7. **Channel `8` — `is_kr_holiday` (Official South Korea National Holiday Flag)**:
   - $x^{(8)}_\tau = \mathbb{I}[\text{date}(\tau) \in \mathcal{H}_{\text{KR}}] \in \{0.0, 1.0\}$, covering **`256` official South Korean national holiday dates (`4,864` slots = `4.67%`)** across `2011–2025` fetched from the Calendarific v2 API and permanently cached in `processed/dataset/kr_holidays_2011_2025.json`.
   - Captures both **movable lunar holidays** (**Seollal**, **Chuseok**, **Buddha's Birthday**) and fixed/substitute holidays (Samiljeol, Children's Day, Memorial Day, Liberation Day, National Foundation Day, Hangeul Day, Christmas). Crucial because weekday holidays invert Seoul transit demand (office hubs drop 50–70% while `Seoul Station`, `Express Bus Terminal`, and `Gimpo Airport` surge) and alert the model when last week's lag (`Ch 2`) hit a holiday.

8. **Channel `9` — `is_covid_restriction` (Pandemic Structural-Regime Flag)**:
   - $x^{(9)}_\tau = \mathbb{I}[\text{2020-02-01} \le \text{date}(\tau) \le \text{2022-05-31}] \in \{0.0, 1.0\}$, covering **`851` days (`16,169` slots = `15.53%` total; `19.42%` of Train; `0.00%` of Val `2023` & Test `2024–2025`)**, paired with RAM-mapped `covid_tier.npy` loss weights:

| Tier | Date Range | Days / Slots | Share | Ch `9` Flag | Loss Weight | Ridership vs. `2019` |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`0` Normal** | `2011–2020-01` & `2022-06–2025` | `4,628 d` / `87,932` | `84.47%` | `0.0` | **`1.0`** | Baseline (`~17.6k` pre; `~15.5–16.3k` post) |
| **`1` Peak COVID** | `2020-02-01 .. 2021-12-31` | `700 d` / `13,300` | `12.78%` | `1.0` | **`0.3`** | **`-28.1%` to `-28.3%`** (`~12.6k/day`) |
| **`2` Recovery** | `2022-01-01 .. 2022-05-31` | `151 d` / `2,869` | `2.76%` | `1.0` | **`0.6`** | **`-19.2%`** + post-midnight curfew |

   - **Why keep + flag + down-weight?** Retains a gap-free 12-year training sequence and exposes lower ridership regimes (`12.6k–14.2k`) so post-COVID `2024–2025` (`~16.1k`) stays inside the learned interpolation range, while Channel `9` separates lockdown/curfew anomalies from normal operation (`0.0` at Val/Test) and tiered weights prevent lockdowns from dominating gradients.
