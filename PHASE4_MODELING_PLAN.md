# Phase 4: Baseline & STGNN Modeling, Benchmarking & Ablations — Team Plan

> **Owner / Lead**: Pranay De · **Scope**: Train, tune, and benchmark all Non-Graph Baselines, Static-Graph STGNNs, Adaptive/Hybrid STGNNs (`Hybrids 1–5`), and Scientific Ablations (`D3, D6, D9`) on identical Phase 3 data & Fleet-Minimization metrics.
> **Locked Dataset & Splits**: `266` Seoul Metro stations (`2011–2025`, `104,101` 19-slot steps) · **Train** `2011–2022` (`83,107` windows) | **Val** `2023` (`6,917` windows) | **Test** `2024–2025` (`13,871` windows) · **Default Horizon**: `H = 19` (`1` full operating day) · **Baseline Floor to Beat (`Val 2023` Seasonal Naive)**: `Overall MAE = 97.94 | RMSE = 327.70 | WAPE = 11.79% | Peak Rush MAE = 152.14 | UnderPred = 49.3%`.
> **Strict Workspace Rules**:
> - **NEVER** modify anything inside `d:\MY PROJECTS\SIH-2026`.
> - **IGNORE** legacy non-functional files in `Project/`.
> - **NEVER** tune hyperparameters on **Test (`2024–2025`)** — tune strictly on **Val (`2023`)**, and run **Test (`2024–2025`) ONCE** on the final winning checkpoint!
> - **NEVER** commit `.pt` / `.pth` / `.ckpt` weights or `processed/dataset/*.npy` tensors to GitHub.

---

## 1. Golden Team Rules ("Lock the Exam, Free the Model")

| Locked *(Identical for Every Teammate)* | Free to Tweak *(Inside Your Own `.ipynb`)* |
| :--- | :--- |
| Phase 3 `create_dataloaders(...)` (`Train/Val/Test` fences + `scaler_stats.json`) | Full `nn.Module` architecture (`hidden_dim`, layers, dropout, activations, heads) |
| Phase 3 `load_graphs(mode=..., norm=..., device=...)` | Optimizer (`AdamW`/`Adam`), learning rate, LR scheduler, weight decay, gradient clip |
| Phase 3 `evaluate_predictions(...)` scorecard (`Overall`, `Multi-Horizon`, `Peak Rush`) | `batch_size`, `max_epochs`, early-stopping patience, `fp16` AMP, model-specific tricks (e.g., DCRNN scheduled sampling) |
| **1 Model = 1 Separate `.ipynb` File** *(zero Git JSON merge conflicts!)* | Final clean `nn.Module` class copied to `src/models/<model_name>.py` once finalized |
| **Read-Only Setup Notebook**: `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` stays untouched! | Every teammate exports `results/<run_name>_scorecard.json` (GitHub) + sends `<model_key>_best.pt` to Pranay |

---

## 2. Clean 2-Level Checkpoint & Delivery Architecture

Every teammate uses `src/models/checkpoint_manager.py` (works automatically on **Google Colab Drive** `My Drive/FYP_SeoulMetro/checkpoints/`, **Kaggle**, and **Local Laptops**):

```text
checkpoints/                             # Gitignored (`checkpoints/**/*.pt`)
├── best_models/                         # Flat! 1 click = all winning champions, clear filenames
│   ├── shared_mlp_best.pt
│   ├── shared_gru_best.pt
│   ├── stgcn_dist_best.pt
│   ├── gwnet_hybrid_dist_adp_best.pt
│   └── ...
└── other_models/                        # 1 folder per model (holds resume + non-winning trials)
    └── stgcn_dist/
        ├── last_resume.pt               # Single overwritten Colab crash-recovery checkpoint
        ├── run01_val72.40.pt            # Non-winning trials automatically archived
        ├── run02_val70.10.pt
        └── run04_val68.50.pt

results/                                 # TRACKED in GitHub (tiny JSONs for master leaderboard!)
├── 00_seasonal_naive_scorecard.json
├── 01_shared_mlp_scorecard.json
├── 02_shared_gru_scorecard.json
└── ...
```

- **How Multi-Run Auto-Ranking Works**: If you train 5 tweaks of `stgcn_dist` and Run #3 has the lowest `Val (2023) MAE`, Run #3 automatically stays in `best_models/stgcn_dist_best.pt` while Runs #1, #2, #4, and #5 are archived safely inside `other_models/stgcn_dist/` — a worse tweak can **never** overwrite your champion!
- **Standard `.pt` Dictionary Payload** *(so Lead Pranay can load ANY teammate's `.pt` effortlessly)*:
  ```python
  {
      "run_name": "stgcn_dist_run03",
      "model_key": "stgcn_dist",
      "model_name": "STGCN",
      "model_kwargs": {"in_features": 10, "hidden_dim": 64, "horizon": 19},
      "graph_mode": "dist",
      "graph_norm": "symmetric",
      "epoch": best_epoch,
      "val_mae": best_val_mae,
      "scaler_stats": scaler,
      "model_state_dict": model.state_dict(),
  }
  ```

---

## 3. Master Phase 4 Experiment Roadmap (`15` Core Runs + `4` Champion Ablations)

Instead of brute-forcing `9 models × 10 graphs = 90` wasteful runs, this **targeted 19-run matrix** proves **every single research claim** in `RESEARCH_LOG.md` cleanly:

```mermaid
flowchart TD
    P40["Phase 4.0: Lead Starter Kit (Pranay)\n.gitignore + checkpoint_manager.py + Read-Only 00_Setup.ipynb"]
    S1["Stage 1: Non-Graph Baselines\n00 Seasonal Naive · 01 MLP · 02 GRU"]
    S2["Stage 2: Static-Graph STGNNs\n03 STGCN (4 graphs) · 04 A3T-GCN · 05 DCRNN"]
    S3["Stage 3: Adaptive & Hybrid STGNNs\n06 AGCRN · 07 Graph WaveNet (Hybrids 1,2,3,5) · 08 ASTGCN (Hybrid 4)"]
    S4["Stage 4: Champion Ablations (on #1 Winner)\nNo-Alighting (D6) · COVID Weight Sweep (D3) · H=3 vs H=19 (D9)"]
    S5["Stage 5: Master Leaderboard & Diagnostics\n10_Master_Leaderboard_and_Analysis.ipynb"]

    P40 --> S1
    P40 --> S2
    P40 --> S3
    S1 --> S5
    S2 --> S5
    S3 --> S4
    S4 --> S5
```

> **Parallelism Tip**: As soon as **Phase 4.0** is pushed to `main`, **Stages 1, 2, and 3 can ALL run in parallel** across teammates! Only **Stage 4 (Ablations)** waits for the Stage 3 champion, and **Stage 5** aggregates everyone's `results/*.json` scorecards.

---

## 4. Live Phase 4 Dashboard & Model Track Assignments

### Phase 4.0 — Shared Setup Kit *(Pranay Solo — Prerequisite)*
| Step | Deliverable(s) | Purpose | Owner | Status |
| :---: | :--- | :--- | :--- | :---: |
| **4.0a** | `.gitignore` | Upgrade `checkpoints/*.pt` → `checkpoints/**/*.pt` (+ `.pth`/`.ckpt`) for nested folders | Lead (Pranay) | `[x] DONE (2026-12-08)` |
| **4.0b** | `src/models/checkpoint_manager.py` | Auto Colab/Kaggle/Local paths, `best_models/` auto-ranking, `last_resume.pt`, `save_scorecard(...)`, `load_best_checkpoint(...)` | Lead (Pranay) | `[x] DONE (2026-12-08)` |
| **4.0c** | `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` | **Strictly read-only** onboarding & verification notebook (Section 1: Local tensor build/load/inspect FIRST; Section 2: Optional Colab T4/Kaggle setup) | Lead (Pranay) | `[x] DONE (2026-12-08)` |
| **4.0d** | `results/00_seasonal_naive_scorecard.json` | Record `Val (2023)` (`MAE=97.94`, `Peak=152.14`) + `Test (2024–2025)` (`MAE=108.88`, `Peak=178.20`) zero-training Seasonal Naive baseline floor | Lead (Pranay) | `[x] DONE (2026-12-08)` |

### Stage 1 — Non-Graph Baselines *(NOT STGNNs — Proves Spatial Graphs Add Value)*
| Run ID | Notebook & Model Class | Graph Preset | Hardware | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Run 01** | `notebooks/01_Shared_MLP.ipynb` (`src/models/mlp.py`) | `none` | Laptop CPU/GPU | _Assign_ | `[ ] TODO` |
| **Run 02** | `notebooks/02_Shared_GRU.ipynb` (`src/models/gru.py`) | `none` | Laptop GPU / Colab | _Assign_ | `[ ] TODO` |

### Stage 2 — Static-Graph STGNNs *(Tests All 4 Single Static Graphs + RNN/Diffusion Variants)*
| Run ID | Notebook & Model Class | Graph Preset & Norm | Hardware | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Runs 03a–03d** | `notebooks/03_STGCN.ipynb` (`src/models/stgcn.py`) | `symmetric`: **`bin`**, **`type`**, **`dist`**, **`sim_train`** *(4-way static graph shootout!)* | Laptop GPU / Colab | _Assign_ | `[ ] TODO` |
| **Run 04** | `notebooks/04_A3TGCN.ipynb` (`src/models/a3tgcn.py`) | `symmetric`: **`dist`** | Laptop GPU / Colab | _Assign_ | `[ ] TODO` |
| **Run 05** | `notebooks/05_DCRNN.ipynb` (`src/models/dcrnn.py`) | `bidirectional`: **`dist`** *(slowest — sequential diffusion GRU)* | **Colab T4 / Kaggle** | _Assign_ | `[ ] TODO` |

### Stage 3 — Adaptive & Hybrid STGNNs *(Core Thesis Showcase — All 5 Hybrids!)*
| Run ID | Notebook & Model Class | Graph Preset & Norm | Hardware | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Run 06** | `notebooks/06_AGCRN.ipynb` (`src/models/agcrn.py`) | `none` + internal **`A_adp`** *(purely data-driven graph)* | Laptop GPU / Colab | _Assign_ | `[ ] TODO` |
| **Runs 07a–07d** | `notebooks/07_GraphWaveNet.ipynb` (`src/models/graph_wavenet.py`) | `bidirectional`: **Hybrid 1** (`hybrid_dist_sim`), **Hybrid 2** (`hybrid_dist_adp`), **Hybrid 3** (`hybrid_triple`), **Hybrid 5** (`hybrid_multiphys`) | Laptop GPU / Colab | _Assign_ | `[ ] TODO` |
| **Run 08** | `notebooks/08_ASTGCN_Dynamic.ipynb` (`src/models/astgcn.py`) | `symmetric`: **Hybrid 4** (`hybrid_dynamic` = `A_dist + A_dyn(t)`) *(highest VRAM)* | **Colab T4 (`15 GB`) / Kaggle** | _Assign_ | `[ ] TODO` |

### Stage 4 — Scientific Ablations on the Champion Model *(Proves D3, D6, D9!)*
| Run ID | Notebook | What It Tests | Purpose for Final Report | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Abl 1** | `notebooks/09_Champion_Ablations.ipynb` | `use_alighting=False` vs. `True` | Quantifies exact boarding MAE drop from past `Alighting` (`D6`) | Lead (Pranay) | `[ ] TODO` |
| **Abl 2–3** | `notebooks/09_Champion_Ablations.ipynb` | `covid_weight=(0.3, 0.6)` vs. `1.0` vs. `0.0` | Proves tiered COVID down-weighting beats unweighted & hard-drop (`D3`) | Lead (Pranay) | `[ ] TODO` |
| **Abl 4** | `notebooks/09_Champion_Ablations.ipynb` | `horizon=3` vs. `horizon=19` | Compares 3h specialist vs. 1-day direct model on `+1h..+3h` (`D9`) | Lead (Pranay) | `[ ] TODO` |

### Stage 5 — Master Leaderboard, Interpretability & Error Diagnostics
| Step | Deliverable | What It Produces | Owner | Status |
| :---: | :--- | :--- | :--- | :---: |
| **5.1** | `notebooks/10_Master_Leaderboard_and_Analysis.ipynb` | Auto-compiled Test (`2024–2025`) comparison table (Overall + `+1h/+3h/+6h/+12h/+19h` + Rush-Hour MAE & Under-Prediction Rate), Gangnam/Seoul Station/Hongdae prediction plots, learned `A_adp` edge map vs. real Seoul Metro, and worst-error holiday/station breakdown | Lead (Pranay) | `[ ] TODO` |

---

## 5. Recommended Starting Training Defaults *(Not Forced — Tweak Freely on Val 2023!)*

| Setting | Recommended Default | Why |
| :--- | :--- | :--- |
| **Training Loss** | `COVIDWeightedLoss(loss_type="huber", huber_delta=1.0)` | Smooth near zero like MSE (crisp convergence) + linear on giant Gangnam rush-hour spikes like MAE (no exploding gradients). *(`"mae"` is also great to test on Val 2023.)* |
| **COVID Weight** | `covid_weight=(0.3, 0.6)` *(Phase 3 default)* | Keep locked across Stages 1–3 so all models are compared fairly; sweep only in Stage 4! |
| **Optimizer & LR** | `AdamW(lr=1e-3, weight_decay=1e-4)` | Stable default for Conv & RNN STGNNs (use `lr=5e-4` for Attention/ASTGCN). |
| **LR Scheduler** | `ReduceLROnPlateau(mode="min", factor=0.5, patience=4)` | Automatically lowers LR when `Val (2023) MAE` plateaus. |
| **Grad Clipping** | `clip_grad_norm_(model.parameters(), max_norm=5.0)` | Prevents RNN (`GRU`/`DCRNN`/`AGCRN`) gradient spikes. |
| **Epochs & Early Stop** | `max_epochs=60`, `early_stop_patience=10` | Watches real-passenger **`Val (2023) MAE`** after every epoch. |
| **Batch Size & AMP** | `batch_size=64` (`32` for `ASTGCN`), `fp16` AMP on CUDA | Cuts Colab T4 training time nearly in half (~15–35 min per STGNN run). |
| **Random Seed** | `42` | Reproducible runs across laptops & Colab. |

---

## 6. Teammate Definition of "Done" (Checklist Per Model)

Before marking your assigned model `[x] DONE`:
1. Model trained & tuned **strictly on `Val (2023)`** (`Test 2024–2025` NEVER used during tuning).
2. Final evaluation run **once** on `Test (2024–2025)` using the loaded `<model_key>_best.pt`.
3. Clean `.ipynb` pushed to GitHub (`notebooks/<NN>_<Model>.ipynb`, 1 clean log line/epoch + Val loss & sample station curve).
4. Clean final `nn.Module` class saved in `src/models/<model_name>.py` and pushed to GitHub.
5. Standardized scorecard saved & pushed to `results/<run_name>_scorecard.json`.
6. Winning `<model_key>_best.pt` sent directly to **Pranay (Team Lead)** for `checkpoints/best_models/`.
