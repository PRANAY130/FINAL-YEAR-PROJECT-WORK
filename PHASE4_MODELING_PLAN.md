# Phase 4: Baseline & STGNN Modeling, Benchmarking & Ablations — Team Plan

> **Owner / Lead**: Pranay De · **Scope**: Train, tune, and benchmark all Non-Graph Baselines, Static-Graph STGNNs, Adaptive/Hybrid STGNNs (`Hybrids 1–5`), and Scientific Ablations (`D3, D6, D9`) on identical Phase 3 data & Fleet-Minimization metrics.
> **Locked Dataset & Splits**: `266` Seoul Metro stations (`2011–2025`, `104,101` 19-slot steps, **`F = 11` input features including target-aligned `boarding_last_week` `[t-133..t-115]` & `target_is_kr_holiday`**) · **Train** `2011–2022` (`83,126` windows) | **Val** `2023` (`6,917` windows) | **Test** `2024–2025` (`13,871` windows) · **Default Horizon**: `H = 19` (`1` full operating day) · **Baseline Floor to Beat (`00_seasonal_naive`)**: Val `2023` **`MAE = 97.94 | Acc = 88.21% | R2 = 90.57%`** (Peak `152.14`) | Test `2024–2025` **`MAE = 108.88 | Acc = 87.34% | R2 = 88.76%`** (Peak `178.20`).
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
| Phase 3 `evaluate_predictions(...)` scorecard (`Overall` MAE/RMSE/WAPE/**Accuracy%/$R^2$%**, `Multi-Horizon`, `Peak Rush`) | `batch_size`, `max_epochs`, early-stopping patience, `fp16` AMP, model-specific tricks (e.g., DCRNN scheduled sampling) |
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

## 3. Master Phase 4 Experiment Roadmap (`14` Core Neural Runs + `1` Naive Floor + `4` Ablations = `18` `.pt` Models / `19` Scorecards)

Instead of brute-forcing `9 models × 10 graphs = 90` wasteful runs, this **targeted 19-scorecard matrix** (`18` trained neural `.pt` models from `8` unique `.py` classes + `1` zero-training Seasonal Naive floor) proves **every single research claim** in `RESEARCH_LOG.md` cleanly:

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

### Stage 1–3 — Baseline Track + 5 Parallel STGNN Tracks *(100% Simultaneous Direct-to-`main`, Zero Merge Conflicts!)*

> **How Zero Merge Conflicts Are Guaranteed (Even Pushing Directly to `main`!)**:
> 1. **Strict Exclusive File Ownership**: Each track owns **100% disjoint filenames** across `notebooks/`, `src/models/`, and `results/`. **Zero teammates ever edit the same file!**
> 2. **Shared Files Are Strictly Read-Only During Stages 1–3**: Only **Lead (Pranay)** edits `PHASE4_MODELING_PLAN.md`, `PHASE4_TEAM_README.md`, `PROJECT_CONTEXT.md`, `RESEARCH_LOG.md`, `src/data/*`, `src/models/graph_loader.py`, `src/models/metrics.py`, `src/models/checkpoint_manager.py`, and `notebooks/00_Team_Setup_and_Colab_Starter.ipynb`.
> 3. **Direct-to-`main` Safe Rule**: Stage ONLY your own files and always run **`git pull --rebase origin main`** right before **`git push origin main`**.

#### Track 0 — Non-Graph Baselines *(Separate From the 5 STGNN Tracks — Fast Ceiling)*
| Track | Models & Runs Owned | Exclusive Files Owned | Exact `model_key`s | Best Hardware | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **Track 0** *(Baselines)* | **Shared MLP** (`none`) + **Shared GRU** (`none`) *(2 fast runs)* | `notebooks/01_Shared_MLP.ipynb`, `notebooks/02_Shared_GRU.ipynb`, `src/models/mlp.py`, `src/models/gru.py`, `results/01_shared_mlp_scorecard.json`, `results/02_shared_gru_scorecard.json` | `shared_mlp`<br>`shared_gru` | Laptop CPU/GPU or Colab T4 | Lead (Pranay) | `[x] DONE (2/2)` |

#### The 5 Independent STGNN Tracks *(All 5 Run Simultaneously!)*
| STGNN Track | STGNN Model(s) & Runs Owned | Exclusive Files Owned *(Nobody Else Touches These!)* | Exact `model_key`s *(For `.pt` Filenames)* | Best Hardware | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **STGNN Track 1** *(Static Graph Shootout)* | **STGCN** (`symmetric`) across all **4 static graphs**: `bin`, `type`, `dist`, `sim_train` (+ pure ablation) *(Conv runs)* | • `notebooks/03_STGCN.ipynb`<br>• `src/models/stgcn.py`<br>• `results/03a_stgcn_bin_scorecard.json`<br>• `results/03b_stgcn_type_scorecard.json`<br>• `results/03c_stgcn_dist_scorecard.json`<br>• `results/03d_stgcn_sim_train_scorecard.json`<br>• `results/03e_stgcn_sim_train_pure_scorecard.json` | `stgcn_bin`<br>`stgcn_type`<br>`stgcn_dist`<br>`stgcn_sim_train` | Laptop GPU or Colab T4 | Rudranil | `[x] DONE (4/4 + pure)` |
| **STGNN Track 2** *(GRU Attention + Pure Adaptive)* | **A3T-GCN** (`symmetric`, `dist`) + **AGCRN** (`none` + pure `A_adp`) *(2 medium GRU-STGNN runs)* | • `notebooks/04_A3TGCN.ipynb`<br>• `notebooks/06_AGCRN.ipynb`<br>• `src/models/a3tgcn.py`<br>• `src/models/agcrn.py`<br>• `results/04_a3tgcn_dist_scorecard.json`<br>• `results/06_agcrn_adp_scorecard.json` | `a3tgcn_dist`<br>`agcrn_adp` | Laptop GPU or Colab T4 | Thirtharaj | `[x] DONE (2/2)` |
| **STGNN Track 3A** *(Directional Diffusion — Physical)* | **DCRNN** (`bidirectional`, `dist`) *(builds shared `src/models/dcrnn.py` once + Seq2Seq diffusion run)* | • `notebooks/05_DCRNN.ipynb`<br>• `src/models/dcrnn.py` *(shared)*<br>• `results/05_dcrnn_dist_scorecard.json` | `dcrnn_dist` | **Colab T4 / Kaggle GPU** | Shreya | `[~] TRAINING` |
| **STGNN Track 3B** *(Directional Diffusion — Similarity)* | **DCRNN** (`bidirectional`, `sim_train`) *(reuses `src/models/dcrnn.py` unmodified on `A_sim_train`)* | • `notebooks/05b_DCRNN_Sim.ipynb`<br>• `results/05b_dcrnn_sim_train_scorecard.json` | `dcrnn_sim_train` | **Colab T4 / Kaggle GPU** | Lead (Pranay) | `[~] BUILT — READY TO TRAIN` |
| **STGNN Track 4A** *(Hybrid 1 — Physical + Similarity)* | **Graph WaveNet** (`bidirectional`): **Hybrid 1** (`hybrid_dist_sim`) *(builds shared `src/models/graph_wavenet.py` ONCE)* | • `src/models/graph_wavenet.py` *(built ONCE)*<br>• `notebooks/07a_GraphWaveNet_H1_DistSim.ipynb`<br>• `results/07a_gwnet_hybrid1_scorecard.json` | `gwnet_hybrid1` | Laptop RTX 3050 Ti or Colab/Kaggle T4 | _Track 4_ | `[~] BUILT — READY TO TRAIN` |
| **STGNN Track 4B** *(Hybrid 2 — Physical + Adaptive)* | **Graph WaveNet** (`bidirectional`): **Hybrid 2** (`hybrid_dist_adp`) *(reuses `graph_wavenet.py`)* | • `notebooks/07b_GraphWaveNet_H2_DistAdp.ipynb`<br>• `results/07b_gwnet_hybrid2_scorecard.json` | `gwnet_hybrid2` | Laptop RTX 3050 Ti or Colab/Kaggle T4 | _Track 4_ | `[~] BUILT — READY TO TRAIN` |
| **STGNN Track 4C** *(Hybrid 3 — Triple Hybrid)* | **Graph WaveNet** (`bidirectional`): **Hybrid 3** (`hybrid_triple`) *(reuses `graph_wavenet.py`)* | • `notebooks/07c_GraphWaveNet_H3_Triple.ipynb`<br>• `results/07c_gwnet_hybrid3_scorecard.json` | `gwnet_hybrid3` | Laptop RTX 3050 Ti or Colab/Kaggle T4 | _Track 4_ | `[~] BUILT — READY TO TRAIN` |
| **STGNN Track 4D** *(Hybrid 5 — Multi-Physics)* | **Graph WaveNet** (`bidirectional`): **Hybrid 5** (`hybrid_multiphys`) *(reuses `graph_wavenet.py` + 4-Hybrid comparison)* | • `notebooks/07d_GraphWaveNet_H5_MultiPhys.ipynb`<br>• `results/07d_gwnet_hybrid5_scorecard.json` | `gwnet_hybrid5` | Laptop RTX 3050 Ti or Colab/Kaggle T4 | _Track 4_ | `[~] BUILT — READY TO TRAIN` |
| **STGNN Track 5** *(Dynamic Spatial Attn — Dedicated!)* | **ASTGCN** (**Hybrid 4**: `symmetric`, `hybrid_dynamic` = `A_dist + A_dyn(t)`) *(1 dedicated high-VRAM dynamic attention run)* | • `notebooks/08_ASTGCN_Dynamic.ipynb`<br>• `src/models/astgcn.py`<br>• `results/08_astgcn_hybrid4_scorecard.json` | `astgcn_hybrid4` | **Colab T4 (`15 GB`) / Kaggle GPU** *(highest VRAM)* | _Teammate 5_ | `[ ] TODO` |

---

### Stage 4 — Scientific Ablations on the Champion Model *(Lead Pranay — After Track 1–5 Finish)*
| Run ID | Notebook & Exclusive Output Files | What It Tests | Purpose for Final Report | Owner | Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Abl 1** | `notebooks/09_Champion_Ablations.ipynb` → `results/09a_abl_no_alighting_scorecard.json` | `use_alighting=False` vs. `True` | Quantifies exact boarding MAE drop from past `Alighting` (`D6`) | Lead (Pranay) | `[ ] TODO` |
| **Abl 2–3** | `notebooks/09_Champion_Ablations.ipynb` → `results/09b_abl_covid_w1_scorecard.json`, `09c_abl_covid_w0_scorecard.json` | `covid_weight=(0.3, 0.6)` vs. `1.0` vs. `0.0` | Proves tiered COVID down-weighting beats unweighted & hard-drop (`D3`) | Lead (Pranay) | `[ ] TODO` |
| **Abl 4** | `notebooks/09_Champion_Ablations.ipynb` → `results/09d_abl_h3_scorecard.json` | `horizon=3` vs. `horizon=19` | Compares 3h specialist vs. 1-day direct model on `+1h..+3h` (`D9`) | Lead (Pranay) | `[ ] TODO` |

### Stage 5 — Master Leaderboard, Interpretability & Error Diagnostics *(Lead Pranay)*
| Step | Deliverable | What It Produces | Owner | Status |
| :---: | :--- | :--- | :--- | :---: |
| **5.1** | `notebooks/10_Master_Leaderboard_and_Analysis.ipynb` | Auto-compiled Test (`2024–2025`) comparison table (Overall + `+1h/+3h/+6h/+12h/+19h` + Rush-Hour MAE & Under-Prediction Rate), Gangnam/Seoul Station/Hongdae prediction plots, learned `A_adp` edge map vs. real Seoul Metro, and worst-error holiday/station breakdown | Lead (Pranay) | `[ ] TODO` |

---

## 4B. Zero-Merge-Conflict Direct-to-`main` Git & Colab Playbook

### Step A — Sync Latest `main` (Run Once Before Starting)
```bash
git checkout main
git pull --rebase origin main
```
*(If working on Google Colab, run **Section 2** then **Section 1** of read-only `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` to verify your GPU, Drive mount, and auto-built tensors.)*

### Step B — Mandatory `nn.Module` Interface Contract *(So Lead Can Load Every `.pt`)*
Every `src/models/<model_name>.py` MUST accept inputs from `train_loader` directly:
- **Input `x`**: `torch.Tensor` of shape `(B, L=19, N=266, F=11)` *(or `F=10` if `use_alighting=False`; includes `target_is_kr_holiday`)*
- **Output `y_hat`**: `torch.Tensor` of shape `(B, H=19, N=266)` *(normalized Boarding ONLY — pass `horizon` via `model_kwargs` so `H=3` works too!)*
- **Static graphs**: Pass `supports` inside `__init__` or register via `self.register_buffer(...)` from `load_graphs(...)`.

### Step C — Train & Auto-Rank Checkpoints Freely Inside Your `.ipynb`
- Experiment with as many tweaks as you like (Run 1, Run 2, Run 3, ...) strictly watching **`Val (2023) MAE`**.
- Call `save_resume_checkpoint(...)` each epoch (survives Colab disconnects!) and `finalize_and_rank_run(...)` at the end of each run (automatically keeps your single best trial in `best_models/<model_key>_best.pt` and archives other trials in `other_models/<model_key>/`).
- Once ALL tuning is finished, load `best_models/<model_key>_best.pt`, evaluate **ONCE** on `test_loader (2024–2025)`, and call `save_scorecard(...)` to generate `results/<run_id>_scorecard.json`.

### Step D — Push ONLY Your Owned Files Directly to `main` (Zero-Conflict Guarantee!)
```bash
git status                           # Verify ONLY your owned .ipynb, .py, and .json appear!
git add notebooks/<your>.ipynb src/models/<your>.py results/<your>_scorecard.json
git commit -m "feat(phase4): add Track X <ModelName> notebook, class, and scorecard"
git pull --rebase origin main        # Pulls teammates' brand-new files cleanly (0% conflicts!)
git push origin main
```
- Send your winning **`<model_key>_best.pt`** file(s) from Google Drive (`My Drive/FYP_SeoulMetro/checkpoints/best_models/`) directly to **Pranay**!

> **Never Run `git add .` Blindly!** Always stage only your own 3 file types (`.ipynb`, `.py`, `.json`) — and NEVER edit `PHASE4_MODELING_PLAN.md`, `PHASE4_TEAM_README.md`, `PROJECT_CONTEXT.md`, `RESEARCH_LOG.md`, or `00_Team_Setup_and_Colab_Starter.ipynb`!

---

## 5. Recommended Starting Training Defaults *(Not Forced — Tweak Freely on Val 2023!)*

| Setting | Recommended Default | Why |
| :--- | :--- | :--- |
| **Training Loss** | `COVIDWeightedLoss(loss_type="mae")` **or** `COVIDWeightedLoss("huber", huber_delta=0.1)` | **Critical scale note**: Because `boarding_std = 1151.52`, `huber_delta=1.0` acts like pure MSE up to `1,152` passengers! Use `"mae"` (directly optimizes MAE & WAPE) or `huber_delta=0.1` (`~115` passengers) for L1 gradients on medium/large errors. |
| **COVID Weight** | `covid_weight=(0.3, 0.6)` *(Phase 3 default)* | Keep locked across Stages 1–3 so all models are compared fairly; sweep only in Stage 4! |
| **Optimizer & LR** | `AdamW(lr=1e-3, weight_decay=1e-4)` | Stable default for Conv & RNN STGNNs (use `lr=5e-4` for Attention/ASTGCN). |
| **LR Scheduler** | `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)` | Automatically lowers LR when `Val (2023) MAE` plateaus (allows clean LR drops inside the 10-epoch patience window). |
| **Grad Clipping** | `clip_grad_norm_(model.parameters(), max_norm=5.0)` | Prevents RNN (`GRU`/`DCRNN`/`AGCRN`) gradient spikes. |
| **Epochs & Early Stop** | `max_epochs=60`, **`early_stop_patience=10`**, **Two-Phase (`warmup=20`, `min_delta=0.10` pax after Ep 20)** | Watches real-passenger **`Val (2023) MAE`**; Epochs `1–20` reset normally on any drop; Epochs `21+` still save best weights on any strict drop (`val_mae < best_val_mae`), but only reset the early-stop counter when improvement ≥ `0.10` pax (`~0.012%` Acc) over `es_best_val_mae`. |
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
