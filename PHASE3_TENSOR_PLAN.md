# Phase 3: Spatio-Temporal Tensors & Pre-Model PyTorch Harness — Implementation Tracker

> **Owner**: Pranay De (Solo Phase) · **Scope**: Everything **before** Phase 4 model training (zero model training code)
> **Locked Specs**: `266` stations (`station_index.json`) · `2011–2022` Train | `2023` Val | `2024–2025` Test · `19` hourly slots/day · Direct `H = 19` default (`H = 3` compatible) · Option 1 Auto-Build + SHA-256 Lock · CPU & NVIDIA CUDA device-agnostic
> **Strict Workspace Rules**:
> - **NEVER** modify anything in `d:\MY PROJECTS\SIH-2026`.
> - **IGNORE** legacy non-functional files in `Project/`.
> - **NEVER** commit `.env` or large `processed/dataset/*.npy` tensors to GitHub.

---

## Live Phase 3 Status Dashboard

| Step | Deliverable(s) | Purpose | Status |
| :---: | :--- | :--- | :---: |
| **Step 3.0** | `.gitignore`, `requirements_modeling.txt`, `PHASE3_TENSOR_PLAN.md` | GitHub 100 MB safety, clean cache ignore, modeling dependencies | `[x] DONE (2026-12-08)` |
| **Step 3.1** | `src/data/build_stgnn_dataset.py` → `processed/dataset/` (`kr_holidays_2011_2025.json`, `scaler_stats.json`, `dataset_metadata.json`, local `.npy` tensors) | Stitch `2011–2025` into `(104101, 266, 2)` flipbook + Calendarific KR holidays (`256` dates) + train-only scaler + SHA-256 lock | `[x] DONE (2026-12-08)` |
| **Step 3.2** | `src/data/stgnn_dataset.py` | Option 1 Auto-Build + SHA-256 verify + lazy PyTorch sliding-window `Dataset` & `create_dataloaders(...)` (`Train=83,107`, `Val=6,917`, `Test=13,871`) | `[x] DONE (2026-12-08)` |
| **Step 3.3** | `src/models/graph_loader.py` | Load & normalize all 7 static `.npy` graphs (`symmetric`, `bidirectional`, `sparse_pyg`) + all 10 `graph_mode` presets (`60/60` CPU+CUDA tests PASS) | `[x] DONE (2026-12-08)` |
| **Step 3.4** | `src/models/metrics.py` | `COVIDWeightedLoss` + inverse scaler + Fleet-Minimization scorecard (Overall MAE/RMSE/WAPE/**Accuracy%/$R^2$%**, Multi-Horizon, Rush-Hour) | `[x] DONE (2026-12-08)` |
| **Step 3.5** | `src/data/verify_phase3.py` → `processed/dataset/phase3_verification_report.json` | All 5 verification gates PASS + Val `2023` Seasonal Naive benchmark (`MAE=97.94`, `RMSE=327.70`, `WAPE=11.79%`, Peak `MAE=152.14`) | `[x] DONE (2026-12-08)` |
| **Step 3.6** | Sync `PROJECT_CONTEXT.md` & `RESEARCH_LOG.md` | Keep entire team aligned for Phase 4 Jupyter model notebooks | `[x] DONE (2026-12-08)` |

---

## Quick Usage Guide for Teammates (Phase 4 Jupyter Notebooks)

Once Phase 3 is marked `DONE` and pushed to `main`, every teammate (on CPU laptops, NVIDIA GPUs, Google Colab, or Kaggle) only needs:

```bash
git pull origin main
pip install -r requirements_modeling.txt
```

Then in **Cell 1** of any Phase 4 model `.ipynb` notebook:

```python
import torch
from src.data.stgnn_dataset import create_dataloaders
from src.models.graph_loader import load_graphs
from src.models.metrics import COVIDWeightedLoss, inverse_scale_boarding, evaluate_predictions

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Auto-builds local `processed/dataset/*.npy` (~15-20s on first run) & checks SHA-256!
train_loader, val_loader, test_loader, scaler = create_dataloaders(
    batch_size=64,
    lookback=19,
    horizon=19,               # 19 = full operating day (or pass 3 for 3h short-term!)
    covid_weight=(0.3, 0.6),  # In-RAM mapping: 0->1.0, 1->0.3 (peak), 2->0.6 (early 2022)
    use_alighting=True,       # Set False for Boarding-only ablation
    use_weekly_lag=True,      # Channel #3: same hour 7 days earlier (t - 133)
    use_target_holiday=True,  # Channel #11 (F=11): known future KR holiday flag for t..t+18
)

# Load any static or hybrid graph preset cleanly onto `device`
graphs = load_graphs(mode="hybrid_dist_adp", norm="bidirectional", device=device)
```

> **Note on GPUs**: CUDA works **only** on NVIDIA GPUs. Every Phase 3 module is 100% device-agnostic (`cuda` if available, else `cpu`). Teammates without an NVIDIA GPU can run small tests locally on CPU and run full Phase 4 training free on **Google Colab / Kaggle NVIDIA T4 GPUs**!
