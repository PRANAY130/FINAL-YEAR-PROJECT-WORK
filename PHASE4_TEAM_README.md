# Phase 4 — Team Implementation Guide (Zero-Merge-Conflict Playbook)

> **Project**: Passenger Onboarding Prediction for Fleet Minimization (Seoul Metro Lines 1–8, `266` Stations, `2011–2025`)  
> **Team Lead**: Pranay De · **Full Research Log**: `RESEARCH_LOG.md` · **Master Dashboard**: `PHASE4_MODELING_PLAN.md`  
> **Read This First**: Phases 0–3 & 4.0 are **100% done**. You do **NOT** need to clean CSVs, build adjacency matrices, fetch holidays, or write sliding windows — just import our Phase 3 loaders and focus 100% on building & tuning your assigned model(s)!

---

## 1. What Is Already Ready for You (1-Line Imports)

| What You Need | Ready-Made Function | Exact Output |
| :--- | :--- | :--- |
| **Train / Val / Test Data** | `from src.data.stgnn_dataset import create_dataloaders` | Auto-builds `processed/dataset/*.npy` (~15–20s on first run, **no API key needed**) & verifies SHA-256!<br>• **Train (`2011–2022`)**: `83,126` windows (`1,299` batches @ `bs=64`)<br>• **Val (`2023`)**: `6,917` windows<br>• **Test (`2024–2025`)**: `13,871` windows<br>• Batch shapes: `x: (B, 19, 266, 11)`, `y: (B, 19, 266)` *(Boarding ONLY)*, `w: (B, 19)`<br>• Channel #2 (`boarding_last_week`) is **target-aligned** (`[t-133..t-115]`, exact 7 days before `y`, zero leakage!) and Channel #10 is `target_is_kr_holiday`! |
| **Normalized Graphs** | `from src.models.graph_loader import load_graphs` | Loads & normalizes any of our `10` static/hybrid presets (`none`, `bin`, `type`, `dist`, `sim_train`, `hybrid_dist_sim`, `hybrid_dist_adp`, `hybrid_triple`, `hybrid_dynamic`, `hybrid_multiphys`) in `symmetric`, `bidirectional`, or `sparse_pyg` format straight onto your GPU/CPU. |
| **Loss & Grading** | `from src.models.metrics import COVIDWeightedLoss, inverse_scale_boarding, evaluate_predictions` | Shared COVID-weighted loss (`"huber"` or `"mae"`) + real-passenger scorecard (**Overall MAE/RMSE/WAPE/Accuracy%/$R^2$%/sMAPE**, **Multi-Horizon `+1h..+19h`**, and **Morning/Evening Rush-Hour MAE, Accuracy% & Under-Prediction Rate**). |
| **Auto-Ranking Saves** | `from src.models.checkpoint_manager import ...` | Auto-saves to Google Drive (`My Drive/FYP_SeoulMetro/checkpoints/`) on Colab or local `checkpoints/`. Keeps your #1 best trial in `best_models/` and archives older trials + `last_resume.pt` in `other_models/<model_key>/`. |

### Baseline Floor Every Model Must Beat *(Already Computed in `results/00_seasonal_naive_scorecard.json`)*
- **Seasonal Naive (`y_hat = same hour 7 days ago`)**:
  - **Val (`2023`)**: Overall **`MAE = 97.94`**, `RMSE = 327.70`, **`Acc = 88.21%`**, **`R2 = 90.57%`**, `WAPE = 11.79%` | Peak Rush **`MAE = 152.14`**, `UnderPred = 49.3%`
  - **Test (`2024–2025`)**: Overall **`MAE = 108.88`**, `RMSE = 367.03`, **`Acc = 87.34%`**, **`R2 = 88.76%`**, `WAPE = 12.66%` | Peak Rush **`MAE = 178.20`**, `UnderPred = 49.1%`

> **Total Models Across All Phases**: `18` trained neural `.pt` models (`2` Track 0 baselines + `12` STGNN runs across Tracks 1–5 + `4` Lead Stage-4 champion ablations) + `1` Seasonal Naive = **`19` JSON scorecards** in `results/`.

---

## 2. The 4 Non-Negotiable Team Rules

1. **ZERO Merge Conflicts (Exclusive File Ownership)**:
   - ONLY create/edit the **exact files listed in your Track row below** (`.ipynb`, `src/models/<your_model>.py`, `results/<your>_scorecard.json`).
   - **NEVER edit** `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` *(strictly read-only!)*, `src/data/*`, `graph_loader.py`, `metrics.py`, `checkpoint_manager.py`, or any `.md` file (`PHASE4_MODELING_PLAN.md`, `RESEARCH_LOG.md`, `PROJECT_CONTEXT.md` are **Lead-Only**).
2. **100% Freedom to Tweak Your Model ("Lock the Exam, Free the Model")**:
   - You are completely free to tune your architecture (`hidden_dim`, layers, dropout, heads), optimizer, learning rate, scheduler, `batch_size`, epochs, and training tricks inside your own `.ipynb`.
3. **NEVER Cheat on Test (`2024–2025`)**:
   - Watch **ONLY `Val (2023)` MAE** while tuning and early stopping.
   - Run **`Test (2024–2025)` ONCE** at the very end on your final loaded `<model_key>_best.pt`!
4. **NEVER Commit Heavy Weights or Tensors**:
   - `.pt` checkpoints and `processed/dataset/*.npy` are gitignored. Push ONLY your `.ipynb`, `src/models/<model>.py`, and tiny `results/*_scorecard.json`, and send your winning `<model_key>_best.pt` file(s) directly to **Pranay (Team Lead)**.
   - **NEVER touch `d:\MY PROJECTS\SIH-2026`** or legacy `Project/` files.

---

## 3. Baseline Track + 5 Independent STGNN Tracks *(100% Simultaneous, Zero File Overlap!)*

> **All 5 STGNN Tracks + Baselines start simultaneously on `main`!** Because every track owns completely disjoint filenames, pushing directly to `main` causes **0% merge conflicts** as long as everyone runs `git pull --rebase origin main` before `git push origin main`.

### Separate Baseline Track *(Non-Graph Ceiling — Fast, Outside the 5 STGNN Tracks)*
| Track | Models & Runs | Exclusive Files Owned | Exact `model_key`s | Hardware |
| :---: | :--- | :--- | :--- | :--- |
| **Track 0** *(Baselines)* | **Shared MLP** (`none`) + **Shared GRU** (`none`) *(2 fast runs)* | `notebooks/01_Shared_MLP.ipynb`, `notebooks/02_Shared_GRU.ipynb`, `src/models/mlp.py`, `src/models/gru.py`, `results/01_shared_mlp_scorecard.json`, `results/02_shared_gru_scorecard.json` | `shared_mlp`<br>`shared_gru` | Laptop CPU/GPU or Colab T4 |

### The 5 Independent STGNN Tracks *(1 Dedicated Track Per Teammate!)*
| STGNN Track | STGNN Model(s) & Runs Owned | Exclusive Files YOU Own *(Nobody Else Touches These!)* | Exact `model_key`s *(For `.pt` Names)* | Recommended Hardware |
| :---: | :--- | :--- | :--- | :--- |
| **STGNN Track 1** *(Static Graph Shootout)* | **STGCN** (`symmetric`) on all **4 static graphs**: `bin`, `type`, `dist`, `sim_train` *(4 fast Conv runs)* | • `notebooks/03_STGCN.ipynb`<br>• `src/models/stgcn.py`<br>• `results/03a_stgcn_bin_scorecard.json`<br>• `results/03b_stgcn_type_scorecard.json`<br>• `results/03c_stgcn_dist_scorecard.json`<br>• `results/03d_stgcn_sim_train_scorecard.json` | `stgcn_bin`<br>`stgcn_type`<br>`stgcn_dist`<br>`stgcn_sim_train` | Laptop GPU or Colab T4 |
| **STGNN Track 2** *(GRU Attention + Pure Adaptive)* | **A3T-GCN** (`symmetric`, `dist`) + **AGCRN** (`none` + learned `A_adp`) *(2 medium GRU-STGNN runs)* | • `notebooks/04_A3TGCN.ipynb`<br>• `notebooks/06_AGCRN.ipynb`<br>• `src/models/a3tgcn.py`<br>• `src/models/agcrn.py`<br>• `results/04_a3tgcn_dist_scorecard.json`<br>• `results/06_agcrn_adp_scorecard.json` | `a3tgcn_dist`<br>`agcrn_adp` | Laptop GPU or Colab T4 |
| **STGNN Track 3A & 3B** *(Directional Diffusion — 2 Separate Notebooks)* | **DCRNN** (`bidirectional`) on **`dist`** (Shreya) & **`sim_train`** (Pranay) *(both share `src/models/dcrnn.py` unmodified!)* | • `src/models/dcrnn.py` *(shared)*<br>• `notebooks/05_DCRNN.ipynb` → `results/05_dcrnn_dist_scorecard.json`<br>• `notebooks/05b_DCRNN_Sim.ipynb` → `results/05b_dcrnn_sim_train_scorecard.json` | `dcrnn_dist`<br>`dcrnn_sim_train` | **Colab T4 / Kaggle GPU** *(slowest per epoch)* |
| **STGNN Track 4A–4D** *(Graph WaveNet — **4 Separate Notebooks**, 1 Per Hybrid!)* | **Graph WaveNet** (`bidirectional`): **H1** (`hybrid_dist_sim`), **H2** (`hybrid_dist_adp`), **H3** (`hybrid_triple`), **H5** (`hybrid_multiphys`) *(all 4 share `src/models/graph_wavenet.py` built ONCE!)* | • `src/models/graph_wavenet.py` *(built ONCE)*<br>• `notebooks/07a_GraphWaveNet_H1_DistSim.ipynb` → `results/07a_gwnet_hybrid1_scorecard.json`<br>• `notebooks/07b_GraphWaveNet_H2_DistAdp.ipynb` → `results/07b_gwnet_hybrid2_scorecard.json`<br>• `notebooks/07c_GraphWaveNet_H3_Triple.ipynb` → `results/07c_gwnet_hybrid3_scorecard.json`<br>• `notebooks/07d_GraphWaveNet_H5_MultiPhys.ipynb` → `results/07d_gwnet_hybrid5_scorecard.json` | `gwnet_hybrid1`<br>`gwnet_hybrid2`<br>`gwnet_hybrid3`<br>`gwnet_hybrid5` | Laptop NVIDIA GPU or Colab/Kaggle T4 |
| **STGNN Track 5** *(Dynamic Spatial Attn — Dedicated!)* | **ASTGCN** (**Hybrid 4**: `symmetric`, `hybrid_dynamic` = `A_dist + A_dyn(t)`) *(1 dedicated high-VRAM dynamic attention run)* | • `notebooks/08_ASTGCN_Dynamic.ipynb`<br>• `src/models/astgcn.py`<br>• `results/08_astgcn_hybrid4_scorecard.json` | `astgcn_hybrid4` | **Colab T4 (`15 GB`) / Kaggle GPU** *(highest VRAM)* |

---

## 4. Step-by-Step Setup Guide (Choose Your Environment)

### First — Pull Latest `main` Locally (Everyone Does This Once)
```bash
git checkout main
git pull --rebase origin main
```

### Option A — No NVIDIA GPU? Use Free Google Colab T4 (`15 GB` VRAM) *(Recommended!)*
> You can use Google Colab either at [colab.research.google.com](https://colab.research.google.com) OR directly inside **VS Code** via the official **`Google Colab`** + **`Jupyter`** extensions (`Select Kernel → Colab → New Colab Server → T4 GPU`).

1. **One-Time GitHub Read-Only Token** *(because our repo is Private)*:
   - Go to **https://github.com/settings/tokens?type=beta** → **Generate new token** → Repository access: **Only select repositories → `FINAL-YEAR-PROJECT-WORK`** → Permissions → **Contents: Read-only** → copy your `github_pat_...` token.
   - *(Optional: save it once under Colab Secrets as `GH_TOKEN` so you never have to paste it again!)*
2. **Verify Setup Using the Read-Only Starter Notebook**:
   - Open `notebooks/00_Team_Setup_and_Colab_Starter.ipynb` *(do NOT edit it!)*.
   - Run **Section 2 (Cell 4 — Colab Setup)** **FIRST**: approve the Google Drive mount and paste your `github_pat_...` into the hidden prompt (token is stripped immediately and never stored).
   - Scroll up and run **Section 1 (Cells 1–3)**: auto-builds all `.npy` tensors (~15–20s) and confirms **`Tesla T4 (15 GB VRAM)`** + `My Drive/FYP_SeoulMetro/checkpoints/`!
3. **Important**: Keep your model notebook **100% pure model code** (no duplicate Colab setup cell needed — see `notebooks/01_Shared_MLP.ipynb` as an example!). Simply attach your model notebook to the **same Colab server** where you ran `00_Team_Setup_and_Colab_Starter.ipynb` (Section 2) once! *(Tip: if you ever pull new code onto Colab, `importlib.reload(...)` in Cell 1 refreshes `src/` modules automatically.)*
4. **Save Your Free Quota**: Always **disconnect/remove the Colab server** when you finish training (`Runtime → Manage sessions → Terminate` or VS Code `Ctrl+Shift+P → Colab: Remove Server`).

### Option B — Local Laptop (NVIDIA GPU or CPU Quick Tests)
```bash
pip install -r requirements_modeling.txt
```
- Open `notebooks/00_Team_Setup_and_Colab_Starter.ipynb`, select your local `.venv` kernel, and run **Section 1 (Cells 1–3) ONLY** *(skip Section 2 completely!)*.

### Option C — Kaggle Free GPU (`30 hrs/week` T4 / P100)
- Same exact flow as Colab: enable GPU accelerator in Kaggle settings, run Section 2 → Section 1, and download checkpoints from `/kaggle/working/checkpoints/best_models/`.

---

## 5. Mandatory Model Contract & Recommended Defaults

### Mandatory `nn.Module` Interface *(So Lead Pranay Can Load Every `.pt` Automatically!)*
Your clean model class in `src/models/<your_model>.py` MUST follow this exact signature:
- **Input `x`**: `(B, L=19, N=266, F)` where `F=11` by default *(includes known future `target_is_kr_holiday`; `F=10` if `use_alighting=False`)*.
- **Output `y_hat`**: `(B, H, N=266)` normalized **Boarding** predictions (`H=19` default; pass `horizon` via `model_kwargs` so `H=3` works too!).
- **Static graphs**: Pass `supports` from `load_graphs(...)` and store them via `self.register_buffer(...)`.

### Recommended Starting Training Hyperparameters *(Tweak Freely on Val 2023!)*
- **Loss**: `COVIDWeightedLoss(loss_type="mae")` **or** `COVIDWeightedLoss(loss_type="huber", huber_delta=0.1)` *(Do **NOT** use `huber_delta=1.0` — since `boarding_std = 1151.52`, `delta=1.0` acts like pure MSE up to `1,152` passengers!)*
- **High-Impact STGNN Modeling Tips *(Fast & Pure Model Identity)*:**
  1. **Residual 7-Day Anchor (`+0.9%` overhead — ALWAYS use!)**: Channel #2 (`x[:, :horizon, :, 2]`) is now the exact 7-day-ago standardized boarding (`Val MAE = 97.94` before Epoch 1!). Predicting **`y_hat = x[:, :horizon, :, 2] + delta`** lets your model learn clean corrections instead of re-learning 266 station scales from scratch.
  2. **Avoid Over-Smoothing**: Because we use global Z-score scaling, always include an **ego/self residual skip** (`x_proj + gcn(x_proj, adj)` or `(1 - γ)*h_self + γ*(adj @ h)`) so mega-hubs like `222 Gangnam` aren't blurred toward smaller neighbors.
  3. **Lightweight Holiday Bypass — NO Heavy Cross-Attention on Non-Attention Models!**:
     - Do **NOT** bolt a 4D `(B, H, L, N)` Cross-Attention decoder (`323k`-token MLP) onto non-attention architectures (`Graph WaveNet`, `DCRNN`, `AGCRN`, `STGCN`, `SharedGRU`) — benchmarks proved it slows epochs by **`+41%` to `+213%`** and blurs model identity!
     - Instead, keep each model's **fast native `(B, N, C) → (B, H, N)` output head** (`17k` tokens) and add a **tiny `< 0.1 ms` exogenous per-horizon holiday skip** (`Linear(2, 1, bias=False)` on `[hol, hol * anchor_7d]` → exact `0` on non-holidays, scale-aware drop on Korean holidays, **< 0.5% speed overhead**, verified `42%` faster in `AGCRN`!).
     - Reserve full Temporal/Spatial Attention strictly for **`A3T-GCN`** and **`ASTGCN`**, where attention IS the defining paper architecture!
- **COVID Weight**: Keep default `covid_weight=(0.3, 0.6)` across all Tracks 1–5 for fair comparison!
- **Optimizer / LR**: `AdamW(lr=1e-3, weight_decay=1e-4)` *(use `lr=5e-4` for Attention/ASTGCN)*
- **LR Scheduler**: `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)` watching **`Val (2023) MAE`**
- **Stability & Speed**: `clip_grad_norm_(model.parameters(), 5.0)`, `max_epochs=60`, **Two-Phase Early Stopping (`early_stop_patience=10`, `warmup=20`, `min_delta=0.10` pax)** *(Epochs `1–20`: normal reset on any `val_mae < best_val_mae`; Epochs `21+`: best weights still update on any strict drop, while `epochs_no_improve` resets to `0` ONLY when `val_mae <= es_best_val_mae - 0.10` pax ≈ `0.012%` Acc!)*, **`batch_size=128` on Colab T4 / Kaggle (`15 GB` VRAM)** for Conv/WaveNet/STGCN (`64` on 4 GB laptops or RNNs, `32` for `ASTGCN`), `seed=42`, and `torch.amp.autocast("cuda")` (`fp16`)!

---

## 6. Copy-Paste Checkpoint & Scorecard Pattern (For Your Model Notebook)

```python
import torch
from src.data.stgnn_dataset import create_dataloaders
from src.models.graph_loader import load_graphs
from src.models.metrics import COVIDWeightedLoss, inverse_scale_boarding, evaluate_predictions
from src.models.checkpoint_manager import (
    build_checkpoint_payload,
    save_resume_checkpoint,
    load_resume_checkpoint,
    finalize_and_rank_run,
    load_best_checkpoint,
    save_scorecard,
)

# 1. During your epoch loop (after validating on val_loader 2023):
save_resume_checkpoint(
    model=model, optimizer=optimizer, scheduler=scheduler,
    model_key="stgcn_dist", epoch=epoch, best_val_mae=best_val_mae,
)
if val_mae < best_val_mae:
    best_val_mae = val_mae
    best_payload = build_checkpoint_payload(
        model=model,
        model_key="stgcn_dist",       # Use the EXACT model_key from Section 3!
        model_name="STGCN",
        model_kwargs=MODEL_KWARGS,    # Exact JSON-serializable kwargs to recreate your model
        graph_mode="dist",
        graph_norm="symmetric",
        epoch=epoch,
        val_mae=best_val_mae,
        scaler_stats=scaler,
        run_name="stgcn_dist_trial1",
    )

# 2. After training finishes -> auto-ranks against all previous tweaks!
#    Best trial stays in `best_models/<model_key>_best.pt`;
#    non-winning trials auto-archive into `other_models/<model_key>/runXX_valYY.YY.pt`!
print(finalize_and_rank_run(best_payload))

# 3. ONLY ONCE all Val (2023) tuning is finished -> grade best checkpoint on Val & Test (2024-2025):
best_ck = load_best_checkpoint("stgcn_dist", model_cls=STGCN, device=device)
# ... predict on val_loader & test_loader, apply inverse_scale_boarding(..., scaler), evaluate_predictions(...) ...

save_scorecard(
    run_name="03c_stgcn_dist",        # Matches your exact filename in Section 3 (adds `_scorecard.json`)
    model_name="STGCN",
    is_stgnn=True,
    graph_mode="dist",
    graph_norm="symmetric",
    val_metrics=val_scorecard,
    test_metrics=test_scorecard,
    hyperparams=MODEL_KWARGS,
    owner="Your Name",
)
```

---

## 7. Track-Specific Quick Tips

- **Track 0 (`MLP` & `GRU` Baselines)**: Reshape `x` from `(B, L, N, F)` → `(B * N, L, F)` so one shared MLP/GRU runs across all 266 stations cleanly, then reshape output back to `(B, H, N)`.
- **STGNN Track 1 (`STGCN`)**: Loop cleanly over `["bin", "type", "dist", "sim_train"]` with `load_graphs(mode=m, norm="symmetric", device=device)`. Use 2 ST-Conv blocks (Gated Temporal 1D Conv + Spatial GCN + Residual + LayerNorm/BatchNorm).
- **STGNN Track 2 (`A3T-GCN` & `AGCRN`)**: `A3T-GCN` pairs `symmetric` (`dist`) gated ego+neighbor GCN + GRU + per-horizon temporal cross-attention over the 19 hidden states; `AGCRN` uses `mode="none"` + trainable node embeddings `E (266, d)` for DAGG + NAPL with the fast native `H=19` head + Residual 7-Day Anchor + `< 0.1 ms` `[hol, hol * anchor]` holiday skip (NO Cross-Attention, GPU `_FastSplitLoader`, and 2-phase early stopping!).
- **STGNN Track 3 (`DCRNN` — 2 Separate Notebooks)**: Run on **Colab T4 / Kaggle** with `fp16` AMP! Both `05_DCRNN.ipynb` (`dist`, Shreya) and `05b_DCRNN_Sim.ipynb` (`sim_train`, Pranay) reuse `src/models/dcrnn.py` unmodified (`norm="bidirectional"` → `[P_fwd, P_bwd]` fused single-GEMM diffusion inside Seq2Seq DCGRU + inverse-sigmoid scheduled sampling + Two-Phase Early Stopping).
- **STGNN Track 4 (`Graph WaveNet` — Split Into 4 Separate Notebooks, 1 Per Hybrid!)**: Build `src/models/graph_wavenet.py` **once**, then run each Hybrid in its own dedicated notebook (so 4 teammates or 4 Kaggle sessions can train all 4 Hybrids simultaneously with zero conflicts!): `07a_GraphWaveNet_H1_DistSim.ipynb` (`hybrid_dist_sim`), `07b_GraphWaveNet_H2_DistAdp.ipynb` (`hybrid_dist_adp`), `07c_GraphWaveNet_H3_Triple.ipynb` (`hybrid_triple`), and `07d_GraphWaveNet_H5_MultiPhys.ipynb` (`hybrid_multiphys`). Always use `norm="bidirectional"`, and whenever `graphs["use_adaptive"]` is `True`, append learned `A_adp = Softmax(ReLU(E1 @ E2.T))` (`E1, E2` of shape `(266, 10)`) to the support list inside the parallel diffusion layer! **Bottleneck-free design rules for WaveNet**: use parallel dilated causal 1D convs (`[1, 2, 1, 2, 1, 2, 1, 2]`), native NCHW **`BatchNorm2d`** (zero `permute` copies!), contiguous `torch.matmul` diffusion, fast native `1×1` skip head (`17k` tokens — **NO heavy 4D Cross-Attention!**) + Residual 7-Day Anchor + tiny `< 0.1 ms` `[hol, hol * anchor]` holiday skip + `batch_size=128` on T4/P100 + GPU `_FastSplitLoader` + Two-Phase Early Stopping!
- **STGNN Track 5 (`ASTGCN / Hybrid 4`)**: Run on **Colab T4 (`15 GB` VRAM)** with `mode="hybrid_dynamic"`, `batch_size=32`, `lr=5e-4`, and `fp16` AMP so `(B, 19, 266, 266)` dynamic spatial attention maps stay comfortably inside VRAM.

---

## 7B. Zero-Accuracy-Loss GPU Speedups & Cloud Tips *(Verified in Track 1)*

If your model is running slowly per epoch on Colab T4 or Kaggle, apply these **0%-accuracy-loss** systems optimizations inside **your own** `.ipynb` / `.py` without modifying shared Phase 3 files (`stgnn_dataset.py` stays untouched!):

1. **Enable cuDNN Auto-Tuning & Fast Matmul**:
   ```python
   if torch.cuda.is_available():
       torch.backends.cudnn.benchmark = True
       torch.set_float32_matmul_precision("high")
   ```
2. **Prefer Contiguous `torch.matmul` Over Strided `torch.einsum`**:
   - Avoid `torch.einsum("nm,bcmt->bcnt", adj, cur)` inside hot loops; permute the node dimension last (`cur.permute(0, 1, 3, 2)`) and call `torch.matmul(..., adj.t())` so CUDA uses contiguous Tensor-Core GEMM.
   - **Backward-compatibility rule**: If you already have saved `.pt` checkpoints, keep layer names and parameter shapes unchanged when optimizing `forward()` so `load_best_checkpoint(...)` still loads old weights cleanly.
3. **GPU-Resident Batch Slicing + GPU-Side Val MAE** *(see `notebooks/03_STGCN.ipynb` Cell 3 for copyable `_GPUDatasetCache`, `_FastSplitLoader`, and `evaluate_fast_val`)*:
   - The shared Phase 3 arrays (`flows_norm`, `time_feats`, `loss_weights`, `slot_indices`) total only **`~215 MiB`** (~1.4% of a 15 GB T4 GPU). Gathering `(B, 19, 266, 11)` batches directly on GPU eliminates `90,024` Python `__getitem__` calls and CPU→GPU copies per epoch with exact `atol=1e-6` parity.
   - **Important (`stgnn_dataset.py` parity)**: Inside `_FastSplitLoader._gather`, slice weekly lag using **`w_idx = t_col - WEEKLY_LAG_STEPS + self.hol_offsets.unsqueeze(0)`** (`[t-133..t-115]`, exact 7 days before target!) — NOT `s_idx - WEEKLY_LAG_STEPS`!
   - Compute `Val MAE` & `Peak Rush MAE` on GPU tensors during the training loop (`evaluate_fast_val`), and reserve full NumPy `evaluate_predictions(...)` for the final champion `Val` & `Test` scorecard cell.
   - Or at minimum, pass `num_workers=2` (on Linux Colab/Kaggle) into `create_dataloaders(..., num_workers=2)`.
4. **Preventing Architecture Bottlenecks in New Models (`Graph WaveNet`, `DCRNN`, `ASTGCN`)**:
   - **Avoid 19× Token Explosion in the Output Head**: Keep the final projection on `(B, N, C)` (`17k` tokens) rather than expanding to `(B, H, N, D)` (`323k` tokens) with 4D FP32 `einsum` Cross-Attention — only `A3T-GCN` and `ASTGCN` should carry temporal attention.
   - **Prefer Native NCHW `BatchNorm2d` Over Permuted `LayerNorm`** inside 2D Conv STGNNs (`Graph WaveNet`): avoids 4× full tensor memory copies per block.
   - **Use `BATCH_SIZE = 128` on Colab T4 / Kaggle (`15–16 GB` VRAM)**: Halves steps/epoch (`1,299 → 650`), cutting epoch time by **~30–40%** with zero accuracy loss *(keep `32`–`64` for `ASTGCN` due to `(B, 19, 266, 266)` dynamic attention maps)*.
5. **Kaggle & Colab File-Saving Safety**:
   - **Kaggle**: Under **Settings → Persistence**, select **`Files only`**. Because Kaggle's Output sidebar often hides deep repo subfolders (`checkpoints/`), copy your finished files to `/kaggle/working/` (e.g., `!cp checkpoints/best_models/<key>_best.pt /kaggle/working/`) and click **`↻` Refresh** (or use a base64 `HTML` download link) right after each model finishes.
   - **Colab**: Use a `My Drive/FYP_SeoulMetro/` folder **owned by the active Google account** (not a shared folder from another account) to prevent Drive FUSE from creating `last_resume (1).pt` collision copies during epoch overwrites.

---

## 8. How to Push Directly to `main` *(Zero-Conflict Delivery Checklist)*

Before pushing, verify:
- [ ] Trained & tuned **strictly on `Val (2023)`**; evaluated **once** on `Test (2024–2025)` using `best_models/<model_key>_best.pt`.
- [ ] Notebook prints **1 clean line per epoch** (no giant `tqdm` spam!) + plots training curve & sample station predictions (`Gangnam` / `Seoul Station`).
- [ ] Clean `nn.Module` class saved in your `src/models/<your_model>.py`.
- [ ] Scorecard saved in `results/<your_run>_scorecard.json` *(if trained on Colab, download it from `My Drive/FYP_SeoulMetro/results/` into your local `results/` folder!)*.

Then push **ONLY your own files directly to `main`** *(ALWAYS run `git pull --rebase origin main` right before pushing — NEVER run `git add .` blindly!)*:
```bash
git status
git add notebooks/<your>.ipynb src/models/<your_model>.py results/<your>_scorecard.json
git commit -m "feat(phase4): add Track X <ModelName> notebook, model class, and scorecard"
git pull --rebase origin main
git push origin main
```
- Because every teammate only touches their own exclusive filenames, **`git pull --rebase origin main`** pulls teammates' new files alongside yours with **0% merge conflicts**!
- Finally, send your winning **`<model_key>_best.pt`** file(s) from `My Drive/FYP_SeoulMetro/checkpoints/best_models/` (or local `checkpoints/best_models/`) directly to **Pranay (Team Lead)**!
