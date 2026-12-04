# Workspace Rules — Final Year Project (Passenger Onboarding Prediction)

## Strict Rules (Non-Negotiable)

1. **NO CHANGES IN `SIH-2026` (`d:\MY PROJECTS\SIH-2026`)**:
   - **Never** create, edit, rename, move, or delete any file or folder inside `d:\MY PROJECTS\SIH-2026` (SIH 2k26).
   - `SIH-2026` is completely frozen. Treat it as strictly read-only (and do not access it unless the user explicitly asks).
2. **Project Scope Boundary (Final Year Project vs. SIH-2026)**:
   - Overall domain: **Fleet Minimization**.
   - **SIH-2026** used a synthetic dataset and included cross-route optimization. Do **not** mix that synthetic pipeline or cross-route optimization scope into this Final Year Project unless explicitly instructed.
   - **Final Year Project (`d:\MY PROJECTS\FINAL YEAR PROJECT WORK`)** scope is **only passenger onboarding (boarding demand) prediction** using the **real Korean transit dataset** and a **Spatio-Temporal Graph Neural Network (STGNN)**.
3. **Wait for Explicit Approval Before Inspecting/Modifying Datasets**:
   - Do not inspect, preprocess, or modify the Korean dataset files until the user explicitly tells this chat to look at them (e.g., after translation is complete).

## Cross-Chat Context & Research Tracking Protocol

- All chats working on this project (e.g., the Korean dataset translation chat and the STGNN modeling chat) share operational state through `PROJECT_CONTEXT.md` in the root of `d:\MY PROJECTS\FINAL YEAR PROJECT WORK`.
- Maintain `RESEARCH_LOG.md` in the root of `d:\MY PROJECTS\FINAL YEAR PROJECT WORK` as the **living research log** — continuously update it whenever new research insights, dataset downloads, graph/architecture decisions, or experiment findings emerge.
- At the start of a chat or handoff, read `PROJECT_CONTEXT.md` (and `RESEARCH_LOG.md` when continuing research) to stay aligned.
- When a major milestone completes (such as finishing dataset translation, finalizing column names, or deciding on graph construction / model architecture), update `PROJECT_CONTEXT.md` and `RESEARCH_LOG.md` with the exact file paths, schema details, and decisions—without modifying `SIH-2026`.
