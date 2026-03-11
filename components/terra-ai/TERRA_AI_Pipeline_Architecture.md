# TERRA.AI Pipeline Architecture
## Master Orchestrator, CUDA Acceleration & Multi-Phase Execution Guide

---

## Overview

The TERRA.AI pipeline transforms raw **SVAMITVA LiDAR point clouds** into **VM0042 carbon credit deliverables** through 6 automated phases. The master script (`run_terra.ps1`) orchestrates everything with production-grade logging, checkpointing, validation, GPU acceleration, and error recovery.

---

## Output Folder Structure

```
Output/
├── _master_state.json          ← Which phases completed (inter-phase resume)
├── _shared/                    ← Cross-phase data bus (auto-populated)
│   ├── dtm_10m.tif             ← From Phase 2
│   ├── slope_deg_10m.tif       ← From Phase 2
│   ├── twi_10m.tif             ← From Phase 2
│   ├── cropland_mask_10m.tif   ← From Phase 1
│   ├── ndvi_10m.tif            ← From Phase 1
│   ├── bsi_10m.tif             ← From Phase 3
│   ├── terra_qrf_model.joblib  ← From Phase 4
│   ├── soc_prediction_10m.tif  ← From Phase 5
│   └── ...
├── _logs/
│   ├── run_20260304_233015.log ← Full log of run on Mar 4
│   └── ...
├── Phase2_Terrain/             ← DTM, slope, TWI, GPS manifest
├── Phase1_Cropland/            ← Cropland mask, NDVI
├── Phase3_BSI/                 ← Bare Soil Index
├── Phase4_QRF/                 ← Trained model, validation report
├── Phase5_SOC/                 ← SOC prediction + uncertainty maps
└── Phase6_VM0042/              ← Compliance package, HTML report
    └── VM0042_Submission/      ← Final submission directory
```

---

## Estimated Time of Completion

| Phase | Name | Estimated Time | Notes |
|-------|------|---------------|-------|
| Phase 2 | Terrain Extraction | 15–45 min | Depends on LAZ tile count, 3 parallel workers |
| Phase 1 | Cropland (offline) | 1–3 min | DTM terrain heuristic (GEE online: 5–10 min) |
| Phase 3 | Bare Soil Index | 1–3 min | Terrain proxy (GEE online: 5–10 min) |
| Phase 4 | QRF Training | 2–10 min | 300 trees, 16 CPU cores. **GPU: ~1 min with cuML** |
| Phase 5 | SOC Prediction | 3–15 min | Tiled. **GPU: ~2 min with PyTorch CUDA** |
| Phase 6 | VM0042 Export | < 1 min | Report generation + packaging |
| **Total** | | **25–75 min** | First run. Resume run: < 5 min |

---

## GPU / CUDA Acceleration

The pipeline detects and uses GPU hardware when available.

### Phase 4 (Training) — cuML RAPIDS

| Mode | Backend | Speed | Requirements |
|------|---------|-------|-------------|
| **GPU** | cuML RandomForestRegressor | ~10x faster | NVIDIA GPU + RAPIDS installed |
| **CPU** | sklearn RandomForestRegressor | Baseline | scikit-learn (always available) |

### Phase 5 (Prediction) — PyTorch CUDA

| Mode | Operation | Speed | Requirements |
|------|-----------|-------|-------------|
| **GPU** | Quantile computation on CUDA tensors | ~5x faster | NVIDIA GPU + PyTorch CUDA |
| **CPU** | NumPy percentile | Baseline | NumPy (always available) |

### Phase 2 (Terrain) — PyTorch CUDA

| Mode | Operation | Speed | Requirements |
|------|-----------|-------|-------------|
| **GPU** | Slope calculation via torch gradients | ~3x faster | NVIDIA GPU + PyTorch CUDA |
| **CPU** | NumPy gradient fallback | Baseline | Always available |

> **No GPU? No problem.** Every GPU path has a CPU fallback. The pipeline runs identically on CPU-only workstations — just slower.

### Detected at Startup

```
  GPU: NVIDIA RTX 3060 | VRAM: 0.0 GB / 12.0 GB
  cuML (RAPIDS): Not installed (CPU fallback)
```

---

## Pipeline Execution Order

```
Phase 2 → Phase 1 → Phase 3 → Phase 4 → Phase 5 → Phase 6
 (LiDAR)  (Sentinel) (BSI)    (Train)   (Predict)  (Export)
```

### Phase Dependencies

| Phase | Reads From | Writes To |
|-------|-----------|-----------|
| Phase 2 (Terrain) | Raw `.laz` files | DTM, Slope, TWI, GPS, Lab CSV |
| Phase 1 (Cropland) | DTM from Phase 2 | Cropland mask, NDVI |
| Phase 3 (BSI) | DTM + Slope from Phase 2 | BSI layer |
| Phase 4 (QRF) | All above + Lab CSV | Trained model (.joblib) |
| Phase 5 (Predict) | All rasters + model | SOC map + uncertainty |
| Phase 6 (Export) | All above | VM0042 deliverables |

---

## Two-Level Checkpoint System

### Level 1 — Inter-Phase (`_master_state.json`)
Tracks which of the 6 phases completed. On re-run with `-Resume`, completed phases are skipped entirely.

### Level 2 — Intra-Phase (per-script `phaseN_state.json`)
Each Python script tracks internal sub-steps. If Phase 4 crashes during cross-validation fold 3, re-running it picks up from fold 3.

### Resume Example

```
Pipeline crashes during Phase 4 training.

Re-run: .\run_terra.ps1 -Resume -SkipSetup

  Phase 2 → SKIP (master checkpoint)
  Phase 1 → SKIP (master checkpoint)
  Phase 3 → SKIP (master checkpoint)
  Phase 4 → RUNS (loads covariates from intra checkpoint, re-trains)
  Phase 5 → RUNS
  Phase 6 → RUNS
```

---

## Logging System

**Dual output** — every line goes to CLI (color-coded) and to `_logs/run_YYYYMMDD_HHMMSS.log`.

Log file contains:
- Machine info, user, all config parameters
- GPU detection results
- ETA table
- Phase banners + full Python script output
- Output validation results (file sizes, status)
- Checkpoint updates
- Final summary with timing table

---

## Output Validation

After each phase, the master script checks for expected files:

```
  ✓ dtm_1m.tif (1.2 GB)
  ✓ dtm_10m.tif (12.5 MB)
  ✗ twi.tif — MISSING (required)     ← Phase NOT marked done
  ○ flow_accum_d8.tif [optional]
```

- **Required** files missing → phase fails validation
- **Critical** phase failure (Phase 2) → pipeline aborts
- **Non-critical** phase failure → warns and continues

---

## CLI Usage

```powershell
# Full pipeline (setup + all 6 phases)
.\run_terra.ps1

# Skip environment setup
.\run_terra.ps1 -SkipSetup

# Dry-run (validate without processing)
.\run_terra.ps1 -DryRun

# Resume after crash
.\run_terra.ps1 -Resume -SkipSetup

# Force fresh re-run
.\run_terra.ps1 -Force

# Skip specific phases
.\run_terra.ps1 -SkipSetup -SkipPhase1 -SkipPhase3

# Individual phase (e.g. re-train model)
python terra_phase4_qrf_training.py --phase2_dir ./Output/_shared --lab_csv ./Output/_shared/simulated_lab_results.csv
```

---

## Defensive Patterns

| Pattern | What It Prevents |
|---------|-----------------|
| CRS validation | Misaligned rasters |
| Degenerate raster rejection | 1×1 pixel outputs |
| `HAS_TORCH` ≠ `HAS_CUDA` | Wrong GPU detection |
| `.total_memory` not `.total_mem` | PyTorch VRAM crash |
| `richdem` → NumPy fallback | Missing dependency |
| cuML → sklearn fallback | No RAPIDS installed |
| Per-step checkpoints | Lost work on crash |
| `--dry-run` mode | Wasted time on bad config |

---

## File Inventory

| File | Lines | Purpose |
|------|-------|---------|
| `run_terra.ps1` | ~900 | Master orchestrator |
| `svamitva_pdal_extraction.py` | ~1400 | Phase 2: LiDAR → DTM |
| `terra_phase1_gee_cropland.py` | ~550 | Phase 1: Cropland |
| `terra_phase3_bare_soil.py` | ~400 | Phase 3: BSI |
| `terra_phase4_qrf_training.py` | ~600 | Phase 4: QRF (GPU) |
| `terra_phase5_soc_prediction.py` | ~490 | Phase 5: SOC (GPU) |
| `terra_phase6_vm0042_export.py` | ~500 | Phase 6: VM0042 |
| `test_pipeline.py` | ~130 | Test harness |
| `requirements.txt` | 13 | Dependencies |

---

*Generated: 2026-03-04 | TERRA.AI Pipeline v1.0*
