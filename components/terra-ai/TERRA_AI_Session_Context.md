# TERRA.AI Pipeline — Engineering Context Log
*Updated: 2026-03-06 15:45 IST*

## Current Status

**Pipeline: COMPLETE** — All 6 phases implemented, tested, documented, and pushed to GitHub.

### What's Done
1. **All 6 Phase Scripts** — Written, tested, verified (AST parse + smoke test):
   - `svamitva_pdal_extraction.py` — Phase 2: LiDAR terrain (1,400 lines, CRS-aware, parallel PDAL)
   - `terra_phase1_gee_cropland.py` — Phase 1: Sentinel-2 cropland + NDVI (GEE + offline fallback)
   - `terra_phase3_bare_soil.py` — Phase 3: Bare Soil Index (GEE + offline fallback)
   - `terra_phase4_qrf_training.py` — Phase 4: QRF training (CUDA/cuML GPU + sklearn CPU)
   - `terra_phase5_soc_prediction.py` — Phase 5: SOC prediction (PyTorch CUDA quantiles)
   - `terra_phase6_vm0042_export.py` — Phase 6: VM0042 compliance export + HTML report

2. **Master Orchestrator** — `run_terra.ps1` (935 lines):
   - Per-phase output subfolders (`Phase2_Terrain/`, `Phase1_Cropland/`, etc.)
   - `_shared/` cross-phase data bus
   - Per-run timestamped log files (`_logs/run_YYYYMMDD_HHMMSS.log`)
   - Master checkpoint JSON for inter-phase resume
   - Intra-phase sub-step checkpoints in each Python script
   - Output validation (required/optional files) after each phase
   - Phase timing + total pipeline timing + ETA display
   - GPU/CUDA auto-detection at startup
   - GEE auto-install + auth check via `Install-EarthEngine`
   - `-Resume`, `-Force`, `-SkipSetup`, `-DryRun`, `-SkipPhaseN` flags

3. **Git Repository** — Pushed to `https://github.com/Dupahar/TERRA.AI`
   - 15 files, 6,820 lines on `main` branch
   - `.gitignore` excludes outputs, binaries, state files, caches

4. **Documentation**:
   - `README.md` — GitHub landing page with badges, pipeline overview, quick start
   - `TERRA_AI_Pipeline_Architecture.md` — Technical architecture, checkpoints, data bus, validation
   - `TERRA_AI_Project_Documentation.md` — Vision, opportunity, how/what/why, file inventory
   - `TERRA_AI_Mistakes_and_Corrections.md` — Bug fix reference
   - `TERRA_AI_Session_Context.md` — This file

## Bug Fixes Applied (All Sessions)

### Session 2026-03-01
- Fixed `torch.cuda.get_device_properties(0).total_mem` → `.total_memory` (PyTorch 2.7+ API)
- Added `richdem` ImportError fallback with pure NumPy D8 implementation

### Session 2026-03-03
- **Fixed `HAS_TORCH` logic bug**: Separated `HAS_TORCH` (import ok) from `HAS_CUDA` (GPU available)
- **Fixed CRS mismatch (CRITICAL)**: Added `detect_laz_crs()` + `filters.reprojection` in PDAL pipeline
- **Fixed degenerate raster validation**: Rejects ≤2×2 pixel outputs
- **Created `clear_bad_tiles.py`**: Clears bad checkpoint entries

### Session 2026-03-04
- **Parallel PDAL**: `ProcessPoolExecutor` with `--workers N` flag (default 3)
- **`--dry-run` flag**: Zero-risk validation before processing
- **Phase 1-6 scripts written**: All world-class, with Rich CLI, checkpoints, dry-run, memory monitoring

### Session 2026-03-05 (Current)
- **Fixed PS1 parse errors**: `$PhaseNum:` → `${PhaseNum}:` (PowerShell scope qualifier)
- **Added CUDA/GPU support**: cuML RAPIDS for Phase 4 training, PyTorch CUDA tensors for Phase 5 quantiles
- **Added ETA display**: Per-phase estimated durations shown before pipeline starts
- **Added `Install-EarthEngine`**: Auto pip install + GEE auth check in master script
- **Set `SCRIPT_DIR`** to `E:\Dupahar_Consultancy\DSM` for workstation
- **`earthengine-api`** added to `requirements.txt`
- **Git initialized**: Pushed to `https://github.com/Dupahar/TERRA.AI` (15 files, 6,820 lines)

### Session 2026-03-06 (Current)
- **NumPy compatibility**: Pinned `numpy=1.26.4` to fix PyTorch `_ARRAY_API` crashes with NumPy 2.x
- **UI Terminal rendering**: Added `$env:PYTHONIOENCODING="utf-8"` to stop Python from crashing on Windows emojis (`🌍`).
- **Memory Fix 1**: Swapped PDAL multiprocessing from `ProcessPoolExecutor` to `ThreadPoolExecutor` to stop Python from running out of RAM (128GB exhausted) on large LiDAR chunks.
- **Memory Fix 2**: Stopped buffering PDAL traceback output (`capture_output=True`), saving directly to disk (`pdal_log_{tile}.txt`) so Python stops throwing `MemoryError` when PDAL crashes.

## Hardware

| Machine | Specs | Status |
|---------|-------|--------|
| Laptop | Intel Ultra 7, 16GB RAM, RTX 4060 8GB, PyTorch 2.7.1+cu118 | ✅ All phases smoke-tested, CUDA verified |
| Workstation | 16 cores, 128GB RAM, no NVIDIA GPU (CPU-only) | 🟡 Phase 2 needs re-run (CRS fix applied) |

## Smoke Test Results (Laptop, 2026-03-05)
- All 9 core Python packages: OK
- PyTorch 2.7.1+cu118 CUDA: OK
- RTX 4060 GPU quantile test: OK
- GEE: NOT INSTALLED (offline fallback works)
- Phase 1-6 logic: ALL PASS
- Estimated total runtime: 20-45 min (first run)

## File Inventory
| File | Lines | Purpose |
|------|-------|---------|
| `run_terra.ps1` | ~935 | Master orchestrator |
| `svamitva_pdal_extraction.py` | ~1,400 | Phase 2: LiDAR → DTM |
| `terra_phase1_gee_cropland.py` | ~550 | Phase 1: Cropland (GEE/offline) |
| `terra_phase3_bare_soil.py` | ~400 | Phase 3: BSI |
| `terra_phase4_qrf_training.py` | ~600 | Phase 4: QRF training (GPU) |
| `terra_phase5_soc_prediction.py` | ~490 | Phase 5: SOC prediction (GPU) |
| `terra_phase6_vm0042_export.py` | ~500 | Phase 6: VM0042 export |
| `test_pipeline.py` | ~130 | Test harness |
| `clear_bad_tiles.py` | ~50 | Utility: clear bad checkpoints |
| `requirements.txt` | 13 | Dependencies (incl. earthengine-api) |
| `README.md` | ~130 | GitHub README |
| `.gitignore` | ~50 | Git ignore rules |
| `TERRA_AI_Pipeline_Architecture.md` | ~180 | Architecture doc |
| `TERRA_AI_Project_Documentation.md` | ~240 | Full project doc |
| `TERRA_AI_Mistakes_and_Corrections.md` | ~100 | Bug fix log |
| `TERRA_AI_Session_Context.md` | — | This file |

## Next Steps

1. **[IMMEDIATE] Re-run Phase 2** on workstation with CRS fix
2. **Authenticate GEE**: `earthengine authenticate` for real Sentinel-2
3. **Collect field samples**: Real SOC lab data at GPS manifest locations
4. **Re-train model**: Swap synthetic → real CSV, re-run Phase 4
5. **Submit to Verra**: VM0042 package auto-generated by Phase 6

## Repository
- **GitHub**: https://github.com/Dupahar/TERRA.AI
- **Branch**: `main`
- **Commit**: `97b35d6` — TERRA.AI v1.0
