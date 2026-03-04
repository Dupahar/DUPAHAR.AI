# TERRA.AI Pipeline — Engineering Context Log
*Updated: 2026-03-03 02:20 IST*

## Current Status & Strategic Decisions

1. **The Blueprint**: Formalized `task.md` blueprint representing the production-grade VM0042 architecture. Strictly separates spatial pipelines across 6 phases.
2. **The Ground-Truth Strategy**: Single engineering blocker is physical soil lab results. Pivoted to **"Simulation First"** strategy:
    *   Build DTM and terrain models from SVAMITVA `.laz` zips
    *   Generate 80-120 GPS Field Coring Manifest using stratified quantile sorting of Elevation and Slope
    *   Synthesize dummy laboratory SOC percentages (`IS_SYNTHETIC = True`) correlated to topographic pooling (High TWI, Low Slope)
    *   When real CSV data arrives, swap files, re-run Phase 4 QRF training — compliant pipeline works instantly
3. **Phase 2 Pipeline STATUS (2026-03-03)**:
    *   `svamitva_pdal_extraction.py` — 1,265 lines, world-class production features
    *   **First run completed 5/11 tiles, but 4 produced empty 498-byte TIFs** (only `118125_devipura` was valid at 4 MB)
    *   **Root cause identified and fixed**: CRS mismatch — `209xxx` .laz files use WGS84 geographic coordinates (lat/lon degrees), not UTM meters. PDAL's `override_srs` stamped wrong CRS without reprojecting, collapsing point clouds to 1×1 pixel rasters
    *   **Bad checkpoints cleared** via `clear_bad_tiles.py`, ready for re-run with CRS fix
4. **Master Automation Script**: `run_terra.ps1` — one-click PowerShell for env setup + pipeline execution
5. **Problem Statement & Market Gap**: Documented — TERRA.AI converts ₹0-cost SVAMITVA drone data into VM0042-compliant carbon credits at 75-90% lower cost than manual methods

## Bug Fixes Applied

### Session 2026-03-01
- Fixed `torch.cuda.get_device_properties(0).total_mem` → `.total_memory` (PyTorch 2.7+ API)
- Added `richdem` ImportError fallback with pure NumPy D8 implementation

### Session 2026-03-03
- **Fixed `HAS_TORCH` logic bug**: Was `torch.cuda.is_available()` → now `True` (means "torch imported"). Added separate `HAS_CUDA` flag. Pipeline was incorrectly reporting "PyTorch not installed" on CPU-only machines.
- **Fixed CRS mismatch (CRITICAL)**:
    *   Added `detect_laz_crs()` function — probes .laz headers with `pdal info --metadata`, falls back to coordinate-range heuristics (degrees → EPSG:4326, meters → assumed projected)
    *   Added `filters.reprojection` stage in PDAL pipeline when native CRS differs from target EPSG
    *   Reprojection happens BEFORE SMRF ground classification so filtering works in meters
- **Fixed degenerate raster validation**: `validate_raster()` now rejects ≤2×2 pixel outputs as fatal "Degenerate raster" errors, refuses to mark them as done in checkpoint
- **Created `clear_bad_tiles.py`**: Utility to clear bad checkpoint entries for degenerate tile DTMs

### Session 2026-03-04 (Performance Refactor)
- **Parallel PDAL tile processing**: Refactored `run_pdal_pipeline()` to use `ProcessPoolExecutor` with 3 workers (configurable via `--workers`). Extracted `_process_single_tile()` as a pickle-safe top-level function. Expected ~3x speedup on 16-core workstation.
- **Added `--dry-run` flag**: Validates setup, detects CRS of all tiles, and reports what would be processed — without running PDAL. Ensures zero-risk validation before committing compute time.
- **Added `--workers N` flag**: Controls parallel tile worker count (default: 3).
- **Optimized ZIP extraction**: Non-Rich path now uses `extractall()` instead of per-member loop (~20-30% faster).
- **Updated `run_terra.ps1`**: Auto dry-run before full pipeline, `-DryRun` switch, `$WORKERS` config variable. Just run `run_terra.ps1` — it validates first, then executes.

## File Inventory
| File | Purpose |
|------|---------|
| `svamitva_pdal_extraction.py` | Phase 2 pipeline (1,265 lines, CRS-aware, GPU/CPU) |
| `run_terra.ps1` | Master automation: conda env setup + pipeline runner |
| `test_pipeline.py` | Synthetic test harness for validation |
| `clear_bad_tiles.py` | Utility: clear bad tile checkpoints before re-run |
| `requirements.txt` | Python deps |
| `TERRA_AI_Session_Context.md` | This file |

## Hardware
| Machine | Specs | Status |
|---------|-------|--------|
| Laptop | Intel Ultra 7, 16GB RAM, RTX 4060 8GB, Win11 | ✅ Python stages pass, used for development |
| Workstation | 16 cores, 128GB RAM, no NVIDIA GPU (CPU-only) | 🟡 Phase 2 running, CRS fix applied, awaiting re-run |

## Phase 2 Tile Processing Status (11 tiles)
| Tile | Size (laz) | CRS | Status |
|------|-----------|-----|--------|
| 209450Kakrahiya_209475allaudinpur | 946 MB | WGS84 | ⬜ Re-run needed |
| 209190Bhorkala_209170Purebairiyar | 1.5 GB | WGS84 | ⬜ Not yet attempted |
| 209266NAGEPUR | 586 MB | WGS84 | ⬜ Re-run needed (was 498B) |
| 118118_Dariyapur | 325 MB | UTM? | ⬜ Not yet attempted |
| 209400MANIKPUR_209399JAYAPUR | 691 MB | WGS84 | ⬜ Not yet attempted |
| 209311SAJOI_209312PARAMPUR | 1.0 GB | WGS84 | ⬜ Re-run needed (was 498B) |
| RF_209183Pure | 178 MB | WGS84? | ⬜ Not yet attempted |
| 118125_devipura urf Dhanna Nagla | 335 MB | UTM | ⬜ Re-run (was valid 4MB, checkpoint cleared) |
| 209532kuruhua_209533mudhadey... | 1.5 GB | WGS84 | ⬜ Re-run needed (was 498B) |
| 209183Pure | 817 MB | WGS84 | ⬜ Re-run needed (was 498B) |
| 118129_Manjhola Khurd | 349 MB | UTM? | ⬜ Not yet attempted |

## Next Execution Steps

1. **[IMMEDIATE] Re-run Phase 2** on workstation:
    - Copy updated `svamitva_pdal_extraction.py` + `pipeline_state.json` to `E:\Dupahar_Consultancy\DSM\`
    - Run: `powershell -ExecutionPolicy Bypass -File .\run_terra.ps1`
    - Monitor: verify `detect_laz_crs()` correctly identifies EPSG:4326 for `209xxx` files
    - Verify: all 11 tiles produce multi-megabyte DTMs (not 498B)
2. **[ ] After Phase 2 completes**: Write Phase 1 GEE script (Sentinel-2 cropland extraction) using 10m grid extent from `dtm_10m.tif`
3. **[ ] After Phase 2 completes**: Write Phase 3 Bare Soil Index script aligned to 10m grid
4. **[ ] Phase 4**: QRF model training (blocked on real SOC lab data, synthetic data available as placeholder)
5. **[ ] Phase 5-6**: SOC prediction map + VM0042 compliance export
