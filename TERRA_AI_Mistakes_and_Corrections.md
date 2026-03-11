# TERRA.AI Pipeline — Mistakes & Corrections Log
*Compiled: 2026-03-04*

This document catalogs every significant mistake we encountered while building the TERRA.AI Phase 2 pipeline (`svamitva_pdal_extraction.py`) and how each was identified, diagnosed, and fixed across four engineering sessions.

---

## 🔴 Bug #1 — Wrong PyTorch VRAM Property Name
**Session:** 2026-03-01  
**Severity:** Runtime crash  

| | Detail |
|---|---|
| **Symptom** | `AttributeError` when the script tried to query GPU memory on machines with an NVIDIA GPU |
| **Mistake** | Used `torch.cuda.get_device_properties(0).total_mem` — a non-existent attribute |
| **Root Cause** | Typo/outdated reference; the correct PyTorch 2.7+ API attribute is `.total_memory` |
| **Fix** | Changed every occurrence to `.total_memory` |

```diff
- total = torch.cuda.get_device_properties(0).total_mem
+ total = torch.cuda.get_device_properties(0).total_memory
```

---

## 🔴 Bug #2 — Missing `richdem` Crashes the Pipeline
**Session:** 2026-03-01  
**Severity:** Hard crash on machines without `richdem` installed  

| | Detail |
|---|---|
| **Symptom** | `ImportError` when the script tried `import richdem` for hydrological derivative calculations (slope, TWI) |
| **Mistake** | Treated `richdem` as a guaranteed dependency — no fallback path |
| **Root Cause** | `richdem` is a C++-compiled library that can be difficult to install, especially on Windows |
| **Fix** | Wrapped `richdem` in a `try/except ImportError` block and added a pure NumPy D8 flow-direction implementation as a fallback, so the pipeline works on any machine |

---

## 🔴 Bug #3 — `HAS_TORCH` Logic Bug (CPU Machines Misidentified)
**Session:** 2026-03-03  
**Severity:** Functional — incorrect hardware reporting, potential code-path errors  

| | Detail |
|---|---|
| **Symptom** | On the 16-core workstation (no NVIDIA GPU), the pipeline printed **"PyTorch not installed"** even though PyTorch was installed — just without CUDA |
| **Mistake** | `HAS_TORCH` was set to `torch.cuda.is_available()` instead of just `True` after a successful import. This conflated "torch is installed" with "CUDA GPU is present" |
| **Root Cause** | A single boolean flag tried to represent two separate facts: (1) is PyTorch importable? (2) is a CUDA GPU available? |
| **Fix** | Split into two separate flags: `HAS_TORCH = True` (means "torch imported successfully") and `HAS_CUDA = torch.cuda.is_available()` (means "GPU present") |

```diff
  try:
      import torch
-     HAS_TORCH = torch.cuda.is_available()
+     HAS_TORCH = True
+     HAS_CUDA = torch.cuda.is_available()
+     TORCH_DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
  except ImportError:
      HAS_TORCH = False
+     HAS_CUDA = False
+     TORCH_DEVICE = None
```

Hardware summary now correctly reports `"No CUDA GPU detected — CPU fallback (PyTorch X.X)"` instead of falsely claiming PyTorch isn't installed.

---

## 🔴 Bug #4 — CRS Mismatch (CRITICAL — Empty DTM Tiles)
**Session:** 2026-03-03  
**Severity:** **Critical** — produced corrupt 498-byte output files for 4 out of 5 tiles  

| | Detail |
|---|---|
| **Symptom** | First run completed 5/11 tiles but **4 produced empty 498-byte TIF files** (only `118125_devipura` produced a valid 4 MB DTM) |
| **Mistake** | Used `override_srs` in the PDAL `writers.gdal` config to stamp EPSG:32644 (UTM 44N) onto every file — but this **does not reproject** the data, it just labels it. Files whose coordinates were in degrees (lat/lon) got labeled as meters |
| **Root Cause** | The `209xxx` series `.laz` files from SVAMITVA use **WGS84 geographic coordinates (EPSG:4326)** — latitude/longitude in degrees. When these degree values (e.g., ~25°N, ~82°E) are interpreted as UTM meters, the entire point cloud collapses to a ~1×1 pixel area, producing a degenerate raster |
| **Why only 1 tile worked** | `118125_devipura` was already in UTM coordinates (meters), so `override_srs` correctly labeled it |
| **Fix** | Three-part fix: |

### Fix 4a — CRS Auto-Detection (`detect_laz_crs()`)
Added a new function that probes each `.laz` file's native CRS before processing:
1. Reads the SRS from the file header via `pdal info --metadata`
2. If the header contains `GEOGCS` → returns `4326`
3. If the header contains `PROJCS` → extracts the EPSG code
4. **Fallback heuristic**: checks coordinate ranges — if X ∈ [-180, 180] and Y ∈ [-90, 90] → geographic

### Fix 4b — Reprojection Stage in PDAL Pipeline
When `detect_laz_crs()` finds a mismatch (e.g., native=4326, target=32644), a `filters.reprojection` step is injected **before** ground classification:

```diff
  stages = [laz_file]
+ if needs_reprojection:
+     stages.append({"type": "filters.reprojection",
+                     "in_srs": f"EPSG:{native_epsg}",
+                     "out_srs": f"EPSG:{epsg_code}"})
```

This ensures SMRF ground filtering operates on **meter-scale** coordinates, not fractional-degree values.

### Fix 4c — Bad Checkpoint Cleanup (`clear_bad_tiles.py`)
Created a utility script to clear checkpoint entries for tiles that produced degenerate outputs, so the pipeline would re-process them on the next run instead of skipping them as "already done."

---

## 🟡 Bug #5 — Degenerate Raster Validation Was Too Lenient
**Session:** 2026-03-03  
**Severity:** Medium — bad tiles were marked as "done" in the checkpoint, blocking re-runs  

| | Detail |
|---|---|
| **Symptom** | 498-byte TIF files (1×1 pixel) passed validation and were marked as completed in `pipeline_state.json` |
| **Mistake** | `validate_raster()` only checked for file existence, CRS presence, and data coverage — not for absurdly small raster dimensions |
| **Root Cause** | A 1×1 pixel raster technically has valid data, a CRS, and even "100% coverage" — but is obviously useless |
| **Fix** | Added a dimension check: rasters ≤2×2 pixels are now flagged as `"Degenerate raster"` — a **fatal** issue that prevents the tile from being marked as done |

```diff
  # Validation checks
  issues = []
  if not src.crs:
      issues.append("Missing CRS")
+ if src.width <= 2 or src.height <= 2:
+     issues.append(f"Degenerate raster ({src.width}x{src.height}) — likely CRS/reprojection failure")
```

When a degenerate raster is detected during tile processing, the file is **deleted** and the tile is **not** marked as done — ensuring automatic retry on the next run.

---

## 🟡 Bug #6 — Sequential Tile Processing Was Too Slow 
**Session:** 2026-03-04  
**Severity:** Performance — not a correctness bug  

| | Detail |
|---|---|
| **Symptom** | Processing 11 tiles (several GB each) sequentially on a 16-core workstation was unnecessarily slow; only 1 CPU core was utilized while 15 sat idle |
| **Mistake** | Original design processed tiles in a simple `for` loop — fine for prototyping but wasteful for production |
| **Fix** | Refactored to use `concurrent.futures.ProcessPoolExecutor` with configurable `--workers N` (default: 3). Extracted `_process_single_tile()` as a top-level, pickle-safe function |

> **Design note:** The worker function intentionally avoids Rich console and shared state (like `PipelineState`) because it runs in a separate process. It uses plain `print()` for output and returns a result tuple for the main process to handle checkpointing and validation.

---

## 🟢 Improvement #7 — No Way to Validate Before Committing Hours of Compute
**Session:** 2026-03-04  
**Severity:** Usability  

| | Detail |
|---|---|
| **Problem** | After the CRS fix, there was no way to verify the fix worked correctly (CRS detection, reprojection plan) without actually running the multi-hour PDAL processing |
| **Fix** | Added a `--dry-run` flag that validates the setup, runs CRS detection on all tiles, and reports exactly what would happen — without executing any PDAL processing |

```
$ python svamitva_pdal_extraction.py --input_dir ./data --output_dir ./out --dry-run

🏜 DRY RUN — would process 11 tiles with 3 workers:
  1. 209266NAGEPUR (586 MB) — CRS: EPSG:4326 → EPSG:32644
  2. 118125_devipura (335 MB) — CRS: EPSG:32644 (native)
  ...
✓ Dry run complete. Remove --dry-run to execute.
```

---

## 🟢 Improvement #8 — Slow ZIP Extraction on Non-Rich Path
**Session:** 2026-03-04  
**Severity:** Minor performance  

| | Detail |
|---|---|
| **Problem** | When `rich` was not installed, ZIP extraction used a per-member extraction loop (`z.extract(member, ...)`) for each file inside the archive |
| **Fix** | The non-Rich code path now uses `z.extractall(input_dir)` — a single call that is ~20-30% faster for large archives |

```diff
  else:
-     for member in members:
-         z.extract(member, input_dir)
+     console.log(f"  Extracting all {len(members)} files...")
+     z.extractall(input_dir)
```

---

## Summary Timeline

| Session | Mistakes Found | Impact |
|---------|---------------|--------|
| **2026-02-24** | Initial pipeline built — no major bugs at this stage | Foundation laid |
| **2026-02-25** | `FileNotFoundError` for PDAL — path/environment issue | Script couldn't start |
| **2026-03-01** | PyTorch `.total_mem` typo + missing `richdem` fallback | Crashes on certain machines |
| **2026-03-03** | CRS mismatch, `HAS_TORCH` logic, weak validation | **4/5 tiles produced empty files** |
| **2026-03-04** | No parallelism, no dry-run, slow extraction | Performance + usability issues |

---

---

## 🔴 Bug #9 — NumPy `<2` Dependency Conflict with PyTorch
**Session:** 2026-03-06
**Severity:** Pipeline Startup Failure

| | Detail |
|---|---|
| **Symptom** | Pipeline crashed immediately in Phase 2 with a PyTorch warning about `_ARRAY_API not found` and `UserWarning: Failed to initialize NumPy`. |
| **Mistake** | Installed standard `numpy`, which automatically grabbed `numpy 2.4.2`, but the PyTorch `2.3.1` wheel required `numpy 1.x`. |
| **Fix** | Hard-pinned `numpy=1.26.4` (or `numpy<2`) in the `conda create` command in `run_terra.ps1` and `requirements.txt`. |

---

## 🟡 Bug #10 — Unicode Encode Error via `rich` Console Emoji
**Session:** 2026-03-06
**Severity:** UI Crash

| | Detail |
|---|---|
| **Symptom** | Python crashed printing the `🌍` emoji on Windows powershell: `UnicodeEncodeError: 'charmap' codec can't encode character...`. |
| **Mistake** | Assumed Windows `cmd` or `powershell` ran UTF-8 by default. It often defaults to `cp1252`. |
| **Fix** | Appended `$env:PYTHONIOENCODING = "utf-8"` and `$env:PYTHONUTF8 = "1"` to `run_terra.ps1` strictly before invoking Python, and added `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8` to fix PowerShell's terminal drawing. |

---

## 🔴 Bug #11 — Multiprocessing Crash & Subprocess MemoryError (Out Of Memory)
**Session:** 2026-03-06
**Severity:** Silently crashed Python pipeline halfway through extraction

| | Detail |
|---|---|
| **Symptom** | Processing 1GB+ point cloud files using 3 workers silently crashed with "crashed" or explicitly threw a Python `MemoryError` inside threading's `_readerthread`. |
| **Mistake 1** | Subprocesses used `capture_output=True`, meaning if PDAL threw thousands of lines of output on a crash, it consumed all available Python memory buffer. |
| **Mistake 2** | Used `ProcessPoolExecutor` with big objects, which duplicates Python memory context on Windows OS for every worker process. Running 3 Python processes taking ~40 GB *each* + 3 C++ PDAL processes exhausted the 128 GB RAM workstation resulting in `std::bad_alloc`. |
| **Fix 1** | Rewrote subprocess running so standard output writes directly to temporary `pdal_log_tile.txt` logfiles (`stdout=log_f`) preventing buffer bloat. |
| **Fix 2** | Changed `ProcessPoolExecutor` to `ThreadPoolExecutor`. Python's GIL won't block because the heavy lifting is completely outsourced to the external `pdal` process (C++ process). Allowed all 128GB of machine RAM to be explicitly consumed by PDAL. |

---

> **Key Lesson:** The CRS mismatch (Bug #4) was the most impactful and subtle bug. The pipeline *appeared* to succeed — files were created, no errors were thrown — but the output was silently useless. The combination of auto-detection, reprojection, and degenerate-raster validation now forms a defense-in-depth strategy against this class of silent failures.
