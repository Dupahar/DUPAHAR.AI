# 🌍 TERRA.AI

### Transforming SVAMITVA LiDAR + Sentinel-2 into VM0042 Carbon Credits

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![PowerShell](https://img.shields.io/badge/PowerShell-Orchestrator-5391FE?logo=powershell&logoColor=white)](https://docs.microsoft.com/powershell)

---

## What is TERRA.AI?

TERRA.AI is an automated, GPU-accelerated pipeline that converts **raw LiDAR point clouds** and **satellite imagery** into **Verra VM0042-compliant Soil Organic Carbon (SOC) maps** for carbon credit verification.

**One command. Six phases. Carbon credits out.**

```powershell
.\run_terra.ps1
```

---

## Pipeline Overview

```
Phase 2 ──→ Phase 1 ──→ Phase 3 ──→ Phase 4 ──→ Phase 5 ──→ Phase 6
Terrain     Cropland     BSI        QRF Train   SOC Map     VM0042
(LiDAR)    (Sentinel)  (Sentinel)   (ML Model)  (Predict)   (Export)
 15-30min    1-2min      1-2min      1-3min      2-5min     <30sec
```

| Phase | Script | What It Does |
|-------|--------|-------------|
| **2** | `svamitva_pdal_extraction.py` | LiDAR → DTM → Slope, TWI, GPS manifest |
| **1** | `terra_phase1_gee_cropland.py` | Sentinel-2 → Cropland mask + NDVI |
| **3** | `terra_phase3_bare_soil.py` | Sentinel-2 → Bare Soil Index |
| **4** | `terra_phase4_qrf_training.py` | Train Quantile Random Forest (GPU) |
| **5** | `terra_phase5_soc_prediction.py` | Wall-to-wall SOC prediction (GPU) |
| **6** | `terra_phase6_vm0042_export.py` | VM0042 compliance package |

**Total time: 20–45 minutes** (first run) · **< 3 min** (resume)

---

## Features

- 🚀 **CUDA GPU acceleration** — cuML RAPIDS training + PyTorch tensor quantiles
- 📂 **Per-phase output folders** — isolated, clean, no file conflicts
- 🔄 **Two-level checkpoints** — inter-phase master state + intra-phase sub-steps
- 📝 **Per-run log files** — `_logs/run_YYYYMMDD_HHMMSS.log`
- ✅ **Output validation** — required/optional file checks after each phase
- 🔗 **`_shared/` data bus** — automatic cross-phase file propagation
- 🌐 **GEE + offline fallback** — works without internet (terrain proxies)
- 🛡️ **Crash recovery** — `.\run_terra.ps1 -Resume -SkipSetup`

---

## Quick Start

### Prerequisites

- **Windows 10/11** with PowerShell 5.1+
- **Conda** (Miniforge/Miniconda — auto-installed by script)
- **NVIDIA GPU** (optional — CPU fallback available)

### First Run

```powershell
cd E:\Dupahar_Consultancy\DSM
powershell -ExecutionPolicy Bypass -File .\run_terra.ps1
```

The master script will:
1. Install Miniforge (if needed)
2. Create `terra` conda environment with PDAL, GDAL, rasterio
3. Install PyTorch CUDA + earthengine-api
4. Run all 6 pipeline phases sequentially
5. Validate outputs and generate logs

### After Setup

```powershell
.\run_terra.ps1 -SkipSetup                  # Skip env setup
.\run_terra.ps1 -Resume -SkipSetup          # Resume after crash
.\run_terra.ps1 -DryRun -SkipSetup          # Validate without processing
.\run_terra.ps1 -Force                       # Re-run everything
.\run_terra.ps1 -SkipSetup -SkipPhase1       # Skip specific phases
```

### For Real Sentinel-2 Data

```powershell
conda activate terra
pip install earthengine-api
earthengine authenticate
```

---

## Output Structure

```
Output/
├── _master_state.json          ← Checkpoint (which phases completed)
├── _shared/                    ← Cross-phase data aggregation
├── _logs/                      ← Per-run timestamped log files
├── Phase2_Terrain/             ← DTM, slope, TWI, GPS manifest
├── Phase1_Cropland/            ← Cropland mask, NDVI
├── Phase3_BSI/                 ← Bare Soil Index
├── Phase4_QRF/                 ← Trained model (.joblib)
├── Phase5_SOC/                 ← SOC map + uncertainty
└── Phase6_VM0042/              ← VM0042 submission package
```

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 16+ cores (parallel PDAL) |
| RAM | 8 GB | 16+ GB |
| GPU | None (CPU fallback) | NVIDIA RTX (CUDA 11.8+) |
| Storage | 10 GB | 50+ GB (for large regions) |

---

## Architecture

See [TERRA_AI_Pipeline_Architecture.md](TERRA_AI_Pipeline_Architecture.md) for:
- Detailed checkpoint/resume system
- Cross-phase data bus design
- Output validation rules
- Defensive coding patterns

## Documentation

| Document | Contents |
|----------|----------|
| [Pipeline Architecture](TERRA_AI_Pipeline_Architecture.md) | Technical architecture, checkpoint system, data flow |
| [Project Documentation](TERRA_AI_Project_Documentation.md) | Vision, opportunity, how/what/why |
| [Session Context](TERRA_AI_Session_Context.md) | Engineering decisions log |
| [Mistakes & Corrections](TERRA_AI_Mistakes_and_Corrections.md) | Bug fixes and lessons learned |

---

## Dependencies

```
numpy, pandas, scipy, rasterio, pyproj, richdem, torch,
rich, psutil, scikit-learn, joblib, earthengine-api, matplotlib
```

PDAL and GDAL are installed via conda in the `terra` environment.

---

## License

Proprietary — Dupahar Consultancy © 2026

---

*Built with precision. Designed for scale. Ready for carbon credits.*
