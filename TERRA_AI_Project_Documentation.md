# TERRA.AI — Project Documentation
## Transforming LiDAR + Satellite Data into Carbon Credits

---

## The Vision

**TERRA.AI** converts government SVAMITVA LiDAR point clouds and Sentinel-2 satellite imagery into **VM0042-compliant Soil Organic Carbon (SOC) maps** for Verra carbon credit verification.

### Why This Matters

| Problem | Solution |
|---------|----------|
| India has 140M hectares of agricultural land with unknown SOC | TERRA.AI maps SOC at 10m resolution |
| Lab soil testing costs ₹2000/sample, needs thousands | QRF model predicts SOC from terrain + spectral features |
| Carbon credits require VM0042 compliance | Pipeline outputs ready-to-submit deliverables |
| Manual processing takes months per region | Automated pipeline: **20-45 minutes per village** |

### The Opportunity

- **Verra VM0042** methodology enables carbon credits from improved agricultural land management
- Each tonne of sequestered CO₂ = 1 carbon credit (~$15-50 USD)
- A single Indian village can generate **50-500 tonnes C** = **$750-25,000/year**
- SVAMITVA data covers **600,000+ villages** — the dataset already exists

---

## How It Works

```
Raw Data In                          Carbon Credits Out
─────────────                        ──────────────────
  .laz LiDAR ──→ [Phase 2] ──→ DTM, Slope, TWI
                                  ↓
  Sentinel-2 ──→ [Phase 1] ──→ Cropland mask, NDVI
                                  ↓
  Sentinel-2 ──→ [Phase 3] ──→ Bare Soil Index
                                  ↓
  Lab samples ──→ [Phase 4] ──→ Trained QRF model
                                  ↓
  All above ────→ [Phase 5] ──→ SOC prediction map + uncertainty
                                  ↓
  All above ────→ [Phase 6] ──→ VM0042 compliance package
                                  ↓
                         Verra submission → Carbon credits → Revenue
```

---

## The Six Phases

### Phase 2: Terrain Extraction (Foundation)
**Input:** SVAMITVA `.laz` point cloud files
**Output:** DTM, Slope, TWI, GPS manifest, synthetic lab data
**How:** PDAL ground classification → DTM → NumPy/richdem derivatives
**Time:** 15-30 min | 3 parallel workers

### Phase 1: Cropland Extraction
**Input:** Sentinel-2 via Google Earth Engine (or DTM fallback)
**Output:** Binary cropland mask, NDVI layer (10m)
**How:** NDVI+EVI thresholding on cloud-free composite (or terrain heuristic)
**Time:** 1-2 min

### Phase 3: Bare Soil Index
**Input:** Sentinel-2 SWIR/NIR/Red/Blue bands (or terrain fallback)
**Output:** BSI layer, BSI masked to cropland
**How:** BSI = (SWIR+Red-NIR-Blue)/(SWIR+Red+NIR+Blue)
**Time:** 1-2 min

### Phase 4: QRF Model Training
**Input:** 6-band covariate stack + lab results CSV
**Output:** Trained RandomForest model (.joblib), validation report
**How:** 300-tree Quantile RF, 5-fold CV, feature importance
**GPU:** cuML RAPIDS when available (~10x faster)
**Time:** 1-3 min (22 cores) | 300 trees

### Phase 5: SOC Prediction Map
**Input:** Covariate stack + trained model
**Output:** Wall-to-wall SOC prediction + pixel-level uncertainty
**How:** Tiled prediction (512px chunks), IQR from tree ensemble
**GPU:** PyTorch CUDA for quantile computation (~5x faster)
**Time:** 2-5 min (RTX 4060)

### Phase 6: VM0042 Compliance Export
**Input:** All outputs from Phases 1-5
**Output:** SOC stock map, zonal statistics, metadata JSON, HTML report, submission package
**How:** SOC% × bulk density × depth → tonnes C/ha
**Time:** < 30 sec

---

## Workstation Specifications

| Component | Spec | Role |
|-----------|------|------|
| **CPU** | 16 physical / 22 logical cores | Parallel PDAL processing, RF training |
| **RAM** | 15.4 GB | Raster stacks, tiled prediction |
| **GPU** | NVIDIA RTX 4060 (8 GB VRAM) | Phase 4/5 acceleration |
| **Storage** | E: drive (363 GB free) | Point clouds + outputs |
| **PyTorch** | 2.7.1+cu118 | CUDA tensor operations |
| **OS** | Windows | PowerShell orchestration |

---

## File Structure

### On Workstation (`E:\Dupahar_Consultancy\DSM\`)

| File | Status | Purpose |
|------|--------|---------|
| `svamitva_pdal_extraction.py` | ✓ EXISTS | Phase 2: LiDAR processing |
| `run_terra.ps1` | ⟳ NEEDS UPDATE | Master orchestrator |
| `requirements.txt` | ⟳ NEEDS UPDATE | Dependencies |
| `test_pipeline.py` | ✓ EXISTS | Test harness |
| `TERRA_AI_Session_Context.md` | ✓ EXISTS | Engineering notes |
| `terra_phase1_gee_cropland.py` | ✗ COPY FROM LAPTOP | Phase 1 |
| `terra_phase3_bare_soil.py` | ✗ COPY FROM LAPTOP | Phase 3 |
| `terra_phase4_qrf_training.py` | ✗ COPY FROM LAPTOP | Phase 4 |
| `terra_phase5_soc_prediction.py` | ✗ COPY FROM LAPTOP | Phase 5 |
| `terra_phase6_vm0042_export.py` | ✗ COPY FROM LAPTOP | Phase 6 |
| `TERRA_AI_Pipeline_Architecture.md` | ✗ COPY FROM LAPTOP | Architecture doc |
| `TERRA_AI_Mistakes_and_Corrections.md` | ✗ COPY FROM LAPTOP | Bug fix log |
| `TERRA_AI_Project_Documentation.md` | ✗ COPY FROM LAPTOP | This document |

### Files to Copy (Laptop → Workstation)

```powershell
# Run this on the workstation to copy all new files:
$src = "C:\Users\mahaj\Downloads\DSM"
$dst = "E:\Dupahar_Consultancy\DSM"

$files = @(
    "run_terra.ps1",
    "requirements.txt",
    "terra_phase1_gee_cropland.py",
    "terra_phase3_bare_soil.py",
    "terra_phase4_qrf_training.py",
    "terra_phase5_soc_prediction.py",
    "terra_phase6_vm0042_export.py",
    "TERRA_AI_Pipeline_Architecture.md",
    "TERRA_AI_Mistakes_and_Corrections.md",
    "TERRA_AI_Project_Documentation.md"
)

foreach ($f in $files) {
    Copy-Item (Join-Path $src $f) (Join-Path $dst $f) -Force
    Write-Host "  Copied: $f"
}
```

### Output Structure (Created Automatically)

```
E:\Dupahar_Consultancy\DSM\Output\
├── _master_state.json
├── _shared/              ← Cross-phase data bus
├── _logs/                ← Per-run log files
├── Phase2_Terrain/       ← DTM, Slope, TWI
├── Phase1_Cropland/      ← Cropland mask, NDVI
├── Phase3_BSI/           ← Bare Soil Index
├── Phase4_QRF/           ← Trained model
├── Phase5_SOC/           ← SOC prediction map
└── Phase6_VM0042/        ← VM0042 submission package
```

---

## Running the Pipeline

### First Time Setup
```powershell
# On workstation (E: drive):
cd E:\Dupahar_Consultancy\DSM

# Full pipeline — installs conda, creates env, runs all 6 phases
powershell -ExecutionPolicy Bypass -File .\run_terra.ps1
```

### After Setup
```powershell
# Skip setup, just run pipeline
.\run_terra.ps1 -SkipSetup

# Resume after crash
.\run_terra.ps1 -Resume -SkipSetup

# Dry-run (validate everything first)
.\run_terra.ps1 -DryRun -SkipSetup
```

### For Real Sentinel-2 Data
```powershell
# In conda terra env, authenticate with Google:
conda activate terra
pip install earthengine-api
earthengine authenticate
# Follow browser prompts → paste token → done
```

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **Offline fallback for GEE** | Pipeline works even without internet/auth |
| **Synthetic SOC first** | Can develop and test full pipeline before field survey |
| **Per-phase subfolders** | Isolation prevents file conflicts |
| **`_shared/` data bus** | Clean cross-phase dependency without modifying scripts |
| **Two-level checkpoints** | Master (which phases done) + per-script (which sub-steps done) |
| **cuML optional** | GPU acceleration if available, CPU fallback always works |
| **VM0042 metadata** | Synthetic data flagged — prevents accidental submission |

---

## Known Limitations

1. **Synthetic SOC data** — Current model uses simulated lab results. Replace with real field data before carbon credit submission.
2. **CRS mismatch on 4 tiles** — Fix is in code. Re-run Phase 2 to reprocess.
3. **15.4 GB RAM** — Adequate for current dataset. Larger regions may need tiled Phase 2 processing.
4. **cuML not installed** — CPU sklearn is fast enough with 22 cores. Optional RAPIDS install for 10x training speedup.

---

## Next Steps

1. **Copy new files to workstation** (see PowerShell script above)
2. **Run full pipeline** on workstation: `.\run_terra.ps1`
3. **Authenticate GEE** for real Sentinel-2 data
4. **Collect field samples** — real SOC lab data at GPS manifest locations
5. **Re-train model** with real data → production SOC maps
6. **Submit to Verra** — VM0042 compliance package is auto-generated

---

*TERRA.AI v1.0 | Dupahar Consultancy | Generated 2026-03-05*
