<div align="center">

# DUPAHAR.AI

### India's Unified Civic Intelligence Platform

**Transforming India's ₹566 Crore SVAMITVA Investment into Actionable Urban Intelligence for Flood Prevention & Governance**

[![Applied AI](https://img.shields.io/badge/Applied-AI-blueviolet?style=for-the-badge)]()
[![Civic Tech](https://img.shields.io/badge/Civic-Tech-green?style=for-the-badge)]()
[![Geo-AI](https://img.shields.io/badge/Geo-AI-blue?style=for-the-badge)]()
[![Urban Flooding](https://img.shields.io/badge/Urban-Flooding-red?style=for-the-badge)]()

---

**3 Live AI Systems** · **91.93% Feature Extraction IoU** · **3.3 cm Flood Prediction Accuracy** · **45 min City Processing**

</div>

---

## The ₹566 Crore Question

> India surveyed **3.28 lakh villages** at centimeter precision through SVAMITVA.  
> Why are we still flooded every monsoon?

The answer: **0%** of this data has been used for hydrology. It sits locked in property records. Not one drainage plan has been generated from it.

**DUPAHAR.AI unlocks this data.** No new surveys. No new budget. Only an intelligence upgrade.

---

## One Platform. Three Intelligence Layers.

```
Input: 3–5 cm GSD                              Output
SVAMITVA Drone Data                             ┌─────────────────────────┐
       │                                        │ GIS-Ready Shapefiles    │
       ▼                                        │ 4D Flood Risk Maps      │
┌─────────────┐  ┌──────────────┐  ┌──────────┐│ Auto DPR Reports (5s)   │
│ LAYER 1     │→ │ LAYER 2      │→ │ LAYER 3  ││ Carbon Credit           │
│ SEE         │  │ SIMULATE     │  │ SUSTAIN  ││ Verification            │
│ 91.93% IoU  │  │ 3.3cm Acc.   │  │ VM0042   │└─────────────────────────┘
└─────────────┘  └──────────────┘  └──────────┘
```

> **Complete drainage intelligence in 45 minutes** vs. 6–8 months manually.

---

Each of these three layers is a **fully independent AI system** developed and maintained by **Team Dupahar**. Each has its own dedicated repository with full code, trained models, documentation, and results. This unified repo brings them together into a single deployable platform.

---

## Layer 1 — SEE: Geo-AI Automated Feature Extraction

<table>
  <tr>
    <td><strong>Dedicated Repo</strong></td>
    <td><a href="https://github.com/Dupahar/GEO-AI-Feature-Extraction">🔗 github.com/Dupahar/GEO-AI-Feature-Extraction</a></td>
  </tr>
  <tr>
    <td><strong>Local Path</strong></td>
    <td><code>components/geo-ai-feature-extraction/</code></td>
  </tr>
</table>

DeepLabV3+ with ResNet50 backbone, purpose-built for SVAMITVA drone orthophotos. 118 training epochs. Confidence-aware inference. Outputs GIS-ready shapefiles.

| Metric | Value |
|---|---:|
| Mean Validation IoU | **91.93%** |
| Waterbody Accuracy | **~97%** |
| Background Accuracy | **~97%** |
| Rare Infra Recall (MoE specialist) | **~77%** |
| Output Format | `.shp` GIS Shapefiles |

**What it extracts:** Buildings (RCC, Tiled, Tin) · Roads (Paved & Unpaved) · Water Bodies (Ponds & Tanks) · Infrastructure (Transformers, Wells)

### Outputs — Segmentation Results

<p align="center">
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_1.png" width="32%" alt="Complex scene segmentation 1" />
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_2.png" width="32%" alt="Complex scene segmentation 2" />
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_3.png" width="32%" alt="Complex scene segmentation 3" />
</p>

<p align="center">
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_water.png" width="32%" alt="Water body detection" />
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_with_legend.png" width="32%" alt="Full legend comparison" />
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_batch_5.png" width="32%" alt="Batch sample" />
</p>

<details>
<summary><strong>More segmentation samples (click to expand)</strong></summary>

<p align="center">
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_batch_1.png" width="32%" alt="Batch 1" />
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_batch_10.png" width="32%" alt="Batch 10" />
  <img src="components/geo-ai-feature-extraction/outputs/comparison_complex_scene_batch_4.png" width="32%" alt="Batch 4" />
</p>

</details>

> Full code, training pipeline, and all outputs → [**GEO-AI-Feature-Extraction repo**](https://github.com/Dupahar/GEO-AI-Feature-Extraction)

---

## Layer 2 — SIMULATE: Physics-Informed Flood Prediction

<table>
  <tr>
    <td><strong>Dedicated Repo</strong></td>
    <td><a href="https://github.com/Dupahar/Eco-Hydro-AI">🔗 github.com/Dupahar/Eco-Hydro-AI</a></td>
  </tr>
  <tr>
    <td><strong>Local Path</strong></td>
    <td><code>components/eco-hydro-ai/</code></td>
  </tr>
</table>

DUALFloodGNN — a physics-informed surrogate trained on SWMM ground-truth simulations. Respects mass conservation. Forces water through alleys, not walls. Validated on Dariyapur SVAMITVA dataset (500,000 points).

| Metric | Value |
|---|---:|
| Avg. Training Error (MAE) | **3.3 cm** |
| Best Validation Error | **1.3 mm** |
| Binary Flood Detection Accuracy | **93.78%** |
| True Flood Recognition Rate | **87.83%** |
| Training MAE Reduction | **72.9%** |

**Key innovations:**
1. **Sonata-MAE Terrain Synthesis** — bare-earth reconstruction beneath dense village clutter
2. **Topological Graph Cut** — building boundaries get zero conductivity, water flows through alleys
3. **SWMM-Calibrated GNN** — 10×–100× faster than full numerical solvers
4. **4D Digital Twin & Risk Maps** — traffic-light risk corridors for emergency response

### Outputs — Flood Prediction & Visualization

<p align="center">
  <img src="components/eco-hydro-ai/DTM_Flood_Prediction_Final_Submission/5_Visualizations/4K_Renders/Cinematic_4K_118118%20Dariyapur.png" width="32%" alt="Cinematic 4K flood render" />
  <img src="components/eco-hydro-ai/DTM_Flood_Prediction_Final_Submission/5_Visualizations/4K_Renders/Velocity_Field_118118%20Dariyapur.png" width="32%" alt="Velocity field visualization" />
  <img src="components/eco-hydro-ai/DTM_Flood_Prediction_Final_Submission/5_Visualizations/Animations/dariyapurr.jpeg" width="32%" alt="Dariyapur GIS preview" />
</p>

<p align="center"><em>Left: Cinematic 4K flood render · Center: Velocity field visualization · Right: GIS output preview</em></p>

<details>
<summary><strong>Confusion matrices & terrain analysis (click to expand)</strong></summary>

<p align="center">
  <img src="components/eco-hydro-ai/GodTier/confusion_matrix_analysis/confusion_matrix_118118_Dariyapur.png" width="32%" alt="Confusion matrix Dariyapur" />
  <img src="components/eco-hydro-ai/GodTier/confusion_matrix_analysis/summary_118118_Dariyapur.png" width="32%" alt="Summary metrics" />
  <img src="components/eco-hydro-ai/GodTier/terrain_analysis/118118_Dariyapur_POINT CLOUD_terrain_viz.png" width="32%" alt="Terrain analysis" />
</p>

</details>

> Full code, GNN models, SWMM data, and all visualizations → [**Eco-Hydro-AI repo**](https://github.com/Dupahar/Eco-Hydro-AI)

---

## Layer 3 — SUSTAIN: Soil Carbon dMRV & Carbon Monetization

<table>
  <tr>
    <td><strong>Dedicated Repo</strong></td>
    <td><a href="https://github.com/Dupahar/TERRA.AI">🔗 github.com/Dupahar/TERRA.AI</a></td>
  </tr>
  <tr>
    <td><strong>Local Path</strong></td>
    <td><code>components/terra-ai/</code></td>
  </tr>
</table>

TERRA.AI converts SVAMITVA LiDAR + Sentinel-2 into VM0042-compliant Soil Organic Carbon (SOC) maps for carbon credit verification. Better drainage → reduced waterlogging → measurable methane reduction → high-integrity carbon credits.

| Metric | Value |
|---|---:|
| Pipeline Time | **20–45 min** (full) / **< 3 min** (resume) |
| Certification | **Verra VM0042** compliant |
| Software Margin at Scale | **85%** |
| Compute Cost | **₹1,680–₹4,200 / 1,000 acres** |
| Pipeline Phases | **6** (fully automated) |

**Pipeline:** LiDAR Terrain → Cropland Mask → Bare Soil Index → QRF Training → SOC Prediction → VM0042 Export

### Outputs — SOC Stock Heatmaps

<table>
  <tr>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_1.png" width="400"/><br/><b>Tile 1</b></td>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_2.png" width="400"/><br/><b>Tile 2</b></td>
  </tr>
  <tr>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_3.png" width="400"/><br/><b>Tile 3</b></td>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_4.png" width="400"/><br/><b>Tile 4</b></td>
  </tr>
</table>

<details>
<summary><strong>More SOC tiles (click to expand)</strong></summary>

<table>
  <tr>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_5.png" width="400"/><br/><b>Tile 5</b></td>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_6.png" width="400"/><br/><b>Tile 6</b></td>
  </tr>
  <tr>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_7.png" width="400"/><br/><b>Tile 7</b></td>
    <td align="center"><img src="components/terra-ai/docs/images/soc_stock_map_tile_8.png" width="400"/><br/><b>Tile 8</b></td>
  </tr>
</table>

</details>

> Each tile shows predicted SOC stock (tonnes C/ha). Warm colours = higher carbon content.

> Full pipeline, training code, and VM0042 export → [**TERRA.AI repo**](https://github.com/Dupahar/TERRA.AI)

---

## What We Built — Real Models. Real Data. Real Results.

| What | Number | Detail |
|---|---:|---|
| Feature Extraction IoU | **91.93%** | DeepLabV3+ · 118 epochs · Full SVAMITVA dataset |
| Flood Prediction Error | **3.3 cm** | DUALFloodGNN · Physics-informed · 100 epochs |
| City Processing Time | **45 min** | TERRA.AI SOC pipeline · 280 ha test area |
| Binary Flood Accuracy | **93.78%** | DUALFloodGNN · 500,000 points · Dariyapur |
| Software Margin at Scale | **85%** | TERRA.AI · FPO ready |
| Live Working AI Systems | **3** | Geo-AI + Eco-Hydro-AI + TERRA.AI · Fully integrated |

> All metrics from actual trained models on real SVAMITVA datasets · Not simulated · Not projected · Deployed & field-validated

---

## Individual Repositories

Each AI system was independently developed, trained, and validated by **Team Dupahar**. Explore the dedicated repos for deep technical details, full training logs, and all artifacts:

| Layer | Repository | Focus |
|---|---|---|
| **SEE** | [Dupahar/GEO-AI-Feature-Extraction](https://github.com/Dupahar/GEO-AI-Feature-Extraction) | Semantic segmentation of drone orthophotos into GIS shapefiles |
| **SIMULATE** | [Dupahar/Eco-Hydro-AI](https://github.com/Dupahar/Eco-Hydro-AI) | Physics-informed flood GNN, terrain synthesis, 4D digital twins |
| **SUSTAIN** | [Dupahar/TERRA.AI](https://github.com/Dupahar/TERRA.AI) | 6-phase SOC pipeline, VM0042 carbon credit verification |

This unified repo consolidates all three into a single platform for end-to-end civic intelligence.

---

## Repository Layout

```
DUPAHAR.AI/
├── components/
│   ├── geo-ai-feature-extraction/   ← Layer 1: SEE
│   ├── eco-hydro-ai/                ← Layer 2: SIMULATE
│   └── terra-ai/                    ← Layer 3: SUSTAIN
├── docs/
│   ├── platform-overview.md
│   └── migration-guide.md
├── scripts/
│   └── import-repos.ps1
└── README.md
```

---

## Business Model

| Tier | Revenue Stream |
|---|---|
| **Tier 1 — Government Consulting** | Drainage DPRs for municipal corporations |
| **Tier 2 — Hydrology SaaS/API** | Flood intelligence APIs for Smart Cities, insurance, agri-tech |
| **Tier 3 — Carbon Monetization** | Revenue share from carbon credits via TERRA.AI MRV system |

---

## Team

| | Name | Role | Affiliation |
|---|---|---|---|
| 🧠 | **Adil Mahajan** | Lead · AI Architecture & Platform Design | DYD-23-01 · B.Tech IT · University of Jammu |
| 🌍 | **Tavishi Amla** | Geo-AI & Research Analyst | DYD-23-21 · B.Tech IT · University of Jammu |
| 🔧 | **Gourav Sharma** | Data Engineering & GIS Expert | DYD-23-06 · B.Tech IT · University of Jammu |
| 📊 | **Narayan Choudhary** | Business Analyst & Operations Management | DYD-23-12 · BBA · University of Jammu |

---

<div align="center">

**DUPAHAR.AI**  
From Drone Data to Flood-Resilient Cities.  
One platform. Three intelligence layers. Zero new surveys. Maximum civic impact.

</div>
