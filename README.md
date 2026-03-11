# DUPAHAR.AI

India's Unified Civic Intelligence Platform

DUPAHAR.AI combines three working AI systems into one civic intelligence stack:

- GEO-AI-Feature-Extraction (See): Geo-AI feature extraction from SVAMITVA drone orthophotos
- Eco-Hydro-AI (Simulate): Physics-informed flood prediction and drainage intelligence
- TERRA.AI (Sustain): Soil carbon dMRV and carbon monetization workflows

## Why this repo exists

India has already invested heavily in high-resolution village mapping through SVAMITVA. This unified repository brings your three production tracks together so you can:

- maintain one codebase and one roadmap
- run integrated workflows end-to-end
- demonstrate impact with a single deployable platform
- collaborate faster across AI, GIS, hydrology, and governance teams

## Unified architecture

1. See (Geo-AI)
- input: SVAMITVA orthophotos
- output: GIS-ready feature layers and shapefiles

2. Simulate (Eco-Hydro)
- input: extracted features + terrain/topology data
- output: flood risk maps, routing intelligence, drainage support outputs

3. Sustain (TERRA)
- input: hydrology + land/soil context
- output: dMRV artifacts, soil carbon intelligence, carbon monetization support

## Repository layout

```
DUPAHAR.AI/
  components/
    geo-ai-feature-extraction/
    eco-hydro-ai/
    terra-ai/
  docs/
    platform-overview.md
    migration-guide.md
  scripts/
    import-repos.ps1
```

## Getting started

1. Clone this repository.
2. Run the import script to pull code from the three existing GitHub repositories.
3. Validate builds/tests component-wise.
4. Add cross-component orchestration in a top-level pipeline.

## Import existing repositories

Use PowerShell from the repository root:

```powershell
./scripts/import-repos.ps1
```

This script imports:

- https://github.com/Dupahar/GEO-AI-Feature-Extraction
- https://github.com/Dupahar/Eco-Hydro-AI
- https://github.com/Dupahar/TERRA.AI

## Strategic positioning

DUPAHAR.AI unlocks value from existing survey data with zero new surveys and focuses on measurable civic outcomes:

- faster drainage intelligence generation
- improved flood preparedness and response
- expanded governance utility from SVAMITVA assets
- carbon-linked sustainability pathways through TERRA.AI

## Team

- Adil Mahajan - AI architecture and platform design
- Tavishi Amla - Geo-AI and research analysis
- Gourav Sharma - Data engineering and GIS
- Narayan Choudhary - Business analysis and operations

## License

Add your preferred license in `LICENSE`.
