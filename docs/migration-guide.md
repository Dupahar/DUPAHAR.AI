# Migration Guide: Consolidate 3 Repos into DUPAHAR.AI

## Source repositories

- https://github.com/Dupahar/GEO-AI-Feature-Extraction
- https://github.com/Dupahar/Eco-Hydro-AI
- https://github.com/Dupahar/TERRA.AI

## Recommended strategy

Use `git subtree` so each component keeps commit history while living in one monorepo.

## Target folders

- `components/geo-ai-feature-extraction`
- `components/eco-hydro-ai`
- `components/terra-ai`

## Import steps

```powershell
git remote add geo-ai https://github.com/Dupahar/GEO-AI-Feature-Extraction.git
git fetch geo-ai
git subtree add --prefix=components/geo-ai-feature-extraction geo-ai main

git remote add eco-hydro https://github.com/Dupahar/Eco-Hydro-AI.git
git fetch eco-hydro
git subtree add --prefix=components/eco-hydro-ai eco-hydro main

git remote add terra-ai https://github.com/Dupahar/TERRA.AI.git
git fetch terra-ai
git subtree add --prefix=components/terra-ai terra-ai main
```

## If a repo uses `master`

Replace `main` with `master` for that repository.

## Optional cleanup

```powershell
git remote remove geo-ai
git remote remove eco-hydro
git remote remove terra-ai
```

## First integration backlog

- standardize Python environments and dependency files
- add shared `Makefile` or task runner
- define common data schema across all three components
- add root-level CI that runs checks per component
