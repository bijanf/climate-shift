# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added — Nature Communications paper foundation (2026-04-20)

The project pivoted from *The Cryosphere* to a *Nature Communications*
submission after a literature review showed that our terminus-type and
regional-heterogeneity findings constitute a genuinely novel contribution
at sufficient scale (n > 5,000). Full roadmap in [PAPER.md](PAPER.md).

**New modules:**
- `glacier_toolkit/acquire/rgi_stats.py` — RGI v6.2 master loader
  (`rgi62_stats.csv`, 216k glaciers) with GLIMSId↔RGIId join,
  simplified terminus-type classification, and elevation/slope covariates.
- `glacier_toolkit/acquire/era5.py` — ERA5-Land extraction via
  `ECMWF/ERA5_LAND/MONTHLY_AGGR` GEE asset for the paper's 0.25°
  supplementary analysis countering the "CRU TS too coarse" objection.
- `glacier_toolkit/acquire/hugonnet.py` — Hugonnet 2021 per-glacier mass
  balance loader. Auto-extracts .tar files and finds `*pergla*.csv`.
- `glacier_toolkit/validate/hugonnet_validation.py` — RGI-based join
  between our retreat rates and Hugonnet `dmdtda`. Centroid fallback.
  Bootstrap CI on the cross-correlation.
- `glacier_toolkit/analyze/multivariate.py` — partial correlation,
  multi-variate OLS with standardized betas, stratified coupling
  tables, one-hot region/terminus encoder.
- `glacier_toolkit/analyze/precipitation_link.py` — CRU TS precipitation
  extraction parallel to `climate_link.py` for the paper's second
  climate predictor.
- `glacier_toolkit/pipelines/run_nc_paper.py` — end-to-end NC paper
  pipeline (`glacier-nc-paper`). Auto-enriches, cross-validates,
  produces all figures.

**Enhancements:**
- `glacier_toolkit/pipelines/run_global.py` — auto-enriches each
  per-region result CSV with RGI metadata (real terminus types,
  elevation, slope, aspect, RGI area).
- `glacier_toolkit/visualize/scale_figures.py` — added
  `figure_hugonnet_validation` (F9).

**Paper (new):**
- `paper/manuscript.tex` — working Nature Communications draft with
  [[TODO]] placeholders for statistics.
- `paper/references.bib` — 18 key citations: Hugonnet 2021 (Nature),
  Bolibar 2022 (NC), Rounce 2023 (Science), Jakob 2023 (GRL),
  Khan 2024 (STOTEN, terminus types), CRU TS, RGI, NDSI methodology.

**Phase 2 scale-up (running in background):**
- `scripts/run_phase2_scaleup.sh` — chained sequential runs of 4
  regions at top-1000: Scandinavia, Alps, Low Latitudes, Southern Andes.
- Iceland (region 6) already completed at top-1000: n=232,
  Spearman ρ = −0.21, p = 0.001.
- Scandinavia (region 8) completed: n=744, Spearman ρ = +0.180,
  p = 8×10⁻⁷ (reinforces the regional positive-coupling pattern in
  cold maritime regions).
- Alps, Low Latitudes, Southern Andes pending.
- Expected combined sample: n ≈ 3,860 glaciers.

**Tests:**
- `tests/test_hugonnet_validation.py` — 11 tests for RGI normalization
  and matching.
- `tests/test_multivariate.py` — 8 tests for partial correlation,
  OLS recovery, standardization, stratified coupling.
- `tests/test_rgi_stats.py` — 12 tests for RGI loader, terminus
  simplification, and the enrichment placeholder-overwrite logic.
- Total: 156 tests passing.

## [0.1.0] — 2026-04-10

### Added

#### Climate shift analysis (existing, ported into the repo)
- `plot_climate_shift.py` — GHCN station-based summer temperature shift analysis (1930-1959 vs 1995-2024) with bootstrap CIs and Welch's t-test
- `plot_climate_maps.py` — CRU TS / E-OBS gridded climate maps for Europe with Instagram-ready dark theme
- 45+ generated visualizations (carousels, slides, regional warming maps)

#### Glacier toolkit (new)
- **Package structure** — `glacier_toolkit/` with 5 modules: `acquire`, `analyze`, `visualize`, `glof`, `pipelines`
- **Global glacier registry** — 20 glaciers across all glaciated regions: Alaska, Greenland, Patagonia, Andes, European Alps, Norway, Iceland, Himalayas, Pamir, East Africa, Antarctica, New Zealand
- **Custom locations** — Analyze any glacier on Earth via `--lat` / `--lon` flags
- **Hemisphere-aware seasonality** — JJA (Northern), DJF (Southern), custom dry-season for tropical glaciers
- **Satellite acquisition**:
  - `acquire/landsat.py` — Landsat 5/7/8/9 via Google Earth Engine with cross-sensor harmonization (Roy et al. 2016)
  - `acquire/sentinel.py` — Sentinel-2 via Copernicus Data Space Ecosystem OData API
  - `acquire/glims.py` — GLIMS glacier boundaries from NSIDC (200,000+ glaciers)
  - `acquire/dem.py` — Copernicus DEM GLO-30 (free, global, 30m)
- **Analysis**:
  - `analyze/ndsi.py` — NDSI snow/ice classification (Dozier 1989) with connected-component filtering
  - `analyze/ndwi.py` — NDWI water body detection (McFeeters 1996) with proglacial lake filtering
  - `analyze/glacier_area.py` — Multi-temporal area change with bootstrap trend CIs
  - `analyze/lake_area.py` — Proglacial lake time series and growth rate
  - `analyze/statistics.py` — Bootstrap CIs (10k samples, seed=42), Mann-Kendall trend test, Welch's t-test, area uncertainty (Granshaw & Fountain 2006)
- **Visualization** (Instagram-ready, dark theme matching `plot_climate_shift.py`):
  - `visualize/ghost_ice.py` — "Ghost Ice" overlay showing where ice used to be
  - `visualize/comparison_maps.py` — Before/after side-by-side panels
  - `visualize/global_dashboard.py` — World map with all tracked glaciers
  - `visualize/timelapse.py` — Animated GIF generation
  - `visualize/carousel.py` — 4-slide Instagram carousel with auto-generated captions
- **GLOF risk assessment**:
  - `glof/lake_detection.py` — Automated glacial lake identification with dam-type classification (moraine/ice/bedrock)
  - `glof/lake_timeseries.py` — Growth rate analysis and volume estimation (Huggel et al. 2002 scaling)
  - `glof/proximity.py` — Downstream settlement exposure via D8 flow routing
  - `glof/risk_classify.py` — Multi-factor risk scoring (LOW / MODERATE / HIGH / VERY HIGH) with LaTeX-ready table export
- **Pipelines** (CLI entry points):
  - `pipelines/run_single_glacier.py` — `glacier-analyze --name aletsch`
  - `pipelines/run_global_overview.py` — `glacier-global` for the world dashboard
  - `pipelines/run_andes_glof.py` — `glacier-glof` for the Andes paper
  - `pipelines/run_social_post.py` — `glacier-social --name columbia`

#### Repository tooling
- `pyproject.toml` — Modern Python packaging with optional dependency groups (`geo`, `gee`, `dev`, `all`)
- `tests/` — 90 pytest tests covering config, statistics, NDSI, NDWI, GLOF, glacier area
- `.github/workflows/ci.yml` — Lint + format + type-check + test on Python 3.10/3.11/3.12
- `.github/workflows/codeql.yml` — Security scanning
- `.pre-commit-config.yaml` — Auto-format on commit
- `LICENSE` — MIT
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`
- GitHub issue templates (bug, feature, new glacier) and PR template
- `.editorconfig` for cross-editor consistency
- `docs/ARCHITECTURE.md` and `docs/QUICKSTART.md`

### Validated
- Columbia Glacier, Alaska — **−70.8% ice area loss** (1986 → 2024), trend −81.5 km²/year (R² = 0.818, n = 8 years)
- Generated 4-slide Instagram carousel + auto-caption end-to-end

[Unreleased]: https://github.com/bijanf/climate-shift/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/bijanf/climate-shift/releases/tag/v0.1.0
