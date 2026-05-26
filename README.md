# climate-shift

> Reference implementation and reproducibility codebase for **"Holocene departure of mountain-glacier regions and the failure of satellite area-AR1 as a critical-slowing-down indicator"** (Fallah, in submission to *Nature Communications*). Manuscript: [`paper/manuscript_v2.pdf`](paper/manuscript_v2.pdf).

[![CI](https://github.com/bijanf/climate-shift/actions/workflows/ci.yml/badge.svg)](https://github.com/bijanf/climate-shift/actions/workflows/ci.yml)
[![CodeQL](https://github.com/bijanf/climate-shift/actions/workflows/codeql.yml/badge.svg)](https://github.com/bijanf/climate-shift/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Tests](https://img.shields.io/badge/tests-200%20passing-brightgreen)](tests/)

<p align="center">
  <img src="docs/images/paper_fig2_terminus_dichotomy.png" alt="Climate-glacier coupling depends on terminus type" width="900"/>
</p>

<p align="center">
  <em>Local warming explains glacier retreat for land-terminating glaciers
  (Spearman ρ = −0.85, p = 0.0002), but not for marine/lake calving glaciers
  where dynamic instability dominates. Analysis of 18 glaciers across 12 regions,
  1985–2024.</em>
</p>

<p align="center">
  <img src="docs/images/columbia_ghost_ice.png" alt="Columbia Glacier ghost ice — 70% loss" width="350"/>
</p>

<p align="center">
  <em>Columbia Glacier, Alaska has lost <strong>70% of its ice area</strong> since 1986.</em>
</p>

---

## What this is

This repository contains everything needed to reproduce the figures, tables, and statistical claims in `paper/manuscript_v2.pdf`:

- **`glacier_toolkit/`** — Python package implementing the per-glacier and per-region satellite analysis pipeline (NDSI/NDWI classification, area time series, bootstrap CIs, Mann-Kendall, multivariate controls, partial Spearman, AR1/CSD diagnostics, surrogate testing).
- **`scripts/`** — 80+ one-shot analysis pipelines (`wp*.py`) and figure builders (`make_fig_*.py`) that run on top of the toolkit and produce the manuscript's five main figures plus all supplementary panels.
- **`tests/`** — 200 pytest tests covering the analysis modules and the coverage-filter refit pipeline.
- **`paper/`** — manuscript v2 (`manuscript_v2.tex` + `manuscript_v2.pdf`) and shared bibliography (`references.bib`).
- **Legacy European climate-shift scripts** (`plot_climate_shift.py`, `plot_climate_maps.py`) remain in the repo root for backwards compatibility with the original 2024–2025 GHCN/CRU/E-OBS visualisation work that seeded this codebase.

---

## Features

### Global glacier registry

20 pre-configured glaciers spanning **every glaciated region on Earth**:

| Region | Glaciers |
|--------|----------|
| Alaska | Columbia, Mendenhall |
| Greenland | Jakobshavn (Sermeq Kujalleq) |
| Patagonia | Grey, Upsala |
| Andes | Palcaraju (Lake Palcacocha), Hualcan (Lake 513), Pastoruri |
| European Alps | Aletsch, Pasterze, Mer de Glace |
| Norway | Briksdalsbreen |
| Iceland | Breiðamerkurjökull |
| Himalayas | Gangotri, Khumbu |
| Pamir Mountains | Fedchenko |
| East Africa | Lewis (Mt Kenya), Furtwängler (Kilimanjaro) |
| Antarctica | Hektoria |
| New Zealand | Franz Josef |

Plus `--lat` / `--lon` flags to analyze **any glacier on Earth**.

### Five analysis modules

| Module | What it does |
|--------|--------------|
| `acquire/` | Download Landsat (GEE), Sentinel-2 (CDSE), GLIMS boundaries (NSIDC), Copernicus DEM |
| `analyze/` | NDSI / NDWI classification, area change, bootstrap CIs, Mann-Kendall trend test |
| `visualize/` | Ghost Ice overlays, before/after comparisons, global Robinson dashboard, Instagram carousels |
| `glof/` | Glacial Lake Outburst Flood risk: detection, growth rates, downstream exposure, multi-factor scoring |
| `pipelines/` | One-command CLI tools for single glaciers, global overviews, GLOF papers, social media |

### Statistical rigor

- **Bootstrap 95% CIs** with 10,000 resamples (Efron & Tibshirani 1993)
- **Mann-Kendall** monotonic trend test (no normality assumption)
- **Welch's t-test** for period comparisons
- **Boundary-pixel uncertainty** for glacier areas (Granshaw & Fountain 2006)
- **Cross-sensor harmonization** for L5/L7 → L8 (Roy et al. 2016)
- **Reproducible** — `seed=42` matches the existing climate shift project

### GLOF risk assessment for scientific papers

Multi-factor risk classification (LOW / MODERATE / HIGH / VERY HIGH) based on:

- Lake area and growth rate
- Dam type (moraine / ice / bedrock; per Emmer & Vilimek 2013)
- Estimated volume (Huggel et al. 2002 scaling)
- Downstream population exposure
- Flow distance to settlements
- Glacier steepness above the lake

Outputs LaTeX-ready risk tables for direct inclusion in papers.

---

## Quickstart

```bash
# Clone the repo
git clone https://github.com/bijanf/climate-shift.git
cd climate-shift

# Install with all dependencies
pip install -e ".[geo,gee]"

# One-time: authenticate Google Earth Engine
earthengine authenticate

# Analyze any glacier
glacier-analyze --name columbia
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md) for the full walkthrough.

---

## Reproducing the paper

Each main-text figure in `paper/manuscript_v2.pdf` is produced by a single, idempotent script under `scripts/`. To regenerate everything:

```bash
# 1. Run the analysis pipelines (writes per-region CSVs under glacier_outputs/paper/)
python scripts/wp25_per_region_mass_loss.py
python scripts/wp7_committed_loss.py
python scripts/wp8_dual_metric_csd.py
python scripts/wp6_holocene_envelope.py

# 2. Build the figures from those CSVs (writes PDFs under glacier_outputs/paper/)
python scripts/make_fig1_global_hero.py
python scripts/make_fig_hero_resilience.py
python scripts/make_fig_resilience_phaseportrait.py
python scripts/make_fig_committed_cone.py
python scripts/make_fig_holocene_departure.py

# 3. Compile the manuscript
cd paper && pdflatex manuscript_v2.tex && bibtex manuscript_v2 && pdflatex manuscript_v2.tex && pdflatex manuscript_v2.tex
```

| Figure | Caption topic | Script |
|--------|---------------|--------|
| Fig. 1 | Glacier response time vs. satellite record length (global hero) | [`scripts/make_fig1_global_hero.py`](scripts/make_fig1_global_hero.py) |
| Fig. 2 | Per-glacier area-AR1 indicator map, 1985–2024 | [`scripts/make_fig_hero_resilience.py`](scripts/make_fig_hero_resilience.py) |
| Fig. 3 | Regional rolling-AR1 indicator geography | [`scripts/make_fig_resilience_phaseportrait.py`](scripts/make_fig_resilience_phaseportrait.py) |
| Fig. 4 | Committed cryospheric loss, per-region fan charts | [`scripts/make_fig_committed_cone.py`](scripts/make_fig_committed_cone.py) |
| Fig. 5 | Holocene departure of mountain-glacier regions | [`scripts/make_fig_holocene_departure.py`](scripts/make_fig_holocene_departure.py) |

Supplementary figures (Pettitt sensitivity, ARFIMA/threshold-AR surrogates, per-region τ_R, Hugonnet 2021 wall-to-wall validation, permutation null, etc.) are produced by the `scripts/wp*.py` and `scripts/make_fig_*.py` files with matching names — see `paper/manuscript_v2.tex` `\includegraphics` paths for the full mapping.

Raw inputs (Landsat NDSI tiles, GLIMS outlines, Hugonnet 2021 mass-balance) are not redistributed in this repository; the `glacier_toolkit/acquire/` modules download them from the original providers (USGS Earth Engine, NSIDC, etc.) into a local cache directory.

---

## Example output

After running `glacier-analyze --name columbia`, you get:

| Slide | Preview |
|-------|---------|
| **Ghost Ice overlay** — historical extent over modern imagery | ![Ghost Ice](docs/images/columbia_ghost_ice.png) |
| **Before/After comparison** | ![Comparison](docs/images/columbia_comparison.png) |
| **Methodology + sources** | ![Methodology](docs/images/columbia_methodology.png) |

Plus a `columbia_caption.txt` with an auto-generated Instagram caption + hashtags, ready to post.

### Headline results (manuscript v2)

| Quantity | Value | Section |
|---|---|---|
| Mountain-glacier regions analysed | 12 (RGI) | §1 |
| Regions in Holocene-departure "Exit" status | 6 (Alaska, Arctic Canada N/S, Greenland Periphery, Svalbard, Tropical Andes) | §3.4 / Fig. 5 |
| Share of global non-icesheet glacier mass in those 6 regions | > 60% | §3.4 |
| Per-region cumulative mass loss 1976–2024 (Alaska, max) | **−1,345 Gt** | Fig. 5 |
| Per-region cumulative mass loss 1976–2024 (Caucasus, min) | −0.7 Gt | Fig. 5 |
| Tests in CI | 200 across 17 files | `tests/` |

See `paper/manuscript_v2.pdf` for the full methodology, confidence intervals, and discussion.

---

## Installation

### Standard install

```bash
pip install -e ".[geo,gee]"
```

### Optional dependency groups

| Group | What it adds | Use when |
|-------|--------------|----------|
| `geo` | rasterio, rioxarray, geopandas, cartopy | Always (for raster/vector analysis) |
| `gee` | earthengine-api | You want to download Landsat imagery |
| `dev` | ruff, mypy, pytest, pre-commit | You're contributing |
| `all` | Everything above | You want the full experience |

### System requirements

- **Python**: 3.10, 3.11, or 3.12
- **OS**: Linux, macOS, or Windows
- **Disk space**: ~10 GB for satellite data cache (per ~10 glaciers)
- **Network**: Required for first-time downloads (cached afterward)
- **Google Earth Engine account**: Free for non-commercial research

---

## Usage

### CLI commands (after `pip install -e .`)

```bash
# Single glacier — full analysis + carousel
glacier-analyze --name aletsch
glacier-analyze --lat -13.95 --lon -70.83 --glacier-name "Quelccaya"

# Global dashboard — world map of all tracked glaciers
glacier-global

# GLOF risk assessment — Andes paper pipeline
glacier-glof

# Quick Instagram content — same as glacier-analyze
glacier-social --name columbia

# ── Nature Communications paper pipeline ────────────────────────
# Server-side per-region NDSI extraction (annual, full population)
glacier-global --region 11 --min-area-km2 1.0 \
    --years 1985,1986,...,2024

# End-to-end NC paper: pooled regression, Hugonnet validation,
# multi-variate, all 5 main figures, summary JSON
glacier-nc-paper

# Indirect-pathway decomposition (bivariate β, partial ρ,
# Baron-Kenny mediation via CRU TS precipitation)
glacier-multipathway-analysis

# Hugonnet 2021 sign-flip validation
glacier-sign-flip-validation

# ERA5-Land SEB (2-m T, dewpoint, downward shortwave) extension
glacier-era5-seb-analysis

# 5-year interval decomposition
glacier-interval-analysis
```

### Python API

```python
from glacier_toolkit.config import get_glacier
from glacier_toolkit.acquire.landsat import export_timeseries
from glacier_toolkit.analyze.glacier_area import (
    build_area_timeseries,
    compute_area_change,
    fit_linear_trend,
)
from glacier_toolkit.visualize.ghost_ice import make_ghost_ice_slide

# 1. Pick a glacier
glacier = get_glacier("aletsch")

# 2. Download satellite data (cached)
ndsi_files = export_timeseries(glacier, year_start=1985, year_end=2024)

# 3. Compute time series
ts_df = build_area_timeseries(ndsi_files)
change = compute_area_change(ts_df)
trend = fit_linear_trend(ts_df)

print(f"Aletsch lost {abs(change['change_pct']):.1f}% of its area")
print(f"Retreat rate: {trend['slope_km2_per_year']:.2f} km²/year")
print(f"95% CI: [{trend['ci_lower']:.2f}, {trend['ci_upper']:.2f}]")
```

---

## Project structure

```
climate-shift/
├── glacier_toolkit/        # The main Python package
│   ├── config.py           # Glacier registry, theme, constants
│   ├── style.py            # Dark-theme matplotlib helpers
│   ├── acquire/            # Satellite & boundary data acquisition
│   ├── analyze/            # NDSI/NDWI classification, AR1/CSD, statistics
│   ├── visualize/          # Instagram-ready slides
│   ├── glof/               # GLOF risk assessment
│   └── pipelines/          # CLI entry points + coverage-filter refit
│
├── scripts/                # Manuscript-v2 analysis pipelines + figure builders
│   ├── wp4_*.py – wp26_*.py    # WPN analysis stages (Pettitt, surrogates, ...)
│   ├── make_fig1_*.py          # Figure 1
│   ├── make_fig_hero_*.py      # Figures 2–3
│   ├── make_fig_committed_*.py # Figure 4
│   └── make_fig_holocene_*.py  # Figure 5
│
├── paper/                  # Submission-ready manuscript
│   ├── manuscript_v2.tex   # LaTeX source
│   ├── manuscript_v2.pdf   # Compiled PDF
│   └── references.bib      # Shared bibliography
│
├── tests/                  # 200 pytest tests across 17 files, no network required
├── docs/                   # ARCHITECTURE.md, QUICKSTART.md, images/
├── .github/                # CI workflows (ci, codeql, docs), templates
│
├── plot_climate_shift.py   # Legacy: GHCN station temperature analysis
├── plot_climate_maps.py    # Legacy: CRU TS / E-OBS gridded maps
│
├── pyproject.toml          # Project metadata, ruff, mypy, pytest, coverage
├── .pre-commit-config.yaml # ruff, ruff-format, mypy, file hygiene
├── .editorconfig           # Cross-editor consistency
├── LICENSE                 # MIT
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── CHANGELOG.md
└── README.md               # ← you are here
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the detailed module breakdown and design decisions.

---

## Development

```bash
# Install with dev dependencies
pip install -e ".[geo,gee,dev]"

# Install pre-commit hooks (auto-format on commit)
pre-commit install

# Run tests
pytest tests/                                                 # 200 tests, ~10 seconds
pytest tests/ --cov=glacier_toolkit                           # with coverage
pytest tests/test_glof.py -v                                  # one file
pytest -k "test_high_risk_lake" -v                            # one test by name

# Lint and format
ruff check glacier_toolkit/ scripts/ tests/                   # check
ruff check --fix glacier_toolkit/ scripts/ tests/             # auto-fix
ruff format glacier_toolkit/ scripts/ tests/                  # format

# Type check (informational)
mypy glacier_toolkit/
```

CI runs on Python 3.10, 3.11, and 3.12 on every push and PR. See [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## Data sources

| Dataset | Used by | License | Citation |
|---------|---------|---------|----------|
| Landsat 5/7/8/9 | `acquire/landsat.py` | Public domain | [USGS](https://www.usgs.gov/landsat-missions) |
| Sentinel-2 | `acquire/sentinel.py` | Free, attribution | [Copernicus](https://dataspace.copernicus.eu) |
| GLIMS glacier outlines | `acquire/glims.py` | Free | [NSIDC](https://nsidc.org/data/glims) |
| Copernicus DEM GLO-30 | `acquire/dem.py` | Free | [AWS Open Data](https://registry.opendata.aws/copernicus-dem/) |
| GHCN-Daily | `plot_climate_shift.py` | Public domain | Menne et al. 2012 |
| CRU TS v4.09 | `plot_climate_maps.py` | Free, attribution | Harris et al. 2020 |
| E-OBS v32 | `plot_climate_maps.py` | Free, attribution | Cornes et al. 2018 |

---

## Citation

If you use this codebase or its derived results, please cite both the manuscript and the software:

```bibtex
@article{fallah_holocene_2026,
  author  = {Fallah, Bijan},
  title   = {Holocene departure of mountain-glacier regions and the failure
             of satellite area-AR1 as a critical-slowing-down indicator},
  journal = {Nature Communications},
  year    = {2026},
  note    = {Manuscript in submission; preprint available on request}
}

@software{climate_shift_toolkit_2026,
  author  = {Fallah, Bijan},
  title   = {climate-shift: Reproducibility codebase for the Holocene-departure
             glacier-mass-loss analysis},
  year    = {2026},
  url     = {https://github.com/bijanf/climate-shift},
  version = {0.1.0}
}
```

And the underlying datasets per their individual citations above (Landsat, GLIMS, Copernicus DEM, Hugonnet 2021, Dussaillant 2025, CRU TS, ERA5-Land).

---

## Roadmap

- [ ] Add Sentinel-2 RGB true-color export for prettier slides
- [ ] Build a global GLOF database from the toolkit (paper pipeline)
- [ ] Add automatic ML-based glacier mask refinement (HED-UNet)
- [ ] Web-based interactive map of all tracked glaciers
- [ ] Drone photogrammetry workflow integration (WebODM)
- [ ] Time-lapse video assembly (MP4 with ffmpeg)
- [ ] Publish v0.1.0 to PyPI

See [open issues](https://github.com/bijanf/climate-shift/issues) and [CHANGELOG.md](CHANGELOG.md).

---

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide.

The fastest way to help:

1. **Add a glacier** to the registry — see [glacier request template](.github/ISSUE_TEMPLATE/glacier_request.yml)
2. **Test on a new region** and report what works and what doesn't
3. **Improve documentation** — typos, examples, clearer explanations
4. **Share visualizations** you generate so others can see what's possible

---

## Inspiration

- *Chasing Ice* (2012) — James Balog and the Extreme Ice Survey
- *Chasing Time* (2024) — sequel documenting accelerating retreat
- The work of thousands of glaciologists making freely available data that anyone can use

---

## License

MIT — see [LICENSE](LICENSE).

Free for any use including commercial. Attribution appreciated but not required.

---

## Author

**Bijan Fallah** — bijan.fallah@gmail.com
