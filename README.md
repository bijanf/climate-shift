# climate-shift

> Reproducibility codebase for **"Holocene departure of mountain-glacier regions and the failure of satellite area-AR1 as a critical-slowing-down indicator"** (Fallah, in submission to *Nature Communications*). Manuscript PDF: [`paper/manuscript_v2.pdf`](paper/manuscript_v2.pdf).

[![CI](https://github.com/bijanf/climate-shift/actions/workflows/ci.yml/badge.svg)](https://github.com/bijanf/climate-shift/actions/workflows/ci.yml)
[![CodeQL](https://github.com/bijanf/climate-shift/actions/workflows/codeql.yml/badge.svg)](https://github.com/bijanf/climate-shift/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Tests](https://img.shields.io/badge/tests-175%20passing-brightgreen)](tests/)

---

## What this is

Everything needed to reproduce the figures, tables, and statistical claims in `paper/manuscript_v2.pdf` — and **nothing else**. The repository contains:

| Path | Role |
|------|------|
| [`paper/manuscript_v2.tex`](paper/manuscript_v2.tex) · [`paper/manuscript_v2.pdf`](paper/manuscript_v2.pdf) | Submission-ready manuscript and bibliography (`paper/references.bib`). |
| [`paper/supplementary.tex`](paper/supplementary.tex) · [`paper/supplementary.pdf`](paper/supplementary.pdf) | Supplementary Information (39 pp): Pettitt sensitivity, ARFIMA / threshold-AR surrogates, per-region τ_R, Hugonnet 2021 wall-to-wall validation, permutation null, neighbour concordance, ERA5-Land SEB-controlled partial-ρ. |
| [`glacier_toolkit/`](glacier_toolkit/) | Installable Python package implementing the per-glacier and per-region satellite pipeline (NDSI classification, area time series, multivariate controls, partial Spearman, AR1/CSD, surrogate tests, Hugonnet 2021 validation, ERA5-Land SEB extraction). |
| [`scripts/`](scripts/) | One-shot analysis pipelines (`wp4_*.py` – `wp26_*.py`) and figure builders (`make_fig*.py`). Each script is idempotent and self-contained. |
| [`paper/figures/`](paper/figures/) | The 27 frozen PDFs (5 main-text + 22 supplementary) cited by `manuscript_v2.tex` and `supplementary.tex`. |
| [`tests/`](tests/) | 175 pytest tests covering the analysis modules and the coverage-filter refit pipeline. No network required. |

---

## Reproducing the paper

```bash
git clone https://github.com/bijanf/climate-shift.git
cd climate-shift
pip install -e ".[geo,gee,paper]"

# 1. Run the analysis pipelines (per-region CSVs land in glacier_outputs/paper/)
python scripts/wp25_per_region_mass_loss.py
python scripts/wp7_committed_loss.py
python scripts/wp8_dual_metric_csd.py
python scripts/wp6_holocene_envelope.py

# 2. Build the five main-text figures
python scripts/make_fig1_global_hero.py
python scripts/make_fig_hero_resilience.py
python scripts/make_fig_resilience_phaseportrait.py
python scripts/make_fig_committed_cone.py
python scripts/make_fig_holocene_departure.py

# 2b. Promote the freshly-built PDFs into paper/figures/ (the tracked
#     submission directory that manuscript_v2.tex includes from).
bash scripts/freeze_paper_figures.sh

# 3. Compile the manuscript and SI
cd paper && pdflatex manuscript_v2.tex && bibtex manuscript_v2 \
         && pdflatex manuscript_v2.tex && pdflatex manuscript_v2.tex \
         && pdflatex supplementary.tex && bibtex supplementary \
         && pdflatex supplementary.tex && pdflatex supplementary.tex
```

### Figure → script mapping

| Figure | Caption topic | Builder |
|--------|---------------|---------|
| Fig. 1 | Glacier response time vs. satellite-record length (global hero) | [`make_fig1_global_hero.py`](scripts/make_fig1_global_hero.py) |
| Fig. 2 | Per-glacier area-AR1 indicator map, 1985–2024 | [`make_fig_hero_resilience.py`](scripts/make_fig_hero_resilience.py) |
| Fig. 3 | Regional rolling-AR1 indicator geography | [`make_fig_resilience_phaseportrait.py`](scripts/make_fig_resilience_phaseportrait.py) |
| Fig. 4 | Committed cryospheric loss — per-region fan charts | [`make_fig_committed_cone.py`](scripts/make_fig_committed_cone.py) |
| Fig. 5 | Holocene departure of mountain-glacier regions | [`make_fig_holocene_departure.py`](scripts/make_fig_holocene_departure.py) |

Supplementary panels (Pettitt sensitivity, ARFIMA / threshold-AR surrogates, per-region τ_R, Hugonnet 2021 wall-to-wall validation, permutation null, neighbour concordance, …) are produced by the `scripts/wp*.py` and `scripts/make_fig_*.py` files of matching name — see `\includegraphics` paths in `paper/manuscript_v2.tex` for the full mapping.

Raw inputs (Landsat tiles, GLIMS outlines, Hugonnet 2021 mass-balance, Dussaillant 2025 per-region series, ERA5-Land SEB) are **not** redistributed here; `glacier_toolkit/acquire/` downloads them from the original providers (USGS Earth Engine, NSIDC, etc.) into a local cache.

---

## Headline results

| Quantity | Value | Section |
|---|---|---|
| Mountain-glacier regions analysed | 12 (RGI) | §1 |
| Regions in Holocene-departure "Exit" status | 6 (Alaska, Arctic Canada N/S, Greenland Periphery, Svalbard, Tropical Andes) | §3.4 · Fig. 5 |
| Share of global non-icesheet glacier mass in those 6 regions | > 60 % | §3.4 |
| Per-region cumulative mass loss 1976–2024 (Alaska, max) | **−1,345 Gt** | Fig. 5 |
| Per-region cumulative mass loss 1976–2024 (Caucasus, min) | −0.7 Gt | Fig. 5 |

See `paper/manuscript_v2.pdf` for the full methodology, confidence intervals, and discussion.

---

## Installation

```bash
pip install -e ".[geo,gee,paper]"          # everything needed to rebuild the figures
pip install -e ".[geo,gee,paper,dev]"      # plus ruff, mypy, pytest, pre-commit
```

| Group | What it adds | Use when |
|-------|--------------|----------|
| `geo` | rasterio, rioxarray, geopandas, cartopy, netCDF4 | Always — raster/vector analysis |
| `gee` | earthengine-api | Downloading Landsat tiles for the toolkit |
| `paper` | seaborn, statsmodels | Building manuscript figures from `scripts/` |
| `dev` | ruff, mypy, pre-commit, pytest, pytest-cov, pytest-xdist | Contributing |
| `all` | Everything above | Full reproducibility + dev tooling |

**System requirements**: Python 3.10/3.11/3.12 · Linux, macOS, or Windows · ~10 GB disk for the satellite cache · Google Earth Engine account (free for research).

---

## Development

```bash
# Pre-commit hooks (ruff, ruff-format, mypy on glacier_toolkit/, file hygiene)
pre-commit install

# Tests
pytest tests/                                       # 175 tests, ~10 s
pytest tests/ --cov=glacier_toolkit                 # with coverage

# Lint and format
ruff check glacier_toolkit/ scripts/ tests/
ruff format --check glacier_toolkit/ scripts/ tests/

# Type check (informational)
mypy glacier_toolkit/
```

CI runs ruff + ruff-format + mypy + pytest across Python 3.10, 3.11, and 3.12 on every push and PR, then builds the sdist and wheel and validates them with `twine check`. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Data sources

| Dataset | Used in | License | Citation |
|---------|---------|---------|----------|
| Landsat 5/7/8/9 | `acquire/landsat.py`, `acquire/landsat_batch.py` | Public domain | [USGS Landsat](https://www.usgs.gov/landsat-missions) |
| GLIMS glacier outlines / RGI | `acquire/glims.py`, `acquire/glims_regions.py`, `acquire/rgi_stats.py` | Free, attribution | [NSIDC GLIMS](https://nsidc.org/data/glims) |
| Hugonnet 2021 mass-balance | `acquire/hugonnet.py`, `validate/hugonnet_validation.py` | Free, attribution | Hugonnet et al. 2021, *Nature* |
| Dussaillant 2025 per-region series | `scripts/fetch_dussaillant2025.py`, `scripts/wp25_per_region_mass_loss.py` | Free, attribution | Dussaillant et al. 2025 |
| ERA5-Land surface-energy-budget variables | `acquire/era5.py`, `scripts/extract_era5_albedo.py` | Copernicus, free | Muñoz-Sabater et al. 2021 |
| CRU TS v4.09 | `scripts/extract_annual_cru_per_glacier.py` | Free, attribution | Harris et al. 2020 |

---

## Citation

If you use this codebase, please cite both the manuscript and the software:

```bibtex
@article{fallah_holocene_2026,
  author  = {Fallah, Bijan},
  title   = {Holocene departure of mountain-glacier regions and the failure
             of satellite area-AR1 as a critical-slowing-down indicator},
  journal = {Nature Communications},
  year    = {2026},
  note    = {Manuscript in submission}
}

@software{climate_shift_toolkit_2026,
  author  = {Fallah, Bijan},
  title   = {climate-shift: Reproducibility codebase for the
             Holocene-departure glacier-mass-loss analysis},
  year    = {2026},
  url     = {https://github.com/bijanf/climate-shift},
  version = {0.1.0}
}
```

And the underlying datasets per their individual citations above.

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**Bijan Fallah** — bijan.fallah01@gmail.com
