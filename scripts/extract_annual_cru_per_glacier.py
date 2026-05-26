"""Annual CRU climate (tmx + pre) at every glacier, 1985–2024.

Loops over every glacier in ``global_results_combined.csv``, snaps it to the
nearest CRU TS 0.5° cell, and extracts the annual mean maximum temperature
(tmx) and annual total precipitation (pre).  Because CRU has only 360 × 720
land cells, ~76 k glaciers collapse to a few thousand unique cells; we
extract once per cell and distribute, which keeps the whole job under a
minute on a laptop.

Output
------
``glacier_outputs/paper/global_annual_climate.parquet`` — long form with
columns ``glac_id, year, t_mean_C, p_mm, cell_lat, cell_lon``.

Run
---
    python3 scripts/extract_annual_cru_per_glacier.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path("/home/bijanf/Documents/climate_shift")
CRU_TMX = ROOT / "data" / "cru_ts4.09.1901.2024.tmx.dat.nc"
CRU_PRE = ROOT / "data" / "cru_ts4.09.1901.2024.pre.dat.nc"
GLACIERS = ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv"
OUT = ROOT / "glacier_outputs" / "paper" / "global_annual_climate.parquet"

YEAR_START, YEAR_END = 1985, 2024


def main():
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] reading glaciers …")
    glaciers = pd.read_csv(
        GLACIERS, usecols=["glac_id", "lat", "lon", "glacier_region"]
    ).dropna(subset=["lat", "lon", "glac_id"])
    print(f"  {len(glaciers):,} glaciers with coordinates")

    print(f"[{time.strftime('%H:%M:%S')}] opening CRU netcdfs …")
    ds_tmx = xr.open_dataset(CRU_TMX)
    ds_pre = xr.open_dataset(CRU_PRE)

    # Restrict to 1985-2024 monthly slabs once
    tmx = ds_tmx["tmx"].sel(time=slice(f"{YEAR_START}-01-01", f"{YEAR_END}-12-31"))
    pre = ds_pre["pre"].sel(time=slice(f"{YEAR_START}-01-01", f"{YEAR_END}-12-31"))
    print(f"  tmx shape {tmx.shape}; pre shape {pre.shape}")

    # Pre-compute annual aggregates on the *full grid* (much cheaper than
    # per-cell aggregation): annual mean tmx, annual total pre.
    print(f"[{time.strftime('%H:%M:%S')}] computing annual grids …")
    tmx_yr = tmx.groupby("time.year").mean("time")        # (year, lat, lon)
    pre_yr = pre.groupby("time.year").sum("time")         # (year, lat, lon)
    print(f"  tmx_yr {tmx_yr.shape}; pre_yr {pre_yr.shape}")

    # Snap each glacier to the nearest CRU cell index (vectorised).
    grid_lat = tmx_yr["lat"].values
    grid_lon = tmx_yr["lon"].values
    g_lats = glaciers["lat"].to_numpy()
    g_lons = glaciers["lon"].to_numpy()

    # The grid is monotonic, so we use searchsorted then pick nearest of the
    # bracketing pair — O(N log G) instead of O(N G).
    def nearest_idx(values, grid):
        idx = np.clip(np.searchsorted(grid, values), 1, len(grid) - 1)
        left = grid[idx - 1]
        right = grid[idx]
        choose_left = (values - left) <= (right - values)
        return np.where(choose_left, idx - 1, idx)

    lat_idx = nearest_idx(g_lats, grid_lat)
    lon_idx = nearest_idx(g_lons, grid_lon)

    glaciers["cell_lat"] = grid_lat[lat_idx]
    glaciers["cell_lon"] = grid_lon[lon_idx]
    glaciers["cell_key"] = lat_idx.astype(np.int64) * len(grid_lon) + lon_idx

    unique_keys, inverse = np.unique(glaciers["cell_key"].to_numpy(), return_inverse=True)
    print(f"  {len(unique_keys):,} unique CRU cells touched by {len(glaciers):,} glaciers")

    # Pull tmx/pre for unique (lat_idx, lon_idx) pairs — vectorised fancy
    # indexing on the year × lat × lon DataArray.
    u_lat_idx = unique_keys // len(grid_lon)
    u_lon_idx = unique_keys %  len(grid_lon)

    print(f"[{time.strftime('%H:%M:%S')}] gathering per-cell time series …")
    tmx_vals = tmx_yr.values[:, u_lat_idx, u_lon_idx].T   # (n_cells, n_years)
    pre_vals = pre_yr.values[:, u_lat_idx, u_lon_idx].T   # (n_cells, n_years)
    years = tmx_yr["year"].values
    print(f"  cell × year matrix: {tmx_vals.shape}")

    # Expand back to per-glacier records.
    n_glaciers = len(glaciers)
    n_years = len(years)
    glac_ids = glaciers["glac_id"].to_numpy()
    cell_lats_per_g = glaciers["cell_lat"].to_numpy()
    cell_lons_per_g = glaciers["cell_lon"].to_numpy()
    region_per_g = glaciers["glacier_region"].to_numpy()

    print(f"[{time.strftime('%H:%M:%S')}] expanding to long form …")
    # Per-glacier values via inverse index
    g_tmx = tmx_vals[inverse, :]              # (n_glaciers, n_years)
    g_pre = pre_vals[inverse, :]

    flat_glac = np.repeat(glac_ids, n_years)
    flat_region = np.repeat(region_per_g, n_years)
    flat_cell_lat = np.repeat(cell_lats_per_g, n_years)
    flat_cell_lon = np.repeat(cell_lons_per_g, n_years)
    flat_year = np.tile(years, n_glaciers)
    flat_tmx = g_tmx.ravel()
    flat_pre = g_pre.ravel()

    out = pd.DataFrame(
        {
            "glac_id": flat_glac,
            "glacier_region": flat_region,
            "year": flat_year.astype(np.int16),
            "t_mean_C": flat_tmx.astype(np.float32),
            "p_mm": flat_pre.astype(np.float32),
            "cell_lat": flat_cell_lat.astype(np.float32),
            "cell_lon": flat_cell_lon.astype(np.float32),
        }
    )
    # Drop rows where the CRU cell has NaN (ice-only / open-ocean cells)
    n_before = len(out)
    out = out.dropna(subset=["t_mean_C"])
    n_drop = n_before - len(out)
    if n_drop:
        print(f"  dropped {n_drop:,} rows with NaN tmx (ocean / ice-only cells)")

    print(f"[{time.strftime('%H:%M:%S')}] writing {OUT} …")
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"  {len(out):,} records  ({OUT.stat().st_size / 1e6:.1f} MB)")
    print(f"  elapsed: {time.time() - t0:.1f} s")

    # Quick sanity numbers
    n_g_with_data = out["glac_id"].nunique()
    print(f"\nGlaciers with at least one valid climate year: {n_g_with_data:,}")
    print(f"Glaciers requested:                              {n_glaciers:,}")
    print(f"Year range in output:  {out['year'].min()}–{out['year'].max()}")
    print(f"t_mean_C summary:  min={out['t_mean_C'].min():.1f}, "
          f"median={out['t_mean_C'].median():.1f}, max={out['t_mean_C'].max():.1f}")
    print(f"p_mm summary:      min={out['p_mm'].min():.0f}, "
          f"median={out['p_mm'].median():.0f}, max={out['p_mm'].max():.0f}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
