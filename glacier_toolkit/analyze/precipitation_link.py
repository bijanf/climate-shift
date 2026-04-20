"""
CRU TS precipitation extraction at glacier locations.

Parallel to `climate_link.py` (temperature) but for precipitation. Two
use cases for the Nature Communications paper:

1. Test if the positive retreat-temperature correlation in tropical /
   Southern-Hemisphere regions is explained by precipitation (wet
   glaciers still grow despite warming).
2. Multi-variate: retreat ~ warming + precipitation change + size + ...
   to separate the two climate forcings.

CRU TS variables:
  - tmx: monthly maximum temperature (handled by climate_link.py)
  - pre: monthly total precipitation (mm/month)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

from ..config import BOOTSTRAP_N, BOOTSTRAP_SEED, CI_LEVEL, PROJECT_ROOT

CRU_TS_PRE = PROJECT_ROOT / "data" / "cru_ts4.09.1901.2024.pre.dat.nc"


def _load_cru_precip(path=None):
    if path is None:
        path = CRU_TS_PRE
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"CRU TS precipitation file not found: {path}\n"
            "Download from https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.09/"
        )
    return xr.open_dataset(path)


def extract_local_precipitation(
    lat,
    lon,
    season=None,
    year_start=1985,
    year_end=2024,
    bbox_pad_deg=0.5,
    cru_path=None,
    variable="pre",
):
    """Extract a local annual total precipitation time series from CRU TS.

    Parameters
    ----------
    lat, lon : float
    season : list of int, optional
        Months to sum. If None, uses all months (annual total).
    year_start, year_end : int
    bbox_pad_deg : float
        Half-width of the spatial averaging box. Default 0.5° (2x2 cells).
    cru_path : Path, optional
    variable : str
        CRU variable. Default "pre" (monthly total precipitation).

    Returns
    -------
    pandas.DataFrame
        Columns: year, precip_mm (season total), n_months.
    """
    ds = _load_cru_precip(cru_path)

    box = ds[variable].sel(
        lat=slice(lat - bbox_pad_deg, lat + bbox_pad_deg),
        lon=slice(lon - bbox_pad_deg, lon + bbox_pad_deg),
    )

    # Spatial mean (cosine-weighted)
    weights = np.cos(np.deg2rad(box.lat))
    box_mean = box.weighted(weights).mean(dim=["lat", "lon"])

    # Time range
    box_mean = box_mean.sel(time=slice(f"{year_start}-01-01", f"{year_end}-12-31"))

    # Season filter
    if season is not None:
        box_mean = box_mean.sel(time=box_mean.time.dt.month.isin(season))

    df = box_mean.to_dataframe().reset_index()
    df["year"] = df["time"].dt.year
    df = df.dropna(subset=[variable])

    # Sum months per year (precipitation is a total, not a mean)
    annual = (
        df.groupby("year")
        .agg(precip_mm=(variable, "sum"), n_months=(variable, "count"))
        .reset_index()
    )

    ds.close()
    return annual


def compute_local_precipitation_trend(
    precip_df,
    year_start=None,
    year_end=None,
    n_boot=BOOTSTRAP_N,
    ci=CI_LEVEL,
    seed=BOOTSTRAP_SEED,
):
    """Linear trend in precipitation (mm per decade) with bootstrap CI.

    Parameters
    ----------
    precip_df : pandas.DataFrame
        From extract_local_precipitation().
    year_start, year_end : int, optional
    n_boot, ci, seed : numeric

    Returns
    -------
    dict
        slope_mm_per_year, slope_mm_per_decade, p_value, r_squared,
        ci_lower, ci_upper, n_years.
    """
    df = precip_df
    if year_start is not None:
        df = df[df["year"] >= year_start]
    if year_end is not None:
        df = df[df["year"] <= year_end]

    if len(df) < 3:
        return {
            "slope_mm_per_year": np.nan,
            "slope_mm_per_decade": np.nan,
            "p_value": np.nan,
            "r_squared": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "n_years": len(df),
        }

    years = df["year"].values.astype(float)
    precip = df["precip_mm"].values

    fit = stats.linregress(years, precip)

    # Bootstrap CI on the slope
    rng = np.random.default_rng(seed)
    n = len(years)
    slopes = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        slopes[i] = stats.linregress(years[idx], precip[idx]).slope
    ci_lo = float(np.percentile(slopes, (1 - ci) / 2 * 100))
    ci_hi = float(np.percentile(slopes, (1 + ci) / 2 * 100))

    return {
        "slope_mm_per_year": float(fit.slope),
        "slope_mm_per_decade": float(fit.slope * 10),
        "p_value": float(fit.pvalue),
        "r_squared": float(fit.rvalue**2),
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "n_years": int(n),
    }


def get_glacier_precipitation(glacier_config, year_start=1985, year_end=2024, **kwargs):
    """Convenience: local precipitation time series for a registry glacier."""
    return extract_local_precipitation(
        lat=glacier_config["lat"],
        lon=glacier_config["lon"],
        season=glacier_config.get("season"),
        year_start=year_start,
        year_end=year_end,
        **kwargs,
    )


def get_glacier_precipitation_trend(glacier_config, year_start=1985, year_end=2024):
    """Convenience: local precipitation trend for a registry glacier."""
    ts = get_glacier_precipitation(glacier_config, year_start, year_end)
    trend = compute_local_precipitation_trend(ts)
    trend["glacier_name"] = glacier_config["name"]
    trend["glacier_region"] = glacier_config["region"]
    return trend
