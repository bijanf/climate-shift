"""
Fixed-interval temporal decomposition of per-glacier climate coupling.

The headline cross-glacier regression in ``correlation.py`` uses a single
linear slope per glacier over the full 1985-2024 window. That estimator
is efficient but discards temporal structure: if the warming-retreat
coupling strengthens after 2000 (the "recoupling" claim of Dussaillant
et al. 2025 NCC), a full-window slope will average the early and late
signals together.

This module re-slices each glacier's annual time series into fixed-width
intervals (default 5 years: 1985-89, 1990-94, ..., 2020-24) and
computes per-interval mean area and mean temperature. The resulting
(glacier, interval) panel supports:

  1. A per-interval cross-glacier regression (pool all glaciers in
     interval k, regress area against temp) to test whether coupling
     strengthens over time.
  2. A stacked within-glacier regression (subtract each glacier's mean
     area and mean temp) to estimate the pooled coupling coefficient
     after removing between-glacier size/climate-regime differences.
  3. A first-difference regression (regress Δarea on Δtemp between
     consecutive intervals) as a non-parametric stationarity check.

Annual area data is assumed to come from the raw GLIMS + NDSI pipeline
(``global_areas_region_*.csv``). Annual temperature is extracted from
CRU TS via ``climate_link.extract_local_temperature``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import stats


def make_intervals(
    year_start: int = 1985,
    year_end: int = 2024,
    interval_years: int = 5,
) -> list[tuple[int, int]]:
    """Return non-overlapping fixed-width intervals covering [start, end].

    Examples
    --------
    >>> make_intervals(1985, 2024, 5)
    [(1985, 1989), (1990, 1994), (1995, 1999), (2000, 2004),
     (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2024)]
    """
    if interval_years <= 0:
        raise ValueError("interval_years must be positive")
    intervals: list[tuple[int, int]] = []
    y = year_start
    while y <= year_end:
        end = min(y + interval_years - 1, year_end)
        intervals.append((y, end))
        y += interval_years
    return intervals


def compute_interval_means(
    annual_df: pd.DataFrame,
    value_col: str,
    year_col: str = "year",
    intervals: Iterable[tuple[int, int]] | None = None,
    min_years_per_interval: int = 3,
) -> pd.DataFrame:
    """Collapse an annual time series into one row per interval.

    Each interval's value is the arithmetic mean of the annual values
    that fall within it. Intervals with fewer than
    ``min_years_per_interval`` valid annual points are dropped.

    Returns a DataFrame with columns::

        interval_start, interval_end, n_years, mean_<value_col>,
        slope_<value_col>_per_year, slope_p_value
    """
    if intervals is None:
        intervals = make_intervals()

    df = annual_df[[year_col, value_col]].dropna()
    out = []
    for ys, ye in intervals:
        sub = df[(df[year_col] >= ys) & (df[year_col] <= ye)]
        if len(sub) < min_years_per_interval:
            continue
        years = sub[year_col].values.astype(float)
        vals = sub[value_col].values.astype(float)
        if len(np.unique(years)) < 2:
            slope = np.nan
            p_val = np.nan
        else:
            fit = stats.linregress(years, vals)
            slope = float(fit.slope)
            p_val = float(fit.pvalue)
        out.append(
            {
                "interval_start": ys,
                "interval_end": ye,
                "n_years": len(sub),
                f"mean_{value_col}": float(vals.mean()),
                f"slope_{value_col}_per_year": slope,
                "slope_p_value": p_val,
            }
        )
    return pd.DataFrame(out)


def couple_glacier_by_interval(
    area_annual: pd.DataFrame,
    temp_annual: pd.DataFrame,
    intervals: Iterable[tuple[int, int]] | None = None,
    area_col: str = "area_km2",
    temp_col: str = "temp_c",
    year_col: str = "year",
    min_years_per_interval: int = 3,
) -> pd.DataFrame:
    """Align area and temperature intervals for a single glacier.

    Returns a DataFrame with one row per interval containing the mean
    area, mean temperature, and per-interval slopes. The output is the
    input to the pooled/stacked regressions below.
    """
    area_int = compute_interval_means(
        area_annual,
        value_col=area_col,
        year_col=year_col,
        intervals=intervals,
        min_years_per_interval=min_years_per_interval,
    )
    temp_int = compute_interval_means(
        temp_annual,
        value_col=temp_col,
        year_col=year_col,
        intervals=intervals,
        min_years_per_interval=min_years_per_interval,
    )
    if area_int.empty or temp_int.empty:
        return pd.DataFrame()

    merged = pd.merge(
        area_int.rename(columns={"n_years": "n_years_area"}),
        temp_int.rename(columns={"n_years": "n_years_temp", "slope_p_value": "slope_p_value_temp"}),
        on=["interval_start", "interval_end"],
        how="inner",
    )
    return merged


def per_interval_cross_glacier_regression(
    panel_df: pd.DataFrame,
    area_col: str = "mean_area_km2",
    temp_col: str = "mean_temp_c",
    interval_col: str = "interval_start",
    min_n_per_interval: int = 20,
) -> pd.DataFrame:
    """For each interval, regress area against temperature across glaciers.

    Returns one row per interval with the Spearman / Pearson / OLS
    statistics for that interval's cross-glacier scatter. A strengthening
    coupling appears as an increasingly negative slope or Spearman ρ.
    """
    rows = []
    for interval_start, sub in panel_df.groupby(interval_col):
        sub = sub.dropna(subset=[area_col, temp_col])
        n = len(sub)
        if n < min_n_per_interval:
            continue
        x = sub[temp_col].values.astype(float)
        y = sub[area_col].values.astype(float)
        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)
        fit = stats.linregress(x, y)
        rows.append(
            {
                "interval_start": int(interval_start),
                "n_glaciers": n,
                "spearman_r": float(sr),
                "spearman_p": float(sp),
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "slope": float(fit.slope),
                "intercept": float(fit.intercept),
                "r_squared": float(fit.rvalue**2),
            }
        )
    return pd.DataFrame(rows)


def stacked_within_glacier_regression(
    panel_df: pd.DataFrame,
    glacier_col: str = "glac_id",
    area_col: str = "mean_area_km2",
    temp_col: str = "mean_temp_c",
) -> dict:
    """Within-glacier regression: subtract each glacier's mean, then pool.

    This is the textbook fixed-effects estimator for panel data. It
    removes between-glacier differences in size and climate regime and
    estimates the average *within-glacier* response of area to
    temperature. Because every glacier is its own control, the estimate
    is unbiased by cross-sectional confounders (latitude, altitude,
    terminus type, etc.).
    """
    df = panel_df.dropna(subset=[area_col, temp_col, glacier_col]).copy()
    if len(df) < 10 or df[glacier_col].nunique() < 3:
        return {
            "n_obs": len(df),
            "n_glaciers": int(df[glacier_col].nunique()) if len(df) else 0,
            "spearman_r": float("nan"),
            "spearman_p": float("nan"),
            "slope": float("nan"),
            "r_squared": float("nan"),
        }

    # Subtract per-glacier mean (within-glacier demeaning)
    df["_area_anom"] = df[area_col] - df.groupby(glacier_col)[area_col].transform("mean")
    df["_temp_anom"] = df[temp_col] - df.groupby(glacier_col)[temp_col].transform("mean")

    x = df["_temp_anom"].values.astype(float)
    y = df["_area_anom"].values.astype(float)
    fit = stats.linregress(x, y)
    sr, sp = stats.spearmanr(x, y)
    pr, pp = stats.pearsonr(x, y)

    return {
        "n_obs": len(df),
        "n_glaciers": int(df[glacier_col].nunique()),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "slope_km2_per_c": float(fit.slope),
        "intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue**2),
        "p_value": float(fit.pvalue),
    }


def first_difference_regression(
    panel_df: pd.DataFrame,
    glacier_col: str = "glac_id",
    interval_col: str = "interval_start",
    area_col: str = "mean_area_km2",
    temp_col: str = "mean_temp_c",
) -> dict:
    """Regress Δarea on Δtemp between consecutive intervals, pooled.

    Each glacier contributes (n_intervals - 1) first-differences.
    A non-parametric stationarity check: if consecutive 5-year warming
    causes consecutive 5-year retreat with constant strength, the slope
    here matches the within-glacier slope above.
    """
    df = panel_df.sort_values([glacier_col, interval_col]).copy()
    df["_darea"] = df.groupby(glacier_col)[area_col].diff()
    df["_dtemp"] = df.groupby(glacier_col)[temp_col].diff()
    df = df.dropna(subset=["_darea", "_dtemp"])

    if len(df) < 10:
        return {
            "n_pairs": len(df),
            "slope_km2_per_c": float("nan"),
            "r_squared": float("nan"),
            "p_value": float("nan"),
        }

    x = df["_dtemp"].values.astype(float)
    y = df["_darea"].values.astype(float)
    fit = stats.linregress(x, y)
    sr, sp = stats.spearmanr(x, y)

    return {
        "n_pairs": len(df),
        "n_glaciers": int(df[glacier_col].nunique()),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
        "slope_km2_per_c": float(fit.slope),
        "r_squared": float(fit.rvalue**2),
        "p_value": float(fit.pvalue),
    }
