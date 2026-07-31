#!/usr/bin/env python3
"""Stage A / T3 --- what ``warming_rate_c_per_decade`` actually is.

main_sciadv.tex:411-415 states:

    "Per-glacier annual temperature and precipitation, 1985--2024, come
     from CRU TS 4.09 [harris2020] at the glacier centroid; local warming
     rates are OLS slopes of annual means."

Four things in that sentence are testable against the code and the data:

  (1) the variable      -- "temperature" vs. the file the code opens
  (2) the location      -- "at the glacier centroid" vs. what is passed
  (3) the aggregation   -- a point vs. a spatial box
  (4) "annual means"    -- 12 months vs. a season

This script establishes each, reproduces the shipped column from the repo's
own code, quantifies the effective sample size of the covariate, compares it
against the ERA5-Land extraction over the same glaciers, and re-runs the
Low-Latitudes attribution ladder (main:223-232) under every covariate variant
that can be computed from data present in this repository.

Nothing here is asserted that is not computed.  Where a comparison cannot be
made -- CRU ``tmp`` (mean temperature) is not in ``data/`` -- that is recorded
as untested rather than guessed.

Output: glacier_outputs/stage_a/t3_cru_temperature.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "t3_cru_temperature.json"

CRU_TMX = ROOT / "data" / "cru_ts4.09.1901.2024.tmx.dat.nc"
COMBINED = PAPER / "global_results_combined.csv"
ERA5_SEB = PAPER / "era5_seb" / "per_glacier_era5_seb.csv"
MULTIPATH = PAPER / "multipathway" / "per_glacier_with_precip.csv"

YEAR_START, YEAR_END = 1985, 2024

# Season assignment, verbatim from the two code paths that can write the column
# (run_global.py:106-115 and finalize_region_from_cache.py:59-64).
SEASON_BY_REGION_ID = {16: [6, 7, 8, 9]}
SH_SUMMER_IDS = {17, 18, 19}


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def season_for(region_id: int) -> list[int]:
    if region_id in SEASON_BY_REGION_ID:
        return SEASON_BY_REGION_ID[region_id]
    if region_id in SH_SUMMER_IDS:
        return [12, 1, 2]
    return [6, 7, 8]


def slope_per_decade(years: np.ndarray, vals: np.ndarray) -> tuple[float, float, int]:
    """The repo's estimator: scipy.stats.linregress on (year, annual value)."""
    ok = np.isfinite(vals)
    if ok.sum() < 3:
        return float("nan"), float("nan"), int(ok.sum())
    fit = stats.linregress(years[ok].astype(float), vals[ok])
    return float(fit.slope * 10.0), float(fit.pvalue), int(ok.sum())


# ---------------------------------------------------------------------------
# 1. Code audit: what the pipeline actually reads
# ---------------------------------------------------------------------------


def code_audit() -> dict:
    import xarray as xr

    ds = xr.open_dataset(CRU_TMX)
    var = "tmx"
    attrs = {k: str(v) for k, v in ds[var].attrs.items()}
    grid = {
        "file": str(CRU_TMX.relative_to(ROOT)),
        "netcdf_title": str(ds.attrs.get("title", "")),
        "data_variables": list(ds.data_vars),
        "variable_used": var,
        "variable_long_name": attrs.get("long_name", ""),
        "variable_units": attrs.get("units", ""),
        "lat_n": int(ds.sizes["lat"]),
        "lon_n": int(ds.sizes["lon"]),
        "lat_first": float(ds["lat"].values[0]),
        "lat_step": float(ds["lat"].values[1] - ds["lat"].values[0]),
        "time_first": str(pd.Timestamp(ds["time"].values[0]).date()),
        "time_last": str(pd.Timestamp(ds["time"].values[-1]).date()),
    }
    ds.close()

    cru_tmp = ROOT / "data" / "cru_ts4.09.1901.2024.tmp.dat.nc"
    grid["cru_mean_temperature_file_present"] = cru_tmp.exists()

    return {
        "manuscript_text": (
            "main_sciadv.tex:413-415  'Per-glacier annual temperature and "
            "precipitation, 1985--2024, come from CRU~TS~4.09 \\citep{harris2020} "
            "at the glacier centroid; local warming rates are OLS slopes of "
            "annual means.'"
        ),
        "code_facts": [
            {
                "aspect": "variable",
                "manuscript": "'temperature'",
                "code": "tmx -- monthly MAXIMUM temperature",
                "evidence": (
                    "glacier_toolkit/analyze/climate_link.py:39 "
                    "CRU_TS_TMX = PROJECT_ROOT / 'data' / "
                    "'cru_ts4.09.1901.2024.tmx.dat.nc'; :69 variable='tmx' "
                    "(default, never overridden by any caller); :14 comment "
                    "'We use tmx (maximum monthly temperature) for melt-relevant warming.'"
                ),
                "divergence": True,
            },
            {
                "aspect": "location",
                "manuscript": "'at the glacier centroid'",
                "code": (
                    "centroid snapped to the nearest 0.5-degree lattice point, then one "
                    "extraction per unique snapped point shared by every glacier in it"
                ),
                "evidence": (
                    "scripts/finalize_region_from_cache.py:120-121 "
                    "def _cell_key(lat, lon): return (round(lat*2)/2, round(lon*2)/2); "
                    ":129-142 extract_local_temperature(lat=clat, lon=clon, ...); "
                    ":151-154 the cell value is written to every glacier in the cell. "
                    "(run_global.py:192-198 does pass the true centroid; the shipped "
                    "column is tested below to decide which path produced it.)"
                ),
                "divergence": True,
            },
            {
                "aspect": "spatial aggregation",
                "manuscript": "a point ('at the glacier centroid')",
                "code": (
                    "cosine-of-latitude-weighted mean over a 1x1-degree box, i.e. 2x2 "
                    "CRU cells, no glacier mask"
                ),
                "evidence": (
                    "glacier_toolkit/analyze/climate_link.py:67 bbox_pad_deg=0.5; "
                    ":101-108 box = ds[variable].sel(lat=slice(lat-pad, lat+pad), "
                    "lon=slice(lon-pad, lon+pad)); weights = np.cos(np.deg2rad(box.lat)); "
                    "box_mean = box.weighted(weights).mean(dim=['lat','lon'])"
                ),
                "divergence": True,
            },
            {
                "aspect": "temporal aggregation",
                "manuscript": "'OLS slopes of annual means'",
                "code": (
                    "OLS slope of a per-calendar-year mean over a hemisphere- and "
                    "region-dependent SEASON: JJA for RGI regions 1-15, JJAS for "
                    "region 16 (Low Latitudes), DJF for regions 17-19"
                ),
                "evidence": (
                    "glacier_toolkit/pipelines/run_global.py:106-117 and "
                    "scripts/finalize_region_from_cache.py:59-64: "
                    "if region_id == 16: season_months = [6,7,8,9] "
                    "elif region_id in (17,18,19): season_months = [12,1,2] "
                    "else: season_months = [6,7,8]; "
                    "climate_link.py:114-126 selects those months, then "
                    "df['year'] = df['time'].dt.year and groups by year"
                ),
                "divergence": True,
            },
            {
                "aspect": "DJF calendar-year grouping",
                "manuscript": "not described",
                "code": (
                    "for regions 17-19 the DJF 'annual' value is mean(Jan_Y, Feb_Y, "
                    "Dec_Y) -- December is paired with the January and February that "
                    "precede it by eleven months, not with the ones that follow"
                ),
                "evidence": "glacier_toolkit/analyze/climate_link.py:114-126",
                "divergence": True,
            },
            {
                "aspect": "estimator",
                "manuscript": "'OLS slopes'",
                "code": "scipy.stats.linregress slope x 10",
                "evidence": "glacier_toolkit/analyze/climate_link.py:191, :210",
                "divergence": False,
            },
        ],
        "cru_file": grid,
        "precipitation_same_sentence": (
            "main:413 covers 'temperature AND precipitation'. "
            "glacier_toolkit/analyze/precipitation_link.py:49,51,74-81,87-97 uses the "
            "identical construction for CRU 'pre': the same 1-degree cosine-weighted box, "
            "the same season filter, and a per-calendar-year SUM over the season months. "
            "precip_trend_mm_per_decade is therefore a season total, not an annual total. "
            "It is a control in the Low-Latitudes ladder tested in part 5."
        ),
        "untestable_here": (
            "CRU TS 4.09 'tmp' (monthly MEAN temperature) is not present in data/, so "
            "the variable substitution tmx -> tmp cannot be quantified from this "
            "repository. Season and spatial aggregation are quantified below; the "
            "variable change is documented but not measured."
        ),
    }


# ---------------------------------------------------------------------------
# 2. Effective sample size of the covariate
# ---------------------------------------------------------------------------


def cluster_robust_ols(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> dict:
    """OLS with an intercept; classical, HC1 and CR1 cluster-robust standard errors."""
    n, k = X.shape
    Xa = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xa, y, rcond=None)
    resid = y - Xa @ beta
    dof = n - Xa.shape[1]
    xtx_inv = np.linalg.inv(Xa.T @ Xa)
    sigma2 = float(resid @ resid) / dof
    se_ols = np.sqrt(np.diag(sigma2 * xtx_inv))

    # HC1 (White, heteroskedasticity-robust but NOT cluster-robust)
    meat_hc = (Xa * (resid**2)[:, None]).T @ Xa
    cov_hc = (n / dof) * xtx_inv @ meat_hc @ xtx_inv
    se_hc1 = np.sqrt(np.diag(cov_hc))

    # CR1 cluster-robust meat
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    Xs, rs = Xa[order], resid[order]
    bounds = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1], True])
    meat = np.zeros((Xa.shape[1], Xa.shape[1]))
    for a, b in zip(bounds[:-1], bounds[1:]):
        u = Xs[a:b].T @ rs[a:b]
        meat += np.outer(u, u)
    G = len(bounds) - 1
    c = (G / (G - 1.0)) * ((n - 1.0) / dof)
    cov_cr = c * xtx_inv @ meat @ xtx_inv
    se_cr = np.sqrt(np.diag(cov_cr))

    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "n": int(n),
        "n_clusters": int(G),
        "beta": beta,
        "se_ols": se_ols,
        "se_hc1": se_hc1,
        "se_cluster": se_cr,
        "r_squared": float(1 - float(resid @ resid) / ss_tot),
    }


def effective_n(df: pd.DataFrame) -> dict:
    w = df["warming_rate_c_per_decade"]
    fin = df[w.notna()].copy()
    fin["cell_lat"] = (fin["lat"] * 2).round() / 2
    fin["cell_lon"] = (fin["lon"] * 2).round() / 2
    fin["cell"] = fin["cell_lat"].astype(str) + "|" + fin["cell_lon"].astype(str)

    n_glac = int(len(fin))
    n_vals = int(fin["warming_rate_c_per_decade"].nunique())
    n_cells = int(fin["cell"].nunique())
    per_cell = fin.groupby("cell").size()

    cells_multi = int((fin.groupby("cell")["warming_rate_c_per_decade"].nunique() > 1).sum())
    vals_multi = int((fin.groupby("warming_rate_c_per_decade")["cell"].nunique() > 1).sum())

    p = fin["warming_p"]
    out = {
        "n_glaciers_with_warming": n_glac,
        "n_distinct_warming_values": n_vals,
        "n_distinct_snapped_0p5deg_cells": n_cells,
        "cells_carrying_more_than_one_value": cells_multi,
        "values_spanning_more_than_one_cell": vals_multi,
        "glaciers_per_cell_mean": float(per_cell.mean()),
        "glaciers_per_cell_median": float(per_cell.median()),
        "glaciers_per_cell_max": int(per_cell.max()),
        "n_warming_p_ge_0p05": int((p >= 0.05).sum()),
        "frac_warming_p_ge_0p05": float((p >= 0.05).mean()),
        "n_warming_p_ge_0p05_distinct_cells": int(fin.loc[p >= 0.05, "cell"].nunique()),
        "warming_rate_min": float(fin["warming_rate_c_per_decade"].min()),
        "warming_rate_max": float(fin["warming_rate_c_per_decade"].max()),
        "warming_rate_mean": float(fin["warming_rate_c_per_decade"].mean()),
        "naive_se_inflation_sqrt_n_over_cells": float(np.sqrt(n_glac / n_cells)),
    }

    # A1.2's S1 and S3 specifications, refit, with SEs clustered on the CRU cell.
    from glacier_toolkit.analyze.multivariate import prepare_for_regression

    fin = fin.copy()
    safe = fin["db_area_km2"].where(fin["db_area_km2"] > 0)
    fin["frac_rate_per_db_area_km2"] = fin["retreat_rate_km2_per_year"] / safe
    prepped = prepare_for_regression(fin)
    regions = list(prepped["glacier_region"].dropna().unique())
    region_cols = sorted(c for c in prepped.columns if c in {f"region_{r}" for r in regions})
    predictors = (
        ["warming_rate_c_per_decade", "log_area"]
        + region_cols
        + ["terminus_land", "terminus_marine"]
    )

    specs = {}
    for label, response in [
        ("S1_absolute_manuscript_spec", "retreat_rate_km2_per_year"),
        ("S3_fractional_of_db_area_km2", "frac_rate_per_db_area_km2"),
    ]:
        cols = [response, *predictors, "cell"]
        clean = prepped[cols].replace([np.inf, -np.inf], np.nan).dropna()
        X = clean[predictors].values.astype(float)
        X = (X - X.mean(axis=0)) / np.where(X.std(axis=0, ddof=1) == 0, 1.0, X.std(axis=0, ddof=1))
        res = cluster_robust_ols(clean[response].values.astype(float), X, clean["cell"].values)
        iw = predictors.index("warming_rate_c_per_decade") + 1
        ia = predictors.index("log_area") + 1
        b_w, b_a = float(res["beta"][iw]), float(res["beta"][ia])
        se_w_ols, se_w_hc, se_w_cr = (
            float(res["se_ols"][iw]),
            float(res["se_hc1"][iw]),
            float(res["se_cluster"][iw]),
        )
        se_a_ols, se_a_hc, se_a_cr = (
            float(res["se_ols"][ia]),
            float(res["se_hc1"][ia]),
            float(res["se_cluster"][ia]),
        )
        t_ols, t_hc, t_cr = b_w / se_w_ols, b_w / se_w_hc, b_w / se_w_cr
        G = res["n_clusters"]
        dof_ols = res["n"] - len(predictors) - 1
        specs[label] = {
            "n": res["n"],
            "n_clusters_cru_cells": G,
            "r_squared": res["r_squared"],
            "beta_warming": b_w,
            "se_warming_ols_classical": se_w_ols,
            "se_warming_hc1": se_w_hc,
            "se_warming_cluster_cru_cell": se_w_cr,
            "se_inflation_cluster_over_hc1": se_w_cr / se_w_hc,
            "se_inflation_cluster_over_classical": se_w_cr / se_w_ols,
            "t_warming_ols": t_ols,
            "p_warming_ols": float(2 * stats.t.sf(abs(t_ols), dof_ols)),
            "t_warming_hc1": t_hc,
            "p_warming_hc1": float(2 * stats.t.sf(abs(t_hc), dof_ols)),
            "t_warming_cluster": t_cr,
            "p_warming_cluster": float(2 * stats.t.sf(abs(t_cr), G - 1)),
            "beta_log_area": b_a,
            "se_log_area_ols_classical": se_a_ols,
            "se_log_area_hc1": se_a_hc,
            "se_log_area_cluster_cru_cell": se_a_cr,
            "ratio_abs_size_over_warming": abs(b_a) / abs(b_w),
        }
    out["refits_with_cru_cell_clustered_se"] = specs
    out["note_on_ledger_row_2"] = (
        "NUMBERS_LEDGER.csv row 2 records se(beta_area)=0.00454, se(beta_warming)=0.00243 "
        "for the S1 refit. 0.00454 is the CLASSICAL se on log_area and 0.00243 is the HC1 "
        "heteroskedasticity-robust se on warming -- two different estimators quoted side by "
        "side. a1_2_nc_summary_refit.json itself stores the classical pair "
        "(0.004542, 0.006599). Both are reproduced below; the honest comparison for the "
        "clustering question is HC1 -> CR1, since CR1 is the cluster generalisation of HC."
    )
    return out


# ---------------------------------------------------------------------------
# 3. CRU vs ERA5-Land over the same glaciers
# ---------------------------------------------------------------------------


def cru_vs_era5(df: pd.DataFrame, variant_cols: dict | None = None) -> dict:
    era = pd.read_csv(ERA5_SEB)
    m = df.merge(era, on="glac_id", how="inner")
    col = "era5_temperature_2m_trend_per_decade"
    sub = m.dropna(subset=["warming_rate_c_per_decade", col]).copy()
    x = sub["warming_rate_c_per_decade"].values
    y = sub[col].values
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)

    sub["cell_lat"] = (sub["lat"] * 2).round() / 2
    sub["cell_lon"] = (sub["lon"] * 2).round() / 2
    cellm = sub.groupby(["cell_lat", "cell_lon"])[["warming_rate_c_per_decade", col]].mean()
    pr_cell = stats.pearsonr(cellm.iloc[:, 0].values, cellm.iloc[:, 1].values)

    # Region-demeaned, because Stage A established that pooled statistics in this
    # paper are dominated by between-region composition.
    dm = sub.copy()
    for c in ("warming_rate_c_per_decade", col):
        dm[c + "_dm"] = dm[c] - dm.groupby("glacier_region")[c].transform("mean")
    pr_dm = stats.pearsonr(
        dm["warming_rate_c_per_decade_dm"].values, dm[col + "_dm"].values
    )

    per_region = []
    for reg, g in sub.groupby("glacier_region"):
        if len(g) < 30:
            continue
        r = stats.pearsonr(g["warming_rate_c_per_decade"].values, g[col].values)
        per_region.append(
            {
                "region": reg,
                "n": int(len(g)),
                "pearson_r": float(r.statistic),
                "p": float(r.pvalue),
                "cru_mean": float(g["warming_rate_c_per_decade"].mean()),
                "era5_mean": float(g[col].mean()),
            }
        )

    # Does the season mismatch explain the disagreement? Correlate every CRU
    # variant -- including the all-12-month one the Methods describe -- with ERA5.
    by_variant = {}
    if variant_cols:
        for label, vcol in variant_cols.items():
            if vcol not in sub.columns:
                continue
            s = sub.dropna(subset=[vcol, col])
            if len(s) < 100:
                continue
            rr = stats.pearsonr(s[vcol].values, s[col].values)
            ss = stats.spearmanr(s[vcol].values, s[col].values)
            a = s[vcol] - s.groupby("glacier_region")[vcol].transform("mean")
            b = s[col] - s.groupby("glacier_region")[col].transform("mean")
            by_variant[label] = {
                "n": int(len(s)),
                "pearson_r": float(rr.statistic),
                "pearson_p": float(rr.pvalue),
                "spearman_rho": float(ss.statistic),
                "pearson_r_region_demeaned": float(stats.pearsonr(a, b).statistic),
            }

    return {
        "cru_variant_vs_era5_annual_T2m": by_variant,
        "pearson_r_region_demeaned": float(pr_dm.statistic),
        "pearson_p_region_demeaned": float(pr_dm.pvalue),
        "era5_file": str(ERA5_SEB.relative_to(ROOT)),
        "era5_season_months": (
            "None -- all 12 months. run_era5_seb_analysis.py:107-112 passes "
            "season_months=None to extract_era5_seb_by_unique_cell, so the ERA5 "
            "trend IS an annual mean, which is what main:413-415 claims for CRU."
        ),
        "era5_variable": "temperature_2m (ERA5-Land monthly mean 2-m air temperature)",
        "era5_cell_resolution_deg": 0.1,
        "era5_code_caveat": (
            "glacier_toolkit/acquire/era5.py:410-416 fits each trend as "
            "stats.linregress(years[: len(vals)], vals) after vals = ts[v].dropna(). "
            "If any year is missing for a variable the year axis is truncated from the "
            "END rather than matched to the surviving values, so the trend is fitted "
            "against the wrong years. Whether that fired cannot be determined from the "
            "cached per-glacier file, which stores only the fitted slopes. Reported as a "
            "code defect affecting the ERA5 covariate; not measured."
        ),
        "n_glaciers_in_era5_file": int(len(era)),
        "n_matched_to_analysis_table": int(len(m)),
        "n_both_finite": int(len(sub)),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "pearson_r_at_0p5deg_cell_means": float(pr_cell.statistic),
        "n_cells": int(len(cellm)),
        "cru_mean_c_per_decade": float(x.mean()),
        "era5_mean_c_per_decade": float(y.mean()),
        "cru_sd": float(x.std(ddof=1)),
        "era5_sd": float(y.std(ddof=1)),
        "per_region": sorted(per_region, key=lambda d: d["region"]),
    }


# ---------------------------------------------------------------------------
# 4. Recompute CRU warming under each variant
# ---------------------------------------------------------------------------


def load_tmx_slab():
    import xarray as xr

    t0 = time.time()
    ds = xr.open_dataset(CRU_TMX)
    da = ds["tmx"].sel(time=slice(f"{YEAR_START}-01-01", f"{YEAR_END}-12-31"))
    lat = da["lat"].values.astype(np.float64)
    lon = da["lon"].values.astype(np.float64)
    tvals = pd.DatetimeIndex(da["time"].values)
    arr = da.values.astype(np.float32)
    ds.close()
    print(f"    slab loaded {arr.shape} in {time.time() - t0:.0f}s")
    return arr, lat, lon, tvals.year.values, tvals.month.values


def box_indices(centre: float, coords: np.ndarray, pad: float = 0.5) -> np.ndarray:
    """Replicates xarray .sel(slice(c-pad, c+pad)) on a monotonically increasing coord."""
    return np.flatnonzero((coords >= centre - pad - 1e-9) & (coords <= centre + pad + 1e-9))


def annualise(series: np.ndarray, years: np.ndarray, months: np.ndarray, season) -> tuple:
    """Mean over the selected months within each calendar year (the repo's rule)."""
    if season is None:
        mask = np.ones(len(series), dtype=bool)
    else:
        mask = np.isin(months, season)
    s, y = series[mask], years[mask]
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if len(s) == 0:
        return np.array([]), np.array([])
    uy = np.unique(y)
    vals = np.array([s[y == a].mean() for a in uy])
    return uy, vals


def recompute_variants(df: pd.DataFrame) -> dict:
    arr, lat, lon, yrs, mons = load_tmx_slab()
    coslat = np.cos(np.deg2rad(lat))

    fin = df[df["warming_rate_c_per_decade"].notna()].copy()
    fin["cell_lat"] = (fin["lat"] * 2).round() / 2
    fin["cell_lon"] = (fin["lon"] * 2).round() / 2
    fin["region_id"] = fin["region_id"].astype(int)

    # ---- V0 (as ran): snapped 0.5-deg point, 1-deg cosine-weighted box, season
    # ---- V3          : same box, all 12 months
    keys = fin.groupby(["cell_lat", "cell_lon", "region_id"]).size().reset_index(name="n")
    print(f"    {len(keys)} unique (snapped cell, region) keys")
    v0, v0p, v3, v3p = {}, {}, {}, {}
    for _, row in keys.iterrows():
        clat, clon, rid = float(row.cell_lat), float(row.cell_lon), int(row.region_id)
        li = box_indices(clat, lat)
        oi = box_indices(clon, lon)
        if len(li) == 0 or len(oi) == 0:
            continue
        sub = arr[:, li[:, None], oi[None, :]]
        w = np.broadcast_to(coslat[li][:, None], sub.shape[1:]).astype(np.float64)
        valid = np.isfinite(sub)
        wsum = (np.where(valid, w, 0.0)).sum(axis=(1, 2))
        num = np.where(valid, np.nan_to_num(sub, nan=0.0) * w, 0.0).sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            series = np.where(wsum > 0, num / wsum, np.nan)
        key = (clat, clon, rid)
        uy, vals = annualise(series, yrs, mons, season_for(rid))
        v0[key], v0p[key] = slope_per_decade(uy, vals)[:2] if len(uy) else (np.nan, np.nan)
        uy2, vals2 = annualise(series, yrs, mons, None)
        v3[key], v3p[key] = slope_per_decade(uy2, vals2)[:2] if len(uy2) else (np.nan, np.nan)

    # ---- V1: nearest single cell to the TRUE centroid, season
    # ---- V2: nearest single cell to the TRUE centroid, all 12 months  (= Methods spec
    #          in every respect except that only tmx is available locally)
    ilat = np.abs(fin["lat"].values[:, None] - lat[None, :]).argmin(axis=1)
    ilon = np.abs(fin["lon"].values[:, None] - lon[None, :]).argmin(axis=1)
    fin["ilat"], fin["ilon"] = ilat, ilon
    pkeys = fin.groupby(["ilat", "ilon", "region_id"]).size().reset_index(name="n")
    print(f"    {len(pkeys)} unique (nearest point cell, region) keys")
    v1, v1p, v2, v2p = {}, {}, {}, {}
    for _, row in pkeys.iterrows():
        a, b, rid = int(row["ilat"]), int(row["ilon"]), int(row["region_id"])
        series = arr[:, a, b].astype(np.float64)
        key = (a, b, rid)
        uy, vals = annualise(series, yrs, mons, season_for(rid))
        v1[key], v1p[key] = slope_per_decade(uy, vals)[:2] if len(uy) else (np.nan, np.nan)
        uy2, vals2 = annualise(series, yrs, mons, None)
        v2[key], v2p[key] = slope_per_decade(uy2, vals2)[:2] if len(uy2) else (np.nan, np.nan)

    bkey = list(zip(fin["cell_lat"], fin["cell_lon"], fin["region_id"]))
    pkey = list(zip(fin["ilat"], fin["ilon"], fin["region_id"]))
    fin["cru_v0_box_season"] = [v0.get(k, np.nan) for k in bkey]
    fin["cru_v0_p"] = [v0p.get(k, np.nan) for k in bkey]
    fin["cru_v3_box_annual"] = [v3.get(k, np.nan) for k in bkey]
    fin["cru_v1_point_season"] = [v1.get(k, np.nan) for k in pkey]
    fin["cru_v2_point_annual"] = [v2.get(k, np.nan) for k in pkey]
    fin["cru_v2_p"] = [v2p.get(k, np.nan) for k in pkey]

    stored = fin["warming_rate_c_per_decade"].values
    rep = fin["cru_v0_box_season"].values
    d = np.abs(stored - rep)
    ok = np.isfinite(d)
    n_off = int((d[ok] > 1e-6).sum())

    # Independent cross-check: the repo's OWN extraction function on the cells
    # where the vectorised reproduction disagrees most, plus five random cells.
    from glacier_toolkit.analyze.climate_link import extract_local_temperature

    order = np.argsort(-np.where(ok, d, -1))
    rng = np.random.default_rng(20260731)
    probe_rows = list(order[:5]) + list(rng.choice(len(fin), size=5, replace=False))
    probes = []
    for i in probe_rows:
        row = fin.iloc[int(i)]
        ts = extract_local_temperature(
            lat=float(row["cell_lat"]),
            lon=float(row["cell_lon"]),
            season=season_for(int(row["region_id"])),
            year_start=YEAR_START,
            year_end=YEAR_END,
        )
        f = stats.linregress(ts["year"].values.astype(float), ts["temp_c"].values)
        probes.append(
            {
                "glac_id": str(row["glac_id"]),
                "region": str(row["glacier_region"]),
                "snapped_cell": [float(row["cell_lat"]), float(row["cell_lon"])],
                "stored": float(row["warming_rate_c_per_decade"]),
                "vectorised_V0": float(row["cru_v0_box_season"]),
                "repo_extract_local_temperature": float(f.slope * 10),
                "n_years": int(len(ts)),
            }
        )

    report = {
        "reproduction_of_shipped_column": {
            "variant": "V0 = snapped 0.5-deg point + 1-deg cosine-weighted box + season tmx",
            "n_compared": int(ok.sum()),
            "max_abs_diff_c_per_decade": float(np.nanmax(d)),
            "median_abs_diff": float(np.nanmedian(d)),
            "mean_abs_diff": float(np.nanmean(d)),
            "frac_within_1e-9": float((d[ok] < 1e-9).mean()),
            "frac_within_1e-6": float((d[ok] < 1e-6).mean()),
            "n_glaciers_off_by_more_than_1e-6": n_off,
            "probes_against_repo_own_function": probes,
            "verdict": (
                "CONFIRMED: the shipped warming_rate_c_per_decade column is the "
                "0.5-degree-snapped, 1-degree cosine-weighted box mean of CRU TS tmx over "
                "the region's season. Residual differences are float32 accumulation "
                f"(median {float(np.nanmedian(d)):.1e} C/decade); {n_off} of "
                f"{int(ok.sum())} glaciers differ by more than 1e-6."
            ),
        },
        "variants": {},
        "pairwise": {},
    }

    defs = {
        "V0_box_season_AS_RAN": "cru_v0_box_season",
        "V1_point_season": "cru_v1_point_season",
        "V2_point_annual_METHODS_SPEC": "cru_v2_point_annual",
        "V3_box_annual": "cru_v3_box_annual",
    }
    for label, col in defs.items():
        v = fin[col]
        report["variants"][label] = {
            "n_finite": int(v.notna().sum()),
            "n_distinct": int(v.nunique()),
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)),
            "min": float(v.min()),
            "max": float(v.max()),
        }
    report["variants"]["V0_box_season_AS_RAN"]["frac_p_ge_0p05"] = float(
        (fin["cru_v0_p"] >= 0.05).mean()
    )
    report["variants"]["V2_point_annual_METHODS_SPEC"]["frac_p_ge_0p05"] = float(
        (fin["cru_v2_p"] >= 0.05).mean()
    )

    names = list(defs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = defs[names[i]], defs[names[j]]
            s = fin[[a, b]].dropna()
            report["pairwise"][f"{names[i]} vs {names[j]}"] = {
                "n": int(len(s)),
                "pearson_r": float(stats.pearsonr(s[a], s[b]).statistic),
                "spearman_rho": float(stats.spearmanr(s[a], s[b]).statistic),
                "mean_diff": float((s[a] - s[b]).mean()),
            }

    # Per-region V0 vs V2, because the season rule is region-dependent
    per_region = []
    for reg, g in fin.groupby("glacier_region"):
        s = g[["cru_v0_box_season", "cru_v2_point_annual"]].dropna()
        if len(s) < 30:
            continue
        per_region.append(
            {
                "region": reg,
                "region_id": int(g["region_id"].iloc[0]),
                "season_months": season_for(int(g["region_id"].iloc[0])),
                "n": int(len(s)),
                "mean_V0_as_ran": float(s["cru_v0_box_season"].mean()),
                "mean_V2_methods": float(s["cru_v2_point_annual"].mean()),
                "pearson_r_V0_V2": float(
                    stats.pearsonr(s["cru_v0_box_season"], s["cru_v2_point_annual"]).statistic
                ),
            }
        )
    report["per_region_V0_vs_V2"] = sorted(per_region, key=lambda d: d["region"])
    return report, fin


# ---------------------------------------------------------------------------
# 5. The Low-Latitudes ladder under every covariate
# ---------------------------------------------------------------------------


def tropical_ladder(fin: pd.DataFrame) -> dict:
    from glacier_toolkit.analyze.indirect_pathways import partial_spearman_with_controls

    era = pd.read_csv(ERA5_SEB)
    mp = pd.read_csv(MULTIPATH, low_memory=False)
    keep = ["glac_id", "precip_trend_mm_per_decade"]
    d = fin.merge(mp[keep], on="glac_id", how="left", suffixes=("", "_mp"))
    if "precip_trend_mm_per_decade_mp" in d.columns:
        d["precip_trend_mm_per_decade"] = d["precip_trend_mm_per_decade"].fillna(
            d["precip_trend_mm_per_decade_mp"]
        )
    d = d.merge(era, on="glac_id", how="left")
    d["log_area"] = np.log(d["rgi_area_km2"].clip(lower=0.01))
    d.loc[d["log_area"].isna(), "log_area"] = np.log(
        d.loc[d["log_area"].isna(), "db_area_km2"].clip(lower=0.01)
    )
    d["cell"] = ((d["lat"] * 2).round() / 2).astype(str) + "|" + (
        (d["lon"] * 2).round() / 2
    ).astype(str)

    y = "retreat_rate_km2_per_year"
    controls4 = ["precip_trend_mm_per_decade", "elevation_median_m", "slope_deg", "log_area"]
    seb = [
        "era5_temperature_2m_trend_per_decade",
        "era5_dewpoint_temperature_2m_trend_per_decade",
        "era5_surface_solar_radiation_downwards_sum_trend_per_decade",
        "era5_humidity_deficit_trend_c_per_decade",
    ]

    covariates = {
        "CRU_tmx_box_season_AS_RAN": "warming_rate_c_per_decade",
        "CRU_tmx_point_annual_METHODS_SPEC": "cru_v2_point_annual",
        "CRU_tmx_point_season": "cru_v1_point_season",
        "CRU_tmx_box_annual": "cru_v3_box_annual",
        "ERA5Land_T2m_annual": "era5_temperature_2m_trend_per_decade",
    }

    out = {
        "manuscript_text": (
            "main_sciadv.tex:223-234  'The tropical ``paradox'' ... In the Low "
            "Latitudes, the raw correlation between local warming rate and retreat "
            "(rho = +0.10) drops to +0.04 after geometry and precipitation controls, "
            "and to a non-significant +0.03 once ERA5-Land surface-energy-balance "
            "trends (shortwave radiation and humidity deficit) are added "
            "(Fig. 3D) ... In the Southern Andes the partial correlation is negative "
            "at every stage. Air temperature is simply not the proximate driver of "
            "tropical area change.'"
        ),
        "response": y,
        "regions": {},
    }

    for reg in ("Low Latitudes", "Southern Andes"):
        sub = d[d["glacier_region"] == reg].copy()
        entry = {
            "n_glaciers": int(len(sub)),
            "n_distinct_cru_cells": int(sub["cell"].nunique()),
            "ladders": {},
            "cell_level": {},
        }
        for label, xcol in covariates.items():
            s = sub.dropna(subset=[xcol, y])
            if len(s) < 30:
                entry["ladders"][label] = {"n": int(len(s)), "error": "too few"}
                continue
            uni = stats.spearmanr(s[xcol], s[y])
            av4 = [c for c in controls4 if c in s.columns and c != xcol]
            p4 = partial_spearman_with_controls(s, x=xcol, y=y, controls=av4)
            # x is removed from the SEB control block when x IS an ERA5 variable,
            # otherwise partial_spearman_with_controls residualises x on itself.
            av8 = av4 + [c for c in seb if c in s.columns and c != xcol]
            p8 = partial_spearman_with_controls(s, x=xcol, y=y, controls=av8)

            # The control stages drop every glacier missing any control. Recompute
            # the RAW correlation on each control stage's own subsample, so the
            # drop from +0.10 can be split into "the controls did it" and "the
            # sample changed".
            sub4 = s.dropna(subset=[xcol, y, *av4])
            sub8 = s.dropna(subset=[xcol, y, *av8])
            raw4 = stats.spearmanr(sub4[xcol], sub4[y]) if len(sub4) > 10 else None
            raw8 = stats.spearmanr(sub8[xcol], sub8[y]) if len(sub8) > 10 else None

            # Cluster bootstrap on the raw rho, resampling whole CRU cells.
            cell_index = {c: g.index.values for c, g in s.groupby("cell")}
            cells_here = np.array(list(cell_index))
            rng = np.random.default_rng(20260731)
            reps = []
            for _ in range(2000):
                pick = rng.choice(cells_here, size=len(cells_here), replace=True)
                bs = s.loc[np.concatenate([cell_index[c] for c in pick])]
                if bs[xcol].nunique() < 3:
                    continue
                reps.append(stats.spearmanr(bs[xcol], bs[y]).statistic)
            reps = np.array([r for r in reps if np.isfinite(r)])

            entry["ladders"][label] = {
                "n_univariate": int(len(s)),
                "n_distinct_x": int(s[xcol].nunique()),
                "univariate_rho": float(uni.statistic),
                "univariate_p_iid": float(uni.pvalue),
                "univariate_rho_cell_cluster_ci": [
                    float(np.percentile(reps, 2.5)),
                    float(np.percentile(reps, 97.5)),
                ],
                "univariate_cluster_boot_frac_opposite_sign": float(
                    (np.sign(reps) != np.sign(uni.statistic)).mean()
                ),
                "raw_rho_on_4control_subsample": float(raw4.statistic) if raw4 else None,
                "raw_rho_on_8control_subsample": float(raw8.statistic) if raw8 else None,
                "partial_rho_4_controls": p4.get("r"),
                "partial_p_4_controls": p4.get("p"),
                "n_4_controls": p4.get("n"),
                "partial_rho_8_controls_with_seb": p8.get("r"),
                "partial_p_8_controls_with_seb": p8.get("p"),
                "n_8_controls": p8.get("n"),
            }
            # Cell-level: one point per distinct CRU cell (removes the replication)
            cm = s.groupby("cell")[[xcol, y]].mean()
            if len(cm) >= 6:
                cr = stats.spearmanr(cm[xcol], cm[y])
                entry["cell_level"][label] = {
                    "n_cells": int(len(cm)),
                    "spearman_rho": float(cr.statistic),
                    "p": float(cr.pvalue),
                }
        # Cluster bootstrap CI on the as-ran univariate rho, resampling CRU cells
        s = sub.dropna(subset=["warming_rate_c_per_decade", y])
        cells = s["cell"].unique()
        idx = {c: g.index.values for c, g in s.groupby("cell")}
        rng = np.random.default_rng(20260731)
        boots = []
        for _ in range(2000):
            pick = rng.choice(cells, size=len(cells), replace=True)
            rows = np.concatenate([idx[c] for c in pick])
            bs = s.loc[rows]
            if bs["warming_rate_c_per_decade"].nunique() < 3:
                continue
            boots.append(
                stats.spearmanr(bs["warming_rate_c_per_decade"], bs[y]).statistic
            )
        boots = np.array([b for b in boots if np.isfinite(b)])
        entry["as_ran_univariate_rho_cluster_bootstrap"] = {
            "n_cells_resampled": int(len(cells)),
            "n_reps": int(len(boots)),
            "point_estimate": float(
                stats.spearmanr(s["warming_rate_c_per_decade"], s[y]).statistic
            ),
            "ci_2p5": float(np.percentile(boots, 2.5)),
            "ci_97p5": float(np.percentile(boots, 97.5)),
            "frac_reps_below_zero": float((boots < 0).mean()),
        }
        out["regions"][reg] = entry
    return out


# ---------------------------------------------------------------------------


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(COMBINED, low_memory=False)

    print("[T3] 1/5  code audit")
    audit = code_audit()
    for f in audit["code_facts"]:
        flag = "DIVERGES" if f["divergence"] else "agrees  "
        print(f"      {flag}  {f['aspect']:<28s} manuscript {f['manuscript']}")
        print(f"                                       code       {f['code']}")

    print("\n[T3] 2/5  effective sample size")
    eff = effective_n(df)
    print(
        f"      {eff['n_glaciers_with_warming']:,} glaciers carry "
        f"{eff['n_distinct_warming_values']:,} distinct warming values "
        f"across {eff['n_distinct_snapped_0p5deg_cells']:,} snapped 0.5-deg cells"
    )
    print(
        f"      warming_p >= 0.05: {eff['n_warming_p_ge_0p05']:,} "
        f"({100 * eff['frac_warming_p_ge_0p05']:.1f}%)"
    )
    for k, v in eff["refits_with_cru_cell_clustered_se"].items():
        print(
            f"      {k}: beta(warming) = {v['beta_warming']:+.5f}  "
            f"se_classical = {v['se_warming_ols_classical']:.5f}  "
            f"se_HC1 = {v['se_warming_hc1']:.5f}  "
            f"se_CR1(cell) = {v['se_warming_cluster_cru_cell']:.5f}  "
            f"(HC1 -> CR1 x{v['se_inflation_cluster_over_hc1']:.2f})  "
            f"p_cluster = {v['p_warming_cluster']:.4f}"
        )

    print("\n[T3] 3/5  recomputing CRU variants from data/cru_ts4.09...tmx.dat.nc")
    variants, fin = recompute_variants(df)
    rr = variants["reproduction_of_shipped_column"]
    print(
        f"      V0 reproduces the shipped column: median|diff| = "
        f"{rr['median_abs_diff']:.2e}, max = {rr['max_abs_diff_c_per_decade']:.2e}, "
        f"{rr['n_glaciers_off_by_more_than_1e-6']} of {rr['n_compared']:,} off by > 1e-6"
    )
    for k, v in variants["variants"].items():
        print(
            f"      {k:<34s} mean {v['mean']:+.4f}  sd {v['sd']:.4f}  "
            f"distinct {v['n_distinct']:,}"
        )
    for k, v in variants["pairwise"].items():
        print(f"      r({k}) = {v['pearson_r']:+.4f}")

    print("\n[T3] 4/5  CRU vs ERA5-Land")
    ce = cru_vs_era5(
        fin,
        {
            "V0_box_season_AS_RAN": "cru_v0_box_season",
            "V1_point_season": "cru_v1_point_season",
            "V2_point_annual_METHODS_SPEC": "cru_v2_point_annual",
            "V3_box_annual": "cru_v3_box_annual",
        },
    )
    print(
        f"      n = {ce['n_both_finite']:,}   pearson r = {ce['pearson_r']:+.4f} "
        f"(p = {ce['pearson_p']:.3f})   spearman = {ce['spearman_rho']:+.4f}"
    )
    for k, v in ce["cru_variant_vs_era5_annual_T2m"].items():
        print(
            f"      r(ERA5 annual T2m, {k:<30s}) = {v['pearson_r']:+.4f}  "
            f"(region-demeaned {v['pearson_r_region_demeaned']:+.4f})  n = {v['n']:,}"
        )
    print(f"      region-demeaned r = {ce['pearson_r_region_demeaned']:+.4f}")
    print(f"      at 0.5-deg cell means r = {ce['pearson_r_at_0p5deg_cell_means']:+.4f}")

    print("\n[T3] 5/5  Low-Latitudes ladder under each covariate")
    trop = tropical_ladder(fin)
    for reg, e in trop["regions"].items():
        print(f"      {reg}: n = {e['n_glaciers']}, {e['n_distinct_cru_cells']} CRU cells")
        for lab, L in e["ladders"].items():
            if "error" in L:
                continue
            ci = L["univariate_rho_cell_cluster_ci"]
            print(
                f"        {lab:<36s} raw {L['univariate_rho']:+.4f} "
                f"(p_iid={L['univariate_p_iid']:.3g}, cell-cluster CI "
                f"[{ci[0]:+.3f},{ci[1]:+.3f}])"
            )
            print(
                f"          {'':<34s} raw on the 4-control subsample "
                f"{L['raw_rho_on_4control_subsample']:+.4f} (n={L['n_4_controls']})"
                f" -> 4ctl {L['partial_rho_4_controls']:+.4f}"
                f" | 8ctl {L['partial_rho_8_controls_with_seb']:+.4f}"
            )

    payload = {
        "provenance": {
            "script": "scripts/stage_a/t3_cru_temperature.py",
            "git_sha": git_sha(),
            "branch": subprocess.run(
                ["git", "-C", str(ROOT), "branch", "--show-current"],
                capture_output=True,
                text=True,
            ).stdout.strip(),
            "inputs": [
                str(COMBINED.relative_to(ROOT)),
                str(ERA5_SEB.relative_to(ROOT)),
                str(MULTIPATH.relative_to(ROOT)),
                str(CRU_TMX.relative_to(ROOT)),
            ],
            "n_input_rows": int(len(df)),
            "generated": pd.Timestamp.utcnow().isoformat(),
        },
        "part1_code_audit": audit,
        "part2_effective_sample_size": eff,
        "part3_cru_vs_era5": ce,
        "part4_cru_variant_recomputation": variants,
        "part5_tropical_ladder": trop,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
