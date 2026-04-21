"""
ERA5-Land climate extraction at glacier locations via Google Earth Engine.

ERA5-Land is a global reanalysis product at 0.1° (~9 km) spatial resolution,
much finer than CRU TS's 0.5° (~50 km). We use it as a supplementary
climate source for the Nature Communications paper:

  - CRU TS (primary): 1901–2024, gauge-based, well-characterized biases
  - ERA5-Land (supplement): 1950–present, reanalysis, captures mountain-
    scale variability that CRU TS smooths away

If our regional dichotomy (negative in Alps, positive in tropics) holds
in both CRU TS and ERA5, reviewers cannot dismiss it as an artifact of
gridded climate resolution.

GEE asset: `ECMWF/ERA5_LAND/MONTHLY_AGGR`
  - Variables: temperature_2m_max, temperature_2m_min, temperature_2m,
    total_precipitation_sum
  - Monthly aggregates of the hourly ERA5-Land

References
----------
Muñoz-Sabater, J., et al. (2021). ERA5-Land: a state-of-the-art global
reanalysis dataset for land applications. ESSD. doi:10.5194/essd-13-4349-2021
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ERA5_LAND_MONTHLY = "ECMWF/ERA5_LAND/MONTHLY_AGGR"

# ──────────────────────────────────────────────────────────────────────────────
# Lazy GEE init (matches pattern in landsat.py / glims_gee.py)
# ──────────────────────────────────────────────────────────────────────────────

_ee = None


def _get_ee():
    global _ee
    if _ee is not None:
        return _ee
    try:
        import ee
    except ImportError as exc:
        raise ImportError(
            "earthengine-api not installed. Run: pip install earthengine-api"
        ) from exc
    try:
        ee.Initialize(opt_url="https://earthengine-highvolume.googleapis.com")
    except Exception:
        ee.Authenticate()
        ee.Initialize(opt_url="https://earthengine-highvolume.googleapis.com")
    _ee = ee
    return ee


# ──────────────────────────────────────────────────────────────────────────────
# Single-point extraction
# ──────────────────────────────────────────────────────────────────────────────


def extract_era5_temperature(
    lat,
    lon,
    year_start=1985,
    year_end=2024,
    season_months=None,
    variable="temperature_2m_max",
    buffer_deg=0.1,
):
    """Extract a local annual temperature time series from ERA5-Land.

    Parameters
    ----------
    lat, lon : float
        Glacier centroid in decimal degrees.
    year_start, year_end : int
    season_months : list of int, optional
        Months to average (e.g. [6, 7, 8] for NH summer). None = all months.
    variable : str
        ERA5-Land variable. 'temperature_2m_max' matches CRU TS 'tmx'.
    buffer_deg : float
        Half-width of the box around (lat, lon) to average over.
        Default 0.1° ≈ one ERA5-Land pixel.

    Returns
    -------
    pandas.DataFrame
        Columns: year, temp_c, n_months.
    """
    ee = _get_ee()

    aoi = ee.Geometry.Rectangle(
        [lon - buffer_deg, lat - buffer_deg, lon + buffer_deg, lat + buffer_deg]
    )

    collection = (
        ee.ImageCollection(ERA5_LAND_MONTHLY)
        .filterDate(f"{year_start}-01-01", f"{year_end}-12-31")
        .select(variable)
    )

    if season_months:
        collection = collection.filter(
            ee.Filter.calendarRange(min(season_months), max(season_months), "month")
        )

    # For each month, reduce over the AOI to get a mean temperature (in K)
    def reduce_monthly(img):
        mean = img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=11132,  # ERA5-Land native ≈ 11 km
            bestEffort=True,
        )
        return ee.Feature(
            None,
            {
                "date": img.date().format("YYYY-MM-dd"),
                "temp_k": mean.get(variable),
            },
        )

    fc = collection.map(reduce_monthly).filter(ee.Filter.notNull(["temp_k"]))
    raw = fc.getInfo()

    rows = []
    for feat in raw.get("features", []):
        props = feat["properties"]
        date_str = props.get("date")
        temp_k = props.get("temp_k")
        if date_str and temp_k is not None:
            rows.append(
                {
                    "date": pd.Timestamp(date_str),
                    "temp_c": float(temp_k) - 273.15,
                }
            )

    if not rows:
        return pd.DataFrame(columns=["year", "temp_c", "n_months"])

    df = pd.DataFrame(rows)
    df["year"] = df["date"].dt.year

    # Optional season filter (already applied in collection.filter above,
    # but keep defensive check for the non-GEE-filter case)
    if season_months:
        df = df[df["date"].dt.month.isin(season_months)]

    annual = (
        df.groupby("year")
        .agg(temp_c=("temp_c", "mean"), n_months=("temp_c", "count"))
        .reset_index()
    )
    return annual


def compute_era5_warming_rate(era5_df):
    """Linear warming rate (°C/decade) from an ERA5 time series.

    Parameters
    ----------
    era5_df : pandas.DataFrame
        From extract_era5_temperature(). Must have 'year' and 'temp_c'.

    Returns
    -------
    dict
        slope_c_per_year, slope_c_per_decade, p_value, r_squared, n_years.
    """
    from scipy import stats

    df = era5_df.dropna(subset=["temp_c"])
    if len(df) < 3:
        return {
            "slope_c_per_year": np.nan,
            "slope_c_per_decade": np.nan,
            "p_value": np.nan,
            "r_squared": np.nan,
            "n_years": len(df),
        }

    fit = stats.linregress(df["year"].astype(float), df["temp_c"])
    return {
        "slope_c_per_year": float(fit.slope),
        "slope_c_per_decade": float(fit.slope * 10),
        "p_value": float(fit.pvalue),
        "r_squared": float(fit.rvalue**2),
        "n_years": len(df),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Batched extraction for many glaciers
# ──────────────────────────────────────────────────────────────────────────────


def extract_era5_batch(
    glacier_df,
    year_start=1985,
    year_end=2024,
    season_months=None,
    variable="temperature_2m_max",
):
    """Extract ERA5 climate time series for many glaciers at once.

    Uses one GEE query per glacier (not batched like landsat_batch),
    because ERA5-Land reduceRegion at 0.1° is cheap — typical batch of
    500 glaciers takes ~5 minutes.

    For larger batches, group glaciers by ERA5-Land cell (0.1° grid) and
    extract once per unique cell — future optimization.

    Parameters
    ----------
    glacier_df : pandas.DataFrame
        Must have columns: glac_id, lat, lon. Can be the output of
        run_global's per-glacier results.
    year_start, year_end : int
    season_months : list of int, optional
    variable : str

    Returns
    -------
    pandas.DataFrame
        One row per glacier with: glac_id, era5_warming_c_per_decade,
        era5_warming_p, era5_n_years.
    """
    rows = []
    for _, row in glacier_df.iterrows():
        try:
            ts = extract_era5_temperature(
                lat=row["lat"],
                lon=row["lon"],
                year_start=year_start,
                year_end=year_end,
                season_months=season_months,
                variable=variable,
            )
            warming = compute_era5_warming_rate(ts)
            rows.append(
                {
                    "glac_id": row.get("glac_id"),
                    "era5_warming_c_per_decade": warming["slope_c_per_decade"],
                    "era5_warming_p": warming["p_value"],
                    "era5_r_squared": warming["r_squared"],
                    "era5_n_years": warming["n_years"],
                }
            )
        except Exception as exc:
            print(f"  ERA5 extraction failed for {row.get('glac_id', '?')}: {exc}")
            rows.append(
                {
                    "glac_id": row.get("glac_id"),
                    "era5_warming_c_per_decade": np.nan,
                    "era5_warming_p": np.nan,
                    "era5_r_squared": np.nan,
                    "era5_n_years": 0,
                }
            )

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Surface Energy Balance proxies: T + dewpoint + SW radiation in one GEE call
# ──────────────────────────────────────────────────────────────────────────────

SEB_VARIABLES = [
    "temperature_2m",  # K
    "dewpoint_temperature_2m",  # K (for humidity)
    "surface_solar_radiation_downwards_sum",  # J/m² (monthly sum)
]


def extract_era5_seb_multi(
    lat,
    lon,
    year_start=1985,
    year_end=2024,
    season_months=None,
    variables=None,
    buffer_deg=0.1,
):
    """Extract multiple ERA5-Land variables in a single GEE call per cell.

    For surface-energy-balance (SEB) analysis the useful triad is:
      - 2m temperature (sensible heat, melt energy)
      - 2m dewpoint temperature (used with T to form humidity / LW balance)
      - downward SW radiation (primary tropical-glacier energy input)

    Returns a DataFrame with columns: year + one column per variable.
    Dewpoint and temperature are in °C; radiation is in J/m² / month
    (average of the season months within each year).
    """
    if variables is None:
        variables = SEB_VARIABLES

    ee = _get_ee()
    aoi = ee.Geometry.Rectangle(
        [lon - buffer_deg, lat - buffer_deg, lon + buffer_deg, lat + buffer_deg]
    )

    collection = (
        ee.ImageCollection(ERA5_LAND_MONTHLY)
        .filterDate(f"{year_start}-01-01", f"{year_end}-12-31")
        .select(variables)
    )
    if season_months:
        collection = collection.filter(
            ee.Filter.calendarRange(min(season_months), max(season_months), "month")
        )

    var_list = ee.List(variables)

    def reduce_monthly(img):
        means = img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=11132,
            bestEffort=True,
        )
        props = ee.Dictionary(means).set("date", img.date().format("YYYY-MM-dd"))
        return ee.Feature(None, props)

    fc = collection.map(reduce_monthly)
    raw = fc.getInfo()

    rows = []
    for feat in raw.get("features", []):
        props = feat["properties"]
        date_str = props.get("date")
        if not date_str:
            continue
        row = {"date": pd.Timestamp(date_str)}
        for v in variables:
            val = props.get(v)
            if val is not None:
                # temperature & dewpoint: convert K → °C
                if v in ("temperature_2m", "dewpoint_temperature_2m"):
                    row[v] = float(val) - 273.15
                else:
                    row[v] = float(val)
            else:
                row[v] = np.nan
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["year", *variables])

    df = pd.DataFrame(rows)
    df["year"] = df["date"].dt.year
    if season_months:
        df = df[df["date"].dt.month.isin(season_months)]

    annual = df.groupby("year")[variables].mean().reset_index()
    return annual


def extract_era5_seb_by_unique_cell(
    glacier_df,
    year_start=1985,
    year_end=2024,
    season_months=None,
    variables=None,
    cell_resolution_deg=0.1,
):
    """Multi-variable unique-cell optimization for SEB analysis.

    Groups glaciers by 0.1° cell, extracts T, Td, SW once per cell, fits
    a linear trend to each variable, and returns per-glacier predictor
    trends joined back via cell membership.

    Output columns per glacier:
      era5_T_trend_c_per_decade
      era5_Td_trend_c_per_decade
      era5_SW_trend_wm2_per_decade
      era5_humidity_deficit_c_per_decade  (= T - Td trend, drier = larger)
    """
    from scipy import stats

    if variables is None:
        variables = SEB_VARIABLES

    df = glacier_df.copy()
    df["_cell_lat"] = (df["lat"] / cell_resolution_deg).round().astype(int) * cell_resolution_deg
    df["_cell_lon"] = (df["lon"] / cell_resolution_deg).round().astype(int) * cell_resolution_deg

    unique_cells = df[["_cell_lat", "_cell_lon"]].drop_duplicates().reset_index(drop=True)
    print(f"  ERA5 SEB: {len(df)} glaciers → {len(unique_cells)} unique cells")

    cell_results = []
    for i, cell in unique_cells.iterrows():
        try:
            ts = extract_era5_seb_multi(
                lat=cell["_cell_lat"],
                lon=cell["_cell_lon"],
                year_start=year_start,
                year_end=year_end,
                season_months=season_months,
                variables=variables,
            )
            if ts.empty:
                continue
            # Fit per-variable linear trends
            years = ts["year"].values.astype(float)
            out = {"_cell_lat": cell["_cell_lat"], "_cell_lon": cell["_cell_lon"]}
            for v in variables:
                vals = ts[v].dropna().values
                if len(vals) < 5:
                    out[f"era5_{v}_trend_per_decade"] = np.nan
                    continue
                fit = stats.linregress(years[: len(vals)], vals)
                out[f"era5_{v}_trend_per_decade"] = float(fit.slope * 10)
            # Humidity deficit (T - Td) trend
            if "temperature_2m" in ts.columns and "dewpoint_temperature_2m" in ts.columns:
                deficit = ts["temperature_2m"] - ts["dewpoint_temperature_2m"]
                if deficit.notna().sum() >= 5:
                    fit = stats.linregress(ts["year"].values[: len(deficit)], deficit.values)
                    out["era5_humidity_deficit_trend_c_per_decade"] = float(fit.slope * 10)
            cell_results.append(out)

            if (i + 1) % 50 == 0:
                print(f"    processed {i + 1}/{len(unique_cells)} cells")
        except Exception as exc:
            print(f"    cell ({cell['_cell_lat']}, {cell['_cell_lon']}) failed: {exc}")

    if not cell_results:
        return pd.DataFrame()

    cell_df = pd.DataFrame(cell_results)
    merged = pd.merge(
        df[["glac_id", "_cell_lat", "_cell_lon"]],
        cell_df,
        on=["_cell_lat", "_cell_lon"],
        how="left",
    )
    return merged.drop(columns=["_cell_lat", "_cell_lon"])


def extract_era5_by_unique_cell(
    glacier_df,
    year_start=1985,
    year_end=2024,
    season_months=None,
    variable="temperature_2m_max",
    cell_resolution_deg=0.1,
):
    """Optimization: group glaciers by ERA5 cell and extract once per cell.

    ERA5-Land is at 0.1° resolution. Many nearby glaciers fall in the same
    cell and would get identical climate. This function:

    1. Bins (lat, lon) to cell_resolution_deg
    2. Extracts climate once per unique cell
    3. Joins results back to all glaciers in that cell

    ~10x speedup for clustered glacier populations (e.g. Alps).

    Returns a DataFrame matching extract_era5_batch output.
    """
    df = glacier_df.copy()
    df["_cell_lat"] = (df["lat"] / cell_resolution_deg).round().astype(int) * cell_resolution_deg
    df["_cell_lon"] = (df["lon"] / cell_resolution_deg).round().astype(int) * cell_resolution_deg

    unique_cells = df[["_cell_lat", "_cell_lon"]].drop_duplicates().reset_index(drop=True)
    print(f"  {len(df)} glaciers → {len(unique_cells)} unique ERA5 cells")

    cell_results = []
    for _i, cell in unique_cells.iterrows():
        try:
            ts = extract_era5_temperature(
                lat=cell["_cell_lat"],
                lon=cell["_cell_lon"],
                year_start=year_start,
                year_end=year_end,
                season_months=season_months,
                variable=variable,
            )
            warming = compute_era5_warming_rate(ts)
            cell_results.append(
                {
                    "_cell_lat": cell["_cell_lat"],
                    "_cell_lon": cell["_cell_lon"],
                    "era5_warming_c_per_decade": warming["slope_c_per_decade"],
                    "era5_warming_p": warming["p_value"],
                    "era5_r_squared": warming["r_squared"],
                    "era5_n_years": warming["n_years"],
                }
            )
        except Exception as exc:
            print(f"  Cell ({cell['_cell_lat']}, {cell['_cell_lon']}) failed: {exc}")

    if not cell_results:
        return pd.DataFrame()

    cell_df = pd.DataFrame(cell_results)
    merged = pd.merge(
        df[["glac_id", "_cell_lat", "_cell_lon"]],
        cell_df,
        on=["_cell_lat", "_cell_lon"],
        how="left",
    )
    return merged.drop(columns=["_cell_lat", "_cell_lon"])
