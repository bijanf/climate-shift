#!/usr/bin/env python3
"""Re-run Steps 4-7 of run_global.py directly from the cached areas CSV.

Skips the year-by-year GEE iteration entirely (Step 3) — assumes the cache
already has the (glac_id, year, ice_area_km2) entries.  Useful when the
extraction has been killed mid-Step-5 and we just need to finish the
per-glacier regression, CRU climate extraction, cross-glacier regression,
and RGI enrichment.

Usage:
    python3 scripts/finalize_region_from_cache.py --region 3
    python3 scripts/finalize_region_from_cache.py --region 5
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from glacier_toolkit.acquire.glims_regions import RGI_REGION_NAMES
from glacier_toolkit.analyze.climate_link import (
    compute_local_warming_rate,
    extract_local_temperature,
)
from glacier_toolkit.analyze.correlation import cross_glacier_regression
from glacier_toolkit.config import PAPER_OUT_DIR


def _value_at(ts_df, year):
    sub = ts_df[ts_df["year"] == year]
    if sub.empty:
        return float("nan")
    return float(sub["ice_area_km2"].iloc[0])


def finalize_region(region_id: int) -> pd.DataFrame:
    region_name = RGI_REGION_NAMES[region_id]
    cache_path = PAPER_OUT_DIR / f"global_areas_region_{region_id:02d}.csv"
    out_csv = PAPER_OUT_DIR / f"global_results_region_{region_id:02d}.csv"

    print(f"\n{'=' * 70}")
    print(f"  FINALIZE FROM CACHE — Region {region_id}: {region_name}")
    print(f"{'=' * 70}\n")

    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")

    print(f"  Reading {cache_path}")
    long_df = pd.read_csv(cache_path, low_memory=False)
    print(
        f"    {len(long_df):,} rows, {long_df['glac_id'].nunique():,} unique glaciers, "
        f"{long_df['year'].nunique()} unique years"
    )

    # Season — same logic as run_global.py
    if region_id == 16:
        season_months = [6, 7, 8, 9]
    elif region_id in (17, 18, 19):
        season_months = [12, 1, 2]
    else:
        season_months = [6, 7, 8]
    print(f"    season_months: {season_months}")

    # Per-glacier metadata (one row per glacier — pick the first occurrence)
    meta_cols = ["glac_id", "glac_name", "centroid_lat", "centroid_lon", "db_area"]
    meta = long_df.drop_duplicates(subset=["glac_id"]).set_index("glac_id")[meta_cols[1:]]

    years_in_cache = sorted(long_df["year"].unique().tolist())
    year_start, year_end = int(years_in_cache[0]), int(years_in_cache[-1])

    # ── Step 4: Per-glacier retreat rates (coverage-filtered, ≥10 clean years) ──
    print("\n  Step 4: Per-glacier retreat rates ...")
    t0 = time.time()
    per_glacier_results = []
    for glac_id, group in long_df.groupby("glac_id"):
        try:
            row = meta.loc[glac_id]
        except KeyError:
            continue
        ts = group.sort_values("year")
        db_area = float(row["db_area"]) if pd.notna(row["db_area"]) else 0.0
        coverage_threshold = 0.30 * db_area
        ts_clean = ts[ts["ice_area_km2"] >= coverage_threshold]
        if len(ts_clean) < 10:
            continue
        fit = stats.linregress(ts_clean["year"].astype(float), ts_clean["ice_area_km2"])
        per_glacier_results.append(
            {
                "glac_id": glac_id,
                "glac_name": row.get("glac_name", "Unnamed"),
                "glacier_region": region_name,
                "lat": float(row["centroid_lat"]),
                "lon": float(row["centroid_lon"]),
                "db_area_km2": float(row["db_area"]),
                "ice_area_1990": _value_at(ts_clean, 1990),
                "ice_area_2024": _value_at(ts_clean, 2024),
                "retreat_rate_km2_per_year": float(fit.slope),
                "retreat_p": float(fit.pvalue),
                "retreat_r2": float(fit.rvalue**2),
                "n_years": len(ts_clean),
                "n_years_raw": len(ts),
                "coverage_filter_threshold_frac": 0.30,
                "terminus_type": "land",
            }
        )
    print(f"    {len(per_glacier_results):,} glaciers with valid trends ({time.time()-t0:.1f}s)")

    # ── Step 5: Local climate at each glacier (CRU TS) ──
    # The CRU TS grid is 0.5°. Glaciers within the same cell have identical
    # climate time series, so we bucket by rounded (lat, lon) coordinates
    # and call extract_local_temperature ONCE per unique cell — a ~50x
    # speedup for Greenland-sized regions (10k glaciers → ~200 cells).
    print("\n  Step 5: Extracting local climate (CRU TS, deduped by 0.5° cell) ...")
    t0 = time.time()

    def _cell_key(lat, lon):
        return (round(lat * 2) / 2, round(lon * 2) / 2)  # snap to 0.5°

    cell_keys = [_cell_key(r["lat"], r["lon"]) for r in per_glacier_results]
    unique_cells = sorted(set(cell_keys))
    print(f"    {len(per_glacier_results):,} glaciers → {len(unique_cells)} unique CRU cells")

    cell_cache = {}
    cell_failures = 0
    for i, (clat, clon) in enumerate(unique_cells, start=1):
        try:
            temp_df = extract_local_temperature(
                lat=clat,
                lon=clon,
                season=season_months,
                year_start=year_start,
                year_end=year_end,
            )
            warming = compute_local_warming_rate(temp_df)
            cell_cache[(clat, clon)] = (
                warming["slope_c_per_decade"],
                warming["p_value"],
            )
        except Exception:
            cell_cache[(clat, clon)] = (np.nan, np.nan)
            cell_failures += 1
        if i % 50 == 0:
            print(f"    {i}/{len(unique_cells)} cells ({(time.time()-t0):.1f}s)")

    # Distribute cell-level climate back to each glacier
    failures = cell_failures
    for r, key in zip(per_glacier_results, cell_keys):
        slope_c, p_val = cell_cache[key]
        r["warming_rate_c_per_decade"] = slope_c
        r["warming_p"] = p_val
        if np.isnan(slope_c):
            failures += 1
    print(
        f"    Done in {(time.time()-t0):.1f}s; "
        f"{cell_failures}/{len(unique_cells)} cell failures"
    )

    # ── Step 6: Cross-glacier regression ──
    print("\n  Step 6: Cross-glacier regression ...")
    cross_all = cross_glacier_regression(per_glacier_results)
    if cross_all["n_glaciers"] >= 3:
        print(f"    ALL n={cross_all['n_glaciers']}:")
        print(f"      Pearson  r:  {cross_all['pearson_r']:+.3f}  p={cross_all['pearson_p']:.4f}")
        print(f"      Spearman ρ:  {cross_all['spearman_r']:+.3f}  p={cross_all['spearman_p']:.4f}")
        print(f"      Slope:       {cross_all['regression_slope']:+.3f} km²/yr per °C/decade")

    # ── Step 7: Enrich with RGI ──
    print("\n  Step 7: Enriching with RGI metadata ...")
    region_df = pd.DataFrame(per_glacier_results)
    region_df["region_id"] = region_id
    try:
        from glacier_toolkit.acquire.rgi_stats import enrich_with_rgi
        region_df = enrich_with_rgi(region_df)
        n_matched = region_df["rgi_id"].notna().sum() if "rgi_id" in region_df.columns else 0
        print(f"    RGI matched: {n_matched}/{len(region_df)}")
    except Exception as exc:
        print(f"    RGI enrichment skipped: {exc}")

    region_df.to_csv(out_csv, index=False)
    print(f"\n  Saved: {out_csv}")
    return region_df


def main():
    parser = argparse.ArgumentParser(description="Finalize a region from its cached areas CSV")
    parser.add_argument("--region", type=int, nargs="+", required=True)
    args = parser.parse_args()
    for region_id in args.region:
        finalize_region(region_id)


if __name__ == "__main__":
    main()
