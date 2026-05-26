"""Extract ERA5-Land forecast_albedo and net SW absorbed per glacier.

Tests the ice-albedo feedback signature properly. Output:
  glacier_outputs/paper/era5_seb/per_glacier_era5_albedo.csv
  columns: glac_id, era5_forecast_albedo_trend_per_decade,
           era5_surface_net_solar_radiation_sum_trend_per_decade
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(ROOT))

from glacier_toolkit.acquire.era5 import extract_era5_seb_by_unique_cell

ALBEDO_VARS = ["forecast_albedo", "surface_net_solar_radiation_sum"]
SEASON_MONTHS = [6, 7, 8]
OUT = ROOT / "glacier_outputs" / "paper" / "era5_seb" / "per_glacier_era5_albedo.csv"


def main():
    src = ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv"
    df = pd.read_csv(src)
    df = df[["glac_id", "lat", "lon"]].dropna().drop_duplicates(subset=["glac_id"])
    print(f"Loaded {len(df):,} glaciers from {src.name}")

    if OUT.exists():
        cached = pd.read_csv(OUT)
        done = set(cached["glac_id"])
        df = df[~df["glac_id"].isin(done)]
        print(f"Resuming: {len(cached):,} done, {len(df):,} remaining")
        if df.empty:
            print("All done.")
            return

    print(f"Running ERA5 albedo extraction for {len(df):,} glaciers ...")
    print(f"Variables: {ALBEDO_VARS}")
    result = extract_era5_seb_by_unique_cell(
        glacier_df=df,
        year_start=1985,
        year_end=2024,
        season_months=SEASON_MONTHS,
        variables=ALBEDO_VARS,
        cell_resolution_deg=0.1,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        prev = pd.read_csv(OUT)
        result = pd.concat([prev, result], ignore_index=True)
        result = result.drop_duplicates(subset=["glac_id"], keep="last")
    result.to_csv(OUT, index=False)
    print(f"Wrote {len(result):,} rows to {OUT}")


if __name__ == "__main__":
    main()
