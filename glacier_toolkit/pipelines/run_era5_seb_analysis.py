#!/usr/bin/env python3
"""
ERA5-Land SEB-variable trend extraction and extended multipathway.

For each glacier in the cached per-region results, extract 1985-2024
trends of three ERA5-Land variables that proxy the surface-energy-
balance terms CRU TS cannot resolve:

  - temperature_2m                       (K → °C)
  - dewpoint_temperature_2m              (K → °C; humidity via T − Td)
  - surface_solar_radiation_downwards_sum (J/m²/month; SW forcing)

Then repeats the multipathway regression with the expanded predictor
set. Used to test whether the tropical +ρ paradox is a radiation story
(SW trend), a humidity story (T − Td trend), or still unexplained.

Usage
-----
    glacier-era5-seb-analysis --regions 16                  # Low Latitudes first
    glacier-era5-seb-analysis                               # every cached region
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..canonical import assert_unique, deduplicate


def main():
    parser = argparse.ArgumentParser(description="ERA5 SEB-variable extended multipathway")
    parser.add_argument("--regions", type=int, nargs="*", default=None)
    parser.add_argument("--year-start", type=int, default=1985)
    parser.add_argument("--year-end", type=int, default=2024)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Recompute ERA5 SEB cache from scratch",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Never call Earth Engine: use the cached SEB trends as-is and "
        "leave uncached glaciers with NaN SEB covariates",
    )
    args = parser.parse_args()

    from glacier_toolkit.acquire.era5 import extract_era5_seb_by_unique_cell
    from glacier_toolkit.analyze.indirect_pathways import per_region_multipathway
    from glacier_toolkit.config import PAPER_OUT_DIR

    out_dir = PAPER_OUT_DIR / "era5_seb"
    out_dir.mkdir(exist_ok=True, parents=True)

    # ── Load per-region results + multipathway enriched (has precip) ─────
    enriched_path = PAPER_OUT_DIR / "multipathway" / "per_glacier_with_precip.csv"
    if not enriched_path.exists():
        print(f"Need {enriched_path}. Run glacier-multipathway-analysis first.")
        return
    enriched = pd.read_csv(enriched_path)
    if args.regions:
        enriched = enriched[enriched["region_id"].isin(args.regions)]
    print(f"  Starting df: {len(enriched)} glaciers")

    # Needs lat, lon per glacier
    if "lat" not in enriched.columns or "lon" not in enriched.columns:
        print("Expected lat/lon columns in per-glacier df.")
        return

    # ── ERA5 SEB extraction per glacier via unique-cell optimisation ─────
    seb_cache_path = out_dir / "per_glacier_era5_seb.csv"

    cached_seb = pd.DataFrame()
    if seb_cache_path.exists() and not args.refresh:
        cached_seb = pd.read_csv(seb_cache_path)
        print(f"  Loaded cached SEB trends: {len(cached_seb)} glaciers")

    want = enriched[["glac_id", "lat", "lon"]].dropna()
    have_ids = set(cached_seb["glac_id"]) if len(cached_seb) else set()
    missing = want[~want["glac_id"].isin(have_ids)]

    if args.cache_only:
        if len(missing) > 0:
            by_region = (
                enriched.loc[enriched["glac_id"].isin(missing["glac_id"])]
                .groupby("glacier_region")["glac_id"]
                .nunique()
                .sort_values(ascending=False)
            )
            print(
                f"  --cache-only: skipping ERA5 extraction for {len(missing)} "
                "uncached glaciers (NaN SEB covariates):"
            )
            for region, n in by_region.items():
                print(f"    {region:28s} {n:6d}")
        seb_df = cached_seb
    elif args.refresh or len(missing) > 0:
        if args.refresh:
            print(f"  Refreshing: extracting ERA5 SEB for all {len(want)} glaciers")
            target = want
        else:
            print(f"  Resuming: extracting ERA5 SEB for {len(missing)} missing glaciers")
            target = missing
        # Hemisphere-aware season months (default: all months — integrated over year)
        new_seb = extract_era5_seb_by_unique_cell(
            target,
            year_start=args.year_start,
            year_end=args.year_end,
            season_months=None,
        )
        if args.refresh or len(cached_seb) == 0:
            seb_df = new_seb
        else:
            seb_df = pd.concat([cached_seb, new_seb], ignore_index=True).drop_duplicates(
                subset="glac_id", keep="last"
            )
        seb_df.to_csv(seb_cache_path, index=False)
        print(f"  Saved SEB trends: {seb_cache_path} ({len(seb_df)} glaciers)")
    else:
        seb_df = cached_seb

    # ── Join SEB trends into the per-glacier df ──────────────────────────
    merged = pd.merge(enriched, seb_df, on="glac_id", how="left")
    joined_path = out_dir / "per_glacier_with_precip_and_seb.csv"
    merged = deduplicate(merged, context="era5_seb_joined")
    assert_unique(merged, context="era5_seb_joined")
    merged.to_csv(joined_path, index=False)

    # ── Extended multipathway controls: add SEB as covariates ────────────
    seb_control_cols = [
        c for c in merged.columns if c.startswith("era5_") and c.endswith("_per_decade")
    ]
    print(f"\n  SEB controls to add: {seb_control_cols}")

    predictors = [
        "warming_rate_c_per_decade",
        "precip_trend_mm_per_decade",
        "elevation_median_m",
        "slope_deg",
        "log_area",
        *seb_control_cols,
    ]

    if "log_area" not in merged.columns:
        if "rgi_area_km2" in merged.columns:
            merged["log_area"] = np.log(merged["rgi_area_km2"].clip(lower=0.01))
        elif "db_area_km2" in merged.columns:
            merged["log_area"] = np.log(merged["db_area_km2"].clip(lower=0.01))

    table = per_region_multipathway(merged, predictors=predictors)
    table_path = out_dir / "per_region_multipathway_with_seb_table.csv"
    table.to_csv(table_path, index=False)

    print("\n  Per-region multipathway with SEB controls:")
    for _, r in table.iterrows():
        print(
            f"    {str(r['region'])[:28]:28s}  n={int(r['n']):5d}  "
            f"partial ρ(T|controls+SEB)={r['partial_rho_T_given_controls']:+.3f}"
        )

    print(f"\n  All outputs in: {out_dir}\n")


if __name__ == "__main__":
    main()
