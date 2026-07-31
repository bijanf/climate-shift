#!/usr/bin/env python3
"""Refit per-glacier retreat slopes after filtering low-coverage years.

Landsat 5 pre-1990 composites over maritime regions (Patagonia, New
Zealand, tropical Andes, Low Latitudes) frequently return full-year
``ice_area_km2 = 0`` from persistent cloud cover or missing imagery.
Including those zeros in a linear fit injects a positive bias into
the retreat-rate slope because the later (partially-recovered)
years dominate the regression.

This pipeline re-reads the cached ``global_areas_region_*.csv``
files, drops glacier-years where ``ice_area_km2`` is below 30% of
the RGI/GLIMS reference ``db_area``, and re-fits the annual linear
trend per glacier. Glaciers with fewer than 10 surviving years are
dropped entirely.

The original per-region results are backed up to ``*_raw.csv``
before being overwritten so downstream pipelines
(``glacier-nc-paper``, multipathway, sign-flip) pick up the cleaned
numbers automatically.

Usage
-----
    glacier-refit-with-coverage-filter
    glacier-refit-with-coverage-filter --threshold 0.5 --min-years 15
    glacier-refit-with-coverage-filter --regions 17 18  # just SA and NZ
"""

from __future__ import annotations

import argparse
import shutil

import pandas as pd
from scipy import stats

from glacier_toolkit.canonical import EXCLUDED_REGIONS, assert_unique, deduplicate


def refit_region(areas_path, results_path, threshold_frac: float = 0.30, min_years: int = 10):
    ad = pd.read_csv(areas_path, low_memory=False)
    ad = ad.dropna(subset=["ice_area_km2", "db_area"])
    # Per-glacier coverage threshold
    thresh_per_glacier = ad.groupby("glac_id")["db_area"].first() * threshold_frac
    ad["_thresh"] = ad["glac_id"].map(thresh_per_glacier)
    ad_clean = ad[ad["ice_area_km2"] >= ad["_thresh"]].copy()

    rows = []
    for gid, sub in ad_clean.groupby("glac_id"):
        if len(sub) < min_years:
            continue
        sub = sub.sort_values("year")
        fit = stats.linregress(sub["year"].astype(float), sub["ice_area_km2"].astype(float))
        rows.append(
            {
                "glac_id": gid,
                "retreat_rate_km2_per_year": float(fit.slope),
                "retreat_p": float(fit.pvalue),
                "retreat_r2": float(fit.rvalue**2),
                "n_years_clean": len(sub),
            }
        )
    clean = pd.DataFrame(
        rows,
        columns=[
            "glac_id",
            "retreat_rate_km2_per_year",
            "retreat_p",
            "retreat_r2",
            "n_years_clean",
        ],
    )

    rd = pd.read_csv(results_path, low_memory=False)

    # If a previous refit pass left its own outputs (and possible
    # pandas-suffixed duplicates) in the CSV, strip them all before merging.
    # Otherwise the next merge collides on suffixes (e.g. n_years_clean_x).
    drop_cols = [
        "retreat_rate_km2_per_year",
        "retreat_rate_km2_per_year_raw",
        "retreat_p",
        "retreat_r2",
        "n_years_clean",
        "coverage_filter_threshold_frac",
    ]
    drop_cols += [
        c
        for c in rd.columns
        if any(
            c.startswith(prefix) and (c.endswith("_x") or c.endswith("_y")) for prefix in drop_cols
        )
    ]

    # Preserve the *raw* (pre-refit) slope before stripping the column.
    if "retreat_rate_km2_per_year" in rd.columns:
        rd = rd.assign(retreat_rate_km2_per_year_raw=rd["retreat_rate_km2_per_year"])
    elif "retreat_rate_km2_per_year_raw" in rd.columns:
        # Already preserved on a prior run — keep it.
        pass

    merged = rd.drop(
        columns=[c for c in drop_cols if c in rd.columns and c != "retreat_rate_km2_per_year_raw"]
    )
    merged = merged.merge(clean, on="glac_id", how="inner")
    merged["coverage_filter_threshold_frac"] = threshold_frac
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Refit per-glacier slopes after coverage filtering"
    )
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--min-years", type=int, default=10)
    parser.add_argument("--regions", type=int, nargs="*", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats but don't overwrite result CSVs",
    )
    args = parser.parse_args()

    from glacier_toolkit.config import PAPER_OUT_DIR

    print(
        f"\n  Coverage filter: ice_area_km2 >= {args.threshold * 100:.0f}% of db_area; "
        f"keep glaciers with >= {args.min_years} clean years\n"
    )

    area_files = sorted(PAPER_OUT_DIR.glob("global_areas_region_*.csv"))
    if args.regions:
        want = set(args.regions)
        area_files = [f for f in area_files if int(f.stem.split("_")[-1]) in want]

    cleaned_frames = []
    for af in area_files:
        rid = int(af.stem.split("_")[-1])
        rp = PAPER_OUT_DIR / f"global_results_region_{rid:02d}.csv"
        if not rp.exists():
            # Silently skipping used to drop New Zealand from the combined table
            # whenever global_results_region_18.csv was absent. Only regions
            # outside the analysis domain may be skipped, and never quietly.
            if rid in EXCLUDED_REGIONS:
                print(f"  region {rid:02d}: skipped — {EXCLUDED_REGIONS[rid]}")
                continue
            raise FileNotFoundError(
                f"{rp} is missing but region {rid} is inside the analysis domain. "
                f"Restore it from global_results_region_{rid:02d}_raw.csv before refitting; "
                "skipping would silently delete the region from global_results_combined.csv."
            )

        raw = pd.read_csv(rp, low_memory=False)
        merged = refit_region(af, rp, threshold_frac=args.threshold, min_years=args.min_years)

        # Print summary
        sub = merged.dropna(subset=["warming_rate_c_per_decade", "retreat_rate_km2_per_year"])
        if len(sub) >= 20:
            rho_raw, _ = stats.spearmanr(
                sub["warming_rate_c_per_decade"], sub["retreat_rate_km2_per_year_raw"]
            )
            rho_clean, _ = stats.spearmanr(
                sub["warming_rate_c_per_decade"], sub["retreat_rate_km2_per_year"]
            )
            print(
                f"  region {rid:02d}: n_raw={len(raw)} -> n_clean={len(merged)}  "
                f"rho raw={rho_raw:+.3f}  clean={rho_clean:+.3f}"
            )

        cleaned_frames.append(merged)

        if not args.dry_run:
            # Backup and overwrite
            backup = PAPER_OUT_DIR / f"global_results_region_{rid:02d}_raw.csv"
            if not backup.exists():
                shutil.copy(rp, backup)
            merged.to_csv(rp, index=False)

    if cleaned_frames and not args.dry_run:
        combined = pd.concat(cleaned_frames, ignore_index=True)
        n_raw = len(combined)
        combined = deduplicate(combined, context="global_results_combined")
        assert_unique(combined, context="global_results_combined")
        combined.to_csv(PAPER_OUT_DIR / "global_results_combined.csv", index=False)
        print(
            f"\n  Saved: global_results_combined.csv  ({n_raw} rows -> {len(combined)} glaciers, "
            f"{combined['region_id'].nunique() if 'region_id' in combined.columns else '?'} regions)\n"
        )
    elif args.dry_run:
        print("\n  Dry run — no files overwritten\n")


if __name__ == "__main__":
    main()
