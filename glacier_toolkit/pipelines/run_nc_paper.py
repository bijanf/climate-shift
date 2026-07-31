#!/usr/bin/env python3
"""
End-to-end Nature Communications paper pipeline.

Run this AFTER the regional area-computation pipelines have populated
the cache with per-region results. This pipeline:

  1. Loads all available per-region results
  2. Runs the cross-region regression (stratified by terminus type)
  3. Runs Hugonnet 2021 cross-validation (if data present)
  4. Runs multi-variate regression (controlling for size, region, terminus)
  5. Runs ERA5 supplementary analysis (if enabled)
  6. Generates all NC paper figures (F1–F9) as PDF+PNG
  7. Writes the final results table (LaTeX-ready)
  8. Outputs a JSON summary with every headline statistic

Usage:
    glacier-nc-paper
    glacier-nc-paper --era5          # also run ERA5 supplement
    glacier-nc-paper --regions 6 8 11 16 17  # specific regions
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from ..canonical import assert_unique, deduplicate


def main():
    parser = argparse.ArgumentParser(description="End-to-end Nature Communications paper pipeline")
    parser.add_argument(
        "--regions",
        type=int,
        nargs="*",
        default=None,
        help="Specific RGI regions to include (default: auto-detect from cache)",
    )
    parser.add_argument(
        "--era5",
        action="store_true",
        help="Also run ERA5 supplementary analysis (slower)",
    )
    parser.add_argument(
        "--skip-hugonnet",
        action="store_true",
        help="Skip Hugonnet cross-validation",
    )
    parser.add_argument(
        "--skip-multivariate",
        action="store_true",
        help="Skip multi-variate regression",
    )
    args = parser.parse_args()

    from glacier_toolkit.analyze.correlation import cross_glacier_regression
    from glacier_toolkit.analyze.multivariate import (
        couple_by_stratum,
        multivariate_regression,
        partial_correlation,
        prepare_for_regression,
    )
    from glacier_toolkit.config import PAPER_OUT_DIR
    from glacier_toolkit.validate.hugonnet_validation import (
        run_hugonnet_cross_validation,
    )
    from glacier_toolkit.visualize.scale_figures import (
        figure_cross_region_combined,
        figure_hugonnet_validation,
        figure_per_region_scatter_grid,
        figure_regional_boxplots,
        figure_world_map_scale,
    )

    print("\n" + "=" * 70)
    print("  NATURE COMMUNICATIONS PAPER PIPELINE")
    print("=" * 70)

    # ── Step 1: Load all available per-region results ────────────────────────
    print("\n  Step 1: Load all regional results from cache")
    cache_files = sorted(
        f
        for f in PAPER_OUT_DIR.glob("global_results_region_*.csv")
        if f.stem.split("_")[-1].isdigit()
    )
    if args.regions:
        wanted = set(args.regions)
        cache_files = [f for f in cache_files if int(f.stem.split("_")[-1]) in wanted]

    if not cache_files:
        print("  ERROR: no per-region results found in cache. Run glacier-global first.")
        return

    dfs = []
    for f in cache_files:
        region_id = int(f.stem.split("_")[-1])
        df = pd.read_csv(f)
        df["region_id"] = region_id
        dfs.append(df)
        print(f"    region {region_id:02d}: {len(df)} glaciers ({f.name})")

    combined = pd.concat(dfs, ignore_index=True)

    # Ensure RGI enrichment even for older per-region CSVs that don't have
    # rgi_id. Safe to call if already enriched — enrich_with_rgi re-merges.
    if "rgi_id" not in combined.columns or combined["rgi_id"].isna().all():
        try:
            from glacier_toolkit.acquire.rgi_stats import enrich_with_rgi

            print("  Enriching combined dataframe with RGI metadata...")
            combined = enrich_with_rgi(combined)
            n_matched = combined["rgi_id"].notna().sum()
            print(
                f"    RGI match rate: {n_matched}/{len(combined)} "
                f"({100 * n_matched / len(combined):.0f}%)"
            )
        except FileNotFoundError:
            print("  RGI stats file not found — Hugonnet validation will use centroid fallback")
        except Exception as exc:
            print(f"  RGI enrichment failed: {exc}")

    combined = deduplicate(combined, context="nc_paper_combined")
    assert_unique(combined, context="nc_paper_combined")
    combined.to_csv(PAPER_OUT_DIR / "global_results_combined.csv", index=False)
    print(f"  Combined: {len(combined)} glaciers across {len(dfs)} regions")

    # ── Step 2: Cross-region regression (the headline finding) ───────────────
    print("\n  Step 2: Cross-region regression")

    records = combined.to_dict("records")
    cross_all = cross_glacier_regression(records)
    cross_land = cross_glacier_regression(records, terminus_filter="land")
    cross_calving = cross_glacier_regression(records, terminus_filter=["marine", "lake"])

    for name, res in [
        ("ALL", cross_all),
        ("LAND-terminating", cross_land),
        ("MARINE/LAKE calving", cross_calving),
    ]:
        n = res.get("n_glaciers", 0)
        if n >= 3:
            print(f"    {name:25s} n={n:5d} ρ={res['spearman_r']:+.3f} (p={res['spearman_p']:.3g})")

    # ── Step 3: Hugonnet cross-validation ────────────────────────────────────
    hugo_stats = None
    if not args.skip_hugonnet:
        print("\n  Step 3: Hugonnet 2021 cross-validation")
        try:
            hugo_stats = run_hugonnet_cross_validation()
        except Exception as exc:
            print(f"    Hugonnet validation failed: {exc}")

    # ── Step 4: Multi-variate regression ─────────────────────────────────────
    multivar_result = None
    if not args.skip_multivariate:
        print("\n  Step 4: Multi-variate regression")
        prepped = prepare_for_regression(combined)

        # Pick only one-hot dummies (prefix "region_"), not the raw numeric
        # region_id column that run_nc_paper adds earlier — including both
        # would be perfectly collinear and blow up the standard errors.
        region_cols = [c for c in prepped.columns if c.startswith("region_") and c != "region_id"]
        # Only include numeric dummies (terminus_land, terminus_marine). Exclude
        # the raw string columns terminus_type and terminus_type_rgi, which would
        # fail the .astype(float) cast inside multivariate_regression.
        string_terminus_cols = {"terminus_type", "terminus_type_rgi"}
        terminus_cols = [
            c
            for c in prepped.columns
            if c.startswith("terminus_") and c not in string_terminus_cols
        ]
        predictors = (
            ["warming_rate_c_per_decade"]
            + (["log_area"] if "log_area" in prepped.columns else [])
            + region_cols
            + terminus_cols
        )

        multivar_result = multivariate_regression(
            prepped, "retreat_rate_km2_per_year", predictors, standardize=True
        )
        print(f"    R² = {multivar_result.get('r_squared', float('nan')):.3f}")

        warming_coef = multivar_result.get("coefficients", {}).get("warming_rate_c_per_decade", {})
        if warming_coef:
            beta = warming_coef.get("beta")
            p = warming_coef.get("p")
            beta_str = f"{beta:+.3f}" if beta is not None else "?"
            p_str = f"{p:.3g}" if p is not None else "?"
            print(f"    warming coefficient (after controls): beta={beta_str}, p={p_str}")

        # Partial correlation controlling for all covariates
        pc_covariates = (
            (["log_area"] if "log_area" in prepped.columns else []) + region_cols + terminus_cols
        )
        if pc_covariates:
            partial = partial_correlation(
                prepped,
                "warming_rate_c_per_decade",
                "retreat_rate_km2_per_year",
                pc_covariates,
                method="spearman",
            )
            print(
                f"    Partial Spearman ρ (after all controls): "
                f"{partial.get('r', float('nan')):+.3f} (p={partial.get('p', float('nan')):.3g})"
            )

        # Per-stratum coupling
        stratum_table = couple_by_stratum(
            combined,
            "warming_rate_c_per_decade",
            "retreat_rate_km2_per_year",
            "glacier_region",
        )
        stratum_table.to_csv(PAPER_OUT_DIR / "per_region_coupling_table.csv", index=False)

    # ── Step 5: Figures ──────────────────────────────────────────────────────
    print("\n  Step 5: Generate NC paper figures")
    try:
        figure_per_region_scatter_grid(combined)
    except Exception as exc:
        print(f"    per-region scatter failed: {exc}")
    try:
        figure_cross_region_combined(combined)
    except Exception as exc:
        print(f"    cross-region combined failed: {exc}")
    try:
        figure_regional_boxplots(combined)
    except Exception as exc:
        print(f"    regional boxplots failed: {exc}")
    try:
        figure_world_map_scale(combined)
    except Exception as exc:
        print(f"    world map failed: {exc}")

    # Hugonnet figure if validation ran
    if hugo_stats and hugo_stats.get("n_matched", 0) > 5:
        try:
            matched_path = PAPER_OUT_DIR / "validation" / "hugonnet_matched.csv"
            if matched_path.exists():
                matched_df = pd.read_csv(matched_path)
                figure_hugonnet_validation(matched_df, stats_dict=hugo_stats)
        except Exception as exc:
            print(f"    hugonnet validation figure failed: {exc}")

    # ── Step 6: Final summary JSON ───────────────────────────────────────────
    print("\n  Step 6: Final summary")
    summary = {
        "n_glaciers_total": len(combined),
        "n_regions": int(combined["glacier_region"].nunique()),
        "cross_all": cross_all,
        "cross_land": cross_land,
        "cross_calving": cross_calving,
        "hugonnet_validation": hugo_stats,
        "multivariate": multivar_result,
    }
    summary_path = PAPER_OUT_DIR / "nc_paper_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Saved: {summary_path}")

    print("\n" + "=" * 70)
    print("  NC PAPER PIPELINE COMPLETE")
    print(f"  Output directory: {PAPER_OUT_DIR}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
