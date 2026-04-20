#!/usr/bin/env python3
"""
5-year interval coupling pipeline.

Loads raw annual ice-area time series from ``global_areas_region_*.csv``
(produced by ``run_global``) and extracts per-glacier annual CRU TS
temperature. Collapses both series into non-overlapping 5-year intervals
and produces:

  1. ``interval_panel_region_<r>.csv`` — one row per (glacier, interval)
     with mean area and mean temperature. Cached per region.
  2. ``interval_panel_combined.csv`` — concatenation of all regions.
  3. ``per_interval_cross_glacier.csv`` — one row per interval giving the
     cross-glacier Spearman and OLS coupling for that interval.
  4. ``within_glacier_fixed_effects.json`` — the within-glacier fixed-
     effects estimator and the first-difference estimator.
  5. ``fig_interval_coupling.(pdf|png)`` — Spearman ρ vs interval with
     per-interval sample size, and a scatter of within-glacier anomalies.

Usage
-----
    glacier-interval-analysis                 # all cached regions
    glacier-interval-analysis --regions 6 8   # specific regions
    glacier-interval-analysis --interval 10   # 10-year windows instead
"""

from __future__ import annotations

import argparse
import json

import pandas as pd


def _extract_temp_for_glacier(lat, lon, season, year_start, year_end):
    from glacier_toolkit.analyze.climate_link import extract_local_temperature

    try:
        return extract_local_temperature(
            lat=lat,
            lon=lon,
            season=season,
            year_start=year_start,
            year_end=year_end,
        )
    except Exception:
        return pd.DataFrame(columns=["year", "temp_c"])


def _season_for(lat):
    from glacier_toolkit.config import (
        SEASON_NH_SUMMER,
        SEASON_SH_SUMMER,
        SEASON_TROPICAL_DRY,
    )

    if abs(lat) < 23.5:
        return SEASON_TROPICAL_DRY
    return SEASON_NH_SUMMER if lat >= 0 else SEASON_SH_SUMMER


def build_interval_panel_for_region(
    region_id: int,
    annual_areas_df: pd.DataFrame,
    interval_years: int = 5,
    year_start: int = 1985,
    year_end: int = 2024,
    min_years_per_interval: int = 3,
) -> pd.DataFrame:
    """Build the (glacier, interval) panel for one RGI region.

    The input ``annual_areas_df`` must have the columns produced by
    the Landsat batch pipeline: ``glac_id``, ``year``, ``ice_area_km2``,
    ``centroid_lat``, ``centroid_lon``.
    """
    from glacier_toolkit.analyze.interval_analysis import (
        couple_glacier_by_interval,
        make_intervals,
    )

    intervals = make_intervals(year_start, year_end, interval_years)

    # One row per glacier for centroid lookup
    centroids = (
        annual_areas_df.groupby("glac_id")
        .agg(lat=("centroid_lat", "first"), lon=("centroid_lon", "first"))
        .reset_index()
    )

    panels = []
    for i, row in centroids.iterrows():
        glac_id = row["glac_id"]
        lat, lon = row["lat"], row["lon"]
        if pd.isna(lat) or pd.isna(lon):
            continue
        area_df = annual_areas_df[annual_areas_df["glac_id"] == glac_id][
            ["year", "ice_area_km2"]
        ].rename(columns={"ice_area_km2": "area_km2"})
        season = _season_for(lat)
        temp_df = _extract_temp_for_glacier(lat, lon, season, year_start, year_end)
        if temp_df.empty:
            continue

        merged = couple_glacier_by_interval(
            area_df,
            temp_df,
            intervals=intervals,
            min_years_per_interval=min_years_per_interval,
        )
        if merged.empty:
            continue
        merged["glac_id"] = glac_id
        merged["region_id"] = region_id
        merged["centroid_lat"] = lat
        merged["centroid_lon"] = lon
        panels.append(merged)

        if (i + 1) % 50 == 0:
            print(f"    processed {i + 1}/{len(centroids)} glaciers")

    if not panels:
        return pd.DataFrame()
    return pd.concat(panels, ignore_index=True)


def _plot_interval_coupling(per_interval_df, within, fd, output_path):
    """Two-panel figure: (a) Spearman ρ vs interval, (b) within-glacier scatter."""
    import matplotlib.pyplot as plt

    from glacier_toolkit.config import C_ACC, C_BG, C_COOL, C_SUB, C_TEXT

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=C_BG)

    # Left: per-interval coupling
    ax1.set_facecolor(C_BG)
    if not per_interval_df.empty:
        xs = per_interval_df["interval_start"].values
        rhos = per_interval_df["spearman_r"].values
        ns = per_interval_df["n_glaciers"].values
        ax1.plot(xs, rhos, "-o", color=C_ACC, lw=2.0, ms=7, mec=C_TEXT, mew=0.8)
        for x, r, n in zip(xs, rhos, ns, strict=False):
            ax1.annotate(
                f"n={n}",
                (x, r),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
                color=C_SUB,
                fontsize=8,
            )
    ax1.axhline(0, color=C_SUB, lw=0.7, alpha=0.6)
    ax1.set_xlabel("Interval start (year)", color=C_TEXT)
    ax1.set_ylabel("Cross-glacier Spearman ρ (area vs. temp)", color=C_TEXT)
    ax1.set_title("Per-interval coupling", color=C_TEXT, fontsize=11)
    for spine in ax1.spines.values():
        spine.set_color(C_SUB)
    ax1.tick_params(colors=C_TEXT)

    # Right: within-glacier anomaly scatter
    ax2.set_facecolor(C_BG)
    ax2.text(
        0.05,
        0.92,
        f"Within-glacier slope: {within.get('slope_km2_per_c', float('nan')):+.2f} km²/°C",
        transform=ax2.transAxes,
        color=C_TEXT,
        fontsize=10,
    )
    ax2.text(
        0.05,
        0.84,
        f"Spearman ρ = {within.get('spearman_r', float('nan')):+.3f} (p={within.get('spearman_p', float('nan')):.2g})",
        transform=ax2.transAxes,
        color=C_SUB,
        fontsize=9,
    )
    ax2.text(
        0.05,
        0.76,
        f"n obs = {within.get('n_obs', 0)}, n glaciers = {within.get('n_glaciers', 0)}",
        transform=ax2.transAxes,
        color=C_SUB,
        fontsize=9,
    )
    ax2.text(
        0.05,
        0.64,
        f"First-difference slope: {fd.get('slope_km2_per_c', float('nan')):+.2f} km²/°C",
        transform=ax2.transAxes,
        color=C_COOL,
        fontsize=9,
    )
    ax2.set_title("Within-glacier fixed-effects summary", color=C_TEXT, fontsize=11)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_color(C_SUB)

    plt.tight_layout()
    fig.savefig(output_path.with_suffix(".pdf"), facecolor=C_BG, dpi=200)
    fig.savefig(output_path.with_suffix(".png"), facecolor=C_BG, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="5-year interval coupling pipeline")
    parser.add_argument("--regions", type=int, nargs="*", default=None)
    parser.add_argument("--interval", type=int, default=5, help="Interval width in years")
    parser.add_argument("--year-start", type=int, default=1985)
    parser.add_argument("--year-end", type=int, default=2024)
    parser.add_argument(
        "--min-years-per-interval",
        type=int,
        default=1,
        help="Min annual observations required in an interval (default 1 — use 3+ with annual data)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore per-region panel cache and recompute",
    )
    args = parser.parse_args()

    from glacier_toolkit.analyze.interval_analysis import (
        first_difference_regression,
        per_interval_cross_glacier_regression,
        stacked_within_glacier_regression,
    )
    from glacier_toolkit.config import PAPER_OUT_DIR

    interval_dir = PAPER_OUT_DIR / "intervals"
    interval_dir.mkdir(exist_ok=True, parents=True)

    area_files = sorted(PAPER_OUT_DIR.glob("global_areas_region_*.csv"))
    if args.regions:
        wanted = set(args.regions)
        area_files = [f for f in area_files if int(f.stem.split("_")[-1]) in wanted]

    if not area_files:
        print("No global_areas_region_*.csv files found.")
        return

    panels = []
    for f in area_files:
        region_id = int(f.stem.split("_")[-1])
        cache = interval_dir / f"interval_panel_region_{region_id:02d}.csv"
        if cache.exists() and not args.refresh:
            panel = pd.read_csv(cache)
            print(f"  region {region_id:02d}: loaded cached panel ({len(panel)} rows)")
        else:
            print(f"  region {region_id:02d}: building interval panel from {f.name}")
            annual = pd.read_csv(f)
            annual = annual[(annual["year"] >= args.year_start) & (annual["year"] <= args.year_end)]
            panel = build_interval_panel_for_region(
                region_id,
                annual,
                interval_years=args.interval,
                year_start=args.year_start,
                year_end=args.year_end,
                min_years_per_interval=args.min_years_per_interval,
            )
            if not panel.empty:
                panel.to_csv(cache, index=False)
                print(f"    saved {cache.name} ({len(panel)} rows)")
        if not panel.empty:
            panels.append(panel)

    if not panels:
        print("No interval panels built.")
        return

    combined = pd.concat(panels, ignore_index=True)
    combined_path = interval_dir / "interval_panel_combined.csv"
    combined.to_csv(combined_path, index=False)
    print(
        f"\n  Combined: {len(combined)} (glacier, interval) rows "
        f"across {combined['glac_id'].nunique()} glaciers"
    )

    # ── Per-interval cross-glacier coupling ──────────────────────────────────
    per_interval = per_interval_cross_glacier_regression(combined)
    per_interval_path = interval_dir / "per_interval_cross_glacier.csv"
    per_interval.to_csv(per_interval_path, index=False)
    print("\n  Per-interval cross-glacier Spearman ρ:")
    for _, r in per_interval.iterrows():
        print(
            f"    {int(r['interval_start'])}: ρ = {r['spearman_r']:+.3f} "
            f"(p = {r['spearman_p']:.2g}, n = {int(r['n_glaciers'])})"
        )

    # ── Within-glacier fixed effects ─────────────────────────────────────────
    within = stacked_within_glacier_regression(combined)
    fd = first_difference_regression(combined)
    summary = {"within_glacier_fixed_effects": within, "first_difference": fd}
    (interval_dir / "within_glacier_fixed_effects.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print("\n  Within-glacier fixed effects (removes size/regime):")
    print(
        f"    slope = {within.get('slope_km2_per_c', float('nan')):+.3f} km²/°C, "
        f"Spearman ρ = {within.get('spearman_r', float('nan')):+.3f} "
        f"(p = {within.get('spearman_p', float('nan')):.2g}, "
        f"n_obs = {within.get('n_obs', 0)})"
    )
    print(
        f"    First-difference slope = {fd.get('slope_km2_per_c', float('nan')):+.3f} km²/°C "
        f"(n_pairs = {fd.get('n_pairs', 0)})"
    )

    # ── Figure ───────────────────────────────────────────────────────────────
    fig_path = interval_dir / "fig_interval_coupling"
    try:
        _plot_interval_coupling(per_interval, within, fd, fig_path)
        print(f"\n  Figure saved: {fig_path.with_suffix('.pdf').name}")
    except Exception as exc:
        print(f"\n  Figure generation failed: {exc}")

    print(f"\n  All outputs in: {interval_dir}\n")


if __name__ == "__main__":
    main()
