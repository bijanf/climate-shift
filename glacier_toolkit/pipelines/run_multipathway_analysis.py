#!/usr/bin/env python3
"""
Multi-pathway decomposition pipeline for the NC paper.

Loads the per-glacier results CSVs (the output of ``run_global``),
extracts per-glacier CRU TS precipitation trend, and runs three
complementary regressions per region:

  1. Bivariate T + P (standardised betas directly comparable)
  2. Partial Spearman ρ(T, retreat) controlling for P + topography
  3. Baron-Kenny mediation: how much of T's effect is routed via P

Outputs
-------
  per_glacier_with_precip.csv        : combined df with precip_trend_mm_per_decade
  per_region_multipathway_table.csv  : one row per region, all estimators
  per_region_multipathway_summary.json
  fig_multipathway_by_region.(pdf|png)

Usage
-----
    glacier-multipathway-analysis                       # every cached region
    glacier-multipathway-analysis --regions 6 8 11 12 16 17 18
    glacier-multipathway-analysis --refresh             # recompute precip cache
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..canonical import assert_unique, deduplicate


def _season_for(lat: float) -> list[int]:
    from glacier_toolkit.config import (
        SEASON_NH_SUMMER,
        SEASON_SH_SUMMER,
        SEASON_TROPICAL_DRY,
    )

    if abs(lat) < 23.5:
        return SEASON_TROPICAL_DRY
    return SEASON_NH_SUMMER if lat >= 0 else SEASON_SH_SUMMER


def extract_precip_trends(
    df: pd.DataFrame,
    year_start: int = 1985,
    year_end: int = 2024,
    cache_path: str | None = None,
) -> pd.DataFrame:
    """For each glacier in df, compute the precipitation trend (mm/decade).

    Returns df with an added column ``precip_trend_mm_per_decade``.
    Cached per-glacier in ``cache_path`` so reruns are cheap.
    """
    from scipy import stats

    from glacier_toolkit.analyze.precipitation_link import (
        extract_local_precipitation,
    )

    def _fast_slope_mm_per_decade(precip_df):
        """Point-estimate precipitation slope in mm/decade — no bootstrap.

        ``compute_local_precipitation_trend`` bootstraps 10k samples per
        glacier which is prohibitively slow at n=10k glaciers. We only
        need the slope for the downstream regression; CI is computed on
        the pooled result instead.
        """
        if len(precip_df) < 3:
            return float("nan")
        fit = stats.linregress(
            precip_df["year"].values.astype(float),
            precip_df["precip_mm"].values.astype(float),
        )
        return float(fit.slope * 10)

    cached = {}
    if cache_path:
        from pathlib import Path

        p = Path(cache_path)
        if p.exists() and p.stat().st_size > 0:
            try:
                prev = pd.read_csv(p)
                cached = {
                    row["glac_id"]: row["precip_trend_mm_per_decade"] for _, row in prev.iterrows()
                }
                print(f"  Precip cache: {len(cached)} glaciers already computed")
            except Exception:
                cached = {}

    precip_trends = []
    n_total = len(df)
    for i, row in df.iterrows():
        gid = row.get("glac_id")
        if gid in cached and not np.isnan(cached[gid]):
            precip_trends.append(cached[gid])
            continue

        lat = row.get("lat")
        lon = row.get("lon")
        if pd.isna(lat) or pd.isna(lon):
            precip_trends.append(np.nan)
            continue

        season = _season_for(lat)
        try:
            precip_df = extract_local_precipitation(
                lat=lat, lon=lon, season=season, year_start=year_start, year_end=year_end
            )
            slope = _fast_slope_mm_per_decade(precip_df)
        except Exception:
            slope = np.nan
        precip_trends.append(slope)

        if (i + 1) % 200 == 0:
            print(f"    precip extracted: {i + 1}/{n_total}")

        # Incremental cache write every 500 glaciers
        if cache_path and (i + 1) % 500 == 0:
            pd.DataFrame(
                {
                    "glac_id": df["glac_id"].iloc[: i + 1].values,
                    "precip_trend_mm_per_decade": precip_trends,
                }
            ).to_csv(cache_path, index=False)

    out = df.copy()
    out["precip_trend_mm_per_decade"] = precip_trends

    if cache_path:
        out[["glac_id", "precip_trend_mm_per_decade"]].to_csv(cache_path, index=False)

    return out


def _plot_multipathway(table: pd.DataFrame, output_path):
    """Three-panel figure: univariate vs partial ρ, standardised betas, mediation."""
    import matplotlib.pyplot as plt

    from glacier_toolkit.config import C_ACC, C_BG, C_COOL, C_SUB, C_TEXT, C_WARM

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.8), facecolor=C_BG)

    regions = table["region"].astype(str).tolist()
    y_pos = np.arange(len(regions))

    # Panel 1: univariate vs partial ρ
    ax1.set_facecolor(C_BG)
    ax1.barh(
        y_pos - 0.18, table["univariate_rho"], 0.35, color=C_WARM, label="univariate ρ(T, retreat)"
    )
    ax1.barh(
        y_pos + 0.18,
        table["partial_rho_T_given_controls"],
        0.35,
        color=C_COOL,
        label="partial ρ | P, topo",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(regions, color=C_TEXT, fontsize=9)
    ax1.axvline(0, color=C_SUB, lw=0.7)
    ax1.set_xlabel("Spearman ρ", color=C_TEXT)
    ax1.set_title("Does temperature coupling survive controls?", color=C_TEXT, fontsize=10)
    ax1.legend(loc="lower right", facecolor=C_BG, edgecolor=C_SUB, labelcolor=C_TEXT, fontsize=8)
    for s in ax1.spines.values():
        s.set_color(C_SUB)
    ax1.tick_params(colors=C_TEXT)

    # Panel 2: standardised betas on T vs P
    ax2.set_facecolor(C_BG)
    ax2.barh(y_pos - 0.18, table["biv_std_beta_T"], 0.35, color=C_ACC, label="β(T) standardised")
    ax2.barh(y_pos + 0.18, table["biv_std_beta_P"], 0.35, color=C_COOL, label="β(P) standardised")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(regions, color=C_TEXT, fontsize=9)
    ax2.axvline(0, color=C_SUB, lw=0.7)
    ax2.set_xlabel("Standardised β", color=C_TEXT)
    ax2.set_title("Which climate predictor dominates?", color=C_TEXT, fontsize=10)
    ax2.legend(loc="lower right", facecolor=C_BG, edgecolor=C_SUB, labelcolor=C_TEXT, fontsize=8)
    for s in ax2.spines.values():
        s.set_color(C_SUB)
    ax2.tick_params(colors=C_TEXT)

    # Panel 3: proportion mediated
    ax3.set_facecolor(C_BG)
    prop = table["proportion_mediated_by_P"].clip(-2, 2)
    ax3.barh(y_pos, prop, 0.55, color=C_ACC)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(regions, color=C_TEXT, fontsize=9)
    ax3.axvline(0, color=C_SUB, lw=0.7)
    ax3.axvline(1, color=C_SUB, lw=0.5, ls="--")
    ax3.set_xlabel("Proportion of T effect mediated by ΔP", color=C_TEXT)
    ax3.set_title("Indirect pathway: precipitation", color=C_TEXT, fontsize=10)
    for s in ax3.spines.values():
        s.set_color(C_SUB)
    ax3.tick_params(colors=C_TEXT)

    plt.tight_layout()
    fig.savefig(output_path.with_suffix(".pdf"), facecolor=C_BG, dpi=200)
    fig.savefig(output_path.with_suffix(".png"), facecolor=C_BG, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Multi-pathway climate-retreat decomposition")
    parser.add_argument("--regions", type=int, nargs="*", default=None)
    parser.add_argument("--year-start", type=int, default=1985)
    parser.add_argument("--year-end", type=int, default=2024)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore precip cache and recompute",
    )
    args = parser.parse_args()

    from glacier_toolkit.analyze.indirect_pathways import per_region_multipathway
    from glacier_toolkit.config import PAPER_OUT_DIR

    out_dir = PAPER_OUT_DIR / "multipathway"
    out_dir.mkdir(exist_ok=True, parents=True)

    # ── Load per-region results ──────────────────────────────────────────
    region_files = sorted(
        f
        for f in PAPER_OUT_DIR.glob("global_results_region_*.csv")
        if f.stem.split("_")[-1].isdigit()
    )
    if args.regions:
        wanted = set(args.regions)
        region_files = [f for f in region_files if int(f.stem.split("_")[-1]) in wanted]
    if not region_files:
        print("No per-region results found. Run glacier-global first.")
        return

    dfs = []
    for f in region_files:
        region_id = int(f.stem.split("_")[-1])
        d = pd.read_csv(f)
        if "region_id" not in d.columns:
            d["region_id"] = region_id
        dfs.append(d)
        print(f"  region {region_id:02d}: {len(d)} glaciers")
    combined = pd.concat(dfs, ignore_index=True)
    print(f"\n  Total: {len(combined)} glaciers across {len(dfs)} regions")

    # ── Extract precipitation trend per glacier ──────────────────────────
    precip_cache = out_dir / "per_glacier_precip_cache.csv"
    if args.refresh and precip_cache.exists():
        precip_cache.unlink()
    print("\n  Step A: Extract CRU TS precipitation trend per glacier ...")
    enriched = extract_precip_trends(
        combined,
        year_start=args.year_start,
        year_end=args.year_end,
        cache_path=str(precip_cache),
    )
    enriched_path = out_dir / "per_glacier_with_precip.csv"
    enriched = deduplicate(enriched, context="multipathway_enriched")
    assert_unique(enriched, context="multipathway_enriched")
    enriched.to_csv(enriched_path, index=False)

    n_valid = enriched["precip_trend_mm_per_decade"].notna().sum()
    print(f"    {n_valid}/{len(enriched)} glaciers have valid precip trend")

    # Ensure log_area column exists
    if "log_area" not in enriched.columns:
        if "rgi_area_km2" in enriched.columns:
            enriched["log_area"] = np.log(enriched["rgi_area_km2"].clip(lower=0.01))
        elif "db_area_km2" in enriched.columns:
            enriched["log_area"] = np.log(enriched["db_area_km2"].clip(lower=0.01))

    # ── Run per-region multi-pathway decomposition ───────────────────────
    print("\n  Step B: Per-region bivariate + partial + mediation ...")
    table = per_region_multipathway(enriched)
    table_path = out_dir / "per_region_multipathway_table.csv"
    table.to_csv(table_path, index=False)

    print(f"\n  Saved: {table_path}\n")
    print("  Per-region headline (n, uni ρ, partial ρ, β_T, β_P, %mediated):")
    for _, r in table.iterrows():
        print(
            f"    {str(r['region'])[:28]:28s}  n={int(r['n']):5d}  "
            f"uni ρ={r['univariate_rho']:+.3f}  "
            f"partial ρ={r['partial_rho_T_given_controls']:+.3f}  "
            f"β_T={r['biv_std_beta_T']:+.3f}  "
            f"β_P={r['biv_std_beta_P']:+.3f}  "
            f"med={r['proportion_mediated_by_P']:+.2f}"
        )

    # ── Summary JSON ─────────────────────────────────────────────────────
    summary = {
        "n_glaciers": len(enriched),
        "n_regions": int(table["region"].nunique()),
        "per_region": table.to_dict("records"),
    }
    summary_path = out_dir / "per_region_multipathway_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # ── Figure ───────────────────────────────────────────────────────────
    fig_path = out_dir / "fig_multipathway_by_region"
    try:
        _plot_multipathway(table, fig_path)
        print(f"\n  Figure: {fig_path.with_suffix('.pdf').name}")
    except Exception as exc:
        print(f"\n  Figure generation failed: {exc}")

    print(f"\n  All outputs in: {out_dir}\n")


if __name__ == "__main__":
    main()
