"""WP4 sensitivity — L5-only Pettitt change-point control.

Defends the headline 2001–2003 change-point cluster against the
reviewer charge that the cluster could be a Landsat-7 SLC failure
artefact (the L7 Scan Line Corrector failed in May 2003, altering
both observation density and the cloud-mask behaviour of any
downstream pipeline that relied on L7 imagery in 2003–onwards).

Our pipeline (`glacier_toolkit/acquire/landsat.py`) prefers L5
(1984–2011) over L7 over L8/L9, so 1985–2010 imagery is L5-dominated.
We re-run the Pettitt change-point test on each glacier's annual
area series truncated to years ≤ 2010, requiring ≥ 18 valid years
in that L5-dominated window. If the change-point cluster at
2001–2003 persists in this strictly pre-L8, L5-dominated subset,
the original signal is robust to L7-SLC failure.

Outputs
-------
    glacier_outputs/paper/pettitt_l5_only.csv
    glacier_outputs/paper/pettitt_l5_only_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.analyze.resilience import regime_shift_pettitt
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "pettitt_l5_only.csv"
OUT_JSON = ROOT / "pettitt_l5_only_summary.json"

CLASSICAL_REGIONS = {
    "Greenland Periphery",
    "Arctic Canada South",
    "Arctic Canada North",
    "Southern Andes",
    "Central Europe",
    "Alaska",
    "Svalbard",
}

# Map our region IDs (1–18) to the area-file names on disk
REGION_FILES = list(ROOT.glob("global_areas_region_*.csv"))

L5_CUTOFF_YEAR = 2010  # last year of L5 clean window
MIN_VALID_YEARS = 18  # minimum coverage required for Pettitt
WINDOW_LOW, WINDOW_HIGH = 1999, 2005  # "is the change-point in this window?"


def load_all_areas() -> pd.DataFrame:
    """Concatenate per-region area parquet/csv files into a long
    glac_id × year × ice_area_km2 table.
    """
    parts = []
    for fp in sorted(REGION_FILES):
        df = pd.read_csv(fp, usecols=["glac_id", "year", "ice_area_km2"])
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    res = pd.read_csv(RES, usecols=["glac_id", "glacier_region", "regime_shift_year"])
    assert_unique(res, context="wp4 resilience metrics")
    res["is_classical"] = res["glacier_region"].isin(CLASSICAL_REGIONS)
    print(f"Loaded resilience metrics: {len(res):,}")

    areas = load_all_areas()
    print(f"Loaded global area observations: {len(areas):,}")

    # Truncate to L5-dominated window (years ≤ 2010)
    areas_l5 = areas[areas.year <= L5_CUTOFF_YEAR].copy()
    print(f"Observations in L5-dominated window (year ≤ {L5_CUTOFF_YEAR}): {len(areas_l5):,}")

    # Build per-glacier list of (years, areas) pairs in the L5 window
    grouped = areas_l5.dropna(subset=["ice_area_km2"]).groupby("glac_id")
    rows = []
    for gid, sub in grouped:
        sub = sub.sort_values("year")
        n_valid = len(sub)
        if n_valid < MIN_VALID_YEARS:
            continue
        series = sub["ice_area_km2"].values
        years = sub["year"].values
        result = regime_shift_pettitt(series)
        if not np.isfinite(result.p_value):
            continue
        cp_year = int(years[result.change_idx]) if result.change_idx is not None else np.nan
        rows.append(
            {
                "glac_id": gid,
                "cp_year_l5": cp_year,
                "cp_p_l5": float(result.p_value),
                "n_valid_l5": n_valid,
            }
        )

    out = pd.DataFrame(rows)
    out = out.merge(res, on="glac_id", how="inner")
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}  (n = {len(out):,})")

    # ── Summary statistics ───────────────────────────────────────
    classical = out[out["is_classical"] & out["cp_p_l5"].lt(0.05)]
    buffered = out[(~out["is_classical"]) & out["cp_p_l5"].lt(0.05)]
    n_classical_sig = len(classical)
    n_buffered_sig = len(buffered)

    pct_classical_in_window = classical["cp_year_l5"].between(WINDOW_LOW, WINDOW_HIGH).sum() / max(
        n_classical_sig, 1
    )
    pct_buffered_in_window = buffered["cp_year_l5"].between(WINDOW_LOW, WINDOW_HIGH).sum() / max(
        n_buffered_sig, 1
    )

    # Also compute the full-record reference using the existing
    # `regime_shift_year` from glacier_resilience_metrics
    full_classical = res.dropna(subset=["regime_shift_year"])
    full_classical = full_classical[full_classical["is_classical"]]
    pct_classical_full = full_classical["regime_shift_year"].between(
        WINDOW_LOW, WINDOW_HIGH
    ).sum() / max(len(full_classical), 1)

    summary = {
        "L5_cutoff_year": L5_CUTOFF_YEAR,
        "min_valid_years": MIN_VALID_YEARS,
        "n_glaciers_l5_pettitt": len(out),
        "n_classical_sig": int(n_classical_sig),
        "n_buffered_sig": int(n_buffered_sig),
        "pct_classical_cp_in_1999_2005_l5": float(pct_classical_in_window),
        "pct_buffered_cp_in_1999_2005_l5": float(pct_buffered_in_window),
        "pct_classical_cp_in_1999_2005_full": float(pct_classical_full),
        "median_cp_year_classical_l5": float(classical["cp_year_l5"].median()),
        "median_cp_year_classical_full": float(full_classical["regime_shift_year"].median()),
    }

    # Per-region break-down
    summary["per_region_l5"] = {}
    for region, sub in out[out["cp_p_l5"].lt(0.05)].groupby("glacier_region"):
        if len(sub) < 30:
            continue
        in_win = sub["cp_year_l5"].between(WINDOW_LOW, WINDOW_HIGH).mean()
        summary["per_region_l5"][region] = {
            "n_sig": len(sub),
            "pct_in_1999_2005": float(in_win),
            "median_cp_year": float(sub["cp_year_l5"].median()),
            "is_classical": bool(region in CLASSICAL_REGIONS),
        }

    print("\n=== L5-only Pettitt sensitivity summary ===")
    print(f"  n glaciers passing ≥ {MIN_VALID_YEARS}-yr coverage filter: {len(out):,}")
    print(f"  classical sig (p < 0.05): {n_classical_sig:,}")
    print(f"  buffered  sig (p < 0.05): {n_buffered_sig:,}")
    print(f"  pct classical cp in 1999-2005 (L5-only): {pct_classical_in_window * 100:.1f}%")
    print(f"  pct classical cp in 1999-2005 (full record): {pct_classical_full * 100:.1f}%")
    print(f"  median cp year classical (L5-only):   {classical['cp_year_l5'].median():.0f}")
    print(
        f"  median cp year classical (full):       {full_classical['regime_shift_year'].median():.0f}"
    )

    print("\nPer-region (L5-only, sig only):")
    for region, s in sorted(
        summary["per_region_l5"].items(), key=lambda kv: -kv[1]["pct_in_1999_2005"]
    ):
        flag = "C" if s["is_classical"] else "B"
        print(
            f"  [{flag}] {region:<28s}  n = {s['n_sig']:>5d}  "
            f"pct cp 1999-2005 = {s['pct_in_1999_2005'] * 100:5.1f}%  "
            f"median = {s['median_cp_year']:.0f}"
        )

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
