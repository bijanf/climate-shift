#!/usr/bin/env python3
"""Stage A / A1.2b — is the size gradient in fractional area loss real, or regional?

main_sciadv.tex:212-216 makes a model-free claim:

    "The binned medians show the same contrast without a model: fractional area
     loss rates steepen monotonically with glacier size --- from -0.25 % yr^-1
     for 1--1.5 km^2 glaciers to -0.5 % yr^-1 above 20 km^2 ..."

Fig. 3B computes that gradient by pooling all 15 regions with no region
control (scripts/make_fig3_drivers.py:161-162). But the same fractional rate,
regressed on log-area *with region fixed effects*, gives a standardised
log-area coefficient of -0.00003 -- smaller than every region dummy and
smaller than the warming coefficient (A1.2, spec S3).

Glacier size is strongly confounded with region: the large ice bodies sit in
the Arctic, the small ones in High Mountain Asia. A pooled size gradient can
therefore be a between-region composition effect and nothing more.

This script computes the binned medians three ways -- pooled (reproducing
Fig. 3B), within each region separately, and after removing the region mean
from both variables -- using the manuscript's own definition of the fractional
rate, ``retreat_rate_km2_per_year / db_area_km2 * 100``.

Output: glacier_outputs/stage_a/a1_2b_size_gradient.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glacier_toolkit.canonical import assert_unique  # noqa: E402

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a1_2b_size_gradient.json"

# The manuscript's own bin edges, from main:213-216.
MS_BINS = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, np.inf]
MS_LABELS = ["1-1.5", "1.5-2", "2-3", "3-5", "5-10", "10-20", ">20"]

MIN_PER_BIN = 30


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def binned(df: pd.DataFrame, value: str = "frac_rate_pct_yr") -> list[dict]:
    out = []
    cut = pd.cut(df["db_area_km2"], bins=MS_BINS, labels=MS_LABELS, right=False)
    for label in MS_LABELS:
        g = df.loc[cut == label, value].dropna()
        if len(g) < MIN_PER_BIN:
            out.append({"bin_km2": label, "n": int(len(g)), "median": None})
            continue
        out.append(
            {
                "bin_km2": label,
                "n": int(len(g)),
                "median": float(np.median(g)),
                "q25": float(np.percentile(g, 25)),
                "q75": float(np.percentile(g, 75)),
            }
        )
    return out


def monotone_decreasing(medians: list[float | None]) -> bool:
    vals = [m for m in medians if m is not None]
    return all(b <= a for a, b in zip(vals, vals[1:]))


def spearman(df: pd.DataFrame, x: str, y: str) -> dict:
    sub = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 30:
        return {"n": int(len(sub)), "rho": None, "p": None}
    rho, p = stats.spearmanr(sub[x], sub[y])
    return {"n": int(len(sub)), "rho": float(rho), "p": float(p)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    assert_unique(df, context="a1_2b combined")

    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df[np.isfinite(df["frac_rate_pct_yr"])].copy()

    # Fig. 3B clips the response to its 1st-99th percentile before binning.
    ylo, yhi = np.percentile(df["frac_rate_pct_yr"], [1, 99])
    df = df[(df["frac_rate_pct_yr"] >= ylo) & (df["frac_rate_pct_yr"] <= yhi)].copy()
    print(f"[a1.2b] {len(df):,} glaciers after the Fig. 3B 1-99% clip")

    # ---- 1. Pooled: reproduces Fig. 3B -----------------------------------
    pooled = binned(df)
    print("\n[a1.2b] POOLED across all regions (the manuscript's Fig. 3B):")
    for row in pooled:
        m = row["median"]
        print(f"    {row['bin_km2']:>7s} km2  n={row['n']:6d}  median = "
              + (f"{m:+.3f} %/yr" if m is not None else "(too few)"))
    pooled_monotone = monotone_decreasing([r["median"] for r in pooled])
    print(f"    monotonically steepening? {pooled_monotone}")
    pooled_rho = spearman(df, "db_area_km2", "frac_rate_pct_yr")
    print(f"    Spearman rho(area, frac rate) = {pooled_rho['rho']:+.4f}  "
          f"(n = {pooled_rho['n']:,}, p = {pooled_rho['p']:.3g})")

    # ---- 2. Within each region separately --------------------------------
    print("\n[a1.2b] WITHIN each region:")
    per_region = {}
    n_monotone = 0
    n_tested = 0
    for region, g in df.groupby("glacier_region"):
        b = binned(g)
        rho = spearman(g, "db_area_km2", "frac_rate_pct_yr")
        filled = [r["median"] for r in b if r["median"] is not None]
        mono = monotone_decreasing([r["median"] for r in b]) if len(filled) >= 3 else None
        if mono is not None:
            n_tested += 1
            n_monotone += int(mono)
        per_region[region] = {"bins": b, "spearman": rho, "monotone_steepening": mono,
                              "n_bins_filled": len(filled)}
        flag = "monotone" if mono else ("not monotone" if mono is False else "too few bins")
        print(f"    {region:<26s} n={rho['n']:6d}  rho={rho['rho']:+.4f} "
              f"p={rho['p']:.2g}  {flag}")
    print(f"    -> monotonically steepening in {n_monotone} of {n_tested} testable regions")

    # ---- 3. Region-demeaned (within-region size effect, pooled) -----------
    dm = df.copy()
    dm["log_area"] = np.log10(dm["db_area_km2"])
    dm["log_area_dm"] = dm["log_area"] - dm.groupby("glacier_region")["log_area"].transform("mean")
    dm["frac_rate_dm"] = dm["frac_rate_pct_yr"] - dm.groupby("glacier_region")[
        "frac_rate_pct_yr"
    ].transform("mean")
    within = spearman(dm, "log_area_dm", "frac_rate_dm")
    between = (
        df.groupby("glacier_region")
        .agg(mean_log_area=("db_area_km2", lambda s: float(np.log10(s).mean())),
             median_frac_rate=("frac_rate_pct_yr", "median"))
        .reset_index()
    )
    b_rho, b_p = stats.spearmanr(between["mean_log_area"], between["median_frac_rate"])

    print("\n[a1.2b] WITHIN vs BETWEEN decomposition:")
    print(f"    within-region  (region-demeaned, glacier level, n = {within['n']:,}): "
          f"rho = {within['rho']:+.4f}  p = {within['p']:.3g}")
    print(f"    between-region (15 regional means):                       "
          f"rho = {b_rho:+.4f}  p = {b_p:.3g}")

    summary = {
        "provenance": {
            "script": "scripts/stage_a/a1_2b_size_gradient.py",
            "git_sha": git_sha(),
            "input_table": "glacier_outputs/paper/global_results_combined.csv",
            "response": "retreat_rate_km2_per_year / db_area_km2 * 100  (Fig. 3B definition)",
            "n_after_1_99_clip": int(len(df)),
        },
        "manuscript_claim": {
            "line": "main_sciadv.tex:212-216",
            "text": ("fractional area loss rates steepen monotonically with glacier size "
                     "--- from -0.25 %/yr for 1-1.5 km2 glaciers to -0.5 %/yr above 20 km2"),
        },
        "pooled": {"bins": pooled, "monotone_steepening": pooled_monotone,
                   "spearman": pooled_rho},
        "per_region": per_region,
        "n_regions_monotone": n_monotone,
        "n_regions_testable": n_tested,
        "within_region_demeaned": within,
        "between_region": {"rho": float(b_rho), "p": float(b_p), "n": int(len(between))},
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
