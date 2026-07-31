#!/usr/bin/env python3
"""Stage A / A1.5 — the coverage filter the Methods describe is not the one that ran.

main_sciadv.tex:384-386:

    "A coverage filter retained glacier-years whose classified area exceeded
     30% of the reference area and glaciers with >= 25 valid years."

The 30% is right: ``coverage_filter_threshold_frac`` is 0.30 for every row of
global_results_combined.csv. The 25 is not.
glacier_toolkit/pipelines/refit_with_coverage_filter.py:40 defaults
``min_years = 10``, the CLI default at :115 is also 10, and the minimum
``n_years_clean`` actually present in the analysis table is exactly 10 --
so 10 is the value that ran.

12,749 of the 48,285 analysed glaciers (26.4%) have fewer than the 25 valid
years the Methods claim were required. The bottom 5% have 13 or fewer.

``n_years_clean`` is not an incidental bookkeeping column. ``n_years_raw`` is
40 for the median glacier, so a low ``n_years_clean`` means the NDSI
classification returned less than 30% of the inventory area in most years --
these are the glaciers whose area trend is least constrained. Whether the
headline rank correlation survives their removal is therefore a question about
the result, not about the filter.

This sweeps min_years over the stated and actual values and recomputes the
headline area-mass statistics at each: the pooled Spearman rho, the linear R^2,
and the per-region rho spread.

Output: glacier_outputs/stage_a/a1_5_coverage_sensitivity.json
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

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a1_5_coverage_sensitivity.json"

MATCHED = PAPER / "validation" / "hugonnet_matched.csv"
COMBINED = PAPER / "global_results_combined.csv"

MIN_YEARS_GRID = [10, 15, 20, 25, 30, 35]
STATED_IN_METHODS = 25
ACTUALLY_USED = 10
MIN_REGION_N = 30
N_BOOT = 2_000
SEED = 42


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()


def boot_ci_spearman(x, y, rng, n_boot=N_BOOT):
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        j = idx[i]
        rhos[i] = stats.spearmanr(x[j], y[j]).statistic
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    comb = pd.read_csv(
        COMBINED, usecols=["glac_id", "n_years_clean", "coverage_filter_threshold_frac"],
        low_memory=False,
    )
    n_fail = int((comb["n_years_clean"] < STATED_IN_METHODS).sum())
    print(f"[a1.5] analysis table: {len(comb):,} glaciers")
    print(f"[a1.5] coverage_filter_threshold_frac values: "
          f"{sorted(comb['coverage_filter_threshold_frac'].dropna().unique())}")
    print(f"[a1.5] minimum n_years_clean present: {int(comb['n_years_clean'].min())} "
          f"(code default {ACTUALLY_USED}; Methods say {STATED_IN_METHODS})")
    print(f"[a1.5] glaciers below the Methods' stated >= {STATED_IN_METHODS} years: "
          f"{n_fail:,} ({100 * n_fail / len(comb):.1f}%)")

    df = pd.read_csv(MATCHED, low_memory=False)
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_rate_pct_yr", "dmdtda", "n_years_clean", "glacier_region"])
    df = df[np.isfinite(df["frac_rate_pct_yr"]) & np.isfinite(df["dmdtda"])].copy()
    print(f"[a1.5] matched to Hugonnet: {len(df):,} glaciers\n")

    print(f"  {'min_years':>9s} {'n':>7s} {'kept':>6s} {'rho':>8s} {'95% CI':>18s} "
          f"{'R^2':>7s} {'regions':>8s} {'rho spread':>11s}")
    rows = []
    for m in MIN_YEARS_GRID:
        sub = df[df["n_years_clean"] >= m]
        x = sub["frac_rate_pct_yr"].to_numpy(float)
        y = sub["dmdtda"].to_numpy(float)
        rho = float(stats.spearmanr(x, y).statistic)
        lo, hi = boot_ci_spearman(x, y, rng)
        lin = stats.linregress(x, y)
        r2 = float(lin.rvalue ** 2)

        per_region = {}
        for region, g in sub.groupby("glacier_region"):
            if len(g) < MIN_REGION_N:
                continue
            per_region[region] = float(
                stats.spearmanr(g["frac_rate_pct_yr"], g["dmdtda"]).statistic
            )
        vals = np.fromiter(per_region.values(), dtype=float)
        spread = float(vals.max() - vals.min()) if len(vals) else float("nan")

        marks = []
        if m == ACTUALLY_USED:
            marks.append("<- ran")
        if m == STATED_IN_METHODS:
            marks.append("<- Methods")
        print(f"  {m:>9d} {len(sub):>7,d} {100 * len(sub) / len(df):>5.1f}% "
              f"{rho:>8.4f} [{lo:+.4f}, {hi:+.4f}] {r2:>7.4f} {len(per_region):>8d} "
              f"{spread:>11.4f}  {' '.join(marks)}")

        rows.append({
            "min_years": m,
            "n": int(len(sub)),
            "fraction_of_matched_sample": float(len(sub) / len(df)),
            "spearman_rho": rho,
            "spearman_rho_ci95": [lo, hi],
            "linear_r_squared": r2,
            "n_regions_at_min_30": int(len(per_region)),
            "per_region_rho": per_region,
            "per_region_rho_spread": spread,
            "is_value_that_ran": m == ACTUALLY_USED,
            "is_value_stated_in_methods": m == STATED_IN_METHODS,
        })

    ran = next(r for r in rows if r["is_value_that_ran"])
    stated = next(r for r in rows if r["is_value_stated_in_methods"])
    print(f"\n  rho at the value that ran (>= {ACTUALLY_USED}):      "
          f"{ran['spearman_rho']:.4f}  (n = {ran['n']:,})")
    print(f"  rho at the value the Methods state (>= {STATED_IN_METHODS}): "
          f"{stated['spearman_rho']:.4f}  (n = {stated['n']:,})")
    print(f"  difference: {stated['spearman_rho'] - ran['spearman_rho']:+.4f}")

    summary = {
        "provenance": {
            "script": "scripts/stage_a/a1_5_coverage_sensitivity.py",
            "git_sha": git_sha(),
            "inputs": [str(MATCHED.relative_to(ROOT)), str(COMBINED.relative_to(ROOT))],
            "n_bootstrap": N_BOOT,
            "seed": SEED,
        },
        "filter_discrepancy": {
            "methods_line": "main_sciadv.tex:384-386",
            "methods_state_min_years": STATED_IN_METHODS,
            "code_default_min_years": ACTUALLY_USED,
            "code_location": "glacier_toolkit/pipelines/refit_with_coverage_filter.py:40,115",
            "min_n_years_clean_in_analysis_table": int(comb["n_years_clean"].min()),
            "n_analysed_glaciers": int(len(comb)),
            "n_below_stated_threshold": n_fail,
            "fraction_below_stated_threshold": float(n_fail / len(comb)),
            "threshold_frac_matches_methods": True,
        },
        "sensitivity": rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
