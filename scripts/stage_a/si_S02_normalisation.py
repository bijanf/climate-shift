#!/usr/bin/env python3
"""Supplementary Sect. S2 — size normalisation, the coverage filter, polygon vintage.

Everything this script computes is needed by paper/si_sections/S02_normalisation.tex
and is NOT already archived under glacier_outputs/stage_a/.  Specifically:

  (1) the distribution of ``n_years_clean`` in the shipped analysis table and in
      the matched sample (the Methods state a >= 25-year rule; the filter that
      ran used 10 -- see NUMBERS_LEDGER row 18 and a1_5_coverage_sensitivity.json);

  (2) bootstrap confidence intervals on the LINEAR R^2 at each point of the
      min_years grid.  a1_5_coverage_sensitivity.json archives rho with a CI but
      R^2 as a bare point estimate;

  (3) the regional composition of the matched sample at each grid point, which is
      what makes the non-monotonicity at min_years = 35 compositional rather than
      physical (ledger row 20 quotes 22.1% -> 6.3% and 34.5% -> 71.7% without
      archiving the underlying shares);

  (4) the unnormalised / size-normalised comparison table, on the current
      deduplicated matched set and on the superseded pre-deduplication snapshot,
      including the RGI-denominator variants and the winsorised control.  The old
      SI Sect. S2 published this table with no archived provenance.

Reads only glacier_outputs/paper/ and glacier_outputs/paper_prededup_2026-07-28/.
Writes glacier_outputs/stage_a/si_S02_normalisation.json.  No manuscript source is
read or written.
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
PREDEDUP = ROOT / "glacier_outputs" / "paper_prededup_2026-07-28"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "si_S02_normalisation.json"

COMBINED = PAPER / "global_results_combined.csv"
MATCHED = PAPER / "validation" / "hugonnet_matched.csv"
MATCHED_PRE = PREDEDUP / "validation" / "hugonnet_matched.csv"

MIN_YEARS_GRID = [10, 15, 20, 25, 30, 35]
STATED_IN_METHODS = 25
ACTUALLY_RAN = 10
N_BOOT = 2_000
SEED = 42


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()


def boot_ci(x, y, rng, fn, n_boot=N_BOOT):
    """Percentile bootstrap CI for fn(x, y), resampling glacier pairs."""
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        j = idx[i]
        vals[i] = fn(x[j], y[j])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _r2(x, y):
    return float(stats.linregress(x, y).rvalue ** 2)


def _rho(x, y):
    return float(stats.spearmanr(x, y).statistic)


def _pearson(x, y):
    return float(stats.pearsonr(x, y).statistic)


def load_matched(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    db = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / db * 100.0
    if "rgi_area_km2" in df.columns:
        rgi = df["rgi_area_km2"].where(df["rgi_area_km2"] > 0)
        df["frac_rate_rgi_pct_yr"] = df["retreat_rate_km2_per_year"] / rgi * 100.0
    df = df[np.isfinite(df["dmdtda"])].copy()
    return df


def winsorise(a: np.ndarray, p: float = 0.01) -> np.ndarray:
    lo, hi = np.percentile(a, [100 * p, 100 * (1 - p)])
    return np.clip(a, lo, hi)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------------------------- (1)
    comb = pd.read_csv(
        COMBINED,
        usecols=["glac_id", "glacier_region", "n_years_clean", "n_years_raw",
                 "coverage_filter_threshold_frac"],
        low_memory=False,
    )
    nyc = comb["n_years_clean"].to_numpy(float)
    thresholds = sorted(comb["coverage_filter_threshold_frac"].dropna().unique())

    df = load_matched(MATCHED)
    nyc_m = df["n_years_clean"].to_numpy(float)

    def describe(a):
        return {
            "n": int(len(a)),
            "min": float(np.min(a)),
            "p05": float(np.percentile(a, 5)),
            "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)),
            "p75": float(np.percentile(a, 75)),
            "max": float(np.max(a)),
            "n_below_25": int((a < 25).sum()),
            "frac_below_25": float((a < 25).mean()),
            "frac_at_least_25": float((a >= 25).mean()),
            "n_at_exactly_10": int((a == 10).sum()),
        }

    # A residual bookkeeping defect: the record spans 40 calendar years, but a
    # few glaciers carry more than 40 clean years because duplicate glacier-years
    # survive inside a single extraction shard.
    over40 = comb[comb["n_years_clean"] > 40]
    dup_years = {
        "record_span_calendar_years": 40,
        "n_glaciers_with_n_years_clean_above_40": int(len(over40)),
        "frac_of_analysis_population": float(len(over40) / len(comb)),
        "regions_affected": {k: int(v) for k, v in
                             over40["glacier_region"].value_counts().to_dict().items()},
        "max_n_years_clean": float(np.max(nyc)),
        "n_glaciers_with_n_years_raw_above_40": int((comb["n_years_raw"] > 40).sum()),
        "worked_example": None,
    }
    try:
        ex_id = str(over40["glac_id"].iloc[0])
        ann = pd.read_csv(PAPER / "global_areas_region_03.csv",
                          usecols=["glac_id", "year"], low_memory=False)
        ex = ann[ann["glac_id"] == ex_id]
        if len(ex):
            dup_years["worked_example"] = {
                "glac_id": ex_id,
                "rows_in_shard_03": int(len(ex)),
                "unique_years_in_shard_03": int(ex["year"].nunique()),
            }
    except Exception as exc:  # pragma: no cover - diagnostic only
        dup_years["worked_example"] = {"error": repr(exc)}

    valid_years = {
        "coverage_filter_threshold_frac_values": [float(t) for t in thresholds],
        "analysis_population_48285": describe(nyc),
        "matched_sample_24941": describe(nyc_m),
        "duplicate_glacier_years": dup_years,
    }
    print("[S2] n_years_clean, analysis population:", valid_years["analysis_population_48285"])
    print("[S2] n_years_clean, matched sample:      ", valid_years["matched_sample_24941"])

    # ---------------------------------------------------------------- (2)+(3)
    grid = []
    n_full = len(df)
    for m in MIN_YEARS_GRID:
        sub = df[df["n_years_clean"] >= m]
        x = sub["frac_rate_pct_yr"].to_numpy(float)
        y = sub["dmdtda"].to_numpy(float)
        rho = _rho(x, y)
        rho_lo, rho_hi = boot_ci(x, y, rng, _rho)
        r2 = _r2(x, y)
        r2_lo, r2_hi = boot_ci(x, y, rng, _r2)

        shares = (sub["glacier_region"].value_counts() / len(sub)).to_dict()
        counts = sub["glacier_region"].value_counts().to_dict()
        per_region_rho = {}
        for region, g in sub.groupby("glacier_region"):
            if len(g) < 30:
                continue
            per_region_rho[region] = _rho(
                g["frac_rate_pct_yr"].to_numpy(float), g["dmdtda"].to_numpy(float)
            )

        grid.append({
            "min_years": m,
            "n": int(len(sub)),
            "fraction_of_matched_sample": float(len(sub) / n_full),
            "spearman_rho": rho,
            "spearman_rho_ci95": [rho_lo, rho_hi],
            "linear_r_squared": r2,
            "linear_r_squared_ci95": [r2_lo, r2_hi],
            "region_counts": {k: int(v) for k, v in counts.items()},
            "region_shares": {k: float(v) for k, v in shares.items()},
            "per_region_rho": per_region_rho,
            "is_value_that_ran": m == ACTUALLY_RAN,
            "is_value_stated_in_methods": m == STATED_IN_METHODS,
        })
        print(f"[S2] min_years={m:2d}  n={len(sub):6,d}  rho={rho:+.4f} "
              f"[{rho_lo:+.4f},{rho_hi:+.4f}]  R2={r2:.4f} [{r2_lo:.4f},{r2_hi:.4f}]")

    g10 = next(g for g in grid if g["min_years"] == 10)
    g35 = next(g for g in grid if g["min_years"] == 35)
    arctic_pair = ["Greenland Periphery", "Arctic Canada South"]
    composition = {
        "note": "the min_years = 35 cell is a different sample, not a cleaner one",
        "central_asia_share_at_10": g10["region_shares"].get("Central Asia"),
        "central_asia_share_at_35": g35["region_shares"].get("Central Asia"),
        "central_asia_rho_at_10": g10["per_region_rho"].get("Central Asia"),
        "central_asia_rho_at_35": g35["per_region_rho"].get("Central Asia"),
        "two_arctic_regions": arctic_pair,
        "two_arctic_share_at_10": float(sum(g10["region_shares"].get(r, 0.0) for r in arctic_pair)),
        "two_arctic_share_at_35": float(sum(g35["region_shares"].get(r, 0.0) for r in arctic_pair)),
        "two_arctic_rho_at_10": {r: g10["per_region_rho"].get(r) for r in arctic_pair},
        "two_arctic_rho_at_35": {r: g35["per_region_rho"].get(r) for r in arctic_pair},
        "n_regions_with_rho_moving_more_than_0.05": int(sum(
            1 for r, v in g35["per_region_rho"].items()
            if r in g10["per_region_rho"] and abs(v - g10["per_region_rho"][r]) > 0.05
        )),
        "n_regions_compared": int(sum(1 for r in g35["per_region_rho"] if r in g10["per_region_rho"])),
    }
    print("[S2] composition:", json.dumps(composition, indent=1, default=float))

    # ---------------------------------------------------------------- (4)
    x_abs = df["retreat_rate_km2_per_year"].to_numpy(float)
    x_frac = df["frac_rate_pct_yr"].to_numpy(float)
    y = df["dmdtda"].to_numpy(float)

    rows = []

    def add_row(label, xx, yy, denom, note=""):
        ok = np.isfinite(xx) & np.isfinite(yy)
        xx, yy = xx[ok], yy[ok]
        r2 = _r2(xx, yy)
        lo, hi = boot_ci(xx, yy, rng, _r2)
        rows.append({
            "form": label,
            "denominator": denom,
            "n": int(len(xx)),
            "pearson_r": _pearson(xx, yy),
            "spearman_rho": _rho(xx, yy),
            "linear_r_squared": r2,
            "linear_r_squared_ci95": [lo, hi],
            "note": note,
        })
        print(f"[S2] {label:52s} n={len(xx):6,d} r={rows[-1]['pearson_r']:+.4f} "
              f"rho={rows[-1]['spearman_rho']:+.4f} R2={r2:.4f} [{lo:.4f},{hi:.4f}]")

    add_row("unnormalised area trend (km2/yr)", x_abs, y, "none")
    add_row("size-normalised (%/yr)", x_frac, y, "GLIMS db_area")
    add_row("size-normalised, RGI denominator, full matched sample",
            df["frac_rate_rgi_pct_yr"].to_numpy(float), y, "RGI rgi_area",
            "the inadmissible normaliser, shown to make the failure explicit")

    # "Matched delineations" -- the subset the old SI Table S2 used without ever
    # stating its rule.  |log2(db_area / rgi_area)| < 1 recovers n = 22,909 exactly.
    ratio_all = df["db_area_km2"].to_numpy(float) / df["rgi_area_km2"].to_numpy(float)
    matched_delin = np.isfinite(ratio_all) & (ratio_all > 0.5) & (ratio_all < 2.0)
    sub = df[matched_delin]
    add_row("size-normalised, matched delineations (GLIMS)",
            sub["frac_rate_pct_yr"].to_numpy(float), sub["dmdtda"].to_numpy(float),
            "GLIMS db_area", "0.5 < db_area/rgi_area < 2")
    add_row("size-normalised, matched delineations (RGI)",
            sub["frac_rate_rgi_pct_yr"].to_numpy(float), sub["dmdtda"].to_numpy(float),
            "RGI rgi_area", "0.5 < db_area/rgi_area < 2")

    add_row("size-normalised, winsorised at 1% (both variables)",
            winsorise(x_frac), winsorise(y), "GLIMS db_area",
            "both variables winsorised at the 1st and 99th percentiles")

    # The old SI quoted a single winsorised value, 0.0889, with no stated rule.
    winsor_grid = {}
    for p in (0.001, 0.005, 0.01, 0.02, 0.05):
        winsor_grid[f"{p:g}"] = {
            "both": _r2(winsorise(x_frac, p), winsorise(y, p)),
            "predictor_only": _r2(winsorise(x_frac, p), y),
            "response_only": _r2(x_frac, winsorise(y, p)),
        }
    print("[S2] winsorising grid:", json.dumps(winsor_grid, indent=1, default=float))

    # The pre-deduplication snapshot, for continuity with the published table.
    pre_row = None
    if MATCHED_PRE.exists():
        pre = load_matched(MATCHED_PRE)
        xp = pre["retreat_rate_km2_per_year"].to_numpy(float)
        yp = pre["dmdtda"].to_numpy(float)
        ok = np.isfinite(xp) & np.isfinite(yp)
        pre_row = {
            "form": "unnormalised area trend (km2/yr), PRE-deduplication",
            "denominator": "none",
            "n": int(ok.sum()),
            "n_rows_in_file": int(len(pre)),
            "n_unique_glac_id": int(pre["glac_id"].nunique()),
            "pearson_r": _pearson(xp[ok], yp[ok]),
            "spearman_rho": _rho(xp[ok], yp[ok]),
            "linear_r_squared": _r2(xp[ok], yp[ok]),
            "source": str(MATCHED_PRE.relative_to(ROOT)),
            "note": "superseded snapshot, reproduced only for continuity with the old SI Table S2",
        }
        print("[S2] pre-dedup:", json.dumps(pre_row, default=float))

    # Why the RGI area is inadmissible as the denominator, on the full matched set.
    rgi_area = df["rgi_area_km2"].to_numpy(float)
    finite_rgi = np.isfinite(rgi_area) & (rgi_area > 0)
    rgi_rate = df["frac_rate_rgi_pct_yr"].to_numpy(float)
    fr = rgi_rate[np.isfinite(rgi_rate)]
    fg = x_frac[np.isfinite(x_frac)]
    ratio = df["db_area_km2"].to_numpy(float)[finite_rgi] / rgi_area[finite_rgi]
    denominator_pathology = {
        "matched_delineation_rule": "0.5 < db_area_km2 / rgi_area_km2 < 2",
        "n_matched_delineations": int(matched_delin.sum()),
        "n_matched_with_finite_dmdtda": int(len(df)),
        "n_with_positive_rgi_area": int(finite_rgi.sum()),
        "n_without_rgi_area": int((~finite_rgi).sum()),
        "min_rgi_area_km2": float(np.nanmin(rgi_area[finite_rgi])),
        "min_db_area_km2": float(df["db_area_km2"].min()),
        "median_db_over_rgi": float(np.median(ratio)),
        "p99_db_over_rgi": float(np.percentile(ratio, 99)),
        "max_db_over_rgi": float(np.max(ratio)),
        "frac_db_over_rgi_ge_1.25": float((ratio >= 1.25).mean()),
        "rgi_normalised_rate_min_pct_yr": float(np.min(fr)),
        "rgi_normalised_rate_max_pct_yr": float(np.max(fr)),
        "n_rgi_normalised_rate_below_minus_100_pct_yr": int((fr < -100).sum()),
        "glims_normalised_rate_min_pct_yr": float(np.min(fg)),
        "glims_normalised_rate_max_pct_yr": float(np.max(fg)),
        "n_glims_normalised_rate_below_minus_100_pct_yr": int((fg < -100).sum()),
    }
    print("[S2] denominator pathology:", json.dumps(denominator_pathology, indent=1, default=float))

    out = {
        "provenance": {
            "script": "scripts/stage_a/si_S02_normalisation.py",
            "git_sha": git_sha(),
            "inputs": [
                str(COMBINED.relative_to(ROOT)),
                str(MATCHED.relative_to(ROOT)),
                str(MATCHED_PRE.relative_to(ROOT)) if MATCHED_PRE.exists() else None,
            ],
            "n_bootstrap": N_BOOT,
            "seed": SEED,
            "ci_method": "percentile bootstrap over glacier pairs",
            "written_for": "paper/si_sections/S02_normalisation.tex",
        },
        "valid_years": valid_years,
        "coverage_sensitivity_grid": grid,
        "composition_at_35": composition,
        "normalisation_table": rows,
        "winsorising_grid": winsor_grid,
        "normalisation_table_prededup_row": pre_row,
        "denominator_pathology": denominator_pathology,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
