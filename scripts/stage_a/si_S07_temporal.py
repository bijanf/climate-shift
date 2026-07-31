#!/usr/bin/env python3
"""SI Sect. S7 — temporal co-registration of the area and mass records.

Rebuilds the two numbers Supplementary Sect. S7 needs and that no archived
Stage A JSON carries in full:

  1. The headline area-mass rank correlation with the per-glacier area trend
     refitted on the geodetic overlap window only (2000-2019 inclusive, the
     span of Hugonnet et al.'s 2000-01-01 to 2020-01-01 period), against the
     full-record fit, on the full available sample and on the subset of
     glaciers fittable under every variant.

  2. The sub-period split quoted in paper/review/NUMBERS_LEDGER.csv row 37 and
     in STAGE_A_REPORT.md (1985-2002 vs 2003-2024).  Those values appear in the
     ledger and the report but in no archived JSON, so they are recomputed here
     from the raw annual series and archived.

Definitions are the production ones, not reinvented:
  coverage filter  keep glacier-year if ice_area_km2 >= 0.30 * db_area
                   (glacier_toolkit/pipelines/refit_with_coverage_filter.py:46)
  min years        10 surviving years inside the window being fitted
  fractional rate  slope_km2_per_yr / db_area * 100  (%/yr)

Each glacier is fitted from the shard copy the deduplication kept, selected via
canonical_glacier_index.kept_query_region.  Region 09 (Russian Arctic) is
outside the analysis domain and never enters a pooled statistic.

Read-only.  Writes glacier_outputs/stage_a/si_S07_temporal.json.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "si_S07_temporal.json"

COMBINED = PAPER / "global_results_combined.csv"
HUGONNET = PAPER / "validation" / "hugonnet_matched.csv"
INDEX = PAPER / "canonical_glacier_index.csv"

COVERAGE_FRAC = 0.30
MIN_YEARS = 10
EXCLUDED_REGION_IDS = {9}
N_BOOT = 2000
SEED = 20260731

# Windows fitted per glacier.  (name, first year, last year, min clean years)
WINDOWS = [
    ("full_record_1985_2024", 1900, 2100, MIN_YEARS),
    ("early_1985_2002", 1900, 2002, MIN_YEARS),
    ("late_2003_2024", 2003, 2100, MIN_YEARS),
    ("hugonnet_window_2000_2019", 2000, 2019, MIN_YEARS),
    ("L5_only_1985_1998", 1900, 1998, MIN_YEARS),
]


def ols_slope(x: np.ndarray, y: np.ndarray, min_n: int):
    """OLS slope and its standard error; NaN when undetermined."""
    n = x.size
    if n < min_n:
        return np.nan, np.nan
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if sxx <= 0:
        return np.nan, np.nan
    b = float(xc @ (y - y.mean()) / sxx)
    resid = (y - y.mean()) - b * xc
    dof = n - 2
    if dof <= 0:
        return b, np.nan
    sig2 = float(resid @ resid) / dof
    return b, float(np.sqrt(sig2 / sxx))


def rho_block(rate: np.ndarray, mass: np.ndarray, boot: bool = True) -> dict:
    a = np.asarray(rate, float)
    b = np.asarray(mass, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = int(a.size)
    if n < 30:
        return {"n": n, "spearman_rho": None, "rho_ci95": None,
                "pearson_r": None, "linear_r2": None}
    rho = float(stats.spearmanr(a, b).statistic)
    r = float(np.corrcoef(a, b)[0, 1])
    ci = None
    if boot:
        rng = np.random.default_rng(SEED)
        bs = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = rng.integers(0, n, n)
            bs[i] = stats.spearmanr(a[idx], b[idx]).statistic
        ci = [round(float(np.percentile(bs, 2.5)), 4),
              round(float(np.percentile(bs, 97.5)), 4)]
    return {"n": n, "spearman_rho": round(rho, 4), "rho_ci95": ci,
            "pearson_r": round(r, 4), "linear_r2": round(r * r, 4)}


def process_shard(path: Path, keep_ids: set) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=["glac_id", "year", "ice_area_km2", "db_area"],
        dtype={"glac_id": "str", "year": "int32",
               "ice_area_km2": "float64", "db_area": "float64"},
    )
    df = df[df["glac_id"].isin(keep_ids)]
    df = df[np.isfinite(df["ice_area_km2"]) & np.isfinite(df["db_area"])
            & (df["db_area"] > 0)]
    if df.empty:
        return pd.DataFrame()
    df = df.sort_values(["glac_id", "year"], kind="stable")

    keep = (df["ice_area_km2"] >= COVERAGE_FRAC * df["db_area"]).to_numpy()
    gid = df["glac_id"].to_numpy()
    yr = df["year"].to_numpy().astype(np.float64)
    ar = df["ice_area_km2"].to_numpy()
    db = df["db_area"].to_numpy()

    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    ends = np.r_[starts[1:], gid.size]

    rows = []
    for s, e in zip(starts, ends):
        k = keep[s:e]
        gy, ga = yr[s:e][k], ar[s:e][k]
        dba = db[s]
        rec = {"glac_id": gid[s], "db_area": dba, "n_years_clean": int(gy.size)}
        for name, lo, hi, min_n in WINDOWS:
            m = (gy >= lo) & (gy <= hi)
            b, se = ols_slope(gy[m], ga[m], min_n)
            rec[f"n_{name}"] = int(m.sum())
            rec[f"rate_{name}"] = b / dba * 100.0 if np.isfinite(b) else np.nan
            rec[f"se_{name}"] = se / dba * 100.0 if np.isfinite(se) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()

    comb = pd.read_csv(COMBINED, usecols=["glac_id", "glacier_region",
                                          "region_id", "db_area_km2"],
                       dtype={"glac_id": "str"}, low_memory=False)
    comb = comb[~comb["region_id"].isin(EXCLUDED_REGION_IDS)]
    pop = set(comb["glac_id"])

    idx = pd.read_csv(INDEX, usecols=["glac_id", "kept_query_region"],
                      dtype={"glac_id": "str"}, low_memory=False)
    idx = idx[idx["glac_id"].isin(pop)]
    shard_of = dict(zip(idx["glac_id"], idx["kept_query_region"].astype(int)))

    hug = pd.read_csv(HUGONNET, usecols=["glac_id", "dmdtda"],
                      dtype={"glac_id": "str"}, low_memory=False)
    hug = hug[np.isfinite(hug["dmdtda"])]
    mass = dict(zip(hug["glac_id"], hug["dmdtda"].astype(float)))

    frames = []
    for path in sorted(PAPER.glob("global_areas_region_*.csv")):
        rid = int(path.stem.split("_")[-1])
        keep_ids = {g for g, s in shard_of.items() if s == rid}
        if not keep_ids:
            continue
        frames.append(process_shard(path, keep_ids))
    fits = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    fits["dmdtda"] = fits["glac_id"].map(mass)
    matched = fits[np.isfinite(fits["dmdtda"])].copy()

    out = {
        "task": "SI S7 — temporal co-registration",
        "generated_by": "scripts/stage_a/si_S07_temporal.py",
        "git_sha": sha,
        "definitions": {
            "coverage_filter": "keep glacier-year if ice_area_km2 >= 0.30 * db_area",
            "min_years_in_window": MIN_YEARS,
            "fractional_rate_pct_yr": "slope_km2_per_yr / db_area * 100",
            "hugonnet_period": "2000-01-01_2020-01-01, fitted as calendar years 2000-2019",
            "shard_copy_selected_via": "canonical_glacier_index.kept_query_region",
            "regions_excluded": sorted(EXCLUDED_REGION_IDS),
            "n_boot": N_BOOT,
        },
        "population": {
            "analysis_glaciers_fitted": int(fits["glac_id"].nunique()),
            "matched_with_finite_dmdtda": int(matched.shape[0]),
        },
        "full_available_sample": {},
        "common_subset": {},
        "median_fitted_rate_pct_yr": {},
        "median_se_pct_yr": {},
        "reliability": {},
    }

    names = [w[0] for w in WINDOWS]
    for name in names:
        out["full_available_sample"][name] = rho_block(
            matched[f"rate_{name}"], matched["dmdtda"])
        col = matched[f"rate_{name}"]
        fin = np.isfinite(col)
        out["median_fitted_rate_pct_yr"][name] = round(float(np.nanmedian(col[fin])), 5)
        out["median_se_pct_yr"][name] = round(
            float(np.nanmedian(matched.loc[fin, f"se_{name}"])), 5)

    # Common subset over the four windows that carry the S7 argument.  The
    # L5-only window is deliberately excluded from the intersection: requiring
    # 10 clean years inside 1985-1998 selects a small, strongly Arctic subset.
    core = [n for n in names if n != "L5_only_1985_1998"]
    common = matched.copy()
    for name in core:
        common = common[np.isfinite(common[f"rate_{name}"])]
    out["common_subset_n"] = int(common.shape[0])
    out["common_subset_windows"] = core
    for name in names:
        out["common_subset"][name] = rho_block(common[f"rate_{name}"],
                                               common["dmdtda"], boot=False)

    all_common = matched.copy()
    for name in names:
        all_common = all_common[np.isfinite(all_common[f"rate_{name}"])]
    out["common_subset_all_windows"] = {
        "n": int(all_common.shape[0]),
        "note": "includes the L5-only window in the intersection; reported only "
                "to show how strongly that requirement selects",
        "by_window": {name: rho_block(all_common[f"rate_{name}"],
                                      all_common["dmdtda"], boot=False)
                      for name in names},
    }

    # Reliability ratio lambda_x = 1 - mean(se^2)/var(rate) for each window,
    # on the glaciers where that window is fittable.  This is the standard
    # errors-in-variables reliability, computed exactly as in A2.3.
    for name in names:
        col = matched[f"rate_{name}"].to_numpy(float)
        se = matched[f"se_{name}"].to_numpy(float)
        m = np.isfinite(col) & np.isfinite(se)
        if m.sum() < 100:
            continue
        var = float(np.var(col[m], ddof=1))
        lam = 1.0 - float(np.mean(se[m] ** 2)) / var if var > 0 else np.nan
        rho_obs = out["full_available_sample"][name]["spearman_rho"]
        out["reliability"][name] = {
            "n": int(m.sum()),
            "lambda_x": round(lam, 4),
            "observed_rho": rho_obs,
        }
    # What rho each window would show if the ONLY thing that changed relative to
    # the full-record fit were the precision of the fitted trend:
    #   rho_pred = rho_full * sqrt(lambda_window / lambda_full)
    lam_full = out["reliability"]["full_record_1985_2024"]["lambda_x"]
    rho_full = out["full_available_sample"]["full_record_1985_2024"]["spearman_rho"]
    for name, rec in out["reliability"].items():
        lam = rec["lambda_x"]
        rec["rho_predicted_from_attenuation_alone"] = (
            round(float(rho_full * np.sqrt(lam / lam_full)), 4)
            if lam > 0 and lam_full > 0 else None)

    # Per-region early/late split, for the regions the paper grades.
    per_region = []
    reg = matched.merge(comb[["glac_id", "glacier_region"]], on="glac_id", how="left")
    for rname, sub in reg.groupby("glacier_region"):
        if sub.shape[0] < 50:
            continue
        per_region.append({
            "region": rname,
            "n_matched": int(sub.shape[0]),
            "full_record": rho_block(sub["rate_full_record_1985_2024"],
                                     sub["dmdtda"], boot=False),
            "early_1985_2002": rho_block(sub["rate_early_1985_2002"],
                                         sub["dmdtda"], boot=False),
            "late_2003_2024": rho_block(sub["rate_late_2003_2024"],
                                        sub["dmdtda"], boot=False),
        })
    out["per_region_early_late"] = per_region

    # Early/late agreement of the two sub-period trends on the same glaciers.
    both = matched[np.isfinite(matched["rate_early_1985_2002"])
                   & np.isfinite(matched["rate_late_2003_2024"])]
    if both.shape[0] > 100:
        out["early_vs_late_trend_agreement"] = {
            "n": int(both.shape[0]),
            "spearman_rho": round(float(stats.spearmanr(
                both["rate_early_1985_2002"], both["rate_late_2003_2024"]).statistic), 4),
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
