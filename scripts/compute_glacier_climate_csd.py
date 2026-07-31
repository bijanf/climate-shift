"""Per-glacier resilience metrics (H1 + H2) for the CRL theory.

For every glacier with annual area data (1985–2024) and a matched CRU
climate cell, this script computes — separately on the two halves
1985–2004 (*early*) and 2005–2024 (*late*) — the lag-1 autocorrelation,
variance, and Spearman correlation with annual temperature, each on
quadratic-detrended residuals.

These quantities directly evaluate the falsifiable hypotheses:

  H1 (CSD):           ΔAR1 = AR1_late − AR1_early should be > 0
                      and correlate positively with fractional area loss
  H2 (decoupling):    Δρ = ρ_late − ρ_early should be < 0 for glaciers
                      near their critical accumulation–area threshold

Coverage filter
---------------
We keep only glacier-years where ice_area_km2 ≥ 0.30 × db_area (the
existing Landsat-coverage filter used elsewhere).  A glacier must have
≥ 8 valid years in *each* half to enter the analysis.

Run
---
    python3 scripts/compute_glacier_climate_csd.py

Output
------
glacier_outputs/paper/glacier_resilience_metrics.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from glacier_toolkit.analyze import resilience as R
from glacier_toolkit.canonical import assert_unique, load_canonical_index, shard_members

ROOT = Path("/home/bijanf/Documents/climate_shift")
OUT = ROOT / "glacier_outputs" / "paper" / "glacier_resilience_metrics.csv"
CLIMATE = ROOT / "glacier_outputs" / "paper" / "global_annual_climate.parquet"
COMBINED = ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv"

YEAR_START, YEAR_END = 1985, 2024
SPLIT_YEAR = 2005  # midpoint of the 40-year window
MIN_YEARS_HALF = 8  # minimum valid years required in each half
COVERAGE_THRESHOLD = 0.30  # ice_area_km2 / db_area threshold


def _coverage_filter(df_long: pd.DataFrame) -> pd.DataFrame:
    """Drop years where Landsat coverage is < 30 % of the RGI reference area."""
    if "db_area" not in df_long.columns:
        return df_long
    valid = df_long["ice_area_km2"] >= COVERAGE_THRESHOLD * df_long["db_area"]
    return df_long[valid]


def _per_glacier_metrics(area_yr: np.ndarray, t_yr: np.ndarray) -> dict:
    """Compute the two-window resilience statistics for one glacier."""
    years = np.arange(YEAR_START, YEAR_END + 1)
    n_total = np.isfinite(area_yr).sum()
    if n_total < 2 * MIN_YEARS_HALF:
        return None

    area_resid = R.detrend(area_yr, method="poly2")

    early = years < SPLIT_YEAR
    late = ~early

    n_e = int(np.isfinite(area_resid[early]).sum())
    n_l = int(np.isfinite(area_resid[late]).sum())
    if n_e < MIN_YEARS_HALF or n_l < MIN_YEARS_HALF:
        return None

    ar1_e = R.ar1(area_resid[early])
    ar1_l = R.ar1(area_resid[late])
    var_e = R.variance(area_resid[early])
    var_l = R.variance(area_resid[late])

    # Pettitt regime-shift on the raw (un-detrended) area series
    pet = R.regime_shift_pettitt(area_yr)
    rs_year = int(years[~np.isnan(area_yr)][pet.change_idx]) if pet.change_idx >= 0 else -1

    out = {
        "ar1_early": ar1_e,
        "ar1_late": ar1_l,
        "delta_ar1": (ar1_l - ar1_e) if np.isfinite(ar1_e + ar1_l) else np.nan,
        "var_early": var_e,
        "var_late": var_l,
        "delta_var_log": (
            np.log(var_l / var_e)
            if np.isfinite(var_e + var_l) and var_e > 0 and var_l > 0
            else np.nan
        ),
        "n_years_early": n_e,
        "n_years_late": n_l,
        "regime_shift_year": rs_year,
        "regime_shift_p": pet.p_value,
    }

    # Boers 2021 statistic: Kendall τ on the rolling AR1 trajectory
    _, ar1_traj = R.rolling_ar1(area_resid, window=10, step=1)
    tau, p = R.csd_kendall_tau(ar1_traj)
    out["ar1_kendall_tau"] = tau
    out["ar1_kendall_p"] = p

    # H2 — climate decoupling.  Spearman of detrended area against detrended
    # temperature in each half.
    if t_yr is not None and np.isfinite(t_yr).sum() >= 2 * MIN_YEARS_HALF:
        t_resid = R.detrend(t_yr, method="poly2")
        for name, mask in (("early", early), ("late", late)):
            a = area_resid[mask]
            tt = t_resid[mask]
            ok = np.isfinite(a) & np.isfinite(tt)
            if ok.sum() >= MIN_YEARS_HALF:
                rho, p_rho = _safe_spearman(a[ok], tt[ok])
                out[f"rho_climate_{name}"] = rho
                out[f"p_climate_{name}"] = p_rho
            else:
                out[f"rho_climate_{name}"] = np.nan
                out[f"p_climate_{name}"] = np.nan
        if np.isfinite(out.get("rho_climate_early", np.nan) + out.get("rho_climate_late", np.nan)):
            out["delta_rho"] = out["rho_climate_late"] - out["rho_climate_early"]
        else:
            out["delta_rho"] = np.nan
    else:
        for name in ("early", "late"):
            out[f"rho_climate_{name}"] = np.nan
            out[f"p_climate_{name}"] = np.nan
        out["delta_rho"] = np.nan

    return out


def _safe_spearman(a, b):
    from scipy import stats

    if len(a) < 4:
        return np.nan, np.nan
    res = stats.spearmanr(a, b)
    return float(res.correlation), float(res.pvalue)


def _build_year_array(df_one_glacier: pd.DataFrame) -> np.ndarray:
    """Return a (40,) float array aligned to years 1985..2024 (NaN where missing)."""
    yrs = df_one_glacier["year"].astype(int).to_numpy()
    vals = df_one_glacier["ice_area_km2"].astype(float).to_numpy()
    out = np.full(YEAR_END - YEAR_START + 1, np.nan)
    keep = (yrs >= YEAR_START) & (yrs <= YEAR_END)
    out[yrs[keep] - YEAR_START] = vals[keep]
    return out


def _build_climate_year_array(df_one_glacier_climate: pd.DataFrame) -> np.ndarray:
    yrs = df_one_glacier_climate["year"].astype(int).to_numpy()
    vals = df_one_glacier_climate["t_mean_C"].astype(float).to_numpy()
    out = np.full(YEAR_END - YEAR_START + 1, np.nan)
    keep = (yrs >= YEAR_START) & (yrs <= YEAR_END)
    out[yrs[keep] - YEAR_START] = vals[keep]
    return out


def main():
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] loading climate parquet …")
    clim = pd.read_parquet(CLIMATE)
    clim = clim[["glac_id", "year", "t_mean_C"]]
    clim_by_glac = {gid: g for gid, g in clim.groupby("glac_id")}
    print(f"  climate available for {len(clim_by_glac):,} glaciers")

    print(f"[{time.strftime('%H:%M:%S')}] loading combined summary …")
    combined = pd.read_csv(
        COMBINED,
        usecols=[
            "glac_id",
            "lat",
            "lon",
            "glacier_region",
            "region_id",
            "ice_area_1990",
            "ice_area_2024",
            "retreat_rate_km2_per_year",
            "warming_rate_c_per_decade",
            "rgi_area_km2",
        ],
    )
    # Region labels must NOT be taken from this summary. `glacier_region` here is
    # whichever shard the glacier was first seen in, which disagreed with the
    # loop's `region_id` on 29% of rows (defect B). Both labels now come from the
    # canonical index below; the summary supplies geometry and rates only.
    combined = combined.drop_duplicates(subset="glac_id", keep="first")
    combined = combined.drop(columns=[c for c in ("glacier_region", "region_id") if c in combined])
    by_glac_summary = combined.set_index("glac_id").to_dict("index")
    print(f"  combined summary for {len(by_glac_summary):,} glaciers")

    index = load_canonical_index()
    labels = index.set_index("glac_id")[["rgi_o1_region", "glacier_region"]].to_dict("index")
    print(f"  canonical index: {len(index):,} glaciers, {int(index['in_domain'].sum()):,} in domain")

    region_files = sorted((ROOT / "glacier_outputs" / "paper").glob("global_areas_region_*.csv"))
    print(f"[{time.strftime('%H:%M:%S')}] {len(region_files)} region area CSVs")

    rows = []
    for rf in region_files:
        rid = int(rf.stem.split("_")[-1])
        # Every in-domain glacier belongs to exactly one shard, so this visits
        # each glacier once instead of recomputing HMA boundary glaciers three
        # times (defect A) — and it drops the out-of-domain leakage (rule R2).
        members = shard_members(rid)
        if not members:
            print(f"  region {rid:02d}: no in-domain glaciers, skipping", flush=True)
            continue

        print(f"  region {rid:02d}: reading {rf.name} …", flush=True)
        df = pd.read_csv(rf, usecols=["glac_id", "year", "ice_area_km2", "db_area"])
        df = df.dropna(subset=["glac_id", "year", "ice_area_km2"])
        df = df[df["glac_id"].isin(members)]
        df = df[(df["year"] >= YEAR_START) & (df["year"] <= YEAR_END)]
        df = _coverage_filter(df)

        n_g = df["glac_id"].nunique()
        print(f"    {n_g:,} of {len(members):,} canonical glaciers pass coverage", flush=True)

        for gid, g in df.groupby("glac_id"):
            area_arr = _build_year_array(g)
            if np.isfinite(area_arr).sum() < 2 * MIN_YEARS_HALF:
                continue
            clim_df = clim_by_glac.get(gid)
            t_arr = _build_climate_year_array(clim_df) if clim_df is not None else None
            metrics = _per_glacier_metrics(area_arr, t_arr)
            if metrics is None:
                continue
            metrics["glac_id"] = gid
            # Rule R1: both labels come from the canonical index, never from the
            # shard the glacier happened to be read from, and never from a
            # keep="first" summary join.
            lab = labels[gid]
            metrics["region_id"] = int(lab["rgi_o1_region"])
            metrics["glacier_region"] = lab["glacier_region"]
            sm = by_glac_summary.get(gid, {})
            metrics["lat"] = sm.get("lat", np.nan)
            metrics["lon"] = sm.get("lon", np.nan)
            metrics["ice_area_1990"] = sm.get("ice_area_1990", np.nan)
            metrics["ice_area_2024"] = sm.get("ice_area_2024", np.nan)
            metrics["retreat_rate_km2_per_year"] = sm.get("retreat_rate_km2_per_year", np.nan)
            metrics["warming_rate_c_per_decade"] = sm.get("warming_rate_c_per_decade", np.nan)
            metrics["rgi_area_km2"] = sm.get("rgi_area_km2", np.nan)
            # Compute fractional loss (cumulative 1990 → 2024)
            base = sm.get("ice_area_1990", np.nan)
            cur = sm.get("ice_area_2024", np.nan)
            if np.isfinite(base) and base > 0 and np.isfinite(cur):
                metrics["frac_loss"] = 1.0 - (cur / max(base, 0.01))
            else:
                metrics["frac_loss"] = np.nan
            rows.append(metrics)

    print(f"[{time.strftime('%H:%M:%S')}] assembling output table …")
    out = pd.DataFrame(rows)
    out = out[
        [
            "glac_id",
            "region_id",
            "glacier_region",
            "lat",
            "lon",
            "ice_area_1990",
            "ice_area_2024",
            "frac_loss",
            "retreat_rate_km2_per_year",
            "warming_rate_c_per_decade",
            "rgi_area_km2",
            "ar1_early",
            "ar1_late",
            "delta_ar1",
            "var_early",
            "var_late",
            "delta_var_log",
            "ar1_kendall_tau",
            "ar1_kendall_p",
            "rho_climate_early",
            "rho_climate_late",
            "delta_rho",
            "p_climate_early",
            "p_climate_late",
            "regime_shift_year",
            "regime_shift_p",
            "n_years_early",
            "n_years_late",
        ]
    ]
    assert_unique(out, context="glacier_resilience_metrics")
    out.to_csv(OUT, index=False)
    print(f"  wrote {OUT}  ({len(out):,} glaciers)")
    print(f"  elapsed: {time.time() - t0:.1f} s")

    # ── headline diagnostics ─────────────────────────────────────────
    print("\n=== Headline diagnostics ===")
    finite_dar1 = out["delta_ar1"].notna().sum()
    print(f"glaciers with finite ΔAR1: {finite_dar1:,}")
    print(
        f"  ΔAR1 > 0:  {(out['delta_ar1'] > 0).sum():,} ({100 * (out['delta_ar1'] > 0).mean():.1f} %)"
    )
    print(f"  ΔAR1 mean: {out['delta_ar1'].mean():+.4f}, median: {out['delta_ar1'].median():+.4f}")
    print(f"\nglaciers with finite Δρ: {out['delta_rho'].notna().sum():,}")
    print(
        f"  Δρ < 0:    {(out['delta_rho'] < 0).sum():,} ({100 * (out['delta_rho'] < 0).mean():.1f} %)"
    )
    print(f"  Δρ mean:   {out['delta_rho'].mean():+.4f}")
    print(
        f"\nKendall τ on rolling AR1: significant rise (p<0.05, τ>0): "
        f"{((out['ar1_kendall_tau'] > 0) & (out['ar1_kendall_p'] < 0.05)).sum():,}"
    )

    print("\nBy region (count / mean ΔAR1 / mean Δρ):")
    for reg, g in out.groupby("glacier_region"):
        n = len(g)
        dar1 = g["delta_ar1"].mean()
        drho = g["delta_rho"].mean()
        floss = g["frac_loss"].mean()
        print(
            f"  {reg:<24s}  n={n:>5d}  ΔAR1={dar1:+.3f}  Δρ={drho:+.3f}  meanLoss={100 * floss:.1f}%"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
