"""Supplementary evidence for SI sections N2-N5 of the Science Advances paper.

Each block answers one referee objection with a computation, not an assertion:

  N2  Area-change detection limit per region, from year-to-year residual
      scatter about the fitted trend. Also states what fraction of
      glaciers have |trend| below their own region's limit — the
      denominator of the blind fraction.
  N3  Stratified re-analysis of the area-mass relationship: debris-prone
      and tidewater glaciers excluded, and by size stratum. Then regress
      the per-region Spearman rho on regional tidewater fraction, median
      size, median elevation and elevation range, to test whether region
      properties predict the coupling strength.
  N4  Temporal co-registration: repeat the headline using area trends
      fitted only on 2000-2020, matching the Hugonnet window exactly.
  N5  Functional form: LOWESS, a quadratic fit and mutual information,
      each scored by 5-fold cross-validation so the flexible fits cannot
      buy R2 with degrees of freedom. This closes off "R2 is low because
      you fitted a line to a curve" — and it sets the headline bound,
      because the cross-validated flexible R2, not the linear one, is
      the most generous honest estimate of how much of the variance in
      mass balance the area record carries.

Writes glacier_outputs/paper/si_supporting_analyses.json and prints a
referee-readable summary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
OUT_JSON = PAPER / "si_supporting_analyses.json"

MIN_REGION_N = 50
RNG = np.random.default_rng(42)


def load() -> pd.DataFrame:
    df = pd.read_csv(MATCHED, low_memory=False)
    assert_unique(df, keys=("glac_id", "period"), context="si matched")
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_area_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_area_pct_yr", "dmdtda"])
    return df[np.isfinite(df["frac_area_pct_yr"]) & np.isfinite(df["dmdtda"])].copy()


def describe(x: np.ndarray, y: np.ndarray, label: str) -> dict:
    if len(x) < 50:
        return {"label": label, "n": int(len(x))}
    r, rp = stats.pearsonr(x, y)
    rho, sp = stats.spearmanr(x, y)
    out = {
        "label": label,
        "n": int(len(x)),
        "pearson_r": float(r),
        "pearson_p": float(rp),
        "spearman_rho": float(rho),
        "spearman_p": float(sp),
        "r_squared": float(r**2),
    }
    print(
        f"  {label:<48} n={out['n']:>6,}  r={r:+.4f}  rho={rho:+.4f}  R2={r ** 2:.4f}"
    )
    return out


# ---------------------------------------------------------------- N2 ---------
def detection_limit(df: pd.DataFrame) -> dict:
    """Per-region area-trend detection limit.

    The detectable trend at 40 years is set by the standard error of the
    OLS slope, which the pipeline already reports implicitly through
    retreat_p. We invert it: for each glacier the two-sided 95% detection
    threshold on the fractional rate is |rate| * t_crit / |t_obs|, and
    t_obs follows from the reported p-value. The regional limit is the
    median over glaciers.
    """
    print("\nN2 — area-change detection limit per region")
    sub = df[(df["retreat_p"] > 0) & (df["retreat_p"] < 1)].copy()
    n_years = sub["n_years_clean"].fillna(40).clip(lower=5)
    dof = (n_years - 2).to_numpy()
    t_obs = np.abs(stats.t.isf(sub["retreat_p"].to_numpy() / 2.0, dof))
    t_crit = stats.t.isf(0.025, dof)
    with np.errstate(divide="ignore", invalid="ignore"):
        limit = np.abs(sub["frac_area_pct_yr"].to_numpy()) * t_crit / t_obs
    sub["detection_limit_pct_yr"] = limit
    sub = sub[np.isfinite(sub["detection_limit_pct_yr"])]

    rows = []
    for region, g in sub.groupby("glacier_region"):
        if len(g) < MIN_REGION_N:
            continue
        med = float(g["detection_limit_pct_yr"].median())
        below = float((g["frac_area_pct_yr"].abs() < med).mean())
        rows.append(
            {
                "region": region,
                "n": int(len(g)),
                "detection_limit_pct_yr": med,
                "fraction_below_limit": below,
            }
        )
        print(
            f"  {region:<28} n={len(g):>6,}  limit={med:.3f} %/yr  "
            f"below={100 * below:.1f}%"
        )
    return {
        "global_median_limit_pct_yr": float(sub["detection_limit_pct_yr"].median()),
        "per_region": rows,
    }


# ---------------------------------------------------------------- N3 ---------
def stratified(df: pd.DataFrame) -> dict:
    print("\nN3 — stratified re-analysis")
    out: dict = {"strata": []}
    x, y = "frac_area_pct_yr", "dmdtda"
    out["strata"].append(describe(df[x].to_numpy(), df[y].to_numpy(), "all matched glaciers"))

    if "is_tidewater" in df.columns:
        land = df[~df["is_tidewater"].astype(bool)]
        out["strata"].append(
            describe(land[x].to_numpy(), land[y].to_numpy(), "land-terminating only")
        )
    # Debris cover is not flagged in the tables; low-elevation, low-slope
    # glaciers are the debris-prone population, so we exclude that corner
    # as a proxy and say so.
    if {"slope_deg", "elevation_median_m"} <= set(df.columns):
        steep = df[(df["slope_deg"] >= 10) | (df["elevation_median_m"] >= 3000)]
        out["strata"].append(
            describe(
                steep[x].to_numpy(), steep[y].to_numpy(),
                "excl. debris-prone proxy (low slope & low elev.)",
            )
        )
    for lo, hi in [(1, 2), (2, 5), (5, 20), (20, 1e6)]:
        s = df[(df["db_area_km2"] >= lo) & (df["db_area_km2"] < hi)]
        out["strata"].append(
            describe(s[x].to_numpy(), s[y].to_numpy(), f"size stratum {lo}-{hi:g} km2")
        )

    # Do region properties predict the coupling strength?
    print("\n  Region-property regression on per-region rho:")
    rows = []
    for region, g in df.groupby("glacier_region"):
        if len(g) < MIN_REGION_N:
            continue
        rows.append(
            {
                "region": region,
                "n": int(len(g)),
                "rho": float(stats.spearmanr(g[x], g[y])[0]),
                "tidewater_fraction": float(g["is_tidewater"].astype(bool).mean())
                if "is_tidewater" in g.columns else np.nan,
                "median_area_km2": float(g["db_area_km2"].median()),
                "median_elev_m": float(g["elevation_median_m"].median())
                if "elevation_median_m" in g.columns else np.nan,
                "elev_range_m": float(
                    (g["elevation_max_m"] - g["elevation_min_m"]).median()
                ) if {"elevation_max_m", "elevation_min_m"} <= set(g.columns) else np.nan,
            }
        )
    props = pd.DataFrame(rows)
    predictors = {}
    for col in ("tidewater_fraction", "median_area_km2", "median_elev_m", "elev_range_m"):
        m = props[col].notna()
        if m.sum() >= 6:
            rho, p = stats.spearmanr(props.loc[m, col], props.loc[m, "rho"])
            predictors[col] = {"spearman_rho": float(rho), "p": float(p),
                               "n_regions": int(m.sum())}
            print(f"    rho ~ {col:<20} rho={rho:+.3f}  p={p:.3f}  "
                  f"(n={int(m.sum())} regions)")
    out["region_properties"] = props.to_dict(orient="records")
    out["region_property_predictors"] = predictors
    return out


# ---------------------------------------------------------------- N4 ---------
def coregistration(df: pd.DataFrame) -> dict:
    """Refit area trends on 2000-2020 only, matching the Hugonnet window."""
    print("\nN4 — temporal co-registration (area trend refitted on 2000-2020)")
    from glacier_toolkit.canonical import shard_members

    keep = set(df["glac_id"])
    parts = []
    for f in sorted(PAPER.glob("global_areas_region_*.csv")):
        tail = f.stem.split("_")[-1]
        if not tail.isdigit():
            continue
        members = shard_members(int(tail)) & keep
        if not members:
            continue
        a = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2"], low_memory=False)
        a = a[a["glac_id"].isin(members)]
        parts.append(a[(a["year"] >= 2000) & (a["year"] <= 2020)])
    areas = pd.concat(parts, ignore_index=True)
    areas = areas[areas["ice_area_km2"].notna() & (areas["ice_area_km2"] > 0)]

    rows = []
    for gid, g in areas.groupby("glac_id"):
        if len(g) < 10:
            continue
        fit = stats.linregress(g["year"].to_numpy(), g["ice_area_km2"].to_numpy())
        rows.append({"glac_id": gid, "slope_2000_2020": fit.slope, "p_2000_2020": fit.pvalue})
    refit = pd.DataFrame(rows)
    print(f"  refitted {len(refit):,} glaciers on the 2000-2020 window")

    merged = df.merge(refit, on="glac_id", how="inner")
    denom = merged["db_area_km2"].where(merged["db_area_km2"] > 0)
    merged["frac_2000_2020"] = merged["slope_2000_2020"] / denom * 100.0
    merged = merged[np.isfinite(merged["frac_2000_2020"])]
    full = describe(
        merged["frac_area_pct_yr"].to_numpy(), merged["dmdtda"].to_numpy(),
        "1985-2024 trend (same glaciers)",
    )
    matched = describe(
        merged["frac_2000_2020"].to_numpy(), merged["dmdtda"].to_numpy(),
        "2000-2020 trend (Hugonnet window)",
    )
    return {"n_refit": int(len(refit)), "full_window": full, "matched_window": matched}


# ---------------------------------------------------------------- N5 ---------
def functional_form(df: pd.DataFrame) -> dict:
    print("\nN5 — functional form (5-fold cross-validated)")
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x = df["frac_area_pct_yr"].to_numpy()
    y = df["dmdtda"].to_numpy()
    lo, hi = np.percentile(x, [0.5, 99.5])
    m = (x >= lo) & (x <= hi)
    x, y = x[m], y[m]

    perm = RNG.permutation(len(x))
    x, y = x[perm], y[perm]
    folds = np.array_split(np.arange(len(x)), 5)

    def cv_r2(predict) -> float:
        """Out-of-fold R2 against the training-fold mean as the null model."""
        sse = sst = 0.0
        for k in range(len(folds)):
            test = folds[k]
            train = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
            pred = predict(x[train], y[train], x[test])
            sse += float(((y[test] - pred) ** 2).sum())
            sst += float(((y[test] - y[train].mean()) ** 2).sum())
        return 1.0 - sse / sst

    def fit_poly(deg: int):
        return lambda xt, yt, xe: np.polyval(np.polyfit(xt, yt, deg), xe)

    def fit_lowess(xt, yt, xe):
        smooth = lowess(yt, xt, frac=0.3, return_sorted=True)
        return np.interp(xe, smooth[:, 0], smooth[:, 1])

    r2_lin = cv_r2(fit_poly(1))
    r2_quad = cv_r2(fit_poly(2))
    r2_lowess = cv_r2(fit_lowess)
    r2_lin_insample = float(stats.linregress(x, y).rvalue ** 2)
    mi = float(mutual_info_regression(x.reshape(-1, 1), y, random_state=42)[0])

    print(f"  CV R2 linear     = {r2_lin:.4f}  (in-sample {r2_lin_insample:.4f})")
    print(f"  CV R2 quadratic  = {r2_quad:.4f}")
    print(f"  CV R2 LOWESS     = {r2_lowess:.4f}  <-- headline bound")
    print(f"  mutual information = {mi:.4f} nats")
    return {
        "n": int(len(x)),
        "cv_folds": len(folds),
        "cv_r2_linear": r2_lin,
        "cv_r2_quadratic": r2_quad,
        "cv_r2_lowess": r2_lowess,
        "r2_linear_in_sample": r2_lin_insample,
        "mutual_information_nats": mi,
    }


def main() -> int:
    df = load()
    print(f"loaded {len(df):,} matched glaciers with finite normalised trends")
    result = {
        "n_matched": int(len(df)),
        "N2_detection_limit": detection_limit(df),
        "N3_stratified": stratified(df),
        "N4_coregistration": coregistration(df),
        "N5_functional_form": functional_form(df),
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
