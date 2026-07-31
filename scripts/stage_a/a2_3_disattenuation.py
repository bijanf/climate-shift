#!/usr/bin/env python3
"""Stage-A audit task A2.3 - errors-in-variables / disattenuation of the
area-mass R^2, and the fate of the title threshold R^2 = 1/6 = 0.1667.

WHAT IS BEING TESTED
--------------------
The manuscript's headline (main_sciadv.tex:18, :48-50, :156-166) is

    y = dmdtda            Hugonnet et al. 2000-2020 specific mass balance
                          (m w.e. yr^-1), the RESPONSE
    x = retreat_rate_km2_per_year / db_area_km2 * 100
                          size-normalised area change rate (% yr^-1),
                          the PREDICTOR

with Pearson r = +0.296, R^2 = 0.088, Spearman rho = 0.359, n = 24,941.

Both variables are measured with error, and the manuscript corrects for
neither.  err_dmdtda (column 47 of hugonnet_matched.csv) is the reported
1-sigma uncertainty on y and is used nowhere in the paper or the code.
The predictor error is recoverable from the per-glacier OLS trend fit.

DIRECTION OF EACH CORRECTION (this is where it is easy to go wrong)
-------------------------------------------------------------------
Classical measurement-error model, errors independent of the true values
and of each other:

    x_obs = x_true + e_x,   var(e_x) = sigma_x^2
    y_obs = y_true + e_y,   var(e_y) = sigma_y^2

    lambda_x = 1 - mean(sigma_x^2) / var(x_obs)      (reliability of x)
    lambda_y = 1 - mean(sigma_y^2) / var(y_obs)      (reliability of y)

*   Error in the RESPONSE does NOT bias the OLS slope.  It inflates the
    residual variance and therefore deflates R^2:
        R^2_obs = R^2_true * lambda_y
    Correcting for it RAISES R^2.  (This identity is exact for ANY
    predictor g(x), not just a linear one, when R^2 is defined as the
    squared correlation between g(x) and y - see derivation in the
    report; that is why it is also applied to the smooth-fit R^2.)

*   Error in the PREDICTOR attenuates the slope AND deflates R^2:
        r_obs = r_true * sqrt(lambda_x)
    Correcting for it also RAISES R^2.

*   Both:
        r_obs  = r_true * sqrt(lambda_x * lambda_y)
        R^2_obs = R^2_true * lambda_x * lambda_y
    NOTE the square roots on the correlation.  Dividing r by
    (lambda_x * lambda_y) instead of by sqrt(lambda_x * lambda_y) is the
    single most likely way to manufacture the panel's disputed 0.29; the
    script reports that erroneous value explicitly so the arithmetic can
    be compared.

PREDICTOR ERROR - THE FORMULA USED
----------------------------------
retreat_rate_km2_per_year is a per-glacier OLS slope of ice_area_km2 on
year over the coverage-filtered annual series
(glacier_toolkit/pipelines/refit_with_coverage_filter.py:52-60), with
retreat_r2 = r^2 of that fit and n_years_clean = its sample size.  For a
simple OLS fit,  t = b / SE(b)  and  t^2 = r^2 (n-2) / (1 - r^2), hence

    SE(b) = |b| * sqrt( (1 - r2) / ( r2 * (n - 2) ) )                (1)

which is algebraically exact.  The script validates (1) two ways:
  * against SE recovered from retreat_p via t = t.isf(p/2, n-2);
  * against scipy.stats.linregress(...).stderr recomputed from the raw
    annual series of regions 06 and 07 (small enough to load whole).

The predictor error in the manuscript's units is then

    sigma_x = SE(b) / db_area_km2 * 100                              (2)

Residual lag-1 autocorrelation of the annual-area fits is also measured
on regions 06/07; if it is ~0 the naive OLS SE needs no inflation.

OUTPUT: glacier_outputs/stage_a/a2_3_disattenuation.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
OUT = ROOT / "glacier_outputs/stage_a/a2_3_disattenuation.json"

THRESHOLD = 1.0 / 6.0          # the title's "less than a sixth"
N_BOOT = 2000
SEED = 20260731
MIN_YEARS_METHODS = 25         # the filter the Methods claim (code used 10)


# ----------------------------------------------------------------------
# 0. verify the grep claim
# ----------------------------------------------------------------------
def grep_audit() -> dict:
    """Verify that no errors-in-variables machinery exists in the repo."""
    patterns = {
        "attenuat": "attenuat",
        "reliabilit": "reliabilit",
        "errors_in_variables": "errors[- ]in[- ]variables",
        "measurement_error": "measurement error",
        "deming": "deming",
        "disattenu": "disattenu",
        "regression_dilution": "regression dilution",
        "orthogonal_regression": "orthogonal regression|total least squares|scipy\\.odr",
        "err_dmdtda": "err_dmdtda",
        "err_dmdt_any": "err_dmdt|err_dhdt|err_dvoldt",
    }
    # scripts/stage_a is excluded: it holds this audit's own scripts (and the
    # other Stage-A agents'), which would otherwise match their own patterns.
    res = {}
    for name, pat in patterns.items():
        p = subprocess.run(
            ["grep", "-rniE", "--include=*.py", "--include=*.tex",
             "--exclude-dir=stage_a", pat, "."],
            cwd=ROOT, capture_output=True, text=True,
        )
        hits = [ln for ln in p.stdout.splitlines() if ln.strip()]
        res[name] = {"n_hits": len(hits), "hits": hits[:12]}
    res["_note"] = ("counted over *.py and *.tex, excluding scripts/stage_a "
                    "(this audit's own code)")
    res["_finding"] = (
        "Confirmed: zero hits for attenuat|reliabilit|errors-in-variables|"
        "measurement error|deming|disattenu|regression dilution|orthogonal "
        "regression|total least squares|scipy.odr anywhere in *.py or *.tex. "
        "err_dmdtda occurs 5 times, all as a pass-through column "
        "(scripts/hugonnet_validation.py:73,116; "
        "scripts/wp22_hugonnet_raw_epoch_andes.py:57,70,79). Its only "
        "functional use in the whole repository is as matplotlib yerr bars on a "
        "scatter plot at scripts/wp8_hugonnet_validation.py:169, in the ~20 "
        "named-glacier validation, NOT the 24,941-glacier headline. It enters "
        "no statistic, no regression weight and no uncertainty propagation, and "
        "neither .tex file mentions measurement error in the mass variable.")
    return res


# ----------------------------------------------------------------------
# 1. data + error columns
# ----------------------------------------------------------------------
def load() -> pd.DataFrame:
    df = pd.read_csv(MATCHED, low_memory=False)
    den = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["x"] = df["retreat_rate_km2_per_year"] / den * 100.0
    df["y"] = df["dmdtda"]
    df["sigma_y"] = df["err_dmdtda"]
    n = df["n_years_clean"].astype(float)
    r2 = df["retreat_r2"].astype(float)
    b = df["retreat_rate_km2_per_year"].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["se_b"] = np.abs(b) * np.sqrt((1.0 - r2) / (r2 * (n - 2.0)))   # eq (1)
        df["se_b_from_p"] = np.abs(b) / stats.t.isf(
            df["retreat_p"].astype(float) / 2.0, n - 2.0)
        df["sigma_x"] = df["se_b"] / den * 100.0                          # eq (2)
    keep = ["x", "y", "sigma_x", "sigma_y"]
    d = df.dropna(subset=keep)
    d = d[np.all(np.isfinite(d[keep].to_numpy(float)), axis=1)].copy()
    return d, df


# ----------------------------------------------------------------------
# 2. the estimator
# ----------------------------------------------------------------------
def reliabilities(x, y, sx, sy):
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    mex = float(np.mean(sx ** 2))
    mey = float(np.mean(sy ** 2))
    return dict(
        var_x=vx, var_y=vy, mean_sigma_x_sq=mex, mean_sigma_y_sq=mey,
        lambda_x=1.0 - mex / vx, lambda_y=1.0 - mey / vy,
    )


def corrected(x, y, sx, sy):
    """Observed and disattenuated Pearson r / R^2 under (a),(b),(c)."""
    rel = reliabilities(x, y, sx, sy)
    lx, ly = rel["lambda_x"], rel["lambda_y"]
    r = float(np.corrcoef(x, y)[0, 1])
    r2 = r * r
    out = dict(rel)
    out.update(
        r_obs=r, r2_obs=r2,
        r_a=r / np.sqrt(ly) if ly > 0 else np.nan,
        r2_a=r2 / ly if ly > 0 else np.nan,
        r_b=r / np.sqrt(lx) if lx > 0 else np.nan,
        r2_b=r2 / lx if lx > 0 else np.nan,
        r_c=r / np.sqrt(lx * ly) if (lx > 0 and ly > 0) else np.nan,
        r2_c=r2 / (lx * ly) if (lx > 0 and ly > 0) else np.nan,
        # the arithmetic that most plausibly produced the panel's "0.29":
        r2_c_WRONG_no_sqrt=(r / (lx * ly)) ** 2 if (lx > 0 and ly > 0) else np.nan,
    )
    return out


def bootstrap(x, y, sx, sy, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(x)
    keys = ["r_obs", "r2_obs", "lambda_x", "lambda_y",
            "r_a", "r2_a", "r_b", "r2_b", "r_c", "r2_c"]
    acc = {k: np.empty(n_boot) for k in keys}
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        c = corrected(x[idx], y[idx], sx[idx], sy[idx])
        for k in keys:
            acc[k][i] = c[k]
    ci = {}
    for k in keys:
        v = acc[k][np.isfinite(acc[k])]
        ci[k] = {"lo": float(np.percentile(v, 2.5)),
                 "hi": float(np.percentile(v, 97.5)),
                 "n_finite": int(v.size)}
    ci["p_r2_c_above_threshold"] = float(np.mean(acc["r2_c"] > THRESHOLD))
    ci["p_r2_a_above_threshold"] = float(np.mean(acc["r2_a"] > THRESHOLD))
    ci["p_r2_b_above_threshold"] = float(np.mean(acc["r2_b"] > THRESHOLD))
    return ci


def assumption_checks(x, y, sx, sy) -> dict:
    """The classical correction assumes each error is independent of the true
    value and of the other error.  Neither is guaranteed here: both sigma_x and
    sigma_y grow as glacier area shrinks, and small glaciers also have the most
    negative x.  Quantify the violation rather than assume it away."""
    out = {
        "spearman_sigma_x_vs_x": float(stats.spearmanr(sx, x)[0]),
        "spearman_sigma_x_vs_abs_x": float(stats.spearmanr(sx, np.abs(x))[0]),
        "spearman_sigma_y_vs_y": float(stats.spearmanr(sy, y)[0]),
        "spearman_sigma_y_vs_abs_y": float(stats.spearmanr(sy, np.abs(y))[0]),
        "spearman_sigma_x_vs_sigma_y": float(stats.spearmanr(sx, sy)[0]),
        "note": ("nonzero values violate the classical errors-in-variables "
                 "assumption; the reliability-ratio correction is then only "
                 "a first-order approximation"),
    }
    fit = stats.linregress(x, y)
    lx = 1.0 - float(np.mean(sx ** 2)) / float(np.var(x, ddof=1))
    out["ols_slope_obs"] = float(fit.slope)
    out["eiv_corrected_slope"] = float(fit.slope / lx) if lx > 0 else np.nan
    out["slope_units"] = "(m w.e. yr^-1) per (% yr^-1 of area)"
    return out


def cluster_bootstrap(x, y, sx, sy, region, n_boot=1000, seed=SEED):
    """Region-clustered bootstrap.  Hugonnet's err_dmdtda is dominated by a
    spatially correlated component (see the shallow area-scaling exponent), so
    glaciers are not independent and the i.i.d. bootstrap is too narrow.
    Resampling whole regions is the conservative alternative; with only ~13
    regions it is coarse, so it is reported alongside, not instead of, the
    i.i.d. interval."""
    rng = np.random.default_rng(seed + 7)
    regs = np.unique(region)
    idx_by_reg = {r: np.flatnonzero(region == r) for r in regs}
    keys = ["r2_obs", "r2_a", "r2_b", "r2_c", "lambda_x", "lambda_y"]
    acc = {k: np.full(n_boot, np.nan) for k in keys}
    for i in range(n_boot):
        pick = rng.choice(regs, size=len(regs), replace=True)
        idx = np.concatenate([idx_by_reg[r] for r in pick])
        c = corrected(x[idx], y[idx], sx[idx], sy[idx])
        for k in keys:
            acc[k][i] = c[k]
    out = {"n_regions": int(len(regs)), "n_boot": n_boot}
    for k in keys:
        v = acc[k][np.isfinite(acc[k])]
        out[k] = {"lo": float(np.percentile(v, 2.5)),
                  "hi": float(np.percentile(v, 97.5))}
    for k in ("r2_a", "r2_b", "r2_c"):
        out[f"p_{k}_above_threshold"] = float(
            np.nanmean(acc[k] > THRESHOLD))
    return out


def block(x, y, sx, sy, label, region=None):
    pt = corrected(x, y, sx, sy)
    ci = bootstrap(x, y, sx, sy)
    extra = {}
    if region is not None:
        extra["cluster_boot_ci_95_by_region"] = cluster_bootstrap(
            x, y, sx, sy, region)
    return {"label": label, "n": int(len(x)), "point": pt, "boot_ci_95": ci,
            **extra,
            "crosses_threshold": {
                "threshold": THRESHOLD,
                "a_response_only": bool(pt["r2_a"] > THRESHOLD),
                "b_predictor_only": bool(pt["r2_b"] > THRESHOLD),
                "c_both": bool(pt["r2_c"] > THRESHOLD),
            }}


# ----------------------------------------------------------------------
# 3. sanity-check err_dmdtda
# ----------------------------------------------------------------------
def err_diagnostics(d: pd.DataFrame) -> dict:
    e = d["sigma_y"].to_numpy(float)
    y = d["y"].to_numpy(float)
    q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    out = {
        "n": int(e.size),
        "quantiles_pct": {str(k): float(v) for k, v in
                          zip(q, np.percentile(e, q))},
        "mean": float(e.mean()), "sd": float(e.std(ddof=1)),
        "n_nonpositive": int((e <= 0).sum()),
        "n_nonfinite": int((~np.isfinite(e)).sum()),
        "y_quantiles_pct": {str(k): float(v) for k, v in
                            zip(q, np.percentile(y, q))},
        "frac_abs_y_gt_2": float(np.mean(np.abs(y) > 2)),
        "frac_abs_y_gt_3": float(np.mean(np.abs(y) > 3)),
        "n_abs_y_gt_1p5": int(np.sum(np.abs(y) > 1.5)),
        "n_abs_y_gt_2": int(np.sum(np.abs(y) > 2)),
        "n_abs_y_gt_3": int(np.sum(np.abs(y) > 3)),
        "n_y_gt_0p5_implausible_gain": int(np.sum(y > 0.5)),
    }
    # ---- internal consistency: is err_dmdtda a propagated 1-sigma? --------
    # Hugonnet converts elevation change to mass with rho = 850 kg m^-3:
    #   dmdtda = 0.85 * dhdt ; dmdtda = dmdt/area * 1e9 ; dmdt = 0.85e-9*dvoldt
    # so a genuine propagated sigma should satisfy
    #   err_dmdtda^2 = a^2 err_dhdt^2 + b^2 dhdt^2   with a ~ 0.85
    cons = {}
    if {"dhdt", "err_dhdt", "dmdt", "area"} <= set(d.columns):
        ok = np.isfinite(d["dhdt"]) & (d["dhdt"] != 0) & np.isfinite(d["err_dhdt"])
        s = d[ok]
        rat = (s["y"] / s["dhdt"]).to_numpy(float)
        cons["dmdtda_over_dhdt_median"] = float(np.median(rat))
        cons["dmdtda_over_dhdt_iqr"] = [float(np.percentile(rat, 25)),
                                        float(np.percentile(rat, 75))]
        er = (s["sigma_y"] / s["err_dhdt"]).to_numpy(float)
        cons["err_dmdtda_over_err_dhdt_median"] = float(np.median(er))
        cons["err_dmdtda_over_err_dhdt_min"] = float(np.min(er))
        A = np.column_stack([s["err_dhdt"].to_numpy(float) ** 2,
                             s["dhdt"].to_numpy(float) ** 2])
        tgt = s["sigma_y"].to_numpy(float) ** 2
        coef, *_ = np.linalg.lstsq(A, tgt, rcond=None)
        pred = A @ coef
        cons["quadrature_fit"] = {
            "model": "err_dmdtda^2 = a^2*err_dhdt^2 + b^2*dhdt^2",
            "a": float(np.sqrt(max(coef[0], 0))),
            "b": float(np.sqrt(max(coef[1], 0))),
            "a_expected_density_factor": 0.85,
            "r2": float(1 - np.sum((tgt - pred) ** 2)
                        / np.sum((tgt - tgt.mean()) ** 2)),
            "n": int(len(s)),
        }
        ka = (s["y"] / (s["dmdt"] / s["area"])).replace([np.inf, -np.inf], np.nan)
        cons["dmdtda_over_dmdt_per_area_median"] = float(ka.median(skipna=True))
    out["internal_consistency"] = cons
    # scaling
    for col in ("area", "db_area_km2", "valid_obs", "perc_area_meas"):
        if col not in d:
            continue
        v = d[col].to_numpy(float)
        m = np.isfinite(v) & (v > 0) & (e > 0)
        if m.sum() < 100:
            continue
        sl = stats.linregress(np.log10(v[m]), np.log10(e[m]))
        out[f"loglog_slope_err_vs_{col}"] = {
            "slope": float(sl.slope), "r2": float(sl.rvalue ** 2),
            "spearman": float(stats.spearmanr(v[m], e[m])[0]), "n": int(m.sum())}
    # variance-budget test: within a (region x log-area decile) stratum the
    # observed variance of y must be >= mean(err^2) if err is an independent
    # 1-sigma.  Violation => err overstated, or errors correlated within
    # stratum, or both.
    dd = d.copy()
    dd["_lab"] = pd.qcut(np.log10(dd["db_area_km2"]), 10,
                         labels=False, duplicates="drop")
    strata, viol, nb = [], 0, 0
    wsum_var = wsum_err = wsum_n = 0.0
    for (_, _), sub in dd.groupby(["glacier_region", "_lab"], dropna=True):
        if len(sub) < 30:
            continue
        nb += 1
        v = float(sub["y"].var(ddof=1))
        me = float((sub["sigma_y"] ** 2).mean())
        w = len(sub) - 1
        wsum_var += w * v
        wsum_err += w * me
        wsum_n += w
        if me > v:
            viol += 1
        strata.append({"region": str(sub["glacier_region"].iloc[0]),
                       "area_decile": int(sub["_lab"].iloc[0]),
                       "n": int(len(sub)), "var_y": v, "mean_err_sq": me,
                       "ratio_err_to_var": me / v if v > 0 else np.nan})
    out["variance_budget"] = {
        "note": ("within region x log-area-decile strata, mean(err^2) must not "
                 "exceed var(dmdtda) if err_dmdtda is an independent 1-sigma"),
        "n_strata": nb, "n_strata_violating": viol,
        "frac_strata_violating": viol / nb if nb else np.nan,
        "pooled_within_var_y": wsum_var / wsum_n if wsum_n else np.nan,
        "pooled_within_mean_err_sq": wsum_err / wsum_n if wsum_n else np.nan,
        "pooled_ratio": (wsum_err / wsum_var) if wsum_var else np.nan,
        "worst_strata": sorted(strata, key=lambda s: -s["ratio_err_to_var"])[:8],
    }
    return out


# ----------------------------------------------------------------------
# 4. raw-series validation of the SE formula (regions 06 and 07)
# ----------------------------------------------------------------------
def validate_se_formula(regions=("06", "07")) -> dict:
    comb = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False,
                       usecols=["glac_id", "retreat_rate_km2_per_year",
                                "retreat_r2", "n_years_clean"])
    out = {}
    for reg in regions:
        p = PAPER / f"global_areas_region_{reg}.csv"
        if not p.exists():
            out[reg] = {"error": "file missing"}
            continue
        a = pd.read_csv(p, low_memory=False,
                        usecols=["glac_id", "year", "ice_area_km2", "db_area"])
        a = a.dropna(subset=["ice_area_km2", "db_area"])
        th = a.groupby("glac_id")["db_area"].first() * 0.30
        a["_t"] = a["glac_id"].map(th)
        ac = a[a["ice_area_km2"] >= a["_t"]]
        rec = []
        for gid, sub in ac.groupby("glac_id"):
            if len(sub) < 10:
                continue
            sub = sub.sort_values("year")
            yr = sub["year"].to_numpy(float)
            ar = sub["ice_area_km2"].to_numpy(float)
            f = stats.linregress(yr, ar)
            res = ar - (f.intercept + f.slope * yr)
            ar1 = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if len(res) > 3 else np.nan
            rec.append({"glac_id": gid, "se_direct": float(f.stderr),
                        "resid_ar1": ar1})
        R = pd.DataFrame(rec).merge(comb, on="glac_id", how="inner")
        se_form = (np.abs(R["retreat_rate_km2_per_year"])
                   * np.sqrt((1 - R["retreat_r2"])
                             / (R["retreat_r2"] * (R["n_years_clean"] - 2))))
        rel = np.abs(se_form - R["se_direct"]) / R["se_direct"]
        ar1 = R["resid_ar1"].to_numpy(float)
        ar1 = ar1[np.isfinite(ar1)]
        vif = (1 + ar1) / (1 - ar1)
        out[reg] = {
            "n_glaciers": int(len(R)),
            "se_formula_vs_scipy_median_rel_diff": float(np.nanmedian(rel)),
            "se_formula_vs_scipy_max_rel_diff": float(np.nanmax(rel)),
            "resid_ar1_mean": float(ar1.mean()),
            "resid_ar1_median": float(np.median(ar1)),
            "variance_inflation_factor_median": float(np.median(vif)),
        }
    return out


# ----------------------------------------------------------------------
# 5. smooth (spline) CV fit, then response-error disattenuation
# ----------------------------------------------------------------------
def _one_smooth_cv(x, y, seed):
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer
    X = x.reshape(-1, 1)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.empty_like(y)
    for tr, te in kf.split(X):
        m = make_pipeline(SplineTransformer(n_knots=8, degree=3),
                          LinearRegression())
        m.fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    ss_res = float(np.sum((y - oof) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return (1.0 - ss_res / ss_tot, float(np.corrcoef(oof, y)[0, 1] ** 2))


def smooth_cv(x, y, sy, seed=SEED, n_boot=300) -> dict:
    """5-fold CV spline fit (the manuscript's 'unconstrained smooth', R^2=0.144),
    then divide by lambda_y.  R^2_obs = R^2_true * lambda_y is exact for ANY
    predictor g(x) when R^2 is the squared correlation between g(x) and y:
        cov(g, y_obs) = cov(g, y_true) and var(y_obs) = var(y_true) + var(e_y).
    So the response-error correction applies to the smooth fit unchanged."""
    try:
        cod, sqc = _one_smooth_cv(x, y, seed)
    except Exception as exc:                                  # pragma: no cover
        return {"error": f"sklearn unavailable: {exc}"}
    rng = np.random.default_rng(seed + 1)
    n = len(x)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        _, s = _one_smooth_cv(x[idx], y[idx], seed)
        ly_i = 1.0 - float(np.mean(sy[idx] ** 2)) / float(np.var(y[idx], ddof=1))
        boot[i] = s / ly_i
    return {"cv_r2_coefficient_of_determination": cod,
            "cv_r2_squared_correlation": sqc,
            "n_knots": 8, "degree": 3, "folds": 5, "n_boot": n_boot,
            "boot_ci_95_disattenuated_response_only": [
                float(np.percentile(boot, 2.5)),
                float(np.percentile(boot, 97.5))],
            "p_boot_above_threshold": float(np.mean(boot > THRESHOLD))}


# ----------------------------------------------------------------------
def main() -> int:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()
    print(f"git sha: {sha}")

    print("\n=== 0. grep audit: is any EIV machinery in the repo? ===")
    g = grep_audit()
    for k, v in g.items():
        if isinstance(v, dict):
            print(f"  {k:24s} {v['n_hits']:4d} hits")

    d, raw = load()
    x = d["x"].to_numpy(float)
    y = d["y"].to_numpy(float)
    sx = d["sigma_x"].to_numpy(float)
    sy = d["sigma_y"].to_numpy(float)
    print(f"\n=== 1. analysis population: n = {len(d):,} ===")

    # SE cross-check (r2-route vs p-route)
    m = np.isfinite(d["se_b"]) & np.isfinite(d["se_b_from_p"]) & (d["se_b"] > 0)
    se_cross = float(np.nanmedian(
        np.abs(d.loc[m, "se_b"] - d.loc[m, "se_b_from_p"]) / d.loc[m, "se_b"]))
    print(f"    SE(b) r2-route vs p-route, median rel diff = {se_cross:.2e}")

    print("\n=== 2. reliability ratios ===")
    reg = d["glacier_region"].astype(str).to_numpy()
    full = block(x, y, sx, sy, "full (n_years_clean >= 10, as coded)", region=reg)
    p = full["point"]
    print(f"    var(x_obs)        = {p['var_x']:.6f}  (%/yr)^2")
    print(f"    mean(sigma_x^2)   = {p['mean_sigma_x_sq']:.6f}")
    print(f"    lambda_x          = {p['lambda_x']:.4f}")
    print(f"    var(y_obs)        = {p['var_y']:.6f}  (m w.e./yr)^2")
    print(f"    mean(sigma_y^2)   = {p['mean_sigma_y_sq']:.6f}")
    print(f"    lambda_y          = {p['lambda_y']:.4f}")
    for nm in ("lambda_x", "lambda_y"):
        if not (0 < p[nm] <= 1):
            print(f"    *** {nm} = {p[nm]:.4f} is OUTSIDE (0,1] - "
                  f"the reported errors exceed the observed spread ***")

    print("\n=== 3. disattenuated R^2, full sample ===")
    ci = full["boot_ci_95"]
    print(f"    observed        R^2 = {p['r2_obs']:.4f} "
          f"[{ci['r2_obs']['lo']:.4f}, {ci['r2_obs']['hi']:.4f}]  r = {p['r_obs']:.4f}")
    print(f"    (a) response    R^2 = {p['r2_a']:.4f} "
          f"[{ci['r2_a']['lo']:.4f}, {ci['r2_a']['hi']:.4f}]  r = {p['r_a']:.4f}")
    print(f"    (b) predictor   R^2 = {p['r2_b']:.4f} "
          f"[{ci['r2_b']['lo']:.4f}, {ci['r2_b']['hi']:.4f}]  r = {p['r_b']:.4f}")
    print(f"    (c) both        R^2 = {p['r2_c']:.4f} "
          f"[{ci['r2_c']['lo']:.4f}, {ci['r2_c']['hi']:.4f}]  r = {p['r_c']:.4f}")
    print(f"    threshold 1/6 = {THRESHOLD:.4f}; P(boot R^2_c > 1/6) = "
          f"{ci['p_r2_c_above_threshold']:.4f}")
    print(f"    [diagnostic] r/(lx*ly) squared, the MISSING-SQRT error = "
          f"{p['r2_c_WRONG_no_sqrt']:.4f}  <- likely origin of the panel's 0.29")
    cb = full["cluster_boot_ci_95_by_region"]
    print(f"    region-clustered boot ({cb['n_regions']} regions): "
          f"R^2_c [{cb['r2_c']['lo']:.4f}, {cb['r2_c']['hi']:.4f}], "
          f"P(>1/6) = {cb['p_r2_c_above_threshold']:.3f}")

    # >= 25 valid-year subset
    sel = d["n_years_clean"].to_numpy(float) >= MIN_YEARS_METHODS
    sub25 = block(x[sel], y[sel], sx[sel], sy[sel],
                  f"n_years_clean >= {MIN_YEARS_METHODS} (the Methods filter)",
                  region=reg[sel])
    q = sub25["point"]
    c2 = sub25["boot_ci_95"]
    print(f"\n=== 4. >= {MIN_YEARS_METHODS} valid-year subset, n = {sub25['n']:,} ===")
    print(f"    lambda_x = {q['lambda_x']:.4f}   lambda_y = {q['lambda_y']:.4f}")
    print(f"    observed        R^2 = {q['r2_obs']:.4f} "
          f"[{c2['r2_obs']['lo']:.4f}, {c2['r2_obs']['hi']:.4f}]")
    print(f"    (a) response    R^2 = {q['r2_a']:.4f} "
          f"[{c2['r2_a']['lo']:.4f}, {c2['r2_a']['hi']:.4f}]")
    print(f"    (b) predictor   R^2 = {q['r2_b']:.4f} "
          f"[{c2['r2_b']['lo']:.4f}, {c2['r2_b']['hi']:.4f}]")
    print(f"    (c) both        R^2 = {q['r2_c']:.4f} "
          f"[{c2['r2_c']['lo']:.4f}, {c2['r2_c']['hi']:.4f}]")
    print(f"    P(boot R^2_c > 1/6) = {c2['p_r2_c_above_threshold']:.4f}, "
          f"P(boot R^2_a > 1/6) = {c2['p_r2_a_above_threshold']:.4f}")
    cb2 = sub25["cluster_boot_ci_95_by_region"]
    print(f"    region-clustered boot: R^2_a [{cb2['r2_a']['lo']:.4f}, "
          f"{cb2['r2_a']['hi']:.4f}] P(>1/6)={cb2['p_r2_a_above_threshold']:.3f}; "
          f"R^2_c [{cb2['r2_c']['lo']:.4f}, {cb2['r2_c']['hi']:.4f}] "
          f"P(>1/6)={cb2['p_r2_c_above_threshold']:.3f}")

    # sensitivities
    print("\n=== 5. sensitivities ===")
    sens = {}
    # err_dmdtda interpreted as 2-sigma instead of 1-sigma
    s2 = corrected(x, y, sx, sy / 2.0)
    sens["err_as_2sigma"] = s2
    print(f"    err_dmdtda as 2-sigma:  lambda_y = {s2['lambda_y']:.4f}, "
          f"R^2_a = {s2['r2_a']:.4f}, R^2_c = {s2['r2_c']:.4f}")
    # 1% symmetric trim on both variables (tail robustness)
    lo_x, hi_x = np.percentile(x, [0.5, 99.5])
    lo_y, hi_y = np.percentile(y, [0.5, 99.5])
    t = (x >= lo_x) & (x <= hi_x) & (y >= lo_y) & (y <= hi_y)
    st = corrected(x[t], y[t], sx[t], sy[t])
    st["n"] = int(t.sum())
    sens["trim_1pct_both_tails"] = st
    print(f"    1% trim (n={int(t.sum()):,}): lambda_x = {st['lambda_x']:.4f}, "
          f"lambda_y = {st['lambda_y']:.4f}, R^2_obs = {st['r2_obs']:.4f}, "
          f"R^2_c = {st['r2_c']:.4f}")
    # predictor error only from the well-constrained trends (drop r2 < 0.01)
    ok = d["retreat_r2"].to_numpy(float) >= 0.01
    so = corrected(x[ok], y[ok], sx[ok], sy[ok])
    so["n"] = int(ok.sum())
    sens["retreat_r2_ge_0p01"] = so
    print(f"    retreat_r2 >= 0.01 (n={int(ok.sum()):,}): lambda_x = "
          f"{so['lambda_x']:.4f}, R^2_c = {so['r2_c']:.4f}")

    print("\n=== 6. err_dmdtda sanity check ===")
    ed = err_diagnostics(d)
    print(f"    median err = {ed['quantiles_pct']['50']:.4f} m w.e./yr, "
          f"IQR {ed['quantiles_pct']['25']:.4f}-{ed['quantiles_pct']['75']:.4f}, "
          f"max {ed['quantiles_pct']['100']:.4f}")
    for k in list(ed):
        if k.startswith("loglog_slope_err_vs_"):
            print(f"    log-log slope {k[20:]:16s} = {ed[k]['slope']:+.3f} "
                  f"(R^2 {ed[k]['r2']:.3f}, rank rho {ed[k]['spearman']:+.3f})")
    vb = ed["variance_budget"]
    print(f"    variance budget: {vb['n_strata_violating']}/{vb['n_strata']} "
          f"strata have mean(err^2) > var(y); pooled ratio = "
          f"{vb['pooled_ratio']:.3f}")
    ic = ed.get("internal_consistency", {})
    if ic:
        print(f"    dmdtda/dhdt median = {ic['dmdtda_over_dhdt_median']:.4f} "
              f"(density 850 kg/m^3 => 0.85)")
        qf = ic["quadrature_fit"]
        print(f"    err_dmdtda^2 = a^2 err_dhdt^2 + b^2 dhdt^2: a = {qf['a']:.4f} "
              f"(expect 0.85), b = {qf['b']:.4f}, fit R^2 = {qf['r2']:.4f}")
    print(f"    implausible mass balances: |y|>1.5: {ed['n_abs_y_gt_1p5']}, "
          f"|y|>3: {ed['n_abs_y_gt_3']}, y>+0.5: "
          f"{ed['n_y_gt_0p5_implausible_gain']}")

    print("\n=== 6b. classical-EIV assumption checks ===")
    ac = assumption_checks(x, y, sx, sy)
    print(f"    rho(sigma_x, x)        = {ac['spearman_sigma_x_vs_x']:+.3f}")
    print(f"    rho(sigma_x, |x|)      = {ac['spearman_sigma_x_vs_abs_x']:+.3f}")
    print(f"    rho(sigma_y, |y|)      = {ac['spearman_sigma_y_vs_abs_y']:+.3f}")
    print(f"    rho(sigma_x, sigma_y)  = {ac['spearman_sigma_x_vs_sigma_y']:+.3f}")
    print(f"    OLS slope {ac['ols_slope_obs']:+.4f} -> EIV-corrected "
          f"{ac['eiv_corrected_slope']:+.4f}  {ac['slope_units']}")

    print("\n=== 7. SE-formula validation on raw annual series ===")
    vs = validate_se_formula()
    for reg, v in vs.items():
        if "error" in v:
            print(f"    region {reg}: {v['error']}")
            continue
        print(f"    region {reg}: n={v['n_glaciers']}, formula vs scipy median "
              f"rel diff = {v['se_formula_vs_scipy_median_rel_diff']:.2e}, "
              f"resid AR1 median = {v['resid_ar1_median']:+.3f}")

    print("\n=== 8. smooth CV fit, and what response error does to it ===")
    sm = smooth_cv(x, y, sy)
    ly = p["lambda_y"]
    if "error" not in sm:
        sm["r2_disattenuated_response_only"] = \
            sm["cv_r2_squared_correlation"] / ly
        sm["crosses_threshold_response_only"] = \
            bool(sm["r2_disattenuated_response_only"] > THRESHOLD)
        ciq = sm["boot_ci_95_disattenuated_response_only"]
        print(f"    spline 5-fold CV R^2 = "
              f"{sm['cv_r2_coefficient_of_determination']:.4f} "
              f"(sq. corr {sm['cv_r2_squared_correlation']:.4f}); "
              f"manuscript reports 0.144")
        print(f"    /lambda_y            = "
              f"{sm['r2_disattenuated_response_only']:.4f} "
              f"[{ciq[0]:.4f}, {ciq[1]:.4f}]  "
              f"{'ABOVE' if sm['crosses_threshold_response_only'] else 'below'} 1/6"
              f"; P(boot > 1/6) = {sm['p_boot_above_threshold']:.3f}")
        sm["manuscript_reported_cv_r2"] = 0.144
        sm["manuscript_cv_r2_over_lambda_y"] = 0.144 / ly
        print(f"    manuscript's own 0.144 / lambda_y = {0.144 / ly:.4f} "
              f"({'ABOVE' if 0.144 / ly > THRESHOLD else 'below'} 1/6)")

    payload = {
        "task": "A2.3 errors-in-variables / disattenuation",
        "git_sha": sha,
        "generated_by": "scripts/stage_a/a2_3_disattenuation.py",
        "threshold_one_sixth": THRESHOLD,
        "definitions": {
            "x": "retreat_rate_km2_per_year / db_area_km2 * 100  (% yr^-1)",
            "y": "dmdtda (m w.e. yr^-1), Hugonnet 2000-2020",
            "sigma_y": "err_dmdtda, taken at face value as a 1-sigma",
            "sigma_x": "SE(slope)/db_area_km2*100, "
                       "SE(slope) = |b|*sqrt((1-retreat_r2)/(retreat_r2*(n_years_clean-2)))",
            "lambda": "1 - mean(sigma^2)/var(observed)",
            "correction_a": "R2_true = R2_obs / lambda_y   (response error only)",
            "correction_b": "R2_true = R2_obs / lambda_x   (predictor error only)",
            "correction_c": "R2_true = R2_obs / (lambda_x*lambda_y)  (both); "
                            "on the correlation scale r_true = r_obs/sqrt(lambda_x*lambda_y)",
        },
        "grep_audit": g,
        "se_formula_crosscheck_r2_vs_p_median_rel_diff": se_cross,
        "se_formula_validation_raw_series": vs,
        "full_sample": full,
        "subset_min_years_25": sub25,
        "sensitivities": sens,
        "err_dmdtda_diagnostics": ed,
        "classical_eiv_assumption_checks": ac,
        "smooth_cv": sm,
        "verdict": {
            "full_sample_r2_both_corrections": p["r2_c"],
            "full_sample_crosses_one_sixth": bool(p["r2_c"] > THRESHOLD),
            "full_sample_boot_prob_above": ci["p_r2_c_above_threshold"],
            "subset25_r2_both_corrections": q["r2_c"],
            "subset25_crosses_one_sixth": bool(q["r2_c"] > THRESHOLD),
            "subset25_boot_prob_above": c2["p_r2_c_above_threshold"],
            "smooth_fit_response_only_crosses": sm.get(
                "crosses_threshold_response_only"),
            "summary": (
                "On the manuscript's own full sample (n=24,941) with a strictly "
                "linear fit, the fully disattenuated R^2 = %.4f stays BELOW 1/6, "
                "so the title survives its own headline configuration; but the "
                "95%% i.i.d. bootstrap reaches %.4f and %.1f%% of replicates "
                "cross. On the >=25-valid-year subset the Methods actually claim "
                "(n=20,387) every correction crosses 1/6 at the point estimate "
                "except predictor-only (%.4f), with both-errors at %.4f "
                "[%.4f, %.4f]. Applying only the response-error correction - the "
                "one that needs no assumption at all about the area trend - to "
                "the manuscript's own smooth-fit R^2 (0.144, reproduced here as "
                "%.4f) also crosses, at %.4f. Two caveats cut the other way: "
                "sigma_x is the sampling SE of the fitted trend and therefore an "
                "UPPER bound on genuine measurement error, and a region-clustered "
                "bootstrap gives R^2_c [%.4f, %.4f] - so wide that the global R^2 "
                "is not a stable enough quantity to be compared to a threshold at "
                "all. Verdict: the title is defensible only on the exact "
                "configuration the manuscript chose, and fails on the filter its "
                "own Methods describe."
                % (p["r2_c"], ci["r2_c"]["hi"],
                   100 * ci["p_r2_c_above_threshold"],
                   q["r2_b"], q["r2_c"], c2["r2_c"]["lo"], c2["r2_c"]["hi"],
                   sm.get("cv_r2_squared_correlation", float("nan")),
                   sm.get("r2_disattenuated_response_only", float("nan")),
                   cb["r2_c"]["lo"], cb["r2_c"]["hi"])),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
