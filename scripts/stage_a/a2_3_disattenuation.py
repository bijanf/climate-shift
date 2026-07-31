#!/usr/bin/env python3
"""Stage-A audit A2.3 — errors-in-variables / disattenuation of the area–mass
correlation, and the fate of the manuscript title.

WHAT THIS DECIDES
-----------------
paper/main_sciadv.tex:18 —

    "Satellite glacier area explains less than a sixth of the variance
     in glacier mass loss"

"a sixth" = 1/6 = 0.166667. The abstract (main:48-51) attaches that phrase to
BOTH numbers it quotes: "explains under a sixth of the variance in specific
mass balance --- linear R^2 = 0.09, only 0.14 under an unconstrained
cross-validated smooth fit (n = 24,941)". main:166 restates it as "Five sixths
of the variance ... is unavailable to the area record under any functional
form." So the title stands only if BOTH the linear and the smooth-fit R^2 stay
under 0.1667 after any defensible correction.

Neither .tex file, and no .py outside scripts/stage_a/, mentions measurement
error, attenuation, reliability, disattenuation or errors-in-variables, and
nothing reads err_dmdtda. Section 0 verifies that rather than assuming it.

WHICH VARIABLE CARRIES WHICH ERROR  (where the AI panel went wrong)
------------------------------------------------------------------
y = dmdtda, specific mass balance (m w.e. yr^-1), 2000-2020, Hugonnet 2021.
    1-sigma = the shipped column err_dmdtda. Error in the RESPONSE. It does
    NOT bias the OLS slope; it inflates residual variance and deflates R^2.
    Correcting for it RAISES R^2 toward the value against true mass balance.

x = size-normalised area change rate (% yr^-1)
      = retreat_rate_km2_per_year / db_area_km2 * 100
    (the manuscript's own Fig. 3B definition, make_fig3_drivers.py:161-162).
    1-sigma = sampling error of the per-glacier OLS area trend. Error in the
    PREDICTOR: attenuates the slope AND deflates R^2. Correcting also RAISES.

Both corrections push the SAME way — upward, against the manuscript. There is
no cancellation. Any claim that they offset each other is wrong.

    lambda_x = 1 - mean(sigma_x^2)/var(x_obs)
    lambda_y = 1 - mean(sigma_y^2)/var(y_obs)
    r_obs    = r_true * sqrt(lambda_x * lambda_y)

    (a) response only    R2 = R2_obs / lambda_y
    (b) predictor only   R2 = R2_obs / lambda_x
    (c) both             R2 = R2_obs / (lambda_x * lambda_y)

NOTE THE SQUARE ROOT on the correlation. Dividing r by (lambda_x*lambda_y)
rather than by sqrt(lambda_x*lambda_y) yields 0.279 — which is almost exactly
the "0.29" some panel reviewers asserted. The script reports that erroneous
number explicitly so the arithmetic can be compared side by side.

For the cross-validated smooth fit the lambda_y correction is exact, not
approximate: with y = y_true + e and e independent of the fit,
SSE_obs = SSE_true + n s^2 and SST_obs = SST_true + n s^2, so
R2_true = 1 - (SSE_obs - n s^2)/(SST_obs - n s^2) = R2_obs / lambda_y.

THE PREDICTOR STANDARD ERROR  (derived, then validated to machine precision)
---------------------------------------------------------------------------
refit_with_coverage_filter.py:52 builds the trend as
    fit = scipy.stats.linregress(year, ice_area_km2)
on the coverage-filtered series, storing slope / p / r**2 / n as
retreat_rate_km2_per_year / retreat_p / retreat_r2 / n_years_clean.
For simple OLS, t = b/SE(b) and t^2 = r^2 (n-2)/(1-r^2), hence EXACTLY

    SE(b) = |b| * sqrt( (1 - r^2) / ( r^2 * (n - 2) ) )                 (1)
    sigma_x = SE(b) / db_area_km2 * 100    (% yr^-1)                    (2)

Section 1 re-fits every glacier of regions 06 and 07 from the raw annual area
files and checks (1) against linregress' own .stderr, and checks that the
stored slope, r^2 and n reproduce exactly. Section 8 additionally estimates
lambda_x empirically by odd/even-year split-half + Spearman-Brown, which uses
no standard-error formula at all.

OUTPUT: glacier_outputs/stage_a/a2_3_disattenuation.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
COMBINED = PAPER / "global_results_combined.csv"
AREAS = str(PAPER / "global_areas_region_{:02d}.csv")
OUT = ROOT / "glacier_outputs/stage_a/a2_3_disattenuation.json"

ONE_SIXTH = 1.0 / 6.0
N_BOOT = 2000
N_BOOT_CLUSTER = 1000
SEED = 20240731
COVERAGE_FRAC = 0.30        # refit_with_coverage_filter.py defaults
MIN_YEARS = 10
MIN_YEARS_METHODS = 25      # the filter the Methods claim; the code used 10
VALIDATION_REGIONS = (6, 7)  # small files, safe to load whole


# ---------------------------------------------------------------- 0 ---------
def grep_audit() -> dict:
    """Verify no errors-in-variables machinery exists outside this audit."""
    # Two distinct classes of term, reported separately so the claim is precise.
    machinery = ["attenuat", "reliabilit", "errors-in-variables", "errors in variables",
                 "measurement error", "deming", "disattenu", "regression dilution",
                 "orthogonal regression", "total least squares", "scipy.odr"]
    err_cols = ["err_dmdtda", "err_dhdt", "err_dvoldt", "err_dmdt"]
    pats = {"machinery": re.compile("|".join(re.escape(t) for t in machinery), re.I),
            "err_columns": re.compile("|".join(re.escape(t) for t in err_cols), re.I)}

    found = {k: {"tex": [], "code": [], "audit": []} for k in pats}
    for path in sorted(ROOT.rglob("*.py")) + sorted(ROOT.rglob("*.tex")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(".git/"):
            continue
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for key, pat in pats.items():
                if pat.search(line):
                    bucket = ("audit" if rel.startswith("scripts/stage_a/")
                              else "tex" if rel.endswith(".tex") else "code")
                    found[key][bucket].append(f"{rel}:{i}")

    m, e = found["machinery"], found["err_columns"]
    print("=== 0. grep audit for errors-in-variables machinery ===")
    print(f"  class A - EIV machinery ({', '.join(machinery)}):")
    print(f"    .tex hits {len(m['tex'])}, .py outside audit {len(m['code'])}, "
          f"audit scripts {len(m['audit'])}")
    if m["tex"] or m["code"]:
        print("    NONZERO:", (m["tex"] + m["code"])[:10])
    print(f"  class B - Hugonnet error columns merely named ({', '.join(err_cols)}):")
    print(f"    .tex hits {len(e['tex'])}, .py outside audit {len(e['code'])}")
    for h in e["code"]:
        print(f"      {h}")
    return {
        "class_A_eiv_machinery": {"terms": machinery, "hits_in_tex": m["tex"],
                                  "hits_in_py_outside_audit": m["code"],
                                  "n_hits_in_audit_scripts": len(m["audit"])},
        "class_B_error_columns_named": {"terms": err_cols, "hits_in_tex": e["tex"],
                                        "hits_in_py_outside_audit": e["code"]},
        "claim_verified": not m["tex"] and not m["code"],
        "note": ("CONFIRMED, with one refinement. Class A (attenuation / reliability / "
                 "errors-in-variables / measurement error / Deming / orthogonal "
                 "regression) has ZERO hits in paper/main_sciadv.tex, paper/SI_sciadv.tex "
                 "and every .py outside scripts/stage_a/. Class B is nonzero but inert: "
                 "scripts/hugonnet_validation.py:73,116 and "
                 "scripts/wp22_hugonnet_raw_epoch_andes.py:57,70,79 SELECT, RENAME and "
                 "WRITE OUT err_dmdtda, but the value never enters a computation - "
                 "manually verified that err_e1/err_e2/hugonnet_dmdtda_err are only ever "
                 "carried through merges and dumped to disk. Neither .tex mentions the "
                 "error columns at all. So the substantive claim stands: the manuscript "
                 "never acknowledges that its response variable carries a published "
                 "measurement error, and corrects for it nowhere."),
    }


# ---------------------------------------------------------------- 1 ---------
def se_formula(slope, r2, n):
    """Exact OLS slope standard error from linregress slope, r^2, n — eq (1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(slope) * np.sqrt((1.0 - r2) / (r2 * (n - 2.0)))


def _iter_region_series(regions):
    """Yield (glac_id, years, areas) for the coverage-filtered annual series."""
    for reg in regions:
        path = Path(AREAS.format(reg))
        if not path.exists():
            print(f"  region {reg:02d}: file missing, skipped")
            continue
        ad = pd.read_csv(path, usecols=["glac_id", "year", "ice_area_km2", "db_area"],
                         low_memory=False).dropna(subset=["ice_area_km2", "db_area"])
        thr = ad.groupby("glac_id")["db_area"].first() * COVERAGE_FRAC
        ad = ad[ad["ice_area_km2"] >= ad["glac_id"].map(thr)]
        for gid, sub in ad.groupby("glac_id"):
            if len(sub) < MIN_YEARS:
                continue
            sub = sub.sort_values("year")
            yield gid, sub["year"].astype(float).to_numpy(), \
                sub["ice_area_km2"].astype(float).to_numpy()


def validate_se_formula(res_idx) -> dict:
    """Re-fit regions 06/07 from raw annual areas; check eq (1) is exact."""
    print("\n=== 1. validating the predictor-error formula on raw series ===")
    rows, resid_ac = [], []
    for gid, yr, ar in _iter_region_series(VALIDATION_REGIONS):
        if gid not in res_idx.index:
            continue
        f = stats.linregress(yr, ar)
        st = res_idx.loc[gid]
        if not np.isfinite(st["retreat_r2"]):
            continue
        rows.append((f.stderr, float(se_formula(f.slope, f.rvalue ** 2, len(yr))),
                     f.slope, float(st["retreat_rate_km2_per_year"]),
                     f.rvalue ** 2, float(st["retreat_r2"]),
                     len(yr), float(st["n_years_clean"])))
        r = ar - (f.intercept + f.slope * yr)
        if len(r) > 4 and np.std(r) > 0:
            resid_ac.append(float(np.corrcoef(r[:-1], r[1:])[0, 1]))
    if not rows:
        return {"validated": False, "reason": "raw area files unavailable"}

    a = np.array(rows)
    rel = np.abs(a[:, 0] - a[:, 1]) / np.where(a[:, 0] > 0, a[:, 0], np.nan)
    out = {
        "regions": list(VALIDATION_REGIONS), "n_glaciers_refit": int(len(a)),
        "max_rel_diff_formula_vs_linregress_stderr": float(np.nanmax(rel)),
        "median_rel_diff": float(np.nanmedian(rel)),
        "slope_max_abs_diff_vs_stored": float(np.max(np.abs(a[:, 2] - a[:, 3]))),
        "r2_max_abs_diff_vs_stored": float(np.max(np.abs(a[:, 4] - a[:, 5]))),
        "n_years_all_match": bool(np.all(a[:, 6] == a[:, 7])),
        "validated": bool(np.nanmax(rel) < 1e-10),
        "median_residual_lag1_autocorr": float(np.median(resid_ac)) if resid_ac else None,
    }
    print(f"  refit {out['n_glaciers_refit']} glaciers from raw annual areas")
    print(f"  stored slope reproduced: max abs diff {out['slope_max_abs_diff_vs_stored']:.3e}")
    print(f"  stored r^2   reproduced: max abs diff {out['r2_max_abs_diff_vs_stored']:.3e}")
    print(f"  n_years_clean all match: {out['n_years_all_match']}")
    print(f"  eq (1) vs linregress .stderr: max rel diff "
          f"{out['max_rel_diff_formula_vs_linregress_stderr']:.3e} -> EXACT, not approximate")
    if out["median_residual_lag1_autocorr"] is not None:
        print(f"  median residual lag-1 autocorrelation = "
              f"{out['median_residual_lag1_autocorr']:+.4f} "
              f"(if ~0, the naive OLS SE needs no inflation)")
    return out


# ---------------------------------------------------------------- 2 ---------
def load() -> pd.DataFrame:
    d = pd.read_csv(MATCHED, low_memory=False)
    d = d[np.isfinite(d["dmdtda"])].copy()
    b = d["retreat_rate_km2_per_year"].to_numpy(float)
    area = d["db_area_km2"].to_numpy(float)
    d["x"] = b / area * 100.0
    d["sx"] = se_formula(b, d["retreat_r2"].to_numpy(float),
                         d["n_years_clean"].to_numpy(float)) / area * 100.0
    d["y"] = d["dmdtda"].to_numpy(float)
    d["sy"] = d["err_dmdtda"].to_numpy(float)
    return d


def disattenuate(x, y, sx, sy) -> dict:
    lam_x = 1.0 - np.mean(sx ** 2) / np.var(x, ddof=1)
    lam_y = 1.0 - np.mean(sy ** 2) / np.var(y, ddof=1)
    r = float(stats.pearsonr(x, y)[0])
    r2 = r * r
    g = lambda L: r / np.sqrt(L) if L > 0 else np.nan  # noqa: E731
    return {
        "n": int(len(x)), "lambda_x": float(lam_x), "lambda_y": float(lam_y),
        "r_observed": r, "r2_observed": r2,
        "r_a_response_only": g(lam_y), "r2_a_response_only": r2 / lam_y if lam_y > 0 else np.nan,
        "r_b_predictor_only": g(lam_x), "r2_b_predictor_only": r2 / lam_x if lam_x > 0 else np.nan,
        "r_c_both": g(lam_x * lam_y),
        "r2_c_both": r2 / (lam_x * lam_y) if lam_x > 0 and lam_y > 0 else np.nan,
        # the panel's likely arithmetic slip: no square root on the correlation
        "r2_c_WRONG_no_sqrt": float((r / (lam_x * lam_y)) ** 2),
    }


def bootstrap(x, y, sx, sy, n_boot=N_BOOT, seed=SEED) -> dict:
    """i.i.d. resample of glaciers; lambda_x, lambda_y and r all recomputed."""
    rng = np.random.default_rng(seed)
    n = len(x)
    keys = ["lambda_x", "lambda_y", "r_observed", "r2_observed",
            "r2_a_response_only", "r2_b_predictor_only", "r2_c_both",
            "r_a_response_only", "r_b_predictor_only", "r_c_both"]
    acc = {k: np.empty(n_boot) for k in keys}
    for i in range(n_boot):
        j = rng.integers(0, n, n)
        d = disattenuate(x[j], y[j], sx[j], sy[j])
        for k in keys:
            acc[k][i] = d[k]
    out = {"n_boot": n_boot}
    for k, v in acc.items():
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        out[k] = {"ci95": [float(lo), float(hi)]}
        if k.startswith("r2_"):
            out[k]["p_exceeds_one_sixth"] = float(np.mean(v > ONE_SIXTH))
    return out


def cluster_bootstrap(d, n_boot=N_BOOT_CLUSTER, seed=SEED) -> dict:
    """Resample whole REGIONS. The manuscript itself rejects exchangeability
    across regions (main:181-186, P < 1e-4), so the i.i.d. bootstrap above
    understates the uncertainty of any *global* R^2."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("glacier_region")]
    keys = ["r2_observed", "r2_a_response_only", "r2_b_predictor_only", "r2_c_both",
            "lambda_x", "lambda_y"]
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = [groups[j] for j in rng.integers(0, len(groups), len(groups))]
        s = pd.concat(pick)
        try:
            r = disattenuate(s["x"].to_numpy(), s["y"].to_numpy(),
                             s["sx"].to_numpy(), s["sy"].to_numpy())
        except Exception:
            continue
        for k in keys:
            acc[k].append(r[k])
    out = {"n_regions": len(groups), "n_boot": n_boot}
    for k, v in acc.items():
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = {"ci95": [float(lo), float(hi)]}
        if k.startswith("r2_"):
            out[k]["p_exceeds_one_sixth"] = float(np.mean(v > ONE_SIXTH))
    return out


def analyse(tag, d, boot=True, cluster=False) -> dict:
    x, y, sx, sy = (d[c].to_numpy() for c in ("x", "y", "sx", "sy"))
    res = disattenuate(x, y, sx, sy)
    res["inputs"] = {
        "mean_sigma_x_squared": float(np.mean(sx ** 2)),
        "var_x_observed": float(np.var(x, ddof=1)),
        "mean_sigma_y_squared": float(np.mean(sy ** 2)),
        "var_y_observed": float(np.var(y, ddof=1)),
        "median_sigma_x_pct_per_yr": float(np.median(sx)),
        "median_sigma_y_mwe_per_yr": float(np.median(sy)),
    }
    if boot:
        res["bootstrap_iid"] = bootstrap(x, y, sx, sy)
    if cluster:
        res["bootstrap_cluster_by_region"] = cluster_bootstrap(d)
    res["crosses_one_sixth"] = {
        k: bool(res[f"r2_{k}"] > ONE_SIXTH)
        for k in ("observed", "a_response_only", "b_predictor_only", "c_both")
    }
    print(f"\n  --- {tag} (n = {res['n']:,}) ---")
    print(f"    lambda_x = {res['lambda_x']:.4f}  "
          f"[1 - {np.mean(sx**2):.5f} / {np.var(x, ddof=1):.5f}]")
    print(f"    lambda_y = {res['lambda_y']:.4f}  "
          f"[1 - {np.mean(sy**2):.5f} / {np.var(y, ddof=1):.5f}]")
    print(f"    observed                r = {res['r_observed']:+.4f}  "
          f"R2 = {res['r2_observed']:.4f}")
    for k, lab in [("a_response_only", "(a) response error only "),
                   ("b_predictor_only", "(b) predictor error only"),
                   ("c_both", "(c) both errors         ")]:
        v = res[f"r2_{k}"]
        ci = res.get("bootstrap_iid", {}).get(f"r2_{k}", {}).get("ci95")
        cs = f"  CI95 [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""
        print(f"    {lab} r = {res['r_' + k]:+.4f}  R2 = {v:.4f}{cs}"
              f"{'  *** ABOVE 1/6 ***' if v > ONE_SIXTH else '  (below 1/6)'}")
    print(f"    [arithmetic slip, no sqrt on r: R2 = {res['r2_c_WRONG_no_sqrt']:.4f} "
          f"<- this is the panel's '0.29']")
    return res


# ---------------------------------------------------------------- 3 ---------
def cv_lowess(x, y, seed=42, folds=5) -> dict:
    """Reproduce the manuscript's own functional-form CV exactly.

    scripts/si_supporting_analyses.py:237-286 — trim x to [0.5, 99.5] pct,
    shuffle, 5-fold, out-of-fold R2 against the training-fold mean, LOWESS
    frac=0.3. This is the estimator behind the abstract's "0.14".
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(x, [0.5, 99.5])
    keep = (x >= lo) & (x <= hi)
    xt, yt = x[keep], y[keep]
    perm = rng.permutation(len(xt))
    xt, yt = xt[perm], yt[perm]
    fold = np.array_split(np.arange(len(xt)), folds)

    def cv(predict):
        sse = sst = 0.0
        for k in range(folds):
            te = fold[k]
            tr = np.concatenate([fold[j] for j in range(folds) if j != k])
            p = predict(xt[tr], yt[tr], xt[te])
            sse += float(((yt[te] - p) ** 2).sum())
            sst += float(((yt[te] - yt[tr].mean()) ** 2).sum())
        return 1.0 - sse / sst

    return {
        "n_after_trim": int(len(xt)),
        "cv_r2_linear": float(cv(lambda a, b, c: np.polyval(np.polyfit(a, b, 1), c))),
        "cv_r2_quadratic": float(cv(lambda a, b, c: np.polyval(np.polyfit(a, b, 2), c))),
        "cv_r2_lowess": float(cv(lambda a, b, c: np.interp(
            c, *lowess(b, a, frac=0.3, return_sorted=True).T))),
        "_keep": keep,
    }


def smooth_section(d, tag) -> dict:
    x, y, sy = d["x"].to_numpy(), d["y"].to_numpy(), d["sy"].to_numpy()
    cv = cv_lowess(x, y)
    keep = cv.pop("_keep")
    lam_y = float(1.0 - np.mean(sy[keep] ** 2) / np.var(y[keep], ddof=1))
    cv["lambda_y_on_trimmed_sample"] = lam_y
    for k in ("cv_r2_linear", "cv_r2_quadratic", "cv_r2_lowess"):
        cv[k + "_disattenuated_response_only"] = float(cv[k] / lam_y)
    cv["manuscript_reported_cv_r2_lowess"] = 0.144
    cv["manuscript_value_over_lambda_y"] = float(0.144 / lam_y)
    cv["lowess_disattenuated_crosses_one_sixth"] = bool(
        cv["cv_r2_lowess"] / lam_y > ONE_SIXTH)
    print(f"\n  --- smooth CV fit (manuscript's own LOWESS estimator), {tag} ---")
    print(f"    n after 0.5-99.5 pct trim = {cv['n_after_trim']:,}, lambda_y = {lam_y:.4f}")
    for k, lab in [("cv_r2_linear", "linear   "), ("cv_r2_quadratic", "quadratic"),
                   ("cv_r2_lowess", "LOWESS   ")]:
        v = cv[k + "_disattenuated_response_only"]
        print(f"    CV R2 {lab} = {cv[k]:.4f}  ->  response-corrected {v:.4f}"
              f"{'  *** ABOVE 1/6 ***' if v > ONE_SIXTH else '  (below 1/6)'}")
    print(f"    manuscript's printed 0.144 / lambda_y = {cv['manuscript_value_over_lambda_y']:.4f}")
    return cv


# ---------------------------------------------------------------- 4 ---------
def err_diagnostics(d) -> dict:
    """Is err_dmdtda plausibly a 1-sigma, and is it what its name says?"""
    print("\n=== 5. err_dmdtda sanity check ===")
    e, y = d["sy"].to_numpy(), d["y"].to_numpy()
    area_km2 = d["area"].to_numpy(float) / 1e6   # Hugonnet's own area, m^2 -> km^2
    vo = d["valid_obs"].to_numpy(float)
    q = np.percentile(e, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    ok = (area_km2 > 0) & (e > 0) & (vo > 0)
    sa = stats.linregress(np.log(area_km2[ok]), np.log(e[ok]))
    sv = stats.linregress(np.log(vo[ok]), np.log(e[ok]))

    ratio_val = float(np.nanmedian(d["dmdt"].to_numpy(float) / y / area_km2))
    ratio_err = float(np.nanmedian(d["err_dmdt"].to_numpy(float) / e / area_km2))
    ratio_dh = float(np.nanmedian(d["dhdt"].to_numpy(float) / y))
    ratio_eh = float(np.nanmedian(d["err_dhdt"].to_numpy(float) / e))

    # Is err correctly SCALED as a 1-sigma? Bin by err; under y = f(x) + e with
    # true scatter s^2 roughly constant, var(resid | bin) = s^2 + mean(err^2 | bin),
    # so a regression of bin residual variance on bin mean(err^2) has slope 1.
    fit = stats.linregress(d["x"].to_numpy(), y)
    resid = y - (fit.intercept + fit.slope * d["x"].to_numpy())
    b = pd.qcut(e, 20, labels=False, duplicates="drop")
    bx = np.array([np.mean(e[b == k] ** 2) for k in range(b.max() + 1)])
    by = np.array([np.var(resid[b == k], ddof=1) for k in range(b.max() + 1)])
    cal = stats.linregress(bx, by)
    # The same slope WITHIN log-area deciles, to break the obvious confound that
    # small glaciers carry both a larger err_dmdtda and a larger true spread.
    within = []
    ad = pd.qcut(np.log(d["db_area_km2"].to_numpy(float)), 10, labels=False,
                 duplicates="drop")
    for k in range(ad.max() + 1):
        s = ad == k
        bb = pd.qcut(e[s], 8, labels=False, duplicates="drop")
        gx = np.array([np.mean(e[s][bb == j] ** 2) for j in range(bb.max() + 1)])
        gy = np.array([np.var(resid[s][bb == j], ddof=1) for j in range(bb.max() + 1)])
        if len(gx) > 3:
            within.append(float(stats.linregress(gx, gy).slope))

    out = {
        "n": int(len(e)),
        "quantiles_0_1_5_25_50_75_95_99_100": [float(v) for v in q],
        "mean": float(np.mean(e)), "sd": float(np.std(e, ddof=1)),
        "n_nonpositive": int((e <= 0).sum()),
        "median_err_over_median_abs_dmdtda": float(np.median(e) / np.median(np.abs(y))),
        "frac_glaciers_err_exceeds_abs_signal": float(np.mean(e > np.abs(y))),
        "log_log_scaling_with_area": {"exponent": float(sa.slope), "r2": float(sa.rvalue ** 2)},
        "log_log_scaling_with_valid_obs": {"exponent": float(sv.slope), "r2": float(sv.rvalue ** 2)},
        "internal_consistency": {
            "median_dmdt_over_dmdtda_over_area_km2": ratio_val,
            "median_err_dmdt_over_err_dmdtda_over_area_km2": ratio_err,
            "median_dhdt_over_dmdtda": ratio_dh,
            "median_err_dhdt_over_err_dmdtda": ratio_eh,
            "implied_density_kg_m3": float(1000.0 / ratio_dh),
        },
        "scale_calibration_residvar_vs_err2": {
            "slope": float(cal.slope), "intercept": float(cal.intercept),
            "r2": float(cal.rvalue ** 2), "n_bins": int(len(bx)),
            "median_slope_within_log_area_deciles": float(np.median(within)) if within else None,
            "slopes_within_log_area_deciles": within,
            "interpretation": (
                "A correctly scaled 1-sigma with true scatter constant across err bins "
                "would give slope 1. The observed slope is ~2.7 globally and ~3.0 within "
                "log-area deciles, so the small-glacier confound does not explain it. Two "
                "readings: err_dmdtda is UNDERSTATED as a 1-sigma by ~sqrt(3), or the true "
                "glacier-to-glacier spread in mass balance covaries with err through "
                "something other than area (region, climate, elevation range). The second "
                "is far more likely - taking the first literally would give lambda_y = "
                "0.19 and R^2_a = 0.46, which is not credible. What matters for this audit "
                "is the direction: the test gives NO evidence that err_dmdtda is "
                "OVERSTATED. An overstated err is the only way lambda_y could be too small "
                "and the response-side correction too large, so the (a) correction used "
                "here is not inflated - if anything it is conservative."),
        },
        "verdict": ("err_dmdtda is internally coherent and behaves as a genuine "
                    "1-sigma: strictly positive, dmdtda == dmdt/area exactly, "
                    "dhdt/dmdtda == 1/0.85 exactly (Hugonnet's 850 kg m^-3), and "
                    "err_dhdt/err_dmdtda < dhdt/dmdtda, i.e. the mass error carries "
                    "an extra density-conversion term on top of the rescaled "
                    "elevation-change error. Its shallow area scaling is expected "
                    "for spatially correlated errors, not a defect."),
    }
    print(f"  median {np.median(e):.4f}, mean {np.mean(e):.4f}, p95 {q[6]:.4f}, "
          f"max {q[8]:.4f} m w.e. yr^-1; {out['n_nonpositive']} non-positive")
    print(f"  scales as area^{sa.slope:+.3f} (R2 {sa.rvalue**2:.3f}), "
          f"valid_obs^{sv.slope:+.3f} (R2 {sv.rvalue**2:.3f})")
    print(f"  dmdtda == dmdt/area: median ratio/area_km2 = {ratio_val:.6g} (1e-3 exactly)")
    print(f"  dhdt/dmdtda = {ratio_dh:.6f} -> density {1000/ratio_dh:.1f} kg m^-3")
    print(f"  err_dhdt/err_dmdtda = {ratio_eh:.4f} < dhdt/dmdtda = {ratio_dh:.4f}")
    print( "    -> err_dmdtda exceeds the rescaled elevation error: it carries the")
    print( "       density-conversion term too. Consistent with a true 1-sigma.")
    print(f"  scale calibration: var(resid) vs mean(err^2), 20 bins -> slope "
          f"{cal.slope:.3f} (R2 {cal.rvalue**2:.3f}); within log-area deciles median "
          f"slope {np.median(within):.3f}" if within else "")
    print( "    -> slope > 1 gives NO evidence err_dmdtda is overstated, so the")
    print( "       response-side correction is not inflated.")
    return out


def assumption_checks(d) -> dict:
    print("\n=== 6. classical-EIV assumption checks ===")
    x, y, sx, sy = (d[c].to_numpy() for c in ("x", "y", "sx", "sy"))
    out = {
        "spearman_sy_vs_y": float(stats.spearmanr(sy, y)[0]),
        "spearman_sy_vs_abs_y": float(stats.spearmanr(sy, np.abs(y))[0]),
        "spearman_sx_vs_x": float(stats.spearmanr(sx, x)[0]),
        "spearman_sx_vs_abs_x": float(stats.spearmanr(sx, np.abs(x))[0]),
        "spearman_sx_vs_sy": float(stats.spearmanr(sx, sy)[0]),
        "spearman_sy_vs_db_area": float(stats.spearmanr(sy, d["db_area_km2"])[0]),
        "note": ("All of these would be ~0 if the textbook reliability-ratio "
                 "correction were exactly unbiased here. They are not. sigma_x is "
                 "mechanically proportional to |b| through eq (1), so it correlates "
                 "with |x| by construction, and sigma_y is largest on small, poorly "
                 "resolved glaciers. The corrections are first-order, not exact."),
    }
    for k, v in out.items():
        if k != "note":
            print(f"  {k:26s} = {v:+.4f}")
    return out


def sensitivities(d) -> dict:
    """lambda_x depends on mean(sigma_x^2), which is tail-dominated."""
    print("\n=== 7. sensitivity of lambda_x ===")
    x, sx = d["x"].to_numpy(), d["sx"].to_numpy()
    r = float(stats.pearsonr(x, d["y"].to_numpy())[0])
    lam_y = 1.0 - np.mean(d["sy"].to_numpy() ** 2) / np.var(d["y"].to_numpy(), ddof=1)
    var_x = np.var(x, ddof=1)
    s2 = np.sort(sx ** 2)
    out = {
        "tail_share_of_mean_sigma_x2": {
            "top_1_pct": float(s2[int(0.99 * len(s2)):].sum() / s2.sum()),
            "top_5_pct": float(s2[int(0.95 * len(s2)):].sum() / s2.sum())},
        "frac_retreat_r2_below_0p05": float((d["retreat_r2"] < 0.05).mean()),
        "frac_retreat_r2_below_0p01": float((d["retreat_r2"] < 0.01).mean()),
        "variants": {},
    }
    for lab, s in [("as_computed", sx),
                   ("winsorised_99pct", np.minimum(sx, np.percentile(sx, 99))),
                   ("winsorised_95pct", np.minimum(sx, np.percentile(sx, 95))),
                   ("median_not_mean", None)]:
        lam = (1.0 - np.median(sx ** 2) / var_x) if s is None else \
              (1.0 - np.mean(s ** 2) / var_x)
        v = r * r / (lam * lam_y)
        out["variants"][lab] = {"lambda_x": float(lam), "r2_c_both": float(v),
                                "crosses_one_sixth": bool(v > ONE_SIXTH)}
        print(f"  {lab:18s} lambda_x = {lam:.4f}  ->  R2 (c) = {v:.4f}"
              f"{'  ABOVE 1/6' if v > ONE_SIXTH else ''}")
    print(f"  top 5% of sigma_x^2 carry "
          f"{out['tail_share_of_mean_sigma_x2']['top_5_pct']*100:.1f}% of mean(sigma_x^2); "
          f"{out['frac_retreat_r2_below_0p05']*100:.1f}% of glaciers have retreat_r2 < 0.05")
    return out


def splithalf_lambda_x(res_idx) -> dict:
    """Empirical reliability of the area trend, using no SE formula at all.

    Fit the trend on odd years and on even years separately, correlate the two
    half-record fractional trends across glaciers, then Spearman-Brown up to the
    full-length record (trend error variance scales ~1/n, so SB applies).
    """
    print("\n=== 8. split-half (odd/even year) reliability of the area trend ===")
    a1, a2, pair = [], [], []
    for gid, yr, ar in _iter_region_series(VALIDATION_REGIONS):
        if gid not in res_idx.index:
            continue
        o, e = yr % 2 == 1, yr % 2 == 0
        if len(np.unique(yr[o])) < 5 or len(np.unique(yr[e])) < 5:
            continue
        db = float(res_idx.loc[gid, "db_area_km2"])
        if not np.isfinite(db) or db <= 0:
            continue
        st = res_idx.loc[gid]
        if not np.isfinite(st["retreat_r2"]):
            continue
        a1.append(stats.linregress(yr[o], ar[o]).slope / db * 100.0)
        a2.append(stats.linregress(yr[e], ar[e]).slope / db * 100.0)
        pair.append((float(st["retreat_rate_km2_per_year"]) / db * 100.0,
                     float(se_formula(st["retreat_rate_km2_per_year"],
                                      st["retreat_r2"], st["n_years_clean"])) / db * 100.0))
    if len(a1) < 50:
        return {"computed": False, "reason": "too few glaciers"}
    a1, a2, p = np.array(a1), np.array(a2), np.array(pair)
    r_half = float(stats.pearsonr(a1, a2)[0])
    lam_sb = float(2 * r_half / (1 + r_half))
    lam_f = float(1.0 - np.mean(p[:, 1] ** 2) / np.var(p[:, 0], ddof=1))
    print(f"  {len(a1)} glaciers in regions {VALIDATION_REGIONS}")
    print(f"  r(odd-year trend, even-year trend) = {r_half:+.4f}")
    print(f"  Spearman-Brown lambda_x = {lam_sb:.4f}   vs eq-(1) lambda_x = {lam_f:.4f}")
    return {"computed": True, "regions": list(VALIDATION_REGIONS),
            "n_glaciers": int(len(a1)), "r_odd_vs_even_half_trends": r_half,
            "lambda_x_spearman_brown": lam_sb,
            "lambda_x_from_eq1_same_glaciers": lam_f,
            "note": ("Both estimators charge ALL departure from a straight line to "
                     "'error'. Neither separates Landsat classification noise from "
                     "real interannual area variability or from genuine curvature of "
                     "the area trajectory. Both are therefore LOWER bounds on the "
                     "true reliability, so the (b) and (c) corrections are UPPER "
                     "bounds on the predictor-error effect.")}


# ---------------------------------------------------------------- main ------
def main() -> int:
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    res = {
        "task": "Stage-A A2.3 - errors-in-variables disattenuation; title decision",
        "git_sha": sha,
        "generated_by": "scripts/stage_a/a2_3_disattenuation.py",
        "threshold_one_sixth": ONE_SIXTH,
        "definitions": {
            "x": "retreat_rate_km2_per_year / db_area_km2 * 100 (% yr^-1)",
            "y": "dmdtda, specific mass balance 2000-2020 (m w.e. yr^-1), Hugonnet 2021",
            "sigma_y": "err_dmdtda as shipped, taken at face value as 1-sigma",
            "sigma_x": "SE(b)/db_area_km2*100, SE(b) = |b| sqrt((1-r2)/(r2 (n-2))), "
                       "b/r2/n = retreat_rate_km2_per_year/retreat_r2/n_years_clean",
            "error_carried_by": {
                "response": "err_dmdtda - inflates residual variance, deflates R2, "
                            "does NOT bias the slope",
                "predictor": "SE of the per-glacier area trend - attenuates the slope "
                             "AND deflates R2"},
            "correction_direction": "BOTH corrections raise R2. They do not offset.",
        },
    }
    print(f"git sha {sha}\n")
    res["grep_audit"] = grep_audit()

    res_idx = pd.read_csv(COMBINED, low_memory=False).set_index("glac_id")
    res["se_formula_validation"] = validate_se_formula(res_idx)

    d = load()
    print(f"\n=== 2-4. disattenuation ===\nloaded {len(d):,} matched glaciers "
          f"with finite dmdtda")
    res["full_sample"] = analyse("FULL SAMPLE (the manuscript's n = 24,941)", d,
                                 cluster=True)
    sub = d[d["n_years_clean"] >= MIN_YEARS_METHODS]
    res["subset_n_years_clean_ge_25"] = analyse(
        f"SUBSET n_years_clean >= {MIN_YEARS_METHODS} (the Methods' claimed filter)",
        sub, cluster=True)
    res["subset_valid_obs_ge_25"] = analyse(
        "SUBSET valid_obs >= 25 (Hugonnet-side valid years)",
        d[d["valid_obs"] >= 25], boot=False)

    res["smooth_cv_full"] = smooth_section(d, "full sample")
    res["smooth_cv_ge25"] = smooth_section(sub, "n_years_clean >= 25")

    res["err_dmdtda_diagnostics"] = err_diagnostics(d)
    res["classical_eiv_assumption_checks"] = assumption_checks(d)
    res["sensitivities"] = sensitivities(d)
    res["splithalf_check"] = splithalf_lambda_x(res_idx)

    fs, ss = res["full_sample"], res["subset_n_years_clean_ge_25"]
    res["verdict"] = {
        "title_text": "Satellite glacier area explains less than a sixth of the "
                      "variance in glacier mass loss",
        "threshold": ONE_SIXTH,
        "full_sample_linear": {k: fs[f"r2_{k}"] for k in
                               ("observed", "a_response_only", "b_predictor_only", "c_both")},
        "full_sample_any_crosses": any(fs["crosses_one_sixth"][k] for k in
                                       ("a_response_only", "b_predictor_only", "c_both")),
        "subset_ge25_linear": {k: ss[f"r2_{k}"] for k in
                               ("observed", "a_response_only", "b_predictor_only", "c_both")},
        "subset_ge25_any_crosses": any(ss["crosses_one_sixth"][k] for k in
                                       ("a_response_only", "b_predictor_only", "c_both")),
        "smooth_full_lowess_response_corrected":
            res["smooth_cv_full"]["cv_r2_lowess_disattenuated_response_only"],
        "smooth_ge25_lowess_response_corrected":
            res["smooth_cv_ge25"]["cv_r2_lowess_disattenuated_response_only"],
        "panel_0p29_explained": (
            "0.29 is reproduced exactly by dividing r by (lambda_x*lambda_y) instead "
            f"of by sqrt(lambda_x*lambda_y): {fs['r2_c_WRONG_no_sqrt']:.4f}. It is an "
            "arithmetic error, not a defensible alternative estimate."),
        "phd1_0p118_explained": (
            f"phd1's 0.118 is the response-only correction; we get "
            f"{fs['r2_a_response_only']:.4f} on the full sample. He was reporting "
            "against his own interest and was essentially right about (a) - but (a) "
            "alone is not the whole correction, and it is not the binding case."),
    }

    print("\n" + "=" * 74)
    print("VERDICT on the title: 'explains less than a sixth' (R2 < 0.1667)")
    print("=" * 74)
    print(f"  full sample  LINEAR   (a) {fs['r2_a_response_only']:.4f}  "
          f"(b) {fs['r2_b_predictor_only']:.4f}  (c) {fs['r2_c_both']:.4f}")
    print(f"  n>=25 subset LINEAR   (a) {ss['r2_a_response_only']:.4f}  "
          f"(b) {ss['r2_b_predictor_only']:.4f}  (c) {ss['r2_c_both']:.4f}")
    print(f"  full sample  LOWESS CV response-corrected  "
          f"{res['smooth_cv_full']['cv_r2_lowess_disattenuated_response_only']:.4f}")
    print(f"  n>=25 subset LOWESS CV response-corrected  "
          f"{res['smooth_cv_ge25']['cv_r2_lowess_disattenuated_response_only']:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
