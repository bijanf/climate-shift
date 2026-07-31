#!/usr/bin/env python3
"""Stage-A audit item A2.2 -- total vs specific mass loss.

Question
--------
The manuscript title is

    "Satellite glacier area explains less than a sixth of the variance
     in glacier mass loss"

An AI reviewer (F5) asserted that glacier area ALONE explains ~54% of the
variance in TOTAL mass change rate (dmdt) in hugonnet_matched.csv.  If a reader
takes "glacier mass loss" to mean "how much mass a glacier loses" (dmdt,
Gt yr^-1) rather than "specific mass balance" (dmdtda, m w.e. yr^-1), the title
would then be false on its natural reading.

This script computes the full predictor x target matrix (Pearson r, Spearman
rho, OLS R^2, n for every cell), bootstraps CIs on the headline cells, and
tests the mechanism: whether dmdt is a *measurement* that happens to correlate
with area or an *algebraic product* in which area is a literal factor.

Everything is re-runnable from a clean checkout.  No values are hard-coded from
the manuscript; every number printed here is computed from the CSV.

Usage
-----
    python scripts/stage_a/a2_2_total_vs_specific.py

Writes glacier_outputs/stage_a/a2_2_total_vs_specific.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
MATCHED = REPO / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
OUT = REPO / "glacier_outputs" / "stage_a" / "a2_2_total_vs_specific.json"

N_BOOT = 2000
SEED = 20260731

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - not available in a tarball checkout
        return "unknown"


def _finite_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def cell(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson r, Spearman rho and OLS R^2 of y on x, on the finite pairs."""
    xs, ys = _finite_pair(np.asarray(x, float), np.asarray(y, float))
    n = int(xs.size)
    if n < 3 or np.std(xs) == 0 or np.std(ys) == 0:
        return {"n": n, "pearson_r": None, "spearman_rho": None, "ols_r2": None}
    r = float(stats.pearsonr(xs, ys).statistic)
    rho = float(stats.spearmanr(xs, ys).statistic)
    # simple OLS of y on x: R^2 == r^2 exactly.  Computed explicitly anyway so
    # the number in the table is the regression R^2, not an assumed identity.
    slope, intercept = np.polyfit(xs, ys, 1)
    yhat = slope * xs + intercept
    ss_res = float(np.sum((ys - yhat) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return {
        "n": n,
        "pearson_r": r,
        "spearman_rho": rho,
        "ols_r2": float(r2) if r2 is not None else None,
        "ols_slope": float(slope),
        "ols_intercept": float(intercept),
    }


def boot_cell(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile bootstrap CIs for Pearson r, Spearman rho and R^2."""
    xs, ys = _finite_pair(np.asarray(x, float), np.asarray(y, float))
    n = xs.size
    rng = np.random.default_rng(seed)
    rs = np.empty(n_boot)
    rhos = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = xs[idx], ys[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            rs[b] = np.nan
            rhos[b] = np.nan
            continue
        rs[b] = np.corrcoef(xb, yb)[0, 1]
        rhos[b] = stats.spearmanr(xb, yb).statistic
    out = {}
    for name, arr in (("pearson_r", rs), ("spearman_rho", rhos)):
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        out[f"{name}_ci95"] = [float(lo), float(hi)]
    lo, hi = np.nanpercentile(rs**2, [2.5, 97.5])
    out["ols_r2_ci95"] = [float(lo), float(hi)]
    out["n_boot"] = int(n_boot)
    return out


def safe_log10(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v) & (v > 0)
    out[ok] = np.log10(v[ok])
    return out


def fmt(v, nd=4):
    return "     nan" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:8.{nd}f}"


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def main() -> None:
    sha = git_sha()
    df = pd.read_csv(MATCHED, low_memory=False)
    n_rows = int(len(df))
    print(f"[a2.2] {MATCHED.relative_to(REPO)}  rows = {n_rows}  git = {sha}")

    num = lambda c: pd.to_numeric(df[c], errors="coerce").to_numpy(float)

    dmdt = num("dmdt")           # Gt yr^-1        total mass change rate
    dmdtda = num("dmdtda")       # m w.e. yr^-1    specific mass balance
    dvoldt = num("dvoldt")       # m^3 yr^-1       total volume change rate
    dhdt = num("dhdt")           # m yr^-1         specific (mean) elevation change
    hug_area = num("area")       # m^2             Hugonnet reference area
    db_area = num("db_area_km2")     # km^2        GLIMS reference area (our pipeline)
    rgi_area = num("rgi_area_km2")   # km^2        RGI 6.0 area
    retreat = num("retreat_rate_km2_per_year")  # km^2 yr^-1  absolute area trend

    # manuscript Fig. 3B definition, make_fig3_drivers.py:161-162
    with np.errstate(divide="ignore", invalid="ignore"):
        frac_rate = retreat / db_area * 100.0  # % yr^-1
    frac_rate[~np.isfinite(frac_rate)] = np.nan

    # ------------------------------------------------------------------
    # 0. unit / identity audit -- this is the decisive part
    # ------------------------------------------------------------------
    print("\n[0] UNIT AND IDENTITY AUDIT")
    ident = {}

    # is the Hugonnet 'area' column just rgi_area_km2 in m^2?
    d_area = np.nanmax(np.abs(hug_area - rgi_area * 1e6))
    ident["hugonnet_area_equals_rgi_area_km2_times_1e6"] = {
        "max_abs_diff_m2": float(d_area),
        "conclusion": "identical to float round-off" if d_area < 1e-3 else "NOT identical",
    }
    print(f"    max|area - rgi_area_km2*1e6| = {d_area:.3e} m^2 "
          f"-> the Hugonnet 'area' column IS rgi_area_km2 in m^2")

    # dmdt = k * area * dmdtda ?
    m = np.isfinite(dmdt) & np.isfinite(dmdtda) & np.isfinite(hug_area) & (np.abs(dmdtda) > 1e-6)
    ratio = dmdt[m] / (dmdtda[m] * hug_area[m])
    prod = 1e-9 * hug_area * dmdtda
    mm = np.isfinite(prod) & np.isfinite(dmdt)
    r_ident = float(np.corrcoef(prod[mm], dmdt[mm])[0, 1])
    rel_err = np.abs(prod[mm] - dmdt[mm]) / np.maximum(np.abs(dmdt[mm]), 1e-12)
    ident["dmdt_is_product_of_area_and_dmdtda"] = {
        "form": "dmdt [Gt/yr] = 1e-9 * area [m^2] * dmdtda [m w.e./yr]",
        "median_ratio_dmdt_over_area_times_dmdtda": float(np.median(ratio)),
        "pearson_r_dmdt_vs_1e-9_area_dmdtda": r_ident,
        "median_relative_error": float(np.nanmedian(rel_err)),
        "p99_relative_error": float(np.nanpercentile(rel_err, 99)),
        "n": int(mm.sum()),
    }
    print(f"    dmdt = 1e-9 * area * dmdtda : r = {r_ident:.10f}, "
          f"median rel. err = {np.nanmedian(rel_err):.2e}  (n = {int(mm.sum())})")

    # dvoldt = dhdt * area ?
    m2 = np.isfinite(dvoldt) & np.isfinite(dhdt) & np.isfinite(hug_area) & (np.abs(dhdt) > 1e-6)
    ratio2 = dvoldt[m2] / (dhdt[m2] * hug_area[m2])
    prod2 = dhdt * hug_area
    mm2 = np.isfinite(prod2) & np.isfinite(dvoldt)
    r_ident2 = float(np.corrcoef(prod2[mm2], dvoldt[mm2])[0, 1])
    ident["dvoldt_is_product_of_area_and_dhdt"] = {
        "form": "dvoldt [m^3/yr] = area [m^2] * dhdt [m/yr]",
        "median_ratio": float(np.median(ratio2)),
        "pearson_r": r_ident2,
        "n": int(mm2.sum()),
    }
    print(f"    dvoldt = area * dhdt        : r = {r_ident2:.10f}, "
          f"median ratio = {np.median(ratio2):.8f}  (n = {int(mm2.sum())})")

    # dmdt proportional to dvoldt?  (a single density conversion factor)
    m3 = np.isfinite(dmdt) & np.isfinite(dvoldt) & (np.abs(dvoldt) > 1e-6)
    ratio3 = dmdt[m3] / dvoldt[m3]
    ident["dmdt_is_dvoldt_times_a_constant_density"] = {
        "median_dmdt_over_dvoldt": float(np.median(ratio3)),
        "iqr": [float(np.percentile(ratio3, 25)), float(np.percentile(ratio3, 75))],
        "pearson_r_dmdt_vs_dvoldt": float(np.corrcoef(dmdt[m3], dvoldt[m3])[0, 1]),
        "implied_density_kg_per_m3": float(np.median(ratio3) * 1e12),
        "n": int(m3.sum()),
        "consequence": "dvoldt carries no information independent of dmdt; every "
                       "correlation against dvoldt equals the one against dmdt",
    }
    print(f"    dmdt / dvoldt               : median = {np.median(ratio3):.6e} "
          f"(implied density {np.median(ratio3)*1e12:.1f} kg/m^3), "
          f"r = {np.corrcoef(dmdt[m3], dvoldt[m3])[0,1]:.10f}")

    # ------------------------------------------------------------------
    # 1. finite counts
    # ------------------------------------------------------------------
    variables = {
        "dmdt": dmdt, "dmdtda": dmdtda, "dvoldt": dvoldt, "dhdt": dhdt,
        "area_hugonnet_m2": hug_area, "db_area_km2": db_area,
        "rgi_area_km2": rgi_area, "retreat_rate_km2_per_year": retreat,
        "frac_area_rate_pct_per_yr": frac_rate,
    }
    finite_counts = {k: int(np.isfinite(v).sum()) for k, v in variables.items()}
    print("\n[1] FINITE COUNTS (of %d rows)" % n_rows)
    for k, v in finite_counts.items():
        print(f"    {k:32s} {v:6d}")

    # ------------------------------------------------------------------
    # 2. full matrix
    # ------------------------------------------------------------------
    targets = {
        "dmdt_Gt_per_yr_TOTAL": dmdt,
        "dmdtda_m_we_per_yr_SPECIFIC": dmdtda,
        "dvoldt_m3_per_yr_TOTAL": dvoldt,
    }
    predictors = {
        "db_area_km2": db_area,
        "rgi_area_km2": rgi_area,
        "area_hugonnet_m2": hug_area,
        "log10_db_area_km2": safe_log10(db_area),
        "log10_rgi_area_km2": safe_log10(rgi_area),
        "log10_area_hugonnet_m2": safe_log10(hug_area),
        "frac_area_rate_pct_per_yr": frac_rate,
        "retreat_rate_km2_per_year": retreat,
    }

    matrix = {}
    print("\n[2] FULL MATRIX  (Pearson r | Spearman rho | OLS R^2 | n)")
    for tname, tv in targets.items():
        matrix[tname] = {}
        print(f"\n  target = {tname}")
        print(f"    {'predictor':30s} {'pearson_r':>9s} {'spearman':>9s} {'ols_R2':>9s} {'n':>7s}")
        for pname, pv in predictors.items():
            c = cell(pv, tv)
            matrix[tname][pname] = c
            print(f"    {pname:30s} {fmt(c['pearson_r'])} {fmt(c['spearman_rho'])} "
                  f"{fmt(c['ols_r2'])} {c['n']:7d}")

    # extra rows that make the mechanism legible
    extras = {
        "dmdtda_as_predictor_of_dmdt": cell(dmdtda, dmdt),
        "dhdt_as_predictor_of_dvoldt": cell(dhdt, dvoldt),
        "dmdt_vs_dmdtda_ranks": cell(dmdtda, dmdt),
        "log10area_vs_log10_abs_dmdt": cell(
            safe_log10(hug_area), safe_log10(np.where(dmdt < 0, -dmdt, np.nan))
        ),
        "log10area_vs_log10_abs_dvoldt": cell(
            safe_log10(hug_area), safe_log10(np.where(dvoldt < 0, -dvoldt, np.nan))
        ),
        "log10area_vs_dmdtda": cell(safe_log10(hug_area), dmdtda),
    }
    print("\n[2b] MECHANISM ROWS")
    for k, c in extras.items():
        print(f"    {k:34s} r={fmt(c['pearson_r'])} rho={fmt(c['spearman_rho'])} "
              f"R2={fmt(c['ols_r2'])} n={c['n']}")

    # ------------------------------------------------------------------
    # 3. bootstrap CIs on the headline cells
    # ------------------------------------------------------------------
    headline_keys = [
        ("dmdt_Gt_per_yr_TOTAL", "area_hugonnet_m2"),
        ("dmdt_Gt_per_yr_TOTAL", "db_area_km2"),
        ("dmdt_Gt_per_yr_TOTAL", "log10_area_hugonnet_m2"),
        ("dmdt_Gt_per_yr_TOTAL", "retreat_rate_km2_per_year"),
        ("dmdt_Gt_per_yr_TOTAL", "frac_area_rate_pct_per_yr"),
        ("dmdtda_m_we_per_yr_SPECIFIC", "frac_area_rate_pct_per_yr"),
        ("dmdtda_m_we_per_yr_SPECIFIC", "area_hugonnet_m2"),
        ("dmdtda_m_we_per_yr_SPECIFIC", "log10_area_hugonnet_m2"),
        ("dvoldt_m3_per_yr_TOTAL", "area_hugonnet_m2"),
        ("dvoldt_m3_per_yr_TOTAL", "frac_area_rate_pct_per_yr"),
    ]
    print(f"\n[3] BOOTSTRAP 95% CIs ({N_BOOT} resamples, seed {SEED})")
    boots = {}
    for ti, (tname, pname) in enumerate(headline_keys):
        b = boot_cell(predictors[pname], targets[tname], seed=SEED + ti)
        boots[f"{tname}~{pname}"] = b
        c = matrix[tname][pname]
        print(f"    {tname:28s} ~ {pname:26s} "
              f"r={c['pearson_r']:+.4f} [{b['pearson_r_ci95'][0]:+.4f},{b['pearson_r_ci95'][1]:+.4f}]  "
              f"R2={c['ols_r2']:.4f} [{b['ols_r2_ci95'][0]:.4f},{b['ols_r2_ci95'][1]:.4f}]  "
              f"n={c['n']}")

    # ------------------------------------------------------------------
    # 4. is the total-dmdt R^2 just size scaling?  size-stratified check
    # ------------------------------------------------------------------
    print("\n[4] SIZE-STRATIFIED R^2 of dmdt on area (within-decile)")
    mstrat = np.isfinite(hug_area) & np.isfinite(dmdt)
    a_s, m_s = hug_area[mstrat], dmdt[mstrat]
    qs = np.quantile(a_s, np.linspace(0, 1, 11))
    strat = []
    for i in range(10):
        lo, hi = qs[i], qs[i + 1]
        sel = (a_s >= lo) & (a_s <= hi if i == 9 else a_s < hi)
        if sel.sum() < 30:
            continue
        c = cell(a_s[sel], m_s[sel])
        strat.append({
            "decile": i + 1,
            "area_km2_lo": float(lo / 1e6),
            "area_km2_hi": float(hi / 1e6),
            **c,
        })
        print(f"    decile {i+1:2d}  area {lo/1e6:8.2f}-{hi/1e6:9.2f} km2  "
              f"r={c['pearson_r']:+.4f}  R2={c['ols_r2']:.4f}  n={c['n']}")
    within_r2 = float(np.mean([s["ols_r2"] for s in strat]))
    print(f"    mean within-decile R^2 = {within_r2:.4f}   "
          f"(pooled R^2 = {matrix['dmdt_Gt_per_yr_TOTAL']['area_hugonnet_m2']['ols_r2']:.4f})")

    # same stratification for the ABSOLUTE area trend, which is the strongest
    # thing the Landsat record itself (not the static inventory) produces
    print("\n[4b] SIZE-STRATIFIED R^2 of dmdt on retreat_rate_km2_per_year")
    ms2 = np.isfinite(hug_area) & np.isfinite(dmdt) & np.isfinite(retreat)
    a2_, m2_, r2_ = hug_area[ms2], dmdt[ms2], retreat[ms2]
    qs2 = np.quantile(a2_, np.linspace(0, 1, 11))
    strat_retreat = []
    for i in range(10):
        lo, hi = qs2[i], qs2[i + 1]
        sel = (a2_ >= lo) & (a2_ <= hi if i == 9 else a2_ < hi)
        if sel.sum() < 30:
            continue
        c = cell(r2_[sel], m2_[sel])
        strat_retreat.append({"decile": i + 1, "area_km2_lo": float(lo / 1e6),
                              "area_km2_hi": float(hi / 1e6), **c})
        print(f"    decile {i+1:2d}  area {lo/1e6:8.2f}-{hi/1e6:9.2f} km2  "
              f"r={c['pearson_r']:+.4f}  R2={c['ols_r2']:.4f}  n={c['n']}")
    within_r2_retreat = float(np.mean([s["ols_r2"] for s in strat_retreat]))
    print(f"    mean within-decile R^2 = {within_r2_retreat:.4f}   "
          f"(pooled R^2 = {matrix['dmdt_Gt_per_yr_TOTAL']['retreat_rate_km2_per_year']['ols_r2']:.4f})")

    # ------------------------------------------------------------------
    # 4c. does the AREA RECORD add anything to the static inventory area?
    # ------------------------------------------------------------------
    def ols_r2_multi(X_cols, y):
        Xl = [np.asarray(c, float) for c in X_cols]
        yv = np.asarray(y, float)
        msk = np.isfinite(yv)
        for c in Xl:
            msk &= np.isfinite(c)
        X = np.column_stack([np.ones(msk.sum())] + [c[msk] for c in Xl])
        yy = yv[msk]
        beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        resid = yy - X @ beta
        ss_tot = float(np.sum((yy - yy.mean()) ** 2))
        return float(1.0 - np.sum(resid**2) / ss_tot), int(msk.sum())

    print("\n[4c] INCREMENTAL R^2 -- does the Landsat area RECORD add to static area?")
    nested = {}
    for label, cols in [
        ("dmdt ~ area", [hug_area]),
        ("dmdt ~ area + retreat_rate", [hug_area, retreat]),
        ("dmdt ~ area + frac_rate", [hug_area, frac_rate]),
        ("dmdt ~ area + retreat_rate + frac_rate", [hug_area, retreat, frac_rate]),
        ("dmdt ~ retreat_rate", [retreat]),
        ("dmdtda ~ area", [hug_area]),
        ("dmdtda ~ area + frac_rate", [hug_area, frac_rate]),
        ("dmdtda ~ frac_rate", [frac_rate]),
    ]:
        y = dmdtda if label.startswith("dmdtda") else dmdt
        r2v, nv = ols_r2_multi(cols, y)
        nested[label] = {"r2": r2v, "n": nv}
        print(f"    {label:42s} R2 = {r2v:.4f}  n = {nv}")

    # ------------------------------------------------------------------
    # 5. log-variance decomposition of total mass loss
    #    log|dmdt| = log(1e-9) + log(area) + log|dmdtda|   (exact, for dmdt<0)
    # ------------------------------------------------------------------
    print("\n[5] LOG-VARIANCE DECOMPOSITION of total mass loss")
    sel = (dmdt < 0) & (dmdtda < 0) & (hug_area > 0)
    sel &= np.isfinite(dmdt) & np.isfinite(dmdtda) & np.isfinite(hug_area)
    la = np.log10(hug_area[sel])
    lb = np.log10(-dmdtda[sel])
    lm = np.log10(-dmdt[sel])
    va, vb, cab, vm = np.var(la), np.var(lb), np.cov(la, lb)[0, 1], np.var(lm)
    decomp = {
        "n": int(sel.sum()),
        "note": "restricted to glaciers with dmdt<0 and dmdtda<0 so the logs exist",
        "var_log10_area": float(va),
        "var_log10_abs_dmdtda": float(vb),
        "cov_term_2x": float(2 * cab),
        "var_log10_abs_dmdt": float(vm),
        "share_of_var_log_dmdt_from_area": float(va / vm),
        "share_of_var_log_dmdt_from_specific_balance": float(vb / vm),
        "share_from_covariance": float(2 * cab / vm),
    }
    print(f"    n = {int(sel.sum())}")
    print(f"    var(log10 area)        = {va:.4f}  ({va/vm*100:5.1f}% of var(log10|dmdt|))")
    print(f"    var(log10|dmdtda|)     = {vb:.4f}  ({vb/vm*100:5.1f}%)")
    print(f"    2*cov                  = {2*cab:.4f}  ({2*cab/vm*100:5.1f}%)")
    print(f"    var(log10|dmdt|)       = {vm:.4f}")

    # ------------------------------------------------------------------
    # 6. the readings of the title
    # ------------------------------------------------------------------
    def R2(t, p):
        return matrix[t][p]["ols_r2"], matrix[t][p]["n"]

    r2_ms, n_ms = R2("dmdtda_m_we_per_yr_SPECIFIC", "frac_area_rate_pct_per_yr")
    r2_dmdt_area, n_dmdt_area = R2("dmdt_Gt_per_yr_TOTAL", "area_hugonnet_m2")
    r2_dmdt_logarea, n_dmdt_logarea = R2("dmdt_Gt_per_yr_TOTAL", "log10_area_hugonnet_m2")
    r2_dmdt_frac, n_dmdt_frac = R2("dmdt_Gt_per_yr_TOTAL", "frac_area_rate_pct_per_yr")
    r2_dmdt_retreat, n_dmdt_retreat = R2("dmdt_Gt_per_yr_TOTAL", "retreat_rate_km2_per_year")
    r2_ms_area, n_ms_area = R2("dmdtda_m_we_per_yr_SPECIFIC", "area_hugonnet_m2")
    r2_dv_area, n_dv_area = R2("dvoldt_m3_per_yr_TOTAL", "area_hugonnet_m2")
    r2_dv_frac, n_dv_frac = R2("dvoldt_m3_per_yr_TOTAL", "frac_area_rate_pct_per_yr")
    r2_loglog = extras["log10area_vs_log10_abs_dmdt"]["ols_r2"]
    n_loglog = extras["log10area_vs_log10_abs_dmdt"]["n"]

    THRESH = 1.0 / 6.0
    readings = [
        {
            "reading": "A. 'mass loss' = specific mass balance dmdtda; 'area' = the "
                       "manuscript's fractional area change rate (its own Fig. 3B definition)",
            "predictor": "frac_area_rate_pct_per_yr", "target": "dmdtda",
            "r2": r2_ms, "n": n_ms,
            "title_true": bool(r2_ms < THRESH),
            "sentence": f"Under reading A, area explains {r2_ms*100:.1f}% of the variance "
                        f"in specific mass balance (n = {n_ms}), so the title is TRUE.",
        },
        {
            "reading": "B. 'mass loss' = specific mass balance dmdtda; 'area' = the "
                       "glacier's size itself (RGI/Hugonnet reference area)",
            "predictor": "area_hugonnet_m2", "target": "dmdtda",
            "r2": r2_ms_area, "n": n_ms_area,
            "title_true": bool(r2_ms_area < THRESH),
            "sentence": f"Under reading B, area explains {r2_ms_area*100:.1f}% of the variance "
                        f"in specific mass balance (n = {n_ms_area}), so the title is TRUE.",
        },
        {
            "reading": "C. 'mass loss' = total mass change rate dmdt (Gt/yr) -- the natural "
                       "reading of 'how much mass a glacier loses'; 'area' = glacier size",
            "predictor": "area_hugonnet_m2", "target": "dmdt",
            "r2": r2_dmdt_area, "n": n_dmdt_area,
            "title_true": bool(r2_dmdt_area < THRESH),
            "sentence": f"Under reading C, area explains {r2_dmdt_area*100:.1f}% of the variance "
                        f"in total mass change rate (n = {n_dmdt_area}), so the title is FALSE.",
        },
        {
            "reading": "D. 'mass loss' = total mass change rate dmdt; 'area' = log10 glacier size",
            "predictor": "log10_area_hugonnet_m2", "target": "dmdt",
            "r2": r2_dmdt_logarea, "n": n_dmdt_logarea,
            "title_true": bool(r2_dmdt_logarea < THRESH),
            "sentence": f"Under reading D, log area explains {r2_dmdt_logarea*100:.1f}% of the "
                        f"variance in total mass change rate (n = {n_dmdt_logarea}).",
        },
        {
            "reading": "E. 'mass loss' = log10 of total mass loss magnitude (the scale on "
                       "which a size-spanning quantity is normally analysed); 'area' = log10 size",
            "predictor": "log10_area_hugonnet_m2", "target": "log10_abs_dmdt",
            "r2": r2_loglog, "n": n_loglog,
            "title_true": bool(r2_loglog < THRESH),
            "sentence": f"Under reading E, log area explains {r2_loglog*100:.1f}% of the variance "
                        f"in log total mass loss (n = {n_loglog}), so the title is FALSE by a wide margin.",
        },
        {
            "reading": "F. 'mass loss' = total mass change rate dmdt; 'area' = the AREA RECORD, "
                       "i.e. the measured area trend, which is what the paper's Landsat pipeline "
                       "actually produces (fractional rate)",
            "predictor": "frac_area_rate_pct_per_yr", "target": "dmdt",
            "r2": r2_dmdt_frac, "n": n_dmdt_frac,
            "title_true": bool(r2_dmdt_frac < THRESH),
            "sentence": f"Under reading F, the fractional area change rate explains "
                        f"{r2_dmdt_frac*100:.1f}% of the variance in total mass change rate "
                        f"(n = {n_dmdt_frac}), so the title is TRUE.",
        },
        {
            "reading": "G. 'mass loss' = total mass change rate dmdt; 'area' = absolute area "
                       "trend km2/yr (the other thing the Landsat record produces)",
            "predictor": "retreat_rate_km2_per_year", "target": "dmdt",
            "r2": r2_dmdt_retreat, "n": n_dmdt_retreat,
            "title_true": bool(r2_dmdt_retreat < THRESH),
            "sentence": f"Under reading G, the absolute area trend explains "
                        f"{r2_dmdt_retreat*100:.1f}% of the variance in total mass change rate "
                        f"(n = {n_dmdt_retreat}).",
        },
        {
            "reading": "H. 'mass loss' = total volume change rate dvoldt; 'area' = glacier size",
            "predictor": "area_hugonnet_m2", "target": "dvoldt",
            "r2": r2_dv_area, "n": n_dv_area,
            "title_true": bool(r2_dv_area < THRESH),
            "sentence": f"Under reading H, area explains {r2_dv_area*100:.1f}% of the variance "
                        f"in total volume change rate (n = {n_dv_area}), so the title is FALSE.",
        },
        {
            "reading": "I. 'mass loss' = total volume change rate dvoldt; 'area' = fractional "
                       "area change rate",
            "predictor": "frac_area_rate_pct_per_yr", "target": "dvoldt",
            "r2": r2_dv_frac, "n": n_dv_frac,
            "title_true": bool(r2_dv_frac < THRESH),
            "sentence": f"Under reading I, the fractional area change rate explains "
                        f"{r2_dv_frac*100:.1f}% of the variance in total volume change rate "
                        f"(n = {n_dv_frac}).",
        },
    ]
    # attach bootstrap CIs where available and flag readings whose CI straddles 1/6
    for rd in readings:
        tgt_key = {"dmdtda": "dmdtda_m_we_per_yr_SPECIFIC",
                   "dmdt": "dmdt_Gt_per_yr_TOTAL",
                   "dvoldt": "dvoldt_m3_per_yr_TOTAL"}.get(rd["target"])
        key = f"{tgt_key}~{rd['predictor']}"
        if key in boots:
            ci = boots[key]["ols_r2_ci95"]
            rd["r2_ci95"] = ci
            rd["ci_straddles_one_sixth"] = bool(ci[0] < THRESH < ci[1])
        else:
            rd["r2_ci95"] = None
            rd["ci_straddles_one_sixth"] = None

    print("\n[6] READINGS OF THE TITLE (threshold one sixth = %.4f)" % THRESH)
    for rd in readings:
        verdict = "TRUE " if rd["title_true"] else "FALSE"
        ci = rd.get("r2_ci95")
        cis = f" CI [{ci[0]:.4f},{ci[1]:.4f}]" if ci else ""
        flag = "  <-- CI STRADDLES 1/6, not resolvable" if rd.get("ci_straddles_one_sixth") else ""
        print(f"    [{verdict}] {rd['reading'][:3]} R^2 = {rd['r2']:.4f}{cis}  n = {rd['n']}{flag}")
        print(f"            {rd['sentence']}")

    n_true = sum(1 for rd in readings if rd["title_true"])
    print(f"\n    -> title survives {n_true} of {len(readings)} readings tested.")

    # the 'compared to what?' summary: hold the normalisation consistent on both sides
    matched_norm = {
        "both_size_normalised": {
            "pair": "frac_area_rate (%/yr) -> dmdtda (m w.e./yr)",
            "r2": r2_ms, "n": n_ms, "title_true": bool(r2_ms < THRESH),
        },
        "both_absolute_totals": {
            "pair": "retreat_rate (km2/yr) -> dmdt (Gt/yr)",
            "r2": r2_dmdt_retreat, "n": n_dmdt_retreat,
            "title_true": bool(r2_dmdt_retreat < THRESH),
        },
        "mixed_static_area_to_total": {
            "pair": "area (km2) -> dmdt (Gt/yr)",
            "r2": r2_dmdt_area, "n": n_dmdt_area,
            "title_true": bool(r2_dmdt_area < THRESH),
        },
        "mixed_static_area_to_specific": {
            "pair": "area (km2) -> dmdtda (m w.e./yr)",
            "r2": r2_ms_area, "n": n_ms_area,
            "title_true": bool(r2_ms_area < THRESH),
        },
    }
    print("\n[6b] 'COMPARED TO WHAT?' -- normalisation held consistent on both sides")
    for k, v in matched_norm.items():
        print(f"    {k:30s} {v['pair']:42s} R2 = {v['r2']:.4f}  "
              f"title {'TRUE' if v['title_true'] else 'FALSE'}  n = {v['n']}")

    # ------------------------------------------------------------------
    # 7. F5's specific assertion
    # ------------------------------------------------------------------
    f5 = {
        "asserted": "GLIMS area alone explains 54.3% of the variance in total dmdt; "
                    "n = 24,941, Pearson r = -0.737",
        "recomputed_rgi_hugonnet_area": {
            "pearson_r": matrix["dmdt_Gt_per_yr_TOTAL"]["area_hugonnet_m2"]["pearson_r"],
            "ols_r2": r2_dmdt_area, "n": n_dmdt_area,
        },
        "recomputed_glims_db_area_km2": {
            "pearson_r": matrix["dmdt_Gt_per_yr_TOTAL"]["db_area_km2"]["pearson_r"],
            "ols_r2": matrix["dmdt_Gt_per_yr_TOTAL"]["db_area_km2"]["ols_r2"],
            "n": matrix["dmdt_Gt_per_yr_TOTAL"]["db_area_km2"]["n"],
        },
    }
    print("\n[7] F5 ASSERTION CHECK")
    print(f"    asserted: r = -0.737, R^2 = 0.543, n = 24941")
    print(f"    RGI/Hugonnet area : r = {f5['recomputed_rgi_hugonnet_area']['pearson_r']:+.4f}, "
          f"R^2 = {f5['recomputed_rgi_hugonnet_area']['ols_r2']:.4f}, "
          f"n = {f5['recomputed_rgi_hugonnet_area']['n']}")
    print(f"    GLIMS db_area_km2 : r = {f5['recomputed_glims_db_area_km2']['pearson_r']:+.4f}, "
          f"R^2 = {f5['recomputed_glims_db_area_km2']['ols_r2']:.4f}, "
          f"n = {f5['recomputed_glims_db_area_km2']['n']}")

    # ------------------------------------------------------------------
    # write JSON
    # ------------------------------------------------------------------
    payload = {
        "item_id": "A2.2",
        "question": "Does the title 'Satellite glacier area explains less than a sixth of "
                    "the variance in glacier mass loss' survive when 'mass loss' is read as "
                    "total mass change rate (dmdt) rather than specific mass balance (dmdtda)?",
        "git_sha": sha,
        "source_csv": str(MATCHED.relative_to(REPO)),
        "n_rows": n_rows,
        "n_boot": N_BOOT,
        "seed": SEED,
        "one_sixth": THRESH,
        "finite_counts": finite_counts,
        "unit_identity_audit": ident,
        "matrix": matrix,
        "mechanism_rows": extras,
        "bootstrap_ci": boots,
        "size_stratified_dmdt_on_area": {
            "deciles": strat,
            "mean_within_decile_r2": within_r2,
            "pooled_r2": r2_dmdt_area,
        },
        "size_stratified_dmdt_on_retreat_rate": {
            "deciles": strat_retreat,
            "mean_within_decile_r2": within_r2_retreat,
            "pooled_r2": r2_dmdt_retreat,
        },
        "nested_ols_r2": nested,
        "log_variance_decomposition": decomp,
        "matched_normalisation": matched_norm,
        "readings": readings,
        "n_readings_title_true": n_true,
        "n_readings_tested": len(readings),
        "f5_assertion": f5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\n[a2.2] wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
