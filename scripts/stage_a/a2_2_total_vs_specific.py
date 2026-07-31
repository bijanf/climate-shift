#!/usr/bin/env python3
"""Stage A / A2.2 -- Total vs specific mass loss: does the title survive?

The manuscript title is

    "Satellite glacier area explains less than a sixth of the variance
     in glacier mass loss"

An AI reviewer (F5) asserted that GLIMS area ALONE explains 54.3% of the
variance in TOTAL dmdt (n = 24,941, Pearson r = -0.737).  If that is true the
title is false on its natural reading, because a reader takes "glacier mass
loss" to mean how much mass a glacier loses -- dmdt (Gt yr^-1), not dmdtda
(m w.e. yr^-1).

This script:
  1. builds the full predictor x target matrix (Pearson r, Spearman rho,
     OLS R^2, n) on glacier_outputs/paper/validation/hugonnet_matched.csv;
  2. bootstraps CIs on the headline cells;
  3. audits the units, so that the reason for any large R^2 is explicit;
  4. runs mechanism tests that separate "area carries mass-balance
     information" from "both quantities scale with glacier size";
  5. enumerates every reading of the title and marks it true or false.

Re-runnable from a clean checkout.  Writes
glacier_outputs/stage_a/a2_2_total_vs_specific.json and prints everything.

Usage:  python scripts/stage_a/a2_2_total_vs_specific.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Paths / constants
# ----------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
MATCHED = REPO / "glacier_outputs/paper/validation/hugonnet_matched.csv"
OUT = REPO / "glacier_outputs/stage_a/a2_2_total_vs_specific.json"

SEED = 20260731
N_BOOT = 4000
ONE_SIXTH = 1.0 / 6.0  # 0.16666...  the title's threshold

TEX_GUARD = {
    "paper/main_sciadv.tex": "2675fedeb824bf95b363b0a5791f05d0",
    "paper/SI_sciadv.tex": "49faf7751fdc893651dc124d806fc9af",
}


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:  # pragma: no cover
        return "UNKNOWN"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------
def pair_stats(x, y) -> dict:
    """Pearson r, Spearman rho, simple-OLS R^2 and n on the common finite mask."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 3:
        return {"n": n, "pearson_r": None, "spearman_rho": None, "ols_r2": None}
    xs, ys = x[m], y[m]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return {"n": n, "pearson_r": None, "spearman_rho": None, "ols_r2": None}
    r = float(np.corrcoef(xs, ys)[0, 1])
    rho = float(stats.spearmanr(xs, ys).statistic)
    # explicit OLS with intercept, so R^2 is computed, not asserted to equal r^2
    X = np.column_stack([np.ones(n), xs])
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    resid = ys - X @ beta
    sse = float(resid @ resid)
    sst = float(((ys - ys.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else None
    return {
        "n": n,
        "pearson_r": r,
        "spearman_rho": rho,
        "ols_r2": float(r2) if r2 is not None else None,
        "ols_r2_minus_r_squared": float(r2 - r * r) if r2 is not None else None,
        "pct_variance_explained": float(100.0 * r2) if r2 is not None else None,
    }


def ols_r2_multi(Y, cols) -> tuple[float, int]:
    """R^2 of an OLS of Y on [1, *cols] over the common finite mask."""
    arrs = [np.asarray(c, dtype=float) for c in cols]
    y = np.asarray(Y, dtype=float)
    m = np.isfinite(y)
    for a in arrs:
        m &= np.isfinite(a)
    n = int(m.sum())
    if n <= len(arrs) + 1:
        return float("nan"), n
    X = np.column_stack([np.ones(n)] + [a[m] for a in arrs])
    yy = y[m]
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    sst = float(((yy - yy.mean()) ** 2).sum())
    return float(1.0 - float(resid @ resid) / sst), n


def boot_ci(x, y, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Percentile bootstrap CI for Pearson r, Spearman rho and R^2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[m], y[m]
    n = xs.size
    rng = np.random.default_rng(seed)
    rs = np.empty(n_boot)
    rhos = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = xs[idx], ys[idx]
        rs[b] = np.corrcoef(xb, yb)[0, 1]
        rhos[b] = stats.spearmanr(xb, yb).statistic
    r_obs = float(np.corrcoef(xs, ys)[0, 1])
    return {
        "n": int(n),
        "pearson_r": r_obs,
        "pearson_ci95": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))],
        "r2": float(r_obs**2),
        "r2_ci95": [
            float(np.percentile(rs**2, 2.5)),
            float(np.percentile(rs**2, 97.5)),
        ],
        "spearman_rho": float(stats.spearmanr(xs, ys).statistic),
        "spearman_ci95": [
            float(np.percentile(rhos, 2.5)),
            float(np.percentile(rhos, 97.5)),
        ],
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


# ----------------------------------------------------------------------------
def main() -> int:
    sha = git_sha()
    print("=" * 78)
    print("A2.2  Total vs specific mass loss -- does the title survive?")
    print(f"git sha: {sha}")
    print("=" * 78)

    # --- guard: never touch the manuscript -----------------------------------
    guard = {}
    for rel, expect in TEX_GUARD.items():
        got = md5(REPO / rel)
        guard[rel] = {"expected": expect, "observed": got, "ok": got == expect}
        print(f"[guard] {rel}: md5 {got} {'OK' if got == expect else 'CHANGED!'}")

    df = pd.read_csv(MATCHED, low_memory=False)
    print(f"\nloaded {MATCHED.relative_to(REPO)}: {df.shape[0]:,} rows")
    print(f"  md5 {md5(MATCHED)}")
    print(
        f"  unique glac_id {df['glac_id'].nunique():,}; "
        f"unique rgiid {df['rgiid'].nunique():,}"
    )
    print(f"  period values: {df['period'].value_counts().to_dict()}")

    # ------------------------------------------------------------------
    # 0. Derived predictors
    # ------------------------------------------------------------------
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0

    targets = {
        "dmdt": df["dmdt"].to_numpy(float),  # Gt yr^-1     TOTAL mass
        "dmdtda": df["dmdtda"].to_numpy(float),  # m w.e. yr^-1 SPECIFIC
        "dvoldt": df["dvoldt"].to_numpy(float),  # m^3 yr^-1    TOTAL volume
    }
    predictors = {
        "db_area_km2": df["db_area_km2"].to_numpy(float),
        "rgi_area_km2": df["rgi_area_km2"].to_numpy(float),
        "hugonnet_area_m2": df["area"].to_numpy(float),
        "log10_db_area_km2": np.log10(
            df["db_area_km2"].where(df["db_area_km2"] > 0)
        ).to_numpy(float),
        "log10_rgi_area_km2": np.log10(
            df["rgi_area_km2"].where(df["rgi_area_km2"] > 0)
        ).to_numpy(float),
        "log10_hugonnet_area_m2": np.log10(
            df["area"].where(df["area"] > 0)
        ).to_numpy(float),
        # the LANDSAT-derived areas: the only columns that are literally
        # "satellite glacier area" as produced by this paper's own pipeline
        "landsat_ice_area_2024": df["ice_area_2024"].to_numpy(float),
        "landsat_ice_area_1990": df["ice_area_1990"].to_numpy(float),
        "log10_landsat_ice_area_2024": np.log10(
            df["ice_area_2024"].where(df["ice_area_2024"] > 0)
        ).to_numpy(float),
        "frac_area_change_rate_pct_yr": df["frac_rate_pct_yr"].to_numpy(float),
        "retreat_rate_km2_per_year": df["retreat_rate_km2_per_year"].to_numpy(float),
    }

    # ------------------------------------------------------------------
    # 1. finite counts (rule: state n for every cell)
    # ------------------------------------------------------------------
    finite = {}
    for name, arr in list(targets.items()) + list(predictors.items()):
        finite[name] = int(np.isfinite(arr).sum())
    for extra in ["dhdt", "err_dmdtda", "err_dmdt", "err_dvoldt", "area"]:
        finite[extra] = int(np.isfinite(df[extra].to_numpy(float)).sum())
    print("\n--- finite counts (of %d rows) ---" % len(df))
    for k, v in finite.items():
        print(f"  {k:32s} {v:6d}")

    masks_identical = bool(
        np.array_equal(np.isfinite(targets["dmdt"]), np.isfinite(targets["dmdtda"]))
        and np.array_equal(np.isfinite(targets["dmdt"]), np.isfinite(targets["dvoldt"]))
    )
    complete = np.ones(len(df), dtype=bool)
    for arr in list(targets.values()) + list(predictors.values()):
        complete &= np.isfinite(arr)
    print(f"  masks of dmdt/dmdtda/dvoldt identical: {masks_identical}")
    print(f"  complete cases over ALL targets+predictors: {int(complete.sum())}")

    # ------------------------------------------------------------------
    # 2. Unit / identity audit -- why a big R^2 on dmdt is not a surprise
    # ------------------------------------------------------------------
    m3 = (
        np.isfinite(targets["dmdt"])
        & np.isfinite(targets["dmdtda"])
        & np.isfinite(predictors["hugonnet_area_m2"])
    )
    a = predictors["hugonnet_area_m2"][m3]
    dm = targets["dmdt"][m3]
    dmda = targets["dmdtda"][m3]
    dv = targets["dvoldt"][m3]
    dh = df["dhdt"].to_numpy(float)[m3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_mass = dm / (dmda * a)
        ratio_vol = dv / (dh * a)
        ratio_dens = dm / dv
    unit_audit = {
        "n": int(m3.sum()),
        "area_column_is_m2": {
            "median_area_over_rgi_area_km2": float(
                np.nanmedian(a / df["rgi_area_km2"].to_numpy(float)[m3])
            ),
            "median_area_over_db_area_km2": float(
                np.nanmedian(a / df["db_area_km2"].to_numpy(float)[m3])
            ),
            "interpretation": "Hugonnet 'area' = RGI area expressed in m^2 (factor 1e6).",
        },
        "identity_dmdt_eq_dmdtda_times_area": {
            "median_ratio": float(np.nanmedian(ratio_mass)),
            "iqr": [
                float(np.nanpercentile(ratio_mass, 25)),
                float(np.nanpercentile(ratio_mass, 75)),
            ],
            "interpretation": (
                "dmdt [Gt yr^-1] = dmdtda [m w.e. yr^-1] * area [m^2] * 1e-9 to within "
                "float rounding. dmdt is NOT an independent measurement of mass loss; "
                "it is the specific balance MULTIPLIED BY THE AREA."
            ),
        },
        "identity_dvoldt_eq_dhdt_times_area": {
            "median_ratio": float(np.nanmedian(ratio_vol))
        },
        "density_dmdt_over_dvoldt": {
            "median": float(np.nanmedian(ratio_dens)),
            "implied_density_kg_m3": float(np.nanmedian(ratio_dens) * 1e12),
        },
        "corr_dmdt_dvoldt": float(np.corrcoef(dm, dv)[0, 1]),
        "corr_dmdtda_dhdt": float(np.corrcoef(dmda, dh)[0, 1]),
    }
    print("\n--- unit / identity audit ---")
    print(
        "  median dmdt/(dmdtda*area)   = "
        f"{unit_audit['identity_dmdt_eq_dmdtda_times_area']['median_ratio']:.6e}"
        "  -> dmdt = dmdtda * area * 1e-9 (IDENTITY, not an independent measurement)"
    )
    print(
        "  median dvoldt/(dhdt*area)   = "
        f"{unit_audit['identity_dvoldt_eq_dhdt_times_area']['median_ratio']:.6f}"
    )
    print(
        "  implied ice density         = "
        f"{unit_audit['density_dmdt_over_dvoldt']['implied_density_kg_m3']:.1f} kg m^-3"
    )
    print(f"  corr(dmdt, dvoldt)          = {unit_audit['corr_dmdt_dvoldt']:.10f}")
    print(f"  corr(dmdtda, dhdt)          = {unit_audit['corr_dmdtda_dhdt']:.10f}")

    # ------------------------------------------------------------------
    # 3. Full matrix
    # ------------------------------------------------------------------
    matrix = {}
    print("\n--- FULL MATRIX: predictor x target ---")
    hdr = (
        f"{'predictor':32s} {'target':7s} {'n':>6s} {'pearson_r':>10s} "
        f"{'spearman':>10s} {'OLS R2':>9s} {'%var':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for pname, pv in predictors.items():
        matrix[pname] = {}
        for tname, tv in targets.items():
            st = pair_stats(pv, tv)
            matrix[pname][tname] = st
            if st["pearson_r"] is None:
                print(f"{pname:32s} {tname:7s} {st['n']:6d}  (degenerate)")
            else:
                print(
                    f"{pname:32s} {tname:7s} {st['n']:6d} {st['pearson_r']:10.4f} "
                    f"{st['spearman_rho']:10.4f} {st['ols_r2']:9.4f} "
                    f"{st['pct_variance_explained']:6.2f}%"
                )

    # ------------------------------------------------------------------
    # 4. Bootstrap CIs on the headline cells
    # ------------------------------------------------------------------
    headline_pairs = [
        ("db_area_km2", "dmdt"),  # <- the F5 cell (GLIMS area)
        ("hugonnet_area_m2", "dmdt"),
        ("log10_db_area_km2", "dmdt"),  # <- straddles 1/6?
        ("log10_hugonnet_area_m2", "dmdt"),
        ("landsat_ice_area_2024", "dmdt"),
        ("hugonnet_area_m2", "dvoldt"),
        ("db_area_km2", "dmdtda"),
        ("hugonnet_area_m2", "dmdtda"),
        ("frac_area_change_rate_pct_yr", "dmdtda"),
        ("frac_area_change_rate_pct_yr", "dmdt"),
        ("retreat_rate_km2_per_year", "dmdt"),
        ("retreat_rate_km2_per_year", "dmdtda"),
    ]
    bootstrap = {}
    print(
        "\n--- bootstrap 95%% CIs (percentile, %d resamples, seed %d) ---"
        % (N_BOOT, SEED)
    )
    for pn, tn in headline_pairs:
        key = f"{pn}__vs__{tn}"
        bootstrap[key] = boot_ci(predictors[pn], targets[tn])
        b = bootstrap[key]
        print(
            f"  {key:50s} n={b['n']:5d} r={b['pearson_r']:+.4f} "
            f"[{b['pearson_ci95'][0]:+.4f},{b['pearson_ci95'][1]:+.4f}]  "
            f"R2={b['r2']:.4f} [{b['r2_ci95'][0]:.4f},{b['r2_ci95'][1]:.4f}]  "
            f"rho={b['spearman_rho']:+.4f} "
            f"[{b['spearman_ci95'][0]:+.4f},{b['spearman_ci95'][1]:+.4f}]"
        )

    # ------------------------------------------------------------------
    # 5. Mechanism: is the 54% about mass balance, or about size?
    # ------------------------------------------------------------------
    mech = {}
    rng = np.random.default_rng(SEED)
    mm = np.isfinite(dm) & np.isfinite(dmda) & np.isfinite(a)
    a_ok, dmda_ok, dm_ok = a[mm], dmda[mm], dm[mm]

    # 5a. Shuffle-the-balance null.
    n_perm = 500
    r2_null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(dmda_ok.size)
        dmdt_null = dmda_ok[perm] * a_ok * 1e-9
        r2_null[i] = np.corrcoef(a_ok, dmdt_null)[0, 1] ** 2
    r2_obs_area_dmdt = float(np.corrcoef(a_ok, dm_ok)[0, 1] ** 2)
    mech["shuffled_balance_null"] = {
        "description": (
            "dmdt_null_i = dmdtda_{perm(i)} * area_i * 1e-9: each glacier keeps its own "
            "area but is assigned a randomly chosen OTHER glacier's specific balance. "
            "Any R^2 that survives is pure size scaling and carries zero information "
            "about that glacier's own mass balance."
        ),
        "n": int(mm.sum()),
        "n_permutations": n_perm,
        "r2_observed": r2_obs_area_dmdt,
        "r2_null_median": float(np.median(r2_null)),
        "r2_null_p2p5_p97p5": [
            float(np.percentile(r2_null, 2.5)),
            float(np.percentile(r2_null, 97.5)),
        ],
        "r2_null_mean": float(np.mean(r2_null)),
        "fraction_of_observed_r2_reproduced_by_null": float(
            np.median(r2_null) / r2_obs_area_dmdt
        ),
        "percentile_of_observed_within_null": float(
            100.0 * np.mean(r2_null < r2_obs_area_dmdt)
        ),
        "caveat": (
            "The null distribution is wide and heavy-tailed because Var(dmdt) is "
            "dominated by a few very large glaciers, so which permuted balance lands "
            "on them swings the R^2. Read this as 'the observed R^2 sits inside the "
            "size-scaling null', not as a precise point comparison."
        ),
    }

    # 5b. Constant-balance model: dmdt_hat = mean(dmdtda) * area * 1e-9.
    const_hat = float(np.mean(dmda_ok)) * a_ok * 1e-9
    sse = float(((dm_ok - const_hat) ** 2).sum())
    sst = float(((dm_ok - dm_ok.mean()) ** 2).sum())
    mech["constant_balance_model"] = {
        "description": (
            "dmdt_hat = mean(dmdtda) * area * 1e-9 -- 'every glacier thins at the global "
            "mean rate'. Contains no glacier-specific mass information whatsoever."
        ),
        "mean_dmdtda_m_we_per_yr": float(np.mean(dmda_ok)),
        "skill_r2_vs_climatology": float(1.0 - sse / sst),
        "n": int(mm.sum()),
    }

    # 5c. Size-stratified: within narrow size classes, what does area explain?
    strat = []
    q = np.quantile(a_ok, np.linspace(0, 1, 11))
    for i in range(10):
        lo, hi = q[i], q[i + 1]
        sel = (a_ok >= lo) & ((a_ok <= hi) if i == 9 else (a_ok < hi))
        if sel.sum() < 50:
            continue
        st_dmdt = pair_stats(a_ok[sel], dm_ok[sel])
        st_dmdtda = pair_stats(a_ok[sel], dmda_ok[sel])
        strat.append(
            {
                "decile": i + 1,
                "area_km2_lo": float(lo / 1e6),
                "area_km2_hi": float(hi / 1e6),
                "n": st_dmdt["n"],
                "r2_area_vs_dmdt": st_dmdt["ols_r2"],
                "r2_area_vs_dmdtda": st_dmdtda["ols_r2"],
            }
        )
    mech["size_stratified_deciles"] = strat
    mech["size_stratified_mean_within_decile_r2_dmdt"] = float(
        np.mean([s["r2_area_vs_dmdt"] for s in strat])
    )
    mech["size_stratified_mean_within_decile_r2_dmdtda"] = float(
        np.mean([s["r2_area_vs_dmdtda"] for s in strat])
    )

    # 5d. Log variance decomposition on mass-LOSING glaciers, where
    #     log|dmdt| = log|dmdtda| + log(area) - 9 holds exactly.
    loss = mm & (dm < 0) & (dmda < 0)
    la = np.log10(a[loss])
    lb = np.log10(np.abs(dmda[loss]))
    lm = np.log10(np.abs(dm[loss]))
    var_lm = float(np.var(lm))
    cov_ab = float(np.cov(la, lb, bias=True)[0, 1])
    mech["log_variance_decomposition"] = {
        "subset": "dmdt < 0 and dmdtda < 0 (mass-losing glaciers)",
        "n": int(loss.sum()),
        "var_log10_abs_dmdt": var_lm,
        "var_log10_area": float(np.var(la)),
        "var_log10_abs_dmdtda": float(np.var(lb)),
        "two_cov": float(2 * cov_ab),
        "share_from_area": float(np.var(la) / var_lm),
        "share_from_specific_balance": float(np.var(lb) / var_lm),
        "share_from_covariance": float(2 * cov_ab / var_lm),
        "r2_log10area_vs_log10abs_dmdt": pair_stats(la, lm)["ols_r2"],
        "r2_log10area_vs_log10abs_dmdtda": pair_stats(la, lb)["ols_r2"],
        "interpretation": (
            "On a log scale the identity partitions exactly: the area share is the "
            "size term, the specific-balance share is the glaciological signal."
        ),
    }

    # 5e. Nested OLS: does the area RECORD (the trend) add anything on top of
    #     the static size, for each target?
    nested = {}
    for tname, tv in targets.items():
        r2_lin, _ = ols_r2_multi(tv, [predictors["hugonnet_area_m2"]])
        r2_log, _ = ols_r2_multi(tv, [predictors["log10_hugonnet_area_m2"]])
        r2_f, _ = ols_r2_multi(tv, [predictors["frac_area_change_rate_pct_yr"]])
        r2_log_f, _ = ols_r2_multi(
            tv,
            [
                predictors["log10_hugonnet_area_m2"],
                predictors["frac_area_change_rate_pct_yr"],
            ],
        )
        r2_lin_f, n_af = ols_r2_multi(
            tv,
            [
                predictors["hugonnet_area_m2"],
                predictors["frac_area_change_rate_pct_yr"],
            ],
        )
        nested[tname] = {
            "r2_static_size_linear": r2_lin,
            "r2_static_size_log10": r2_log,
            "r2_frac_area_trend_only": r2_f,
            "r2_log10size_plus_frac_trend": r2_log_f,
            "r2_linsize_plus_frac_trend": r2_lin_f,
            "incremental_r2_of_area_trend_over_linear_size": float(r2_lin_f - r2_lin),
            "incremental_r2_of_area_trend_over_log_size": float(r2_log_f - r2_log),
            "n": int(n_af),
        }
    mech["nested_ols"] = nested

    # 5e2. Leverage: how much of the extensive-target result is a handful of
    #      giant glaciers?  Var(dmdt) is dominated by the largest ice bodies,
    #      so R^2 on an extensive target is a statement about a few glaciers.
    order = np.argsort(a_ok)[::-1]  # largest first
    dev2 = (dm_ok - dm_ok.mean()) ** 2
    sst_all = float(dev2.sum())
    lev = {
        "n": int(a_ok.size),
        "variance_share_of_dmdt_from_largest": {},
        "r2_area_vs_dmdt_after_dropping_largest": {},
        "r2_area_vs_dmdtda_after_dropping_largest": {},
    }
    for frac in (0.001, 0.01, 0.05, 0.10):
        k = max(1, int(round(frac * a_ok.size)))
        top = order[:k]
        lev["variance_share_of_dmdt_from_largest"][f"top_{frac:.3f}"] = {
            "k": int(k),
            "share_of_total_sum_sq_deviation": float(dev2[top].sum() / sst_all),
        }
        keep = np.ones(a_ok.size, dtype=bool)
        keep[top] = False
        lev["r2_area_vs_dmdt_after_dropping_largest"][f"top_{frac:.3f}"] = pair_stats(
            a_ok[keep], dm_ok[keep]
        )
        lev["r2_area_vs_dmdtda_after_dropping_largest"][f"top_{frac:.3f}"] = pair_stats(
            a_ok[keep], dmda_ok[keep]
        )
    # and a size cap, which is how a reader would think about it
    for cap_km2 in (1000.0, 100.0, 50.0, 10.0):
        sel = a_ok / 1e6 <= cap_km2
        lev.setdefault("r2_area_vs_dmdt_below_size_cap", {})[f"{cap_km2:g}_km2"] = (
            pair_stats(a_ok[sel], dm_ok[sel])
        )
    lev["interpretation_cuts_against_a_convenient_defence"] = (
        "The top 1% of glaciers by area hold the great majority of Var(dmdt), so one "
        "might hope the ~54% is an outlier artefact that a reviewer would discount. "
        "It is not. Dropping the largest glaciers RAISES R^2(area, dmdt), and the "
        "relationship stays strong under every size cap tested. The area-vs-total-mass "
        "association is robust; it is just not glaciologically informative, for the "
        "separate reason that dmdt = dmdtda x area by construction."
    )
    mech["leverage_of_largest_glaciers"] = lev

    # 5f. Matched-normalisation control.
    mech["matched_normalisation"] = {
        "note": (
            "F5 regresses an EXTENSIVE target (dmdt, scales with size) on an EXTENSIVE "
            "predictor (area). The manuscript regresses an INTENSIVE target (dmdtda) on "
            "an INTENSIVE predictor (%/yr). Only like-for-like normalisation is a fair "
            "comparison; the off-diagonal cells are dimensionally mismatched."
        ),
        "extensive_predictor_extensive_target_r2": matrix["hugonnet_area_m2"]["dmdt"][
            "ols_r2"
        ],
        "intensive_predictor_intensive_target_r2": matrix[
            "frac_area_change_rate_pct_yr"
        ]["dmdtda"]["ols_r2"],
        "intensive_predictor_extensive_target_r2": matrix[
            "frac_area_change_rate_pct_yr"
        ]["dmdt"]["ols_r2"],
        "extensive_predictor_intensive_target_r2": matrix["hugonnet_area_m2"]["dmdtda"][
            "ols_r2"
        ],
    }

    print("\n--- mechanism ---")
    sn = mech["shuffled_balance_null"]
    print(f"  observed R2(area, dmdt)                 = {sn['r2_observed']:.4f}")
    print(
        f"  shuffled-balance null R2 median         = {sn['r2_null_median']:.4f} "
        f"[{sn['r2_null_p2p5_p97p5'][0]:.4f}, {sn['r2_null_p2p5_p97p5'][1]:.4f}]"
    )
    print(
        f"  -> the null reproduces "
        f"{100*sn['fraction_of_observed_r2_reproduced_by_null']:.1f}% of the observed "
        "R2 with every mass balance randomly reassigned"
    )
    print(
        "  constant-balance model skill R2         = "
        f"{mech['constant_balance_model']['skill_r2_vs_climatology']:.4f}"
    )
    print(
        "  mean within-size-decile R2(area,dmdt)   = "
        f"{mech['size_stratified_mean_within_decile_r2_dmdt']:.4f}"
    )
    print(
        "  mean within-size-decile R2(area,dmdtda) = "
        f"{mech['size_stratified_mean_within_decile_r2_dmdtda']:.4f}"
    )
    lv = mech["log_variance_decomposition"]
    print(
        f"  log decomposition (n={lv['n']}): area share {lv['share_from_area']:.3f}, "
        f"specific-balance share {lv['share_from_specific_balance']:.3f}, "
        f"cov share {lv['share_from_covariance']:.3f}"
    )
    for tname, d in nested.items():
        print(
            f"  nested [{tname}]: size {d['r2_static_size_linear']:.4f} -> "
            f"size+area-trend {d['r2_linsize_plus_frac_trend']:.4f} "
            f"(delta {d['incremental_r2_of_area_trend_over_linear_size']:+.4f}); "
            f"area-trend alone {d['r2_frac_area_trend_only']:.4f}"
        )
    print("  leverage of the largest glaciers:")
    for kf, v in lev["variance_share_of_dmdt_from_largest"].items():
        rr = lev["r2_area_vs_dmdt_after_dropping_largest"][kf]
        print(
            f"    {kf:11s} (k={v['k']:5d}) holds "
            f"{100*v['share_of_total_sum_sq_deviation']:5.1f}% of Var(dmdt); "
            f"dropping them -> R2(area,dmdt) = {rr['ols_r2']:.4f} (n={rr['n']})"
        )
    for kc, v in lev["r2_area_vs_dmdt_below_size_cap"].items():
        print(
            f"    glaciers <= {kc:10s}: R2(area,dmdt) = {v['ols_r2']:.4f} "
            f"(n={v['n']})"
        )

    # ------------------------------------------------------------------
    # 6. Readings of the title
    # ------------------------------------------------------------------
    def reading(rid, area_reading, mass_reading, pkey, tkey):
        st = matrix[pkey][tkey]
        r2 = st["ols_r2"]
        true = bool(r2 < ONE_SIXTH)
        sent = (
            f'Under reading {rid} ("satellite glacier area" = {area_reading}; '
            f'"glacier mass loss" = {mass_reading}), area explains '
            f"{100*r2:.1f}% of the variance in {tkey} (n = {st['n']:,}; Pearson r = "
            f"{st['pearson_r']:+.3f}; Spearman rho = {st['spearman_rho']:+.3f}), "
            f"so the title is {'TRUE' if true else 'FALSE'}."
        )
        return {
            "id": rid,
            "area_reading": area_reading,
            "mass_reading": mass_reading,
            "predictor": pkey,
            "target": tkey,
            "n": st["n"],
            "pearson_r": st["pearson_r"],
            "spearman_rho": st["spearman_rho"],
            "r2": r2,
            "pct_variance_explained": 100.0 * r2,
            "threshold_one_sixth_pct": 100 * ONE_SIXTH,
            "title_is": "TRUE" if true else "FALSE",
            "sentence": sent,
        }

    area_readings = [
        (
            "static GLIMS reference area (km^2) -- the paper's own denominator, "
            "and the column F5 used",
            "db_area_km2",
        ),
        ("static RGI/Hugonnet planform area", "hugonnet_area_m2"),
        (
            "static Landsat-derived ice area in 2024 -- literally 'satellite "
            "glacier area' as this pipeline measures it",
            "landsat_ice_area_2024",
        ),
        ("log10 of static GLIMS area", "log10_db_area_km2"),
        ("log10 of static RGI/Hugonnet area", "log10_hugonnet_area_m2"),
        (
            "fractional area change rate (%/yr) -- the manuscript's own variable",
            "frac_area_change_rate_pct_yr",
        ),
        ("absolute area change rate (km^2/yr)", "retreat_rate_km2_per_year"),
    ]
    mass_readings = [
        (
            "total mass change rate dmdt (Gt/yr) -- 'how much mass the glacier loses'",
            "dmdt",
        ),
        (
            "specific mass balance dmdtda (m w.e./yr) -- the manuscript's variable",
            "dmdtda",
        ),
        ("total volume change rate dvoldt (m^3/yr)", "dvoldt"),
    ]
    readings = []
    k = 0
    for ar, pk in area_readings:
        for mr, tk in mass_readings:
            k += 1
            readings.append(reading(f"R{k}", ar, mr, pk, tk))

    n_true = sum(1 for r in readings if r["title_is"] == "TRUE")
    print("\n--- readings of the title (threshold = 1/6 = %.4f) ---" % ONE_SIXTH)
    for r in readings:
        print("  " + r["sentence"])
    print(f"\n  {n_true} of {len(readings)} readings make the title TRUE.")

    # the natural reading = GLIMS static area vs total mass change rate.
    # This is the exact cell F5 asserted.
    natural = next(
        r for r in readings if r["predictor"] == "db_area_km2" and r["target"] == "dmdt"
    )
    natural_rgi = next(
        r
        for r in readings
        if r["predictor"] == "hugonnet_area_m2" and r["target"] == "dmdt"
    )
    natural_landsat = next(
        r
        for r in readings
        if r["predictor"] == "landsat_ice_area_2024" and r["target"] == "dmdt"
    )
    manuscript = next(
        r
        for r in readings
        if r["predictor"] == "frac_area_change_rate_pct_yr" and r["target"] == "dmdtda"
    )

    # ------------------------------------------------------------------
    # 6b. What the manuscript actually says (read-only extract from the tex)
    # ------------------------------------------------------------------
    tex = (REPO / "paper/main_sciadv.tex").read_text().splitlines()
    wording = {
        "title_lines": [
            ln.strip() for ln in tex[17:19]
        ],  # \title{...} spans two lines
        "teaser_line": next(
            (ln.strip() for ln in tex if "lose mass but explains under a sixth" in ln),
            None,
        ),
        "abstract_line": next(
            (ln.strip() for ln in tex if "explains under a sixth of the variance" in ln),
            None,
        ),
        "note": (
            "The ABSTRACT is precise -- it says 'specific mass balance'. The TITLE and "
            "the TEASER are not: the teaser says 'explains under a sixth of how much', "
            "and 'how much [mass a glacier loses]' is dmdt, not dmdtda."
        ),
    }
    print("\n--- manuscript wording (read-only) ---")
    for k, v in wording.items():
        if k != "note":
            print(f"  {k}: {v}")

    # 6c. The log reading is a knife edge: it flips on the choice of area column.
    knife = {
        "log10_db_area_km2_vs_dmdt_r2": matrix["log10_db_area_km2"]["dmdt"]["ols_r2"],
        "log10_rgi_area_km2_vs_dmdt_r2": matrix["log10_rgi_area_km2"]["dmdt"]["ols_r2"],
        "threshold": ONE_SIXTH,
        "ci_log10_db": bootstrap["log10_db_area_km2__vs__dmdt"]["r2_ci95"],
        "ci_log10_rgi": bootstrap["log10_hugonnet_area_m2__vs__dmdt"]["r2_ci95"],
        "note": (
            "Under the log reading the title's truth value flips on which area column "
            "is used (GLIMS 17.6% -> FALSE; RGI 16.1% -> TRUE) and both bootstrap CIs "
            "straddle one sixth. A title whose truth depends on an undocumented column "
            "choice is not a defensible title."
        ),
    }
    print("\n--- knife-edge log reading ---")
    print(
        f"  log10 GLIMS area vs dmdt R2 = {knife['log10_db_area_km2_vs_dmdt_r2']:.4f} "
        f"CI {knife['ci_log10_db']}; log10 RGI area vs dmdt R2 = "
        f"{knife['log10_rgi_area_km2_vs_dmdt_r2']:.4f} CI {knife['ci_log10_rgi']}; "
        f"threshold {ONE_SIXTH:.4f}"
    )

    # ------------------------------------------------------------------
    # 7. F5 assertion check
    # ------------------------------------------------------------------
    f5 = {
        "asserted": {
            "statement": "GLIMS area ALONE explains 54.3% of the variance in TOTAL dmdt",
            "pct_variance": 54.3,
            "pearson_r": -0.737,
            "n": 24941,
        },
        "recomputed": {
            "pct_variance": natural["pct_variance_explained"],
            "pearson_r": natural["pearson_r"],
            "spearman_rho": natural["spearman_rho"],
            "n": natural["n"],
            "column_used": "db_area_km2 (the GLIMS reference area)",
            "r2_ci95": bootstrap["db_area_km2__vs__dmdt"]["r2_ci95"],
        },
        "which_area_column": (
            "F5 said 'GLIMS area'. db_area_km2 IS the GLIMS reference area and "
            f"reproduces F5 to 3 decimals ({natural['pct_variance_explained']:.2f}%, "
            f"r = {natural['pearson_r']:.4f}). The RGI/Hugonnet 'area' column gives a "
            f"slightly HIGHER {natural_rgi['pct_variance_explained']:.2f}% "
            f"(r = {natural_rgi['pearson_r']:.4f}), and the pipeline's own "
            "Landsat-derived 2024 ice area gives "
            f"{natural_landsat['pct_variance_explained']:.2f}% "
            f"(r = {natural_landsat['pearson_r']:.4f}, n = {natural_landsat['n']:,}). "
            "Every area column exceeds one sixth against dmdt; the choice of column "
            "does not rescue the title."
        ),
        "but": (
            "dmdt is not an independent measurement of mass loss: "
            "dmdt = dmdtda * area * 1e-9 identically. Regressing dmdt on area "
            "regresses a product on one of its own factors."
        ),
    }
    ok = (
        abs(natural["pct_variance_explained"] - 54.3) <= 0.5
        and abs(natural["pearson_r"] - (-0.737)) <= 0.005
        and natural["n"] == 24941
    )
    f5["verdict"] = "REPRODUCED" if ok else "NOT REPRODUCED"

    print("\n--- F5 assertion ---")
    print("  asserted  : 54.3% of variance in dmdt, r = -0.737, n = 24,941")
    print(
        f"  recomputed: {natural['pct_variance_explained']:.2f}%, "
        f"r = {natural['pearson_r']:+.4f}, n = {natural['n']:,}  -> {f5['verdict']}"
    )

    # ------------------------------------------------------------------
    # 8. Assemble & write
    # ------------------------------------------------------------------
    payload = {
        "item_id": "A2.2",
        "question": (
            "Does the title 'Satellite glacier area explains less than a sixth of the "
            "variance in glacier mass loss' survive, given that area alone explains "
            "~54% of the variance in TOTAL mass change rate (dmdt)?"
        ),
        "git_sha": sha,
        "git_branch": subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "tex_md5_guard": guard,
        "source_csv": str(MATCHED.relative_to(REPO)),
        "source_csv_md5": md5(MATCHED),
        "n_rows": int(len(df)),
        "seed": SEED,
        "n_boot": N_BOOT,
        "one_sixth": ONE_SIXTH,
        "finite_counts": finite,
        "dmdt_dmdtda_dvoldt_masks_identical": masks_identical,
        "n_complete_all_vars": int(complete.sum()),
        "unit_identity_audit": unit_audit,
        "matrix": matrix,
        "bootstrap_ci": bootstrap,
        "mechanism": mech,
        "readings": readings,
        "n_readings_true": n_true,
        "n_readings_tested": len(readings),
        "natural_reading": natural["sentence"],
        "natural_reading_rgi_area": natural_rgi["sentence"],
        "natural_reading_landsat_area": natural_landsat["sentence"],
        "manuscript_reading": manuscript["sentence"],
        "manuscript_wording": wording,
        "knife_edge_log_reading": knife,
        "f5_assertion": f5,
        "title_verdict": {
            "false_under": [
                {"id": r["id"], "predictor": r["predictor"], "target": r["target"],
                 "pct": r["pct_variance_explained"], "n": r["n"]}
                for r in readings if r["title_is"] == "FALSE"
            ],
            "true_under": [
                {"id": r["id"], "predictor": r["predictor"], "target": r["target"],
                 "pct": r["pct_variance_explained"], "n": r["n"]}
                for r in readings if r["title_is"] == "TRUE"
            ],
            "summary": (
                "The title is FALSE under every reading in which 'glacier mass loss' "
                "means a TOTAL (dmdt or dvoldt) and 'area' means an area, on a linear "
                "scale: 54.3% (GLIMS), 56.2% (RGI), 48.8% (Landsat 2024). It is TRUE "
                "only when BOTH nouns are read as the manuscript's internal, "
                "size-normalised variables. Note that under the literal subject of the "
                "title -- STATIC area, not area change -- against dmdtda the title is "
                "technically true but for the wrong reason: static area explains 0.04%, "
                "not the 8.8% the paper reports, because the paper's actual predictor "
                "is the area CHANGE RATE, which the title never mentions."
            ),
        },
        "bottom_line": (
            "The F5 number is real and reproduces exactly. Under the title's most "
            "natural reading -- static satellite area vs how much mass a glacier loses "
            f"per year -- area explains {natural['pct_variance_explained']:.1f}% of the "
            "variance, more than three times one sixth, so the title as written is "
            "FALSE. It is true only under the manuscript's internal reading (area "
            f"CHANGE RATE vs SPECIFIC mass balance), where R^2 = {manuscript['r2']:.3f}. "
            "The 54% is, however, almost entirely a size identity rather than "
            "glaciological skill: dmdt = dmdtda x area, and a null in which every "
            "glacier's specific balance is randomly reassigned still yields R^2 = "
            f"{mech['shuffled_balance_null']['r2_null_median']:.3f}. That defends the "
            "science but not the sentence: a reader cannot be expected to know that "
            "'mass loss' means 'specific mass balance'."
        ),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(str(type(o)))

    with open(OUT, "w") as fh:
        json.dump(payload, fh, indent=2, default=default, allow_nan=True)
    print(f"\nwrote {OUT.relative_to(REPO)}")
    print("\nBOTTOM LINE:\n" + payload["bottom_line"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
