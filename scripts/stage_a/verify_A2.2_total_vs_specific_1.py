#!/usr/bin/env python3
"""ADVERSARIAL REPLICATION (round 2) of Stage-A item A2.2 -- total vs specific
mass loss, and whether the manuscript title survives.

NOTE ON FILE HISTORY: a round-1 verification script previously occupied this
path and is preserved in git at commit 02a6f56.  Recover it with
    git show 02a6f56:scripts/stage_a/verify_A2.2_total_vs_specific_1.py
Round 1 confirmed the F5 arithmetic.  Round 2 (this file) re-derives it again
by different routes and attacks the parts round 1 did not.

Claims under test:
  (a) F5 / A2.2 headline: "GLIMS area ALONE explains 54.3% of the variance in
      TOTAL dmdt in hugonnet_matched.csv (n = 24,941, Pearson r = -0.737)"
  (b) A2.2 decisive_finding: "...the title is false under every reading in
      which 'glacier mass loss' means how much mass a glacier loses..."

Everything below is recomputed from
glacier_outputs/paper/validation/hugonnet_matched.csv.  Nothing is taken from
scripts/stage_a/a2_2_total_vs_specific.py or its JSON.

Routes used for the headline R^2 (independent code paths):
  R1 numpy corrcoef^2   R2 statsmodels OLS.rsquared   R3 sklearn .score
  R4 normal equations by hand
  R5 RECONSTRUCTION -- never touch the file's dmdt column.  Rebuild
     dmdt_hat = dmdtda * area * 1e-9 from the two columns the identity says it
     is made of and regress THAT on area.  If R5 == R1, the "total mass"
     target is not an independent measurement of anything.

Break attempts NOT run by A2.2 or by verification round 1:
  * SPATIAL CLUSTER BOOTSTRAP on 2x2 degree cells.  A2.2's own caveat says its
    iid intervals are too narrow; nobody had computed an honest one.  This
    decides whether the log-area "knife edge" is a knife edge or just noise.
  * unstated-filter sweep, including the >=25 valid-year filter the Methods
    claim (the code used 10), Hugonnet coverage, tidewater, retreat_p.
  * per-RGI-region decomposition: is 54% a global fact or one region?
  * concentration of Var(dmdt): how many glaciers carry half of it.
  * an explicit COUNTEREXAMPLE SEARCH against A2.2's decisive_finding wording.
  * matched-vs-unmatched size bias of the 25,513-row Hugonnet subset.

Writes glacier_outputs/stage_a/verify_A2.2_total_vs_specific_1.json.
Read-only w.r.t. the manuscript; re-runnable from a clean checkout.
Usage: python scripts/stage_a/verify_A2.2_total_vs_specific_1.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
MATCHED = REPO / "glacier_outputs/paper/validation/hugonnet_matched.csv"
COMBINED = REPO / "glacier_outputs/paper/global_results_combined.csv"
OUT = REPO / "glacier_outputs/stage_a/verify_A2.2_total_vs_specific_1.json"

ONE_SIXTH = 1.0 / 6.0
SEED = 913771  # deliberately not A2.2's seed and not round 1's
N_BOOT = 4000
N_PERM = 2000  # 4x A2.2's permutation count

TEX_GUARD = {
    "paper/main_sciadv.tex": "2675fedeb824bf95b363b0a5791f05d0",
    "paper/SI_sciadv.tex": "49faf7751fdc893651dc124d806fc9af",
}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sh(*a) -> str:
    try:
        return subprocess.check_output(list(a), cwd=REPO, text=True).strip()
    except Exception:
        return "UNKNOWN"


def quick(x, y):
    """(pearson r, r^2, n) on the pairwise-complete mask."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return float("nan"), float("nan"), n
    r = float(np.corrcoef(x[m], y[m])[0, 1])
    return r, r * r, n


def r2_five_ways(x, y) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[m], y[m]
    out = {"n": int(m.sum())}
    r = float(np.corrcoef(xs, ys)[0, 1])
    out["r_numpy"] = r
    out["r2_R1_numpy_corrcoef_sq"] = r * r
    try:
        import statsmodels.api as sm

        out["r2_R2_statsmodels"] = float(sm.OLS(ys, sm.add_constant(xs)).fit().rsquared)
    except Exception as e:  # pragma: no cover
        out["r2_R2_statsmodels"] = None
        out["statsmodels_error"] = str(e)
    try:
        from sklearn.linear_model import LinearRegression

        out["r2_R3_sklearn"] = float(
            LinearRegression().fit(xs.reshape(-1, 1), ys).score(xs.reshape(-1, 1), ys)
        )
    except Exception as e:  # pragma: no cover
        out["r2_R3_sklearn"] = None
        out["sklearn_error"] = str(e)
    sxx = float(((xs - xs.mean()) ** 2).sum())
    sxy = float(((xs - xs.mean()) * (ys - ys.mean())).sum())
    syy = float(((ys - ys.mean()) ** 2).sum())
    out["r2_R4_normal_equations"] = float(sxy * sxy / (sxx * syy))
    vals = [v for k, v in out.items() if k.startswith("r2_R") and v is not None]
    out["max_spread_across_routes"] = float(np.max(vals) - np.min(vals))
    out["spearman_rho"] = float(stats.spearmanr(xs, ys).statistic)
    out["spearman_rho_sq"] = out["spearman_rho"] ** 2
    return out


def boot(x, y, groups=None, n_boot=N_BOOT, seed=SEED) -> dict:
    """Percentile bootstrap of r and R^2.  groups -> resample CLUSTERS."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[m], y[m]
    n = xs.size
    rng = np.random.default_rng(seed)
    rs = np.empty(n_boot)
    if groups is None:
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            rs[b] = np.corrcoef(xs[idx], ys[idx])[0, 1]
    else:
        g = np.asarray(groups)[m]
        uniq, inv = np.unique(g, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        srt = inv[order]
        st = np.searchsorted(srt, np.arange(uniq.size), side="left")
        en = np.searchsorted(srt, np.arange(uniq.size), side="right")
        members = [order[st[k] : en[k]] for k in range(uniq.size)]
        K = uniq.size
        for b in range(n_boot):
            idx = np.concatenate([members[k] for k in rng.integers(0, K, K)])
            xb, yb = xs[idx], ys[idx]
            rs[b] = (
                np.corrcoef(xb, yb)[0, 1]
                if np.std(xb) > 0 and np.std(yb) > 0
                else np.nan
            )
    rs = rs[np.isfinite(rs)]
    r_obs = float(np.corrcoef(xs, ys)[0, 1])
    return {
        "scheme": "cluster_2deg" if groups is not None else "iid",
        "n": int(n),
        "n_boot_ok": int(rs.size),
        "seed": int(seed),
        "r": r_obs,
        "r2_point": r_obs**2,
        "r2_boot_median": float(np.median(rs**2)),
        "r2_ci95_percentile": [
            float(np.percentile(rs**2, 2.5)),
            float(np.percentile(rs**2, 97.5)),
        ],
        "bootstrap_bias_in_r2": float(np.mean(rs**2) - r_obs**2),
        "P_r2_below_one_sixth": float(np.mean(rs**2 < ONE_SIXTH)),
    }


def main() -> int:
    sha = sh("git", "rev-parse", "--short", "HEAD")
    print("=" * 78)
    print("VERIFY A2.2 (round 2) -- adversarial replication")
    print(f"git sha {sha}  branch {sh('git','rev-parse','--abbrev-ref','HEAD')}")
    print("=" * 78)

    guard = {}
    for rel, exp in TEX_GUARD.items():
        got = md5(REPO / rel)
        guard[rel] = {"expected": exp, "observed": got, "ok": got == exp}
        print(f"[guard] {rel} {got} {'OK' if got == exp else 'CHANGED'}")

    df = pd.read_csv(MATCHED, low_memory=False)
    print(f"\nrows {len(df):,}  md5 {md5(MATCHED)}")

    db = df["db_area_km2"].to_numpy(float)
    rgi = df["rgi_area_km2"].to_numpy(float)
    hug = df["area"].to_numpy(float)
    dmdt = df["dmdt"].to_numpy(float)
    dmdtda = df["dmdtda"].to_numpy(float)
    dvoldt = df["dvoldt"].to_numpy(float)
    dhdt = df["dhdt"].to_numpy(float)
    ls24 = df["ice_area_2024"].to_numpy(float)
    ls90 = df["ice_area_1990"].to_numpy(float)
    retr = df["retreat_rate_km2_per_year"].to_numpy(float)

    def lg(v):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(db > 0, retr / db * 100.0, np.nan)
    log_db, log_rgi, log_hug, log_ls24 = lg(db), lg(rgi), lg(hug), lg(ls24)
    recon = dmdtda * hug * 1e-9  # rebuilt total mass, Gt/yr

    prov = {
        "csv_md5": md5(MATCHED),
        "n_rows": int(len(df)),
        "n_unique_glac_id": int(df["glac_id"].nunique()),
        "n_unique_rgiid": int(df["rgiid"].nunique()),
        "periods": sorted(df["period"].dropna().unique().tolist()),
        "db_area_km2_min_max": [float(np.nanmin(db)), float(np.nanmax(db))],
        "rgi_area_km2_min_max": [float(np.nanmin(rgi)), float(np.nanmax(rgi))],
        "n_rgi_area_lt_1km2": int(np.nansum(rgi < 1.0)),
        "n_db_area_lt_1km2": int(np.nansum(db < 1.0)),
        "sum_dmdt_Gt_per_yr": float(np.nansum(dmdt)),
        "mean_dmdtda_m_we_per_yr": float(np.nanmean(dmdtda)),
        "n_years_clean_min_max": [
            int(df["n_years_clean"].min()),
            int(df["n_years_clean"].max()),
        ],
    }
    print(
        f"  unique glac_id {prov['n_unique_glac_id']:,}, rgiid "
        f"{prov['n_unique_rgiid']:,}, periods {prov['periods']}"
    )
    print(
        f"  db_area {prov['db_area_km2_min_max']}  rgi_area "
        f"{prov['rgi_area_km2_min_max']}  rgi<1km2: {prov['n_rgi_area_lt_1km2']}"
    )
    print(f"  sum(dmdt) = {prov['sum_dmdt_Gt_per_yr']:.2f} Gt/yr")

    # ---------------------------------------------- 1. are the names honest?
    m3 = np.isfinite(dmdt) & np.isfinite(dmdtda) & np.isfinite(hug)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(dmdt) > 0, (recon - dmdt) / np.abs(dmdt), np.nan)
    relf = rel[m3 & np.isfinite(rel)]
    units = {
        "dmdt_is_a_TOTAL_in_Gt_per_yr": {
            "sum_Gt_per_yr": float(np.nansum(dmdt)),
            "median_Gt_per_yr": float(np.nanmedian(dmdt)),
            "check": (
                "Hugonnet et al. 2021 give ~-267 Gt/yr for ALL glaciers globally "
                "2000-2019.  This 24,941-glacier, >=1 km^2, 14-region subset sums "
                "to about -122 Gt/yr, the right order of magnitude for a TOTAL.  "
                "dmdt is total mass; dmdtda is specific.  The names are honest."
            ),
        },
        "dmdtda_is_SPECIFIC_m_we_per_yr": {
            "median": float(np.nanmedian(dmdtda)),
            "p1_p99": [
                float(np.nanpercentile(dmdtda, 1)),
                float(np.nanpercentile(dmdtda, 99)),
            ],
        },
        "identity_dmdt_eq_dmdtda_x_area_x_1e-9": {
            "n": int(relf.size),
            "median_abs_rel_resid": float(np.median(np.abs(relf))),
            "p99_abs_rel_resid": float(np.percentile(np.abs(relf), 99)),
            "max_abs_rel_resid": float(np.max(np.abs(relf))),
            "frac_abs_rel_resid_gt_1e-2": float(np.mean(np.abs(relf) > 1e-2)),
            "frac_abs_rel_resid_gt_1e-1": float(np.mean(np.abs(relf) > 1e-1)),
            "note": (
                "Holds to PUBLICATION ROUNDING, not to float precision: the CSV "
                "stores dmdt to 6 dp and dmdtda to 4 dp, so glaciers whose "
                "|dmdt| approaches 1e-6 Gt/yr have large RELATIVE residuals.  "
                "A2.2's phrase 'to float precision' is too strong; the substance "
                "(dmdt is derived, not independently measured) is right."
            ),
        },
        "corr_dmdt_dvoldt": float(np.corrcoef(dmdt[m3], dvoldt[m3])[0, 1]),
        "corr_dmdtda_dhdt": float(np.corrcoef(dmdtda[m3], dhdt[m3])[0, 1]),
        "implied_density_kg_m3": float(np.nanmedian(dmdt[m3] / dvoldt[m3]) * 1e12),
    }
    i = units["identity_dmdt_eq_dmdtda_x_area_x_1e-9"]
    print("\n--- units / identity ---")
    print(
        f"  |rel resid| median {i['median_abs_rel_resid']:.3e}  p99 "
        f"{i['p99_abs_rel_resid']:.3e}  max {i['max_abs_rel_resid']:.3e}  "
        f"frac>1% {i['frac_abs_rel_resid_gt_1e-2']:.4f}"
    )
    print(f"  implied density {units['implied_density_kg_m3']:.1f} kg/m^3")

    # ------------------------------------------ 2. headline, five routes + R5
    head = r2_five_ways(db, dmdt)
    head_rgi = r2_five_ways(hug, dmdt)
    r5r, r5r2, r5n = quick(db, recon)
    r5r_rgi, r5r2_rgi, _ = quick(hug, recon)
    head["R5_reconstruction"] = {
        "note": "file's dmdt column never used; target = dmdtda*area*1e-9",
        "r2_db_area_vs_reconstructed": r5r2,
        "r_db_area_vs_reconstructed": r5r,
        "n": r5n,
        "delta_vs_file_dmdt": float(r5r2 - head["r2_R1_numpy_corrcoef_sq"]),
        "r2_rgi_area_vs_reconstructed": r5r2_rgi,
        "r_rgi_area_vs_reconstructed": r5r_rgi,
        "delta_rgi_vs_file_dmdt": float(r5r2_rgi - head_rgi["r2_R1_numpy_corrcoef_sq"]),
    }
    print("\n--- headline db_area_km2 (GLIMS) vs dmdt ---")
    for k in (
        "r2_R1_numpy_corrcoef_sq",
        "r2_R2_statsmodels",
        "r2_R3_sklearn",
        "r2_R4_normal_equations",
    ):
        print(f"  {k:28s} {head[k]:.12f}")
    print(
        f"  R5 reconstruction            {r5r2:.12f}  (delta "
        f"{r5r2-head['r2_R1_numpy_corrcoef_sq']:+.2e})"
    )
    print(
        f"  n = {head['n']:,}  r = {head['r_numpy']:+.6f}  rho = "
        f"{head['spearman_rho']:+.6f} (rho^2 = {head['spearman_rho_sq']:.4f})"
    )
    print(
        f"  RGI/Hugonnet area vs dmdt: R2 = "
        f"{head_rgi['r2_R1_numpy_corrcoef_sq']:.6f}, r = {head_rgi['r_numpy']:+.6f}, "
        f"n = {head_rgi['n']:,}"
    )

    # ------------------------------------------------------ 3. per-cell n
    predictors = {
        "db_area_km2": db,
        "rgi_area_km2": rgi,
        "hugonnet_area_m2": hug,
        "log10_db_area_km2": log_db,
        "log10_rgi_area_km2": log_rgi,
        "log10_hugonnet_area_m2": log_hug,
        "landsat_ice_area_2024": ls24,
        "landsat_ice_area_1990": ls90,
        "log10_landsat_ice_area_2024": log_ls24,
        "frac_area_change_rate_pct_yr": frac,
        "retreat_rate_km2_per_year": retr,
    }
    targets = {"dmdt": dmdt, "dmdtda": dmdtda, "dvoldt": dvoldt}
    n_audit = {}
    for pn, pv in predictors.items():
        n_audit[pn] = {
            "n_finite": int(np.isfinite(pv).sum()),
            "n_with_dmdt": int((np.isfinite(pv) & np.isfinite(dmdt)).sum()),
            "dmdt_mask_subset_of_predictor_mask": bool(
                np.all(np.isfinite(pv)[np.isfinite(dmdt)])
            ),
        }
    ns = sorted({v["n_with_dmdt"] for v in n_audit.values()})
    n_audit["_distinct_n_across_predictor_x_dmdt_cells"] = ns
    n_audit["_all_cells_same_rows"] = bool(len(ns) == 1)
    common = np.ones(len(df), bool)
    for k, v in predictors.items():
        if k == "landsat_ice_area_1990":
            continue
        common &= np.isfinite(v)
    for v in targets.values():
        common &= np.isfinite(v)
    n_audit["_n_common_excl_ice_area_1990"] = int(common.sum())
    strict = np.ones(len(df), bool)
    for v in list(predictors.values()) + list(targets.values()):
        strict &= np.isfinite(v)
    n_audit["_n_common_all_columns"] = int(strict.sum())
    print("\n--- per-cell n ---")
    for pn, d in n_audit.items():
        if pn.startswith("_"):
            print(f"  {pn:44s} {d}")
        else:
            print(
                f"  {pn:32s} finite {d['n_finite']:6d}  with dmdt "
                f"{d['n_with_dmdt']:6d}  subset "
                f"{d['dmdt_mask_subset_of_predictor_mask']}"
            )

    mat_pair, mat_common = {}, {}
    for pn, pv in predictors.items():
        mat_pair[pn], mat_common[pn] = {}, {}
        for tn, tv in targets.items():
            r, r2, n = quick(pv, tv)
            mat_pair[pn][tn] = {"n": n, "r": r, "r2": r2}
            rc, r2c, nc = quick(pv[common], tv[common])
            mat_common[pn][tn] = {"n": nc, "r": rc, "r2": r2c}
    print("\n--- vs dmdt: pairwise -> common subsample ---")
    for pn in predictors:
        a, b = mat_pair[pn]["dmdt"], mat_common[pn]["dmdt"]
        print(
            f"  {pn:32s} {a['r2']:.4f} (n={a['n']:5d}) -> {b['r2']:.4f} "
            f"(n={b['n']:5d})  delta {b['r2']-a['r2']:+.4f}"
        )

    # ---------------------------------------------- 4. area column provenance
    ok2 = np.isfinite(db) & np.isfinite(rgi) & (rgi > 0)
    ratio = db[ok2] / rgi[ok2]
    hm = np.isfinite(hug)
    area_prov = {
        "n": int(ok2.sum()),
        "median_db_over_rgi": float(np.median(ratio)),
        "frac_within_1pct": float(np.mean(np.abs(ratio - 1) < 0.01)),
        "frac_off_gt_5pct": float(np.mean(np.abs(ratio - 1) > 0.05)),
        "frac_off_gt_25pct": float(np.mean(np.abs(ratio - 1) > 0.25)),
        "frac_off_gt_2x": float(np.mean((ratio > 2) | (ratio < 0.5))),
        "n_rgi_lt_1km2_while_db_ge_1km2": int(np.sum(rgi[ok2] < 1.0)),
        "hugonnet_area_is_rgi_x_1e6_max_rel_diff": float(
            np.nanmax(np.abs(hug[hm] / 1e6 - rgi[hm]) / np.maximum(rgi[hm], 1e-12))
        ),
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        wm = ok2 & (np.abs(db / np.where(rgi > 0, rgi, np.nan) - 1) < 0.05)
    _, r2_wm_db, n_wm = quick(db[wm], dmdt[wm])
    _, r2_wm_rgi, _ = quick(rgi[wm], dmdt[wm])
    area_prov["restricted_to_db_within_5pct_of_rgi"] = {
        "n": n_wm,
        "r2_db_vs_dmdt": r2_wm_db,
        "r2_rgi_vs_dmdt": r2_wm_rgi,
        "note": (
            "On glaciers where the two inventory areas agree, the two R^2 "
            "converge.  The 0.543 vs 0.562 gap on the full sample is "
            "GLIMS-to-RGI area-matching noise, not a scientific difference."
        ),
    }
    print("\n--- area column provenance ---")
    print(
        f"  db/rgi median {area_prov['median_db_over_rgi']:.5f}; within 1%: "
        f"{100*area_prov['frac_within_1pct']:.1f}%; off >25%: "
        f"{100*area_prov['frac_off_gt_25pct']:.1f}%; off >2x: "
        f"{100*area_prov['frac_off_gt_2x']:.2f}%; rgi<1km2 while db>=1km2: "
        f"{area_prov['n_rgi_lt_1km2_while_db_ge_1km2']}"
    )
    print(
        f"  hugonnet area == rgi_area_km2*1e6 to max rel diff "
        f"{area_prov['hugonnet_area_is_rgi_x_1e6_max_rel_diff']:.2e}"
    )
    print(
        f"  well-matched only (n={n_wm}): R2(db)={r2_wm_db:.4f} "
        f"R2(rgi)={r2_wm_rgi:.4f}"
    )

    # ----------------------------------- 5. unstated filters / hostile sweep
    sweep = {}

    def add(tag, sel, pred=db, targ=dmdt):
        r, r2, n = quick(pred[sel], targ[sel])
        sweep[tag] = {"n": n, "r": r, "r2": r2, "above_one_sixth": bool(r2 > ONE_SIXTH)}

    allr = np.ones(len(df), bool)
    add("baseline_all_rows", allr)
    add("METHODS_STATED_n_years_clean_ge_25", df["n_years_clean"].to_numpy() >= 25)
    add("code_used_n_years_clean_ge_10", df["n_years_clean"].to_numpy() >= 10)
    add("valid_obs_py_ge_10", df["valid_obs_py"].to_numpy(float) >= 10)
    add("perc_area_meas_ge_0p8", df["perc_area_meas"].to_numpy(float) >= 0.8)
    add("exclude_tidewater", ~df["is_tidewater"].to_numpy(bool))
    add("retreat_p_lt_0p05", df["retreat_p"].to_numpy(float) < 0.05)
    add("db_area_le_100_km2", db <= 100)
    add("db_area_le_10_km2", db <= 10)
    add("db_area_le_5_km2", db <= 5)
    add("db_area_ge_10_km2", db >= 10)
    add("mass_losing_only", dmdt < 0)
    ok = np.isfinite(db) & np.isfinite(dmdt)
    idx = np.where(ok)[0]
    order = idx[np.argsort(db[idx])[::-1]]
    for fd in (0.001, 0.01, 0.05, 0.10):
        k = max(1, int(round(fd * idx.size)))
        sel = ok.copy()
        sel[order[:k]] = False
        add(f"drop_largest_{fd:.3f}_by_db_area", sel)

    # same, ranking and regressing on the RGI area (what A2.2's leverage used)
    okr = np.isfinite(hug) & np.isfinite(dmdt)
    idxr = np.where(okr)[0]
    orderr = idxr[np.argsort(hug[idxr])[::-1]]
    dmo = dmdt[okr]
    dev2 = (dmo - dmo.mean()) ** 2
    srt = np.argsort(hug[okr])[::-1]
    lev_rgi = {}
    for fd in (0.001, 0.01, 0.05, 0.10):
        k = max(1, int(round(fd * idxr.size)))
        sel = okr.copy()
        sel[orderr[:k]] = False
        _, r2d, nd = quick(hug[sel], dmdt[sel])
        lev_rgi[f"drop_top_{fd:.3f}"] = {
            "n": nd,
            "r2": r2d,
            "var_share_of_dropped": float(dev2[srt[:k]].sum() / dev2.sum()),
        }
    for cap in (1000.0, 100.0, 50.0, 10.0):
        sel = okr & (hug / 1e6 <= cap)
        _, r2c, nc = quick(hug[sel], dmdt[sel])
        lev_rgi[f"cap_{cap:g}_km2"] = {"n": nc, "r2": r2c}

    srt_dev = np.sort(dev2)[::-1]
    cum = np.cumsum(srt_dev) / dev2.sum()
    conc = {
        "n": int(dmo.size),
        "n_glaciers_holding_50pct_of_var_dmdt": int(np.searchsorted(cum, 0.50) + 1),
        "n_glaciers_holding_90pct_of_var_dmdt": int(np.searchsorted(cum, 0.90) + 1),
        "var_share_of_single_largest_contributor": float(srt_dev[0] / dev2.sum()),
        "excess_kurtosis_dmdt": float(stats.kurtosis(dmo)),
    }
    print("\n--- filter sweep, R2(db_area, dmdt) ---")
    for k, v in sweep.items():
        print(
            f"  {k:38s} n={v['n']:6d} R2={v['r2']:.4f} "
            f"{'>1/6' if v['above_one_sixth'] else '<=1/6  <-- TITLE TRUE'}"
        )
    print("\n--- leverage on the RGI-area cell (the column A2.2's leverage used) ---")
    for k, v in lev_rgi.items():
        extra = (
            f"var share dropped {100*v['var_share_of_dropped']:.1f}%"
            if "var_share_of_dropped" in v
            else ""
        )
        print(f"  {k:22s} n={v['n']:6d} R2={v['r2']:.4f} {extra}")
    print(f"\n  Var(dmdt) concentration: {conc}")

    # 5b. The size-cap result differs wildly between the two area columns
    #     (db_area<=10 km^2 -> R^2 0.15; rgi_area<=10 km^2 -> R^2 0.46).
    #     Disentangle: is that a real size effect or a GLIMS/RGI mismatch
    #     artefact?  dmdt is built from the RGI area, so selecting on db_area
    #     lets badly matched glaciers with large RGI area (hence large |dmdt|)
    #     into a supposedly "small glacier" subset.
    cap_dis = {}
    for cap in (50.0, 10.0, 5.0):
        sel_db = np.isfinite(db) & (db <= cap)
        sel_rgi = np.isfinite(rgi) & (rgi <= cap)
        sel_wm = wm & (db <= cap) & (rgi <= cap)
        row = {}
        for tag, sel in (
            ("select_on_db_area", sel_db),
            ("select_on_rgi_area", sel_rgi),
            ("select_on_both_and_well_matched", sel_wm),
        ):
            _, r2a, na = quick(db[sel], dmdt[sel])
            _, r2b, _ = quick(rgi[sel], dmdt[sel])
            row[tag] = {
                "n": na,
                "r2_predictor_db_area": r2a,
                "r2_predictor_rgi_area": r2b,
                "frac_of_24941": float(na / 24941.0),
            }
        cap_dis[f"cap_{cap:g}_km2"] = row
    print("\n--- size-cap disentangling (db vs rgi selection & predictor) ---")
    for cap, row in cap_dis.items():
        print(f"  {cap}")
        for tag, v in row.items():
            print(
                f"    {tag:34s} n={v['n']:6d} ({100*v['frac_of_24941']:4.1f}% of "
                f"sample)  R2(db)={v['r2_predictor_db_area']:.4f}  "
                f"R2(rgi)={v['r2_predictor_rgi_area']:.4f}"
            )

    per_region = {}
    o1 = df["o1_region"].to_numpy(float)
    for reg in sorted({float(v) for v in o1[np.isfinite(o1)]}):
        sel = o1 == reg
        if sel.sum() < 50:
            continue
        _, r2a, na = quick(db[sel], dmdt[sel])
        _, r2b, _ = quick(frac[sel], dmdtda[sel])
        per_region[f"o1_{int(reg):02d}"] = {
            "n": na,
            "r2_db_area_vs_dmdt": r2a,
            "r2_frac_rate_vs_dmdtda": r2b,
        }
    vals = [v["r2_db_area_vs_dmdt"] for v in per_region.values()]
    per_region["_summary"] = {
        "n_regions": len(vals),
        "median": float(np.median(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "n_above_one_sixth": int(np.sum(np.array(vals) > ONE_SIXTH)),
    }
    print("\n--- per RGI O1 region ---")
    for k, v in per_region.items():
        if k.startswith("_"):
            continue
        print(
            f"  {k} n={v['n']:5d}  R2(area,dmdt)={v['r2_db_area_vs_dmdt']:.4f}  "
            f"R2(frac,dmdtda)={v['r2_frac_rate_vs_dmdtda']:.4f}"
        )
    print(f"  {per_region['_summary']}")

    # ---------------------------------------- 6. functional-form readings
    forms = {}

    def addf(tag, x, y):
        r, r2, n = quick(x, y)
        forms[tag] = {"r": r, "r2": r2, "n": n, "title_true": bool(r2 < ONE_SIXTH)}

    with np.errstate(invalid="ignore"):
        sqrt_db = np.sqrt(np.where(db > 0, db, np.nan))
    addf("linear_db_vs_dmdt", db, dmdt)
    addf("linear_rgi_vs_dmdt", hug, dmdt)
    addf("linear_landsat2024_vs_dmdt", ls24, dmdt)
    addf("log10db_vs_dmdt", log_db, dmdt)
    addf("log10rgi_vs_dmdt", log_rgi, dmdt)
    addf("log10landsat2024_vs_dmdt", log_ls24, dmdt)
    addf("sqrt_db_vs_dmdt", sqrt_db, dmdt)
    addf("db_vs_abs_dmdt", db, np.abs(dmdt))
    addf("retreat_rate_vs_dmdt", retr, dmdt)
    addf("frac_rate_vs_dmdt", frac, dmdt)
    addf("frac_rate_vs_dmdtda", frac, dmdtda)
    addf("db_vs_dmdtda", db, dmdtda)
    forms["rank_db_vs_dmdt_rho_squared"] = {
        "r": head["spearman_rho"],
        "r2": head["spearman_rho_sq"],
        "n": head["n"],
        "title_true": bool(head["spearman_rho_sq"] < ONE_SIXTH),
    }
    okq = np.isfinite(db) & np.isfinite(dmdt)
    for deg in (2, 3):
        X = np.column_stack([db[okq] ** p for p in range(deg + 1)])
        beta, *_ = np.linalg.lstsq(X, dmdt[okq], rcond=None)
        res = dmdt[okq] - X @ beta
        sst = float(((dmdt[okq] - dmdt[okq].mean()) ** 2).sum())
        r2p = float(1 - float(res @ res) / sst)
        forms[f"poly{deg}_db_vs_dmdt"] = {
            "r": None,
            "r2": r2p,
            "n": int(okq.sum()),
            "title_true": bool(r2p < ONE_SIXTH),
        }
    print("\n--- functional forms ---")
    for k, v in forms.items():
        print(
            f"  {k:34s} R2={v['r2']:.4f} n={v['n']:6d} "
            f"{'TITLE-TRUE' if v['title_true'] else 'TITLE-FALSE'}"
        )

    # counterexample search against A2.2's decisive_finding wording
    counter = []
    for pn in predictors:
        for tn in ("dmdt", "dvoldt"):
            c = mat_pair[pn][tn]
            if np.isfinite(c["r2"]) and c["r2"] < ONE_SIXTH:
                counter.append(
                    {"predictor": pn, "target": tn, "r2": c["r2"], "n": c["n"]}
                )
    decisive = {
        "a2_2_says": (
            "'the title is false under every reading in which glacier mass loss "
            "means how much mass a glacier loses'"
        ),
        "counterexamples": counter,
        "n_counterexamples": len(counter),
        "verdict": (
            "OVERCLAIM in the decisive_finding string.  Readings exist where the "
            "mass noun IS a total (dmdt/dvoldt) and R^2 < 1/6, so the title is "
            "TRUE under them.  A2.2's own JSON body carries the qualifier 'on a "
            "linear scale'; the decisive_finding sentence drops it, and A2.2's "
            "own caveat 9 concedes the log reading is a knife edge."
            if counter
            else "no counterexample; the wording stands"
        ),
    }
    print("\n--- counterexamples to 'FALSE under EVERY total-mass reading' ---")
    for c in counter:
        print(f"  {c['predictor']:32s} vs {c['target']:7s} R2={c['r2']:.4f} n={c['n']}")

    # ------------------------------------- 7. iid vs spatial cluster bootstrap
    lat = df["CenLat"].to_numpy(float)
    lon = df["CenLon"].to_numpy(float)
    bad = ~np.isfinite(lat) | ~np.isfinite(lon)
    lat = np.where(bad, df["lat"].to_numpy(float), lat)
    lon = np.where(bad, df["lon"].to_numpy(float), lon)
    cell = np.where(
        np.isfinite(lat) & np.isfinite(lon),
        np.floor(lat / 2.0) * 1000 + np.floor(lon / 2.0),
        -99999.0,
    )
    n_cells = int(pd.unique(cell).size)
    boots = {"_n_2deg_cells": n_cells}
    for tag, xv, yv in [
        ("db_area_vs_dmdt", db, dmdt),
        ("log10_db_area_vs_dmdt", log_db, dmdt),
        ("log10_rgi_area_vs_dmdt", log_rgi, dmdt),
        ("frac_rate_vs_dmdtda", frac, dmdtda),
    ]:
        boots[tag + "__iid"] = boot(xv, yv)
        boots[tag + "__cluster2deg"] = boot(xv, yv, groups=cell)
    print(f"\n--- bootstraps (2-deg cells: {n_cells}) ---")
    for k, v in boots.items():
        if k.startswith("_"):
            continue
        print(
            f"  {k:42s} R2={v['r2_point']:.4f} CI[{v['r2_ci95_percentile'][0]:.4f},"
            f"{v['r2_ci95_percentile'][1]:.4f}] bias={v['bootstrap_bias_in_r2']:+.4f} "
            f"P(R2<1/6)={v['P_r2_below_one_sixth']:.3f}"
        )

    # ------------------------------------------------------- 8. mechanism
    mm = np.isfinite(db) & np.isfinite(dmdt) & np.isfinite(dmdtda) & np.isfinite(hug)
    A_db, A_rgi, B, M = db[mm], hug[mm], dmdtda[mm], dmdt[mm]
    rng = np.random.default_rng(SEED)
    nd_null, nr_null = np.empty(N_PERM), np.empty(N_PERM)
    for t in range(N_PERM):
        p = rng.permutation(B.size)
        Mn = B[p] * A_rgi * 1e-9
        nd_null[t] = np.corrcoef(A_db, Mn)[0, 1] ** 2
        nr_null[t] = np.corrcoef(A_rgi, Mn)[0, 1] ** 2
    obs_db = float(np.corrcoef(A_db, M)[0, 1] ** 2)
    obs_rgi = float(np.corrcoef(A_rgi, M)[0, 1] ** 2)
    hat = float(np.mean(B)) * A_rgi * 1e-9
    mech = {
        "shuffled_balance_null": {
            "n": int(mm.sum()),
            "n_perm": N_PERM,
            "seed": SEED,
            "db_area": {
                "observed_r2": obs_db,
                "null_median": float(np.median(nd_null)),
                "null_ci95": [
                    float(np.percentile(nd_null, 2.5)),
                    float(np.percentile(nd_null, 97.5)),
                ],
                "pctile_of_observed": float(100 * np.mean(nd_null < obs_db)),
            },
            "rgi_area": {
                "observed_r2": obs_rgi,
                "null_median": float(np.median(nr_null)),
                "null_ci95": [
                    float(np.percentile(nr_null, 2.5)),
                    float(np.percentile(nr_null, 97.5)),
                ],
                "pctile_of_observed": float(100 * np.mean(nr_null < obs_rgi)),
                "frac_null_below_one_sixth": float(np.mean(nr_null < ONE_SIXTH)),
            },
            "apples_to_apples_note": (
                "A2.2's null is built on the RGI area (the factor inside the "
                "identity) and must be compared with the RGI observed value "
                "0.5617, NOT with the 0.5434 GLIMS headline it is juxtaposed "
                "with in the decisive_finding.  Both comparisons are given here."
            ),
        },
        "constant_balance_model_skill_r2": float(
            1 - float(((M - hat) ** 2).sum()) / float(((M - M.mean()) ** 2).sum())
        ),
    }
    q = np.quantile(A_db, np.linspace(0, 1, 11))
    dec = []
    for k in range(10):
        lo, hi = q[k], q[k + 1]
        s = (A_db >= lo) & ((A_db <= hi) if k == 9 else (A_db < hi))
        if s.sum() < 50:
            continue
        _, r2d, nn = quick(A_db[s], M[s])
        _, r2s, _ = quick(A_db[s], B[s])
        dec.append(
            {
                "decile": k + 1,
                "lo_km2": float(lo),
                "hi_km2": float(hi),
                "n": nn,
                "r2_area_dmdt": r2d,
                "r2_area_dmdtda": r2s,
            }
        )
    mech["within_area_decile"] = dec
    mech["mean_within_decile_r2_area_dmdt"] = float(
        np.mean([d["r2_area_dmdt"] for d in dec])
    )
    ls = mm & (dmdt < 0) & (dmdtda < 0)
    la = np.log10(hug[ls])
    lb = np.log10(np.abs(dmdtda[ls]))
    lmv = np.log10(np.abs(dmdt[ls]))
    vl = float(np.var(lmv))
    cab = float(np.cov(la, lb, bias=True)[0, 1])
    mech["log_variance_decomposition"] = {
        "n": int(ls.sum()),
        "var_log_abs_dmdt": vl,
        "share_area": float(np.var(la) / vl),
        "share_specific_balance": float(np.var(lb) / vl),
        "share_2cov": float(2 * cab / vl),
        "shares_sum_to": float((np.var(la) + np.var(lb) + 2 * cab) / vl),
    }

    def nested(y, cols):
        arrs = [np.asarray(c, float) for c in cols]
        m = np.isfinite(np.asarray(y, float))
        for a_ in arrs:
            m &= np.isfinite(a_)
        X = np.column_stack([np.ones(int(m.sum()))] + [a_[m] for a_ in arrs])
        yy = np.asarray(y, float)[m]
        beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        res = yy - X @ beta
        sst = float(((yy - yy.mean()) ** 2).sum())
        return float(1 - float(res @ res) / sst), int(m.sum())

    nest = {}
    for tn, tv in targets.items():
        a1, _ = nested(tv, [hug])
        a2_, n2 = nested(tv, [hug, frac])
        a3, _ = nested(tv, [frac])
        nest[tn] = {
            "r2_size_only": a1,
            "r2_size_plus_trend": a2_,
            "r2_trend_only": a3,
            "incremental_r2_of_trend": a2_ - a1,
            "n": n2,
        }
    mech["nested_ols"] = nest
    print("\n--- mechanism ---")
    s = mech["shuffled_balance_null"]
    print(
        f"  db_area : observed {s['db_area']['observed_r2']:.4f}  null median "
        f"{s['db_area']['null_median']:.4f} CI "
        f"[{s['db_area']['null_ci95'][0]:.4f},{s['db_area']['null_ci95'][1]:.4f}] "
        f"pctile {s['db_area']['pctile_of_observed']:.1f}"
    )
    print(
        f"  rgi_area: observed {s['rgi_area']['observed_r2']:.4f}  null median "
        f"{s['rgi_area']['null_median']:.4f} CI "
        f"[{s['rgi_area']['null_ci95'][0]:.4f},{s['rgi_area']['null_ci95'][1]:.4f}] "
        f"pctile {s['rgi_area']['pctile_of_observed']:.1f}"
    )
    print(f"  constant-balance skill R2 {mech['constant_balance_model_skill_r2']:.4f}")
    print(
        f"  mean within-decile R2(area,dmdt) "
        f"{mech['mean_within_decile_r2_area_dmdt']:.4f}"
    )
    lv = mech["log_variance_decomposition"]
    print(
        f"  log decomposition n={lv['n']}: area {lv['share_area']:.4f} + balance "
        f"{lv['share_specific_balance']:.4f} + 2cov {lv['share_2cov']:.4f} = "
        f"{lv['shares_sum_to']:.8f}"
    )
    for tn, d in nest.items():
        print(
            f"  nested[{tn:6s}] size {d['r2_size_only']:.4f} -> +trend "
            f"{d['r2_size_plus_trend']:.4f} (delta "
            f"{d['incremental_r2_of_trend']:+.4f}); trend alone "
            f"{d['r2_trend_only']:.4f}"
        )

    # ------------------------------------ 9. is the matched subset size-biased?
    try:
        pop = pd.read_csv(COMBINED, usecols=["glac_id", "db_area_km2"], low_memory=False)
        inm = pop["glac_id"].isin(set(df["glac_id"]))
        subset_bias = {
            "n_population": int(len(pop)),
            "n_matched": int(inm.sum()),
            "n_matched_rows_not_in_population": int(
                len(set(df["glac_id"]) - set(pop["glac_id"]))
            ),
            "median_db_area_matched": float(pop.loc[inm, "db_area_km2"].median()),
            "median_db_area_unmatched": float(pop.loc[~inm, "db_area_km2"].median()),
            "mean_db_area_matched": float(pop.loc[inm, "db_area_km2"].mean()),
            "mean_db_area_unmatched": float(pop.loc[~inm, "db_area_km2"].mean()),
            "note": (
                "The Hugonnet-matched subset is a size-biased sample of the "
                "48,285-glacier analysis population; any R^2 quoted on it is "
                "conditional on that selection."
            ),
        }
        print("\n--- matched-subset size bias ---")
        print(
            f"  matched {subset_bias['n_matched']:,}/{subset_bias['n_population']:,}; "
            f"median db_area matched {subset_bias['median_db_area_matched']:.3f} vs "
            f"unmatched {subset_bias['median_db_area_unmatched']:.3f} km^2"
        )
    except Exception as e:  # pragma: no cover
        subset_bias = {"error": str(e)}

    # ------------------------------------------------- 10. manuscript reading
    fm = np.isfinite(frac) & np.isfinite(dmdtda)
    r_ms, r2_ms, n_ms = quick(frac, dmdtda)
    rho_ms = float(stats.spearmanr(frac[fm], dmdtda[fm]).statistic)
    r_st, r2_st, n_st = quick(db, dmdtda)
    ms = {
        "frac_rate_vs_dmdtda": {"r": r_ms, "r2": r2_ms, "rho": rho_ms, "n": n_ms},
        "static_db_area_vs_dmdtda": {"r": r_st, "r2": r2_st, "n": n_st},
        "unexplained_fraction_linear": float(1 - r2_ms),
    }
    print("\n--- manuscript reading ---")
    print(
        f"  frac rate vs dmdtda: r={r_ms:+.4f} R2={r2_ms:.4f} rho={rho_ms:+.4f} "
        f"n={n_ms:,}"
    )
    print(f"  static db_area vs dmdtda: r={r_st:+.4f} R2={r2_st:.6f} n={n_st:,}")

    payload = {
        "item_id": "A2.2_total_vs_specific",
        "verifier": "adversarial replication round 2",
        "git_sha": sha,
        "git_branch": sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "tex_md5_guard": guard,
        "source_csv": str(MATCHED.relative_to(REPO)),
        "seed": SEED,
        "n_boot": N_BOOT,
        "n_perm": N_PERM,
        "one_sixth": ONE_SIXTH,
        "provenance": prov,
        "units_and_identity": units,
        "headline_db_area_vs_dmdt": head,
        "headline_rgi_area_vs_dmdt": head_rgi,
        "per_cell_n_audit": n_audit,
        "matrix_pairwise": mat_pair,
        "matrix_common_subsample": mat_common,
        "area_column_provenance": area_prov,
        "filter_sweep": sweep,
        "size_cap_disentangle": cap_dis,
        "leverage_on_rgi_area_cell": lev_rgi,
        "variance_concentration": conc,
        "per_rgi_region": per_region,
        "functional_forms": forms,
        "decisive_finding_wording_test": decisive,
        "bootstraps": boots,
        "mechanism": mech,
        "matched_subset_size_bias": subset_bias,
        "manuscript_reading": ms,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
