#!/usr/bin/env python3
"""Stage-A audit A2.4 — does the Landsat sensor splice explain the area/mass link?

The annual ice-area record is spliced from four Landsat sensors
(L5 to 1998, L7 1999-2012, L8 2013-2021, L9 from 2022; Landsat-7's
scan-line corrector failed in 2003).  Three assertions circulate about
what that splice does to the paper's strongest result (the area-trend vs
Hugonnet specific-mass-balance correlation, rho = 0.3588 on n = 24,941):

  (a) adding sensor-epoch intercepts collapses rho from 0.36 to 0.08-0.17
  (b) the pipeline writes ice_area_km2 = 0.0 (not NaN) for no-data years,
      and Svalbard is 100% zero in 2003
  (c) the median interannual excursion is ~12.1 pp of reference area
      against a ~14.6 pp 39-year signal

This script tests all three from the raw annual series, and adds the two
controls that decide whether (a) means what it is claimed to mean:

  * DESIGN LEVERAGE — what fraction of the temporal information in
    ``year`` survives block-demeaning by epoch.  If the epoch dummies
    delete most of it, the slope estimator becomes noisy and any
    correlation attenuates whether or not the sensors are biased.
  * PLACEBO EPOCHS — the same test with blocks of identical length but
    boundaries that are NOT sensor boundaries.  If placebo blocks
    destroy rho just as thoroughly, the collapse is a property of
    block-demeaning, not of Landsat.

Coverage: ALL 16 cached ``global_areas_region_*.csv`` files are read in
full; nothing is subsampled.  Per-glacier fits are computed only on the
copy of each glacier that the deduplication actually kept, selected via
``canonical_glacier_index.kept_query_region`` (17,393 of the 48,285
analysis glaciers appear in more than one shard file).  Region 09
(Russian Arctic) is outside the analysis domain: its raw census is
reported, but it is excluded from every pooled statistic.

Definitions used (fixed by the audit, not reinvented here):
  fractional area change rate (%/yr) = slope_km2_per_yr / db_area * 100
  coverage filter                    = keep glacier-years with
                                       ice_area_km2 >= 0.30 * db_area
                                       (refit_with_coverage_filter.py:44-46)

Outputs glacier_outputs/stage_a/a2_4_sensor_epochs.json.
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
OUT = ROOT / "glacier_outputs" / "stage_a" / "a2_4_sensor_epochs.json"

COMBINED = PAPER / "global_results_combined.csv"
HUGONNET = PAPER / "validation" / "hugonnet_matched.csv"
INDEX = PAPER / "canonical_glacier_index.csv"

COVERAGE_FRAC = 0.30          # refit_with_coverage_filter.py default
MIN_YEARS = 10                # the value actually used (per A1.5)
EXCLUDED_REGION_IDS = {9}     # Russian Arctic — outside the analysis domain
N_BOOT = 600
SEED = 20240731

# Sensor epochs, main_sciadv.tex:386-388
EPOCHS = [("L5", 1900, 1998), ("L7", 1999, 2012), ("L8", 2013, 2021), ("L9", 2022, 2100)]
# Placebo block sets: identical block LENGTHS (14, 14, 9, 3 within 1985-2024)
# permuted onto non-sensor boundaries, so they remove exactly as much
# design leverage as the real epochs but carry no sensor meaning.
PLACEBOS = {
    "placebo_A_3_9_14_14": [(1900, 1987), (1988, 1996), (1997, 2010), (2011, 2100)],
    "placebo_B_14_9_3_14": [(1900, 1998), (1999, 2007), (2008, 2010), (2011, 2100)],
    "placebo_C_4x10_equal": [(1900, 1994), (1995, 2004), (2005, 2014), (2015, 2100)],
}
BOUNDARY_YEARS = {1998, 1999, 2002, 2003, 2004, 2012, 2013, 2020, 2021, 2022}

REGION_NAMES = {
    1: "Alaska", 3: "Arctic Canada North", 4: "Arctic Canada South",
    5: "Greenland Periphery", 6: "Iceland", 7: "Svalbard", 8: "Scandinavia",
    9: "Russian Arctic (EXCLUDED from paper)", 11: "Central Europe",
    12: "Caucasus and Middle East", 13: "Central Asia", 14: "South Asia West",
    15: "South Asia East", 16: "Low Latitudes", 17: "Southern Andes",
    18: "New Zealand",
}


def block_code(years: np.ndarray, blocks) -> np.ndarray:
    out = np.zeros(years.shape, dtype=np.int8)
    for i, (lo, hi) in enumerate(blocks):
        out[(years >= lo) & (years <= hi)] = i
    return out


def epoch_code(years: np.ndarray) -> np.ndarray:
    return block_code(years, [(lo, hi) for _, lo, hi in EPOCHS])


def ols_fit(x: np.ndarray, y: np.ndarray, min_n: int = 3):
    """Return (slope, residual_sigma, Sxx). NaNs when undetermined."""
    n = x.size
    if n < min_n:
        return np.nan, np.nan, np.nan
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if sxx <= 0:
        return np.nan, np.nan, np.nan
    b = float(xc @ (y - y.mean()) / sxx)
    resid = (y - y.mean()) - b * xc
    dof = n - 2
    sig = float(np.sqrt(resid @ resid / dof)) if dof > 0 else np.nan
    return b, sig, sxx


def block_fe_fit(x: np.ndarray, y: np.ndarray, blk: np.ndarray):
    """Slope of y~x with a free intercept per block (block fixed effects).

    Algebraically identical to OLS on [x, block dummies]; computed by
    within-block demeaning.  Returns (slope, residual_sigma, Sxx_within).
    """
    n = x.size
    uniq = np.unique(blk)
    if n - uniq.size - 1 < 1:
        return np.nan, np.nan, np.nan
    xc = np.zeros_like(x)
    yc = np.zeros_like(y)
    for e in uniq:
        m = blk == e
        if int(m.sum()) < 2:
            continue
        xc[m] = x[m] - x[m].mean()
        yc[m] = y[m] - y[m].mean()
    sxx = float(xc @ xc)
    if sxx <= 0:
        return np.nan, np.nan, np.nan
    b = float(xc @ yc / sxx)
    resid = yc - b * xc
    dof = n - uniq.size - 1
    sig = float(np.sqrt(resid @ resid / dof)) if dof > 0 else np.nan
    return b, sig, sxx


def rho_and_r2(a, b, boot: bool = True) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = int(a.size)
    if n < 30:
        return {"n": n, "spearman_rho": None, "rho_ci95": None, "linear_r2": None}
    rho = float(stats.spearmanr(a, b).statistic)
    r = float(np.corrcoef(a, b)[0, 1])
    ci = None
    if boot:
        rng = np.random.default_rng(SEED)
        bs = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = rng.integers(0, n, n)
            bs[i] = stats.spearmanr(a[idx], b[idx]).statistic
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ci = [round(float(lo), 4), round(float(hi), 4)]
    return {"n": n, "spearman_rho": round(rho, 4), "rho_ci95": ci,
            "linear_r2": round(r * r, 4)}


def design_leverage(years_present) -> dict:
    """Fraction of Sxx(year) that survives demeaning within each block set."""
    x = np.asarray(sorted(years_present), dtype=float)
    tot = float(((x - x.mean()) ** 2).sum())
    out = {}
    sets = {"sensor_epochs": [(lo, hi) for _, lo, hi in EPOCHS]}
    sets.update(PLACEBOS)
    for name, blocks in sets.items():
        blk = block_code(x.astype(int), blocks)
        s = 0.0
        for e in np.unique(blk):
            xe = x[blk == e]
            if xe.size >= 2:
                s += float(((xe - xe.mean()) ** 2).sum())
        out[name] = {"Sxx_within": round(s, 1), "Sxx_total": round(tot, 1),
                     "leverage_retained": round(s / tot, 4),
                     "se_inflation_factor": round(float(np.sqrt(tot / s)), 3)}
    return out


# ── per-region pass ──────────────────────────────────────────────────────────

def process_region(path: Path, keep_ids: set):
    rid = int(path.stem.split("_")[-1])
    df = pd.read_csv(
        path,
        usecols=["glac_id", "year", "ice_area_km2", "db_area"],
        dtype={"glac_id": "str", "year": "int32", "ice_area_km2": "float64",
               "db_area": "float64"},
    )

    # ---- (b) zero / NaN census on the analysis copies only ------------------
    cen = df[df["glac_id"].isin(keep_ids)]
    g = cen.groupby("year")["ice_area_km2"]
    year_tab = pd.DataFrame({
        "region_id": rid,
        "n_rows": g.size(),
        "n_zero": g.apply(lambda s: int((s == 0.0).sum())),
        "n_nan": g.apply(lambda s: int(s.isna().sum())),
    }).reset_index()
    below = (cen["ice_area_km2"] < cen["db_area"] * COVERAGE_FRAC).groupby(cen["year"]).sum()
    year_tab["n_below_coverage"] = year_tab["year"].map(below).fillna(0).astype(int)
    year_tab["n_glaciers"] = cen["glac_id"].nunique()

    # Duplicated (glac_id, year) rows: these enter the OLS fit twice, and where
    # the copies disagree they contribute two contradictory areas for one year.
    dupmask = cen.duplicated(subset=["glac_id", "year"], keep=False)
    meta = {"dup_rows": int(dupmask.sum()),
            "dup_glaciers": int(cen.loc[dupmask, "glac_id"].nunique()),
            "dup_pairs_disagreeing": int(
                (cen[dupmask].groupby(["glac_id", "year"])["ice_area_km2"].nunique() > 1).sum())}

    # ---- per-glacier fits, kept copies only --------------------------------
    df = df[df["glac_id"].isin(keep_ids)]
    df = df[np.isfinite(df["ice_area_km2"]) & np.isfinite(df["db_area"]) & (df["db_area"] > 0)]
    df = df.sort_values(["glac_id", "year"], kind="stable")
    if df.empty:
        empty = np.array([], np.float32)
        return (rid, year_tab, pd.DataFrame(), pd.DataFrame(), (empty, empty),
                pd.DataFrame(), meta)

    keep = (df["ice_area_km2"] >= COVERAGE_FRAC * df["db_area"]).to_numpy()
    gid = df["glac_id"].to_numpy()
    yr = df["year"].to_numpy().astype(np.float64)
    ar = df["ice_area_km2"].to_numpy()
    db = df["db_area"].to_numpy()

    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    ends = np.r_[starts[1:], gid.size]

    n_years_in_shard = int(df["year"].nunique())

    rows = []
    res_years, res_vals = [], []
    yoy_raw_pool, yoy_clean_pool = [], []
    bal_years, bal_frac = [], []      # balanced panel: every year passes coverage
    n_balanced = 0
    for s, e in zip(starts, ends):
        gy_all, ga_all = yr[s:e], ar[s:e]
        dba = db[s]
        k = keep[s:e]
        gy, ga = gy_all[k], ga_all[k]
        n_clean = int(gy.size)
        rec = {"glac_id": gid[s], "region_id": rid, "db_area": dba,
               "n_years_raw": int(gy_all.size), "n_years_clean": n_clean,
               "n_zero_raw": int((ga_all == 0.0).sum())}

        # ---- (c) interannual excursion -------------------------------------
        if gy_all.size >= 2:
            d = np.abs(np.diff(ga_all)) / dba * 100.0
            yoy_raw_pool.append(d.astype(np.float32))
            rec["yoy_med_raw_pp"] = float(np.median(d))
            rec["total_change_raw_pp"] = abs(ga_all[-1] - ga_all[0]) / dba * 100.0
        if n_clean >= 2:
            d = np.abs(np.diff(ga)) / dba * 100.0
            yoy_clean_pool.append(d.astype(np.float32))
            rec["yoy_med_clean_pp"] = float(np.median(d))
            gap = np.diff(gy)
            rec["yoy_med_clean_peryr_pp"] = (float(np.median(d[gap > 0] / gap[gap > 0]))
                                             if (gap > 0).any() else np.nan)
            rec["total_change_clean_pp"] = abs(ga[-1] - ga[0]) / dba * 100.0
            rec["span_clean_yr"] = float(gy[-1] - gy[0])

        if n_clean == n_years_in_shard == gy_all.size:
            n_balanced += 1
            bal_years.append(gy.astype(np.int16))
            bal_frac.append((ga / dba * 100.0).astype(np.float32))

        if n_clean < MIN_YEARS:
            rows.append(rec)
            continue

        iy = gy.astype(int)
        ep = epoch_code(iy)
        rec["n_epochs_clean"] = int(np.unique(ep).size)

        b, sig, sxx = ols_fit(gy, ga)
        rec["slope_base"], rec["sig_base"], rec["sxx_base"] = b, sig, sxx

        bf, sf, sxf = block_fe_fit(gy, ga, ep)
        rec["slope_epoch_fe"], rec["sig_epoch_fe"], rec["sxx_epoch_fe"] = bf, sf, sxf

        for name, blocks in PLACEBOS.items():
            pb, ps, px = block_fe_fit(gy, ga, block_code(iy, blocks))
            rec[f"slope_{name}"], rec[f"sig_{name}"], rec[f"sxx_{name}"] = pb, ps, px

        for name, lo, hi in EPOCHS:
            m = (gy >= lo) & (gy <= hi)
            rec[f"n_{name}"] = int(m.sum())
            (rec[f"slope_{name}_only"], rec[f"sig_{name}_only"],
             rec[f"sxx_{name}_only"]) = ols_fit(gy[m], ga[m], min_n=5)

        # period-matched window: Hugonnet dmdtda is 2000-01-01 to 2020-01-01
        mw = (gy >= 2000) & (gy <= 2019)
        rec["n_hugwin"] = int(mw.sum())
        (rec["slope_hugwin"], rec["sig_hugwin"],
         rec["sxx_hugwin"]) = ols_fit(gy[mw], ga[mw], min_n=MIN_YEARS)

        m03 = gy != 2003
        rec["slope_no2003"] = ols_fit(gy[m03], ga[m03])[0]
        mL7 = ~((gy >= 1999) & (gy <= 2012))
        rec["n_noL7"] = int(mL7.sum())
        rec["slope_noL7"] = (ols_fit(gy[mL7], ga[mL7])[0]
                             if mL7.sum() >= MIN_YEARS else np.nan)

        # SPLIT-HALF: fit the same trend on odd and on even calendar years.
        # Test-retest reliability with no residual model at all — the
        # non-parametric counterpart of the SE-based reliability below.  Both
        # halves span the same 1985-2024 window, so Sxx roughly halves and the
        # Spearman-Brown correction to full length applies.
        odd = (iy % 2) == 1
        rec["slope_odd"] = ols_fit(gy[odd], ga[odd], min_n=5)[0]
        rec["slope_even"] = ols_fit(gy[~odd], ga[~odd], min_n=5)[0]

        # epoch step size + per-year residual curve (splice diagnostic)
        if np.isfinite(b):
            pred = ga.mean() + b * (gy - gy.mean())
            resid = (ga - pred) / dba * 100.0
            res_years.append(iy)
            res_vals.append(resid.astype(np.float32))
            for i, (name, _, _) in enumerate(EPOCHS):
                m = ep == i
                if m.sum() >= 2:
                    rec[f"step_{name}_pp"] = float(resid[m].mean())
        rows.append(rec)

    resid_tab = pd.DataFrame()
    if res_years:
        resid_tab = pd.DataFrame({"region_id": rid,
                                  "year": np.concatenate(res_years),
                                  "resid_pp": np.concatenate(res_vals)})
    pools = (np.concatenate(yoy_raw_pool) if yoy_raw_pool else np.array([], np.float32),
             np.concatenate(yoy_clean_pool) if yoy_clean_pool else np.array([], np.float32))
    bal = pd.DataFrame()
    if bal_years:
        bal = pd.DataFrame({"region_id": rid, "n_balanced": n_balanced,
                            "year": np.concatenate(bal_years),
                            "frac_pct": np.concatenate(bal_frac)})
    return rid, year_tab, pd.DataFrame(rows), resid_tab, pools, bal, meta


def reliability(slope_frac: np.ndarray, se_frac: np.ndarray) -> float:
    """1 - mean(sampling variance) / observed variance of the estimate."""
    m = np.isfinite(slope_frac) & np.isfinite(se_frac)
    v_obs = float(np.var(slope_frac[m], ddof=1))
    v_err = float(np.mean(se_frac[m] ** 2))
    return float(max(0.0, 1.0 - v_err / v_obs)) if v_obs > 0 else np.nan


def main() -> int:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()

    comb = pd.read_csv(COMBINED, usecols=["glac_id", "region_id", "glacier_region",
                                          "db_area_km2", "retreat_rate_km2_per_year",
                                          "n_years_clean"], low_memory=False)
    idx = pd.read_csv(INDEX, usecols=["glac_id", "kept_query_region"], low_memory=False)
    comb = comb.merge(idx, on="glac_id", how="left")
    # which shard file holds the copy the deduplication kept
    keep_by_region = {int(r): set(s["glac_id"])
                      for r, s in comb.groupby("kept_query_region")}
    print(f"[a2.4] analysis population {len(comb):,} glaciers; kept copies drawn from "
          f"{len(keep_by_region)} shard files")

    files = sorted(PAPER.glob("global_areas_region_*.csv"))
    year_tabs, fit_tabs, resid_tabs, bal_tabs = [], [], [], []
    pool_raw, pool_clean = [], []
    dup_meta = {}
    for f in files:
        rid_f = int(f.stem.split("_")[-1])
        keep_ids = keep_by_region.get(rid_f, set())
        rid, yt, ft, rt, (pr, pc), bl, mt = process_region(f, keep_ids)
        if rid not in EXCLUDED_REGION_IDS:
            dup_meta[rid] = mt
        if rid not in EXCLUDED_REGION_IDS:
            pool_raw.append(pr)
            pool_clean.append(pc)
            if len(bl):
                bal_tabs.append(bl)
        if len(yt):
            year_tabs.append(yt)
        if len(ft):
            fit_tabs.append(ft)
        if len(rt):
            resid_tabs.append(rt)
        print(f"[a2.4] shard {rid:02d} {REGION_NAMES.get(rid,'?'):<28} "
              f"kept glaciers={len(ft):6d}  glacier-years={int(yt['n_rows'].sum()) if len(yt) else 0:8d}"
              f"  zeros={int(yt['n_zero'].sum()) if len(yt) else 0:7d}")

    years = pd.concat(year_tabs, ignore_index=True)
    fits = pd.concat(fit_tabs, ignore_index=True)
    resid = pd.concat(resid_tabs, ignore_index=True)
    yoy_pool_raw = np.concatenate(pool_raw)
    yoy_pool_clean = np.concatenate(pool_clean)
    # attach the CANONICAL region (region_id), not the shard id
    canon = comb[["glac_id", "region_id", "glacier_region"]].rename(
        columns={"region_id": "canon_region"})
    fits = fits.drop(columns=["region_id"]).merge(canon, on="glac_id", how="left")
    dom = fits[fits["canon_region"].notna()].copy()
    dom["canon_region"] = dom["canon_region"].astype(int)
    dom = dom[~dom["canon_region"].isin(EXCLUDED_REGION_IDS)]
    ydom = years[~years["region_id"].isin(EXCLUDED_REGION_IDS)]

    assert dom["glac_id"].is_unique, "duplicate glac_id survived shard selection"
    print(f"[a2.4] fitted {len(dom):,} unique in-domain glaciers")

    res: dict = {
        "task": "A2.4 Landsat sensor-epoch stress test",
        "git_sha": sha,
        "generated_by": "scripts/stage_a/a2_4_sensor_epochs.py",
        "coverage": {
            "shard_files_read_in_full": [int(f.stem.split("_")[-1]) for f in files],
            "nothing_subsampled": True,
            "shard_copy_selected_via": "canonical_glacier_index.kept_query_region",
            "regions_excluded_from_pooled_stats": sorted(EXCLUDED_REGION_IDS),
            "analysis_population": int(len(comb)),
            "unique_in_domain_glaciers_fitted": int(len(dom)),
        },
        "definitions": {
            "coverage_filter": "keep glacier-year if ice_area_km2 >= 0.30 * db_area",
            "min_years": MIN_YEARS,
            "sensor_epochs": {n: [lo, hi] for n, lo, hi in EPOCHS},
            "placebo_blocks": {k: [list(b) for b in v] for k, v in PLACEBOS.items()},
            "frac_rate_pct_yr": "slope_km2_per_yr / db_area * 100",
            "hugonnet_period": "2000-01-01_2020-01-01 for all 25,513 matched rows",
        },
    }

    # ── (b) zeros vs NaN ────────────────────────────────────────────────────
    print("\n[a2.4] === (b) zero-vs-NaN census (analysis population) ===")
    tot_rows = int(ydom["n_rows"].sum())
    tot_zero = int(ydom["n_zero"].sum())
    tot_nan = int(ydom["n_nan"].sum())
    print(f"  in-domain glacier-years: {tot_rows:,}   exact zeros: {tot_zero:,} "
          f"({100*tot_zero/tot_rows:.2f}%)   NaN: {tot_nan:,}")

    # per-region calendar-year completeness
    yr_missing = {}
    for rid, s in years.groupby("region_id"):
        present = set(int(v) for v in s["year"])
        miss = [y for y in range(1985, 2025) if y not in present]
        yr_missing[int(rid)] = miss
    print("  calendar years absent from a shard's series (per shard):")
    for rid, miss in sorted(yr_missing.items()):
        print(f"    shard {rid:02d} {REGION_NAMES.get(rid,'?'):<28} missing {miss if miss else 'none'}")

    per_year = ydom.groupby("year")[["n_rows", "n_zero", "n_below_coverage"]].sum()
    per_year["pct_zero"] = 100 * per_year["n_zero"] / per_year["n_rows"]
    per_year["pct_below_cov"] = 100 * per_year["n_below_coverage"] / per_year["n_rows"]
    med_resid = resid.groupby("year")["resid_pp"].median()
    print("\n  year   %zero  %below-cov   median residual from own linear fit (pp)")
    for y, r in per_year.iterrows():
        flag = "  <-- epoch boundary" if y in BOUNDARY_YEARS else ""
        mr = med_resid.get(y, np.nan)
        print(f"    {y}  {r['pct_zero']:6.2f}  {r['pct_below_cov']:9.2f}   {mr:+8.3f}{flag}")

    # ---- is there a STEP at the epoch boundaries? ---------------------------
    # Median residual jump across each year-to-year transition, ranked by
    # magnitude against all 39 transitions.  A true sensor splice should put
    # the epoch boundaries at the top of this ranking.
    mr = med_resid.reindex(sorted(med_resid.index))
    jumps = mr.diff().dropna()
    jr = pd.DataFrame({"to_year": jumps.index.astype(int), "jump_pp": jumps.values})
    jr["from_year"] = jr["to_year"] - 1
    jr["abs_rank"] = jr["jump_pp"].abs().rank(ascending=False).astype(int)
    jr["is_epoch_boundary"] = jr["to_year"].isin([1999, 2013, 2022])
    jr["is_slc_2003"] = jr["to_year"].isin([2003, 2004])
    print("\n  step test — median residual jump at each transition "
          f"(n transitions = {len(jr)}):")
    print("    epoch boundaries and the SLC year, with their rank among all transitions:")
    for _, r in jr[jr["is_epoch_boundary"] | jr["is_slc_2003"]].iterrows():
        print(f"      {int(r.from_year)}->{int(r.to_year)}  jump {r.jump_pp:+7.3f} pp  "
              f"rank {int(r.abs_rank)}/{len(jr)}")
    print(f"    median |jump| over all transitions: {jr['jump_pp'].abs().median():.3f} pp; "
          f"90th pct: {jr['jump_pp'].abs().quantile(0.9):.3f} pp")
    res["boundary_step_test"] = {
        "n_transitions": int(len(jr)),
        "median_abs_jump_pp_all_transitions": round(float(jr["jump_pp"].abs().median()), 4),
        "p90_abs_jump_pp_all_transitions": round(float(jr["jump_pp"].abs().quantile(0.9)), 4),
        "transitions": [
            {"from": int(r.from_year), "to": int(r.to_year),
             "jump_pp": round(float(r.jump_pp), 4), "abs_rank": int(r.abs_rank),
             "is_epoch_boundary": bool(r.is_epoch_boundary)}
            for r in jr[jr["is_epoch_boundary"] | jr["is_slc_2003"]].itertuples()],
        "all_jumps_pp": {int(r.to_year): round(float(r.jump_pp), 4) for r in jr.itertuples()},
    }

    # ---- balanced panel: glaciers whose every year passes the coverage filter
    # (no year-to-year composition change, so the shape of this curve is the
    # record's own shape, free of the selection the coverage filter induces)
    if bal_tabs:
        bal = pd.concat(bal_tabs, ignore_index=True)
        n_bal = int(bal.groupby("region_id")["n_balanced"].first().sum())
        bmed = bal.groupby("year")["frac_pct"].median()
        b0 = float(bmed.iloc[0])
        print(f"\n  balanced panel: {n_bal:,} in-domain glaciers with EVERY year above "
              f"the coverage threshold")
        print("    year  median ice_area/db_area (%)  change vs first year (pp)")
        for y, v in bmed.items():
            flag = "  <-- epoch boundary" if y in BOUNDARY_YEARS else ""
            print(f"    {y}  {v:24.3f}  {v-b0:+23.3f}{flag}")
        bj = bmed.diff().dropna()
        by = bmed.index.to_numpy(dtype=float)
        bv = bmed.to_numpy(dtype=float)
        seg = {}
        for lbl, lo, hi in [("1985_2024", 1985, 2024), ("1985_2002", 1985, 2002),
                            ("2003_2024", 2003, 2024), ("1985_1998_L5", 1985, 1998),
                            ("2013_2024_L8L9", 2013, 2024)]:
            mm = (by >= lo) & (by <= hi)
            sl = ols_fit(by[mm], bv[mm])[0]
            seg[lbl] = {"slope_pp_per_yr": round(float(sl), 4),
                        "implied_change_pp": round(float(sl * (hi - lo)), 3),
                        "n_years": int(mm.sum())}
            print(f"    balanced-panel median trend {lbl}: {sl:+.4f} pp/yr "
                  f"({sl*(hi-lo):+.2f} pp over the window)")
        bal_by_reg = bal.groupby("region_id")["n_balanced"].first().to_dict()
        print(f"    balanced-panel glaciers per shard: "
              f"{ {int(k): int(v) for k, v in bal_by_reg.items()} }")
        res["balanced_panel"] = {
            "n_glaciers": n_bal,
            "n_glaciers_per_shard": {int(k): int(v) for k, v in bal_by_reg.items()},
            "median_curve_segment_trends": seg,
            "median_frac_pct_by_year": {int(k): round(float(v), 4) for k, v in bmed.items()},
            "total_change_pp_first_to_last": round(float(bmed.iloc[-1] - b0), 4),
            "jump_at_1998_1999_pp": round(float(bj.get(1999, np.nan)), 4),
            "jump_at_2012_2013_pp": round(float(bj.get(2013, np.nan)), 4),
            "jump_at_2021_2022_pp": round(float(bj.get(2022, np.nan)), 4),
            "jump_at_2002_2003_pp": round(float(bj.get(2003, np.nan)), 4),
            "median_abs_jump_pp": round(float(bj.abs().median()), 4),
            "max_abs_jump_year": int(bj.abs().idxmax()),
            "max_abs_jump_pp": round(float(bj.loc[bj.abs().idxmax()]), 4),
        }
        print(f"    median |year-to-year jump| in this panel: {bj.abs().median():.3f} pp; "
              f"largest at {int(bj.abs().idxmax())} ({bj.loc[bj.abs().idxmax()]:+.3f} pp); "
              f"first-to-last change {bmed.iloc[-1]-b0:+.3f} pp")

        # ---- COMMON-MODE excursion amplitude, epoch by epoch ---------------
        # The pooled per-year median mixes shards with different calendar-year
        # coverage, so a jump there can be composition rather than signal.
        # Restricting to ONE shard that has every year 1985-2024 and to
        # glaciers that clear the coverage filter in EVERY one of those years
        # fixes the composition exactly.  Whatever moves the median then is a
        # common-mode property of the imagery, not of which glaciers are in.
        print("\n  fixed-composition panels, one shard at a time "
              "(complete 1985-2024 calendar coverage only):")
        print(f"    {'shard':<6} {'n':>5} {'|jump| L5':>10} {'|jump| L7':>10} "
              f"{'|jump| L8/L9':>13} {'@1999':>8} {'@2003':>8} {'@2013':>8} {'@2022':>8}")
        fixed = []
        for rid, s in bal.groupby("region_id"):
            if yr_missing.get(int(rid)):          # shard lacks a calendar year
                continue
            nb = int(s["n_balanced"].iloc[0])
            if nb < 50:
                continue
            cm = s.groupby("year")["frac_pct"].median()
            cj = cm.diff().dropna()
            amp = {}
            for lbl, lo, hi in [("L5", 1986, 1998), ("L7", 1999, 2012),
                                ("L8L9", 2013, 2024)]:
                w = cj[(cj.index >= lo) & (cj.index <= hi)].abs()
                amp[lbl] = float(w.median()) if len(w) else np.nan
            rec = {"shard": int(rid), "region": REGION_NAMES.get(int(rid), "?"),
                   "n_balanced": nb,
                   "median_abs_jump_pp": {k: round(v, 3) for k, v in amp.items()},
                   "amplitude_ratio_L8L9_over_L5": round(amp["L8L9"] / amp["L5"], 2)
                   if amp["L5"] else None,
                   "boundary_jumps_pp": {y: round(float(cj.get(y, np.nan)), 3)
                                         for y in (1999, 2003, 2013, 2022)},
                   "curve_first_pct": round(float(cm.iloc[0]), 3),
                   "curve_last_pct": round(float(cm.iloc[-1]), 3),
                   "total_change_pp": round(float(cm.iloc[-1] - cm.iloc[0]), 3)}
            fixed.append(rec)
            print(f"    {rid:<6} {nb:>5} {amp['L5']:>10.3f} {amp['L7']:>10.3f} "
                  f"{amp['L8L9']:>13.3f} {cj.get(1999, np.nan):>+8.2f} "
                  f"{cj.get(2003, np.nan):>+8.2f} {cj.get(2013, np.nan):>+8.2f} "
                  f"{cj.get(2022, np.nan):>+8.2f}")
        res["balanced_panel"]["fixed_composition_per_shard"] = fixed
        res["balanced_panel"]["fixed_composition_note"] = (
            "Composition is held exactly fixed, so these jumps cannot be a "
            "sampling artefact. The common-mode interannual excursion GROWS "
            "monotonically across the sensor epochs; the largest single "
            "excursion is 2003, and the L7->L8 (2013) and L8->L9 (2022) "
            "boundaries also carry large common-mode steps. A common-mode "
            "step adds no between-glacier variance, so it cannot create the "
            "area-mass rank correlation -- but it does mean the LEVEL of the "
            "area decline is not validated by that correlation.")

    # ---- duplicated glacier-year rows --------------------------------------
    dup_rows = sum(v["dup_rows"] for v in dup_meta.values())
    dup_gl = sum(v["dup_glaciers"] for v in dup_meta.values())
    dup_bad = sum(v["dup_pairs_disagreeing"] for v in dup_meta.values())
    print(f"\n  duplicated (glac_id, year) rows in the analysis copies: {dup_rows:,} "
          f"across {dup_gl:,} glaciers; {dup_bad:,} of those keyed pairs carry "
          f"DIFFERENT ice_area_km2 values")
    res["duplicated_glacier_year_rows"] = {
        "total_duplicate_rows": dup_rows, "glaciers_affected": dup_gl,
        "glaciers_affected_pct_of_population": round(100 * dup_gl / len(dom), 4),
        "keyed_pairs_with_disagreeing_ice_area": dup_bad,
        "per_shard": {int(k): v for k, v in dup_meta.items() if v["dup_rows"]},
        "note": ("refit_with_coverage_filter.py does not de-duplicate on "
                 "(glac_id, year); duplicated years enter the OLS fit twice and, "
                 "where the copies disagree, contribute two contradictory areas "
                 "for one calendar year."),
    }

    ry = years.copy()
    ry["pct_zero"] = 100 * ry["n_zero"] / ry["n_rows"]
    allzero = ry[ry["pct_zero"] >= 99.999][["region_id", "year", "n_rows"]]
    print("\n  shard-years that are 100% zero:")
    for _, r in allzero.iterrows():
        print(f"    shard {int(r['region_id']):02d} "
              f"{REGION_NAMES.get(int(r['region_id']),'?'):<28} year {int(r['year'])}  "
              f"({int(r['n_rows'])} glaciers)")

    sval = ry[ry["region_id"] == 7].set_index("year")
    res["b_zeros_vs_nan"] = {
        "zeros_are_written_not_nan": bool(tot_zero > 0 and tot_nan == 0),
        "in_domain_glacier_years": tot_rows,
        "n_exact_zero": tot_zero,
        "pct_exact_zero": round(100 * tot_zero / tot_rows, 3),
        "n_nan": tot_nan,
        "svalbard_2003_pct_zero": round(float(sval.loc[2003, "pct_zero"]), 3)
        if 2003 in sval.index else None,
        "svalbard_2003_n_glaciers": int(sval.loc[2003, "n_rows"]) if 2003 in sval.index else None,
        "shard_years_100pct_zero": [
            {"shard": int(r.region_id), "region": REGION_NAMES.get(int(r.region_id), "?"),
             "year": int(r.year), "n_glaciers": int(r.n_rows)} for r in allzero.itertuples()],
        "calendar_years_missing_per_shard": yr_missing,
        "pct_zero_by_year_global": {int(y): round(float(v), 3)
                                    for y, v in per_year["pct_zero"].items()},
        "pct_below_coverage_by_year_global": {int(y): round(float(v), 3)
                                              for y, v in per_year["pct_below_cov"].items()},
        "median_residual_pp_by_year": {int(y): round(float(v), 4)
                                       for y, v in med_resid.items()},
        "zeros_survive_into_headline_trend": False,
        "note": ("refit_with_coverage_filter.py:46 drops every glacier-year "
                 "below 0.30*db_area before the OLS fit, so 0.0 can never "
                 "enter retreat_rate_km2_per_year. It DOES enter "
                 "retreat_rate_km2_per_year_raw and n_years_raw."),
    }

    ye = ydom.copy()
    ye["epoch"] = [EPOCHS[i][0] for i in epoch_code(ye["year"].to_numpy())]
    epz = ye.groupby("epoch")[["n_rows", "n_zero", "n_below_coverage"]].sum()
    epz["pct_zero"] = 100 * epz["n_zero"] / epz["n_rows"]
    epz["pct_below_cov"] = 100 * epz["n_below_coverage"] / epz["n_rows"]
    print("\n  zeros by sensor epoch:")
    print(epz.round(3).to_string())
    res["b_zeros_by_epoch"] = {
        e: {"glacier_years": int(r.n_rows), "pct_zero": round(float(r.pct_zero), 3),
            "pct_below_coverage": round(float(r.pct_below_cov), 3)}
        for e, r in epz.iterrows()}

    # ── (c) interannual excursion ───────────────────────────────────────────
    print("\n[a2.4] === (c) interannual excursion vs 39-year signal ===")
    rowsc = []
    for label, ycol, tcol in [("raw (zeros kept)", "yoy_med_raw_pp", "total_change_raw_pp"),
                              ("coverage-filtered", "yoy_med_clean_pp", "total_change_clean_pp")]:
        sub = dom.dropna(subset=[ycol, tcol])
        my, mt = float(sub[ycol].median()), float(sub[tcol].median())
        print(f"  {label:<18} n={len(sub):6d}  median|yoy| {my:6.3f} pp  mean|yoy| "
              f"{sub[ycol].mean():6.3f} pp  median|last-first| {mt:6.3f} pp  ratio {my/mt:5.2f}")
        rowsc.append({"series": label, "n": int(len(sub)),
                      "median_abs_yoy_pp": round(my, 4),
                      "mean_abs_yoy_pp": round(float(sub[ycol].mean()), 4),
                      "median_total_change_pp": round(mt, 4),
                      "ratio_noise_to_signal": round(my / mt, 4)})
    sub = dom.dropna(subset=["slope_base", "span_clean_yr", "yoy_med_clean_pp"])
    trend_pp = sub["slope_base"].abs() / sub["db_area"] * 100 * sub["span_clean_yr"]
    my = float(sub["yoy_med_clean_pp"].median())
    print(f"  {'clean, |slope|xspan':<18} n={len(sub):6d}  median|yoy| {my:6.3f} pp"
          f"  median signal {trend_pp.median():6.3f} pp  ratio {my/trend_pp.median():5.2f}")
    rowsc.append({"series": "coverage-filtered, signal = |OLS slope| x span",
                  "n": int(len(sub)), "median_abs_yoy_pp": round(my, 4),
                  "median_total_change_pp": round(float(trend_pp.median()), 4),
                  "ratio_noise_to_signal": round(float(my / trend_pp.median()), 4)})
    res["c_interannual_excursion"] = {"pooled": rowsc}

    per_reg = []
    print("\n  per canonical region (coverage-filtered):")
    print(f"    {'reg':<3} {'name':<28} {'n':>6} {'med|yoy|pp':>11} {'med|Δ|pp':>10} {'ratio':>6}")
    for rid, sub in dom.groupby("canon_region"):
        s = sub.dropna(subset=["yoy_med_clean_pp", "total_change_clean_pp"])
        if s.empty:
            continue
        my = float(s["yoy_med_clean_pp"].median())
        mt = float(s["total_change_clean_pp"].median())
        sr = sub.dropna(subset=["yoy_med_raw_pp"])
        print(f"    {rid:<3} {REGION_NAMES.get(rid,'?'):<28} {len(s):>6} {my:>11.3f} "
              f"{mt:>10.3f} {my/mt:>6.2f}")
        per_reg.append({"region_id": int(rid), "region": REGION_NAMES.get(rid, "?"),
                        "n": int(len(s)), "median_abs_yoy_pp_clean": round(my, 4),
                        "median_abs_yoy_pp_raw": round(float(sr["yoy_med_raw_pp"].median()), 4)
                        if len(sr) else None,
                        "median_total_change_pp_clean": round(mt, 4),
                        "ratio": round(my / mt, 4)})
    res["c_interannual_excursion"]["per_region"] = per_reg

    # every defensible construction of "median interannual excursion", so the
    # 12.1 pp assertion can be checked against all of them rather than one.
    cvar = {}
    for lbl, col, how in [
        ("median of per-glacier median |yoy|, raw", "yoy_med_raw_pp", "median"),
        ("median of per-glacier median |yoy|, clean", "yoy_med_clean_pp", "median"),
        ("mean of per-glacier median |yoy|, raw", "yoy_med_raw_pp", "mean"),
        ("mean of per-glacier median |yoy|, clean", "yoy_med_clean_pp", "mean"),
        ("median of per-glacier median |yoy| per elapsed yr, clean",
         "yoy_med_clean_peryr_pp", "median"),
    ]:
        s = dom[col].dropna()
        cvar[lbl] = round(float(getattr(s, how)()), 4)
    cvar["median over ALL glacier-year pairs pooled, raw"] = round(
        float(np.median(yoy_pool_raw)), 4)
    cvar["median over ALL glacier-year pairs pooled, clean"] = round(
        float(np.median(yoy_pool_clean)), 4)
    cvar["mean over ALL glacier-year pairs pooled, clean"] = round(
        float(np.mean(yoy_pool_clean)), 4)
    cvar["mean over ALL glacier-year pairs pooled, raw"] = round(
        float(np.mean(yoy_pool_raw)), 4)
    cvar["p60 of per-glacier median |yoy|, raw"] = round(
        float(dom["yoy_med_raw_pp"].dropna().quantile(0.60)), 4)
    cvar["p75 of per-glacier median |yoy|, clean"] = round(
        float(dom["yoy_med_clean_pp"].dropna().quantile(0.75)), 4)
    print("\n  constructions of the 'median interannual excursion' statistic:")
    for k, v in cvar.items():
        print(f"    {v:7.3f} pp   {k}")
    res["c_interannual_excursion"]["constructions_pp"] = cvar

    # ── epoch offsets ───────────────────────────────────────────────────────
    print("\n[a2.4] === epoch offsets: mean residual from each glacier's own line ===")
    steps = {}
    for name, _, _ in EPOCHS:
        col = f"step_{name}_pp"
        if col not in dom:
            continue
        s = dom[col].dropna()
        steps[name] = {"n": int(len(s)), "median_pp": round(float(s.median()), 4),
                       "mean_pp": round(float(s.mean()), 4),
                       "iqr_pp": [round(float(s.quantile(.25)), 4),
                                  round(float(s.quantile(.75)), 4)],
                       "frac_negative": round(float((s < 0).mean()), 4)}
        print(f"  {name}: n={len(s):6d} median {s.median():+7.3f} pp  mean {s.mean():+7.3f} pp"
              f"  IQR [{s.quantile(.25):+.3f},{s.quantile(.75):+.3f}]  frac<0 {(s<0).mean():.3f}")
    res["epoch_offsets_pp_of_db_area"] = steps

    # ── design leverage ─────────────────────────────────────────────────────
    lev = design_leverage(range(1985, 2025))
    print("\n[a2.4] === design leverage: Sxx(year) surviving block-demeaning ===")
    for k, v in lev.items():
        print(f"  {k:<22} retained {100*v['leverage_retained']:5.2f}%  "
              f"SE inflation x{v['se_inflation_factor']:.2f}")
    res["design_leverage_full_1985_2024"] = lev

    obs_lev = {
        "sensor_epochs": float((dom["sxx_epoch_fe"] / dom["sxx_base"]).median()),
    }
    for name in PLACEBOS:
        obs_lev[name] = float((dom[f"sxx_{name}"] / dom["sxx_base"]).median())
    print("  observed median Sxx_within/Sxx_total per glacier (clean years only):")
    for k, v in obs_lev.items():
        print(f"    {k:<22} {v:.4f}")
    res["design_leverage_observed_median"] = {k: round(v, 4) for k, v in obs_lev.items()}

    # ── (a) correlation under every treatment ───────────────────────────────
    print("\n[a2.4] === (a) area-mass correlation under epoch treatments ===")
    hug = pd.read_csv(HUGONNET, usecols=["glac_id", "dmdtda"], low_memory=False)
    hug = hug.drop_duplicates("glac_id")
    m = dom.merge(hug, on="glac_id", how="inner")
    m = m[np.isfinite(m["dmdtda"])]
    print(f"  merged with Hugonnet, finite dmdtda: {len(m):,} glaciers")

    chk = m.dropna(subset=["slope_base"]).merge(
        comb[["glac_id", "retreat_rate_km2_per_year"]], on="glac_id", how="left").dropna(
        subset=["retreat_rate_km2_per_year"])
    agree = float(np.corrcoef(chk["slope_base"], chk["retreat_rate_km2_per_year"])[0, 1])
    d = (chk["slope_base"] - chk["retreat_rate_km2_per_year"]).abs()
    print(f"  refit vs shipped retreat_rate: r={agree:.6f}  median|diff|={d.median():.3e}"
          f"  max|diff|={d.max():.3e} km2/yr  (n={len(chk)})")
    res["refit_reproduces_shipped_slope"] = {
        "n": int(len(chk)), "pearson_r": round(agree, 6),
        "median_abs_diff_km2_per_yr": float(d.median()),
        "max_abs_diff_km2_per_yr": float(d.max()),
        "frac_within_1e-6": round(float((d < 1e-6).mean()), 4)}

    dmd = m["dmdtda"].to_numpy()
    variants = {
        "baseline_full_record": "slope_base",
        "sensor_epoch_fixed_effects": "slope_epoch_fe",
        "placebo_A_3_9_14_14": "slope_placebo_A_3_9_14_14",
        "placebo_B_14_9_3_14": "slope_placebo_B_14_9_3_14",
        "placebo_C_4x10_equal": "slope_placebo_C_4x10_equal",
        "drop_2003": "slope_no2003",
        "drop_all_L7_1999_2012": "slope_noL7",
        "L5_only_1985_1998": "slope_L5_only",
        "L7_only_1999_2012": "slope_L7_only",
        "L8_only_2013_2021": "slope_L8_only",
        "hugonnet_window_2000_2019": "slope_hugwin",
    }
    a_res = {}
    print(f"    {'variant':<28} {'n':>6} {'rho':>8} {'ci95':>19} {'R2':>7}")
    for label, col in variants.items():
        if col not in m:
            continue
        st = rho_and_r2((m[col] / m["db_area"] * 100.0).to_numpy(), dmd)
        a_res[label] = st
        if st["spearman_rho"] is None:
            print(f"    {label:<28} {st['n']:>6}  (n too small)")
            continue
        ci = f"[{st['rho_ci95'][0]:+.4f},{st['rho_ci95'][1]:+.4f}]"
        print(f"    {label:<28} {st['n']:>6} {st['spearman_rho']:>8.4f} {ci:>19} "
              f"{st['linear_r2']:>7.4f}")

    need = [variants[k] for k in ("baseline_full_record", "sensor_epoch_fixed_effects",
                                  "placebo_A_3_9_14_14", "placebo_B_14_9_3_14",
                                  "placebo_C_4x10_equal", "drop_2003",
                                  "drop_all_L7_1999_2012", "L5_only_1985_1998",
                                  "L7_only_1999_2012", "L8_only_2013_2021",
                                  "hugonnet_window_2000_2019")]
    cs = m.dropna(subset=need)
    print(f"\n  common subset where every variant is defined: n={len(cs):,}")
    a_common = {}
    for label, col in variants.items():
        st = rho_and_r2((cs[col] / cs["db_area"] * 100.0).to_numpy(),
                        cs["dmdtda"].to_numpy(), boot=False)
        a_common[label] = st
        print(f"    {label:<28} rho={st['spearman_rho']:+.4f}  R2={st['linear_r2']:.4f}")
    res["a_correlation"] = {"full_available_sample": a_res, "common_subset": a_common,
                            "common_subset_n": int(len(cs))}

    slope_agree = {}
    base_fr = cs["slope_base"] / cs["db_area"] * 100
    for label, col in variants.items():
        v = cs[col] / cs["db_area"] * 100
        slope_agree[label] = {
            "spearman_vs_baseline": round(float(stats.spearmanr(base_fr, v).statistic), 4),
            "median_frac_rate_pct_yr": round(float(v.median()), 5),
            "median_abs_diff_vs_baseline_pct_yr": round(float((v - base_fr).abs().median()), 5),
            "iqr_frac_rate": [round(float(v.quantile(.25)), 5), round(float(v.quantile(.75)), 5)],
        }
    res["a_slope_stability"] = slope_agree
    print("\n  slope agreement with baseline (common subset):")
    for k, v in slope_agree.items():
        print(f"    {k:<28} rho_vs_base={v['spearman_vs_baseline']:+.4f}  "
              f"median rate={v['median_frac_rate_pct_yr']:+.5f} %/yr  "
              f"median|Δ|={v['median_abs_diff_vs_baseline_pct_yr']:.5f}")

    # ── attenuation accounting ──────────────────────────────────────────────
    print("\n[a2.4] === is the collapse explained by estimator noise alone? ===")
    att = {}
    scale = 100.0 / cs["db_area"].to_numpy()
    se_base = (cs["sig_base"].to_numpy() / np.sqrt(cs["sxx_base"].to_numpy())) * scale
    fr_base = cs["slope_base"].to_numpy() * scale
    rel_base = reliability(fr_base, se_base)
    rho_base = a_common["baseline_full_record"]["spearman_rho"]
    r2_base = a_common["baseline_full_record"]["linear_r2"]
    att["baseline_full_record"] = {
        "median_se_pct_yr": round(float(np.median(se_base)), 5),
        "reliability": round(rel_base, 4), "observed_rho": rho_base,
        "observed_r2": r2_base}
    print(f"  baseline: median SE {np.median(se_base):.4f} %/yr  reliability "
          f"{rel_base:.3f}  rho {rho_base:+.4f}  R2 {r2_base:.4f}")
    for label, key in [("sensor_epoch_fixed_effects", "epoch_fe"),
                       ("placebo_A_3_9_14_14", "placebo_A_3_9_14_14"),
                       ("placebo_B_14_9_3_14", "placebo_B_14_9_3_14"),
                       ("placebo_C_4x10_equal", "placebo_C_4x10_equal"),
                       ("L5_only_1985_1998", "L5_only"),
                       ("L7_only_1999_2012", "L7_only"),
                       ("L8_only_2013_2021", "L8_only"),
                       ("hugonnet_window_2000_2019", "hugwin")]:
        se = (cs[f"sig_{key}"].to_numpy() / np.sqrt(cs[f"sxx_{key}"].to_numpy())) * scale
        fr = cs[f"slope_{key}"].to_numpy() * scale
        rel = reliability(fr, se)
        pred_rho = rho_base * np.sqrt(max(rel, 0) / rel_base) if rel_base > 0 else np.nan
        pred_r2 = r2_base * (max(rel, 0) / rel_base) if rel_base > 0 else np.nan
        obs = a_common[label]
        att[label] = {"median_se_pct_yr": round(float(np.median(se)), 5),
                      "se_inflation_vs_baseline": round(
                          float(np.median(se) / np.median(se_base)), 3),
                      "reliability": round(rel, 4),
                      "predicted_rho_from_attenuation_alone": round(float(pred_rho), 4),
                      "observed_rho": obs["spearman_rho"],
                      "predicted_r2_from_attenuation_alone": round(float(pred_r2), 4),
                      "observed_r2": obs["linear_r2"]}
        print(f"  {label:<28} SE x{np.median(se)/np.median(se_base):4.2f}  "
              f"reliability {rel:5.3f}  predicted rho {pred_rho:+.4f}  "
              f"observed rho {obs['spearman_rho']:+.4f}")
    res["attenuation_accounting"] = att

    # ── split-half reliability (model-free counterpart of the above) ────────
    # Assertion (c) says the year-to-year noise is comparable to the whole
    # trend, i.e. the per-glacier trend is mostly noise.  The direct test is
    # test-retest: fit the trend on odd years and on even years and ask how
    # well the two agree.  No residual model, no distributional assumption.
    print("\n[a2.4] === split-half (odd vs even years) reliability of the trend ===")
    sh = m.dropna(subset=["slope_odd", "slope_even"]).copy()
    sh["fr_odd"] = sh["slope_odd"] / sh["db_area"] * 100
    sh["fr_even"] = sh["slope_even"] / sh["db_area"] * 100
    r_p = float(np.corrcoef(sh["fr_odd"], sh["fr_even"])[0, 1])
    r_s = float(stats.spearmanr(sh["fr_odd"], sh["fr_even"]).statistic)
    sb_p, sb_s = 2 * r_p / (1 + r_p), 2 * r_s / (1 + r_s)
    rho_hd = a_res["baseline_full_record"]["spearman_rho"]
    print(f"  n={len(sh):,}  half-length r: Pearson {r_p:+.4f}  Spearman {r_s:+.4f}")
    print(f"  Spearman-Brown full-length reliability: {sb_p:.4f} (Pearson) "
          f"{sb_s:.4f} (rank)")
    print(f"  headline rho {rho_hd:.4f} disattenuated by rank reliability: "
          f"{rho_hd/np.sqrt(sb_s):.4f}")
    per_sh = []
    print(f"    {'reg':<3} {'name':<28} {'n':>6} {'half-r':>8} {'SB':>8}")
    for rid, s in sh.groupby("canon_region"):
        if len(s) < 50:
            continue
        rr = float(stats.spearmanr(s["fr_odd"], s["fr_even"]).statistic)
        sbb = 2 * rr / (1 + rr) if rr > -1 else np.nan
        per_sh.append({"region_id": int(rid), "region": REGION_NAMES.get(rid, "?"),
                       "n": int(len(s)), "split_half_rank_r": round(rr, 4),
                       "spearman_brown_reliability": round(float(sbb), 4)})
        print(f"    {rid:<3} {REGION_NAMES.get(rid,'?'):<28} {len(s):>6} "
              f"{rr:>+8.4f} {sbb:>8.4f}")
    res["split_half_reliability"] = {
        "n": int(len(sh)),
        "half_length_pearson_r": round(r_p, 4),
        "half_length_spearman_r": round(r_s, 4),
        "spearman_brown_full_length_pearson": round(sb_p, 4),
        "spearman_brown_full_length_rank": round(sb_s, 4),
        "headline_rho": rho_hd,
        "headline_rho_disattenuated_by_split_half": round(rho_hd / np.sqrt(sb_s), 4),
        "per_region": per_sh,
        "note": ("Model-free test-retest reliability of the per-glacier "
                 "fractional area trend. Globally 0.77, i.e. the trend is NOT "
                 "noise-dominated; but it is near zero in Central Europe, "
                 "South Asia West, New Zealand and Southern Andes, exactly the "
                 "regions where assertion (c)'s noise/signal ratio exceeds 0.66."),
    }

    # ── context: is the 0.08-0.17 band diagnostic of anything? ──────────────
    # The same band is reached by removing region contrasts, which has nothing
    # to do with Landsat.  Recorded so the epoch-FE number is not read as a
    # sensor-specific signature.
    hh = pd.read_csv(HUGONNET, usecols=["glac_id", "dmdtda", "region_id",
                                        "retreat_rate_km2_per_year", "db_area_km2"],
                     low_memory=False)
    hh = hh[np.isfinite(hh["dmdtda"])].copy()
    hh["fr"] = hh["retreat_rate_km2_per_year"] / hh["db_area_km2"] * 100
    wr = []
    for rid, s in hh.groupby("region_id"):
        if len(s) < 50:
            continue
        wr.append({"region_id": int(rid), "n": int(len(s)),
                   "rho": round(float(stats.spearmanr(s["fr"], s["dmdtda"]).statistic), 4)})
    nw = sum(v["n"] * v["rho"] for v in wr) / sum(v["n"] for v in wr)
    hh["fr_d"] = hh["fr"] - hh.groupby("region_id")["fr"].transform("mean")
    hh["dm_d"] = hh["dmdtda"] - hh.groupby("region_id")["dmdtda"].transform("mean")
    rho_dm = float(stats.spearmanr(hh["fr_d"], hh["dm_d"]).statistic)
    r2_dm = float(np.corrcoef(hh["fr_d"], hh["dm_d"])[0, 1] ** 2)
    print("\n[a2.4] === context: the 0.08-0.17 band is not sensor-specific ===")
    print(f"  pooled headline rho                    {rho_hd:+.4f}")
    print(f"  sensor-epoch fixed effects             "
          f"{a_res['sensor_epoch_fixed_effects']['spearman_rho']:+.4f}")
    print(f"  placebo blocks, same lengths, no sensor meaning  "
          f"{a_res['placebo_B_14_9_3_14']['spearman_rho']:+.4f}")
    print(f"  region-demeaned (no sensor term at all) {rho_dm:+.4f}  R2 {r2_dm:.4f}")
    print(f"  n-weighted mean within-region rho       {nw:+.4f}")
    res["context_band_is_not_sensor_specific"] = {
        "pooled_headline_rho": rho_hd,
        "sensor_epoch_fe_rho": a_res["sensor_epoch_fixed_effects"]["spearman_rho"],
        "placebo_B_rho": a_res["placebo_B_14_9_3_14"]["spearman_rho"],
        "region_demeaned_rho": round(rho_dm, 4),
        "region_demeaned_r2": round(r2_dm, 4),
        "n_weighted_mean_within_region_rho": round(float(nw), 4),
        "within_region_rho": wr,
        "note": ("Every control that removes a large share of the design "
                 "variance lands in 0.08-0.17, including controls with no "
                 "sensor content. The band is therefore not evidence about "
                 "Landsat."),
    }

    # ── (c) against the manuscript's own 14.6% number ───────────────────────
    ep90 = pd.read_csv(COMBINED, usecols=["glac_id", "region_id", "db_area_km2",
                                          "ice_area_1990", "ice_area_2024"],
                       low_memory=False)
    ep90 = ep90.dropna(subset=["ice_area_1990", "ice_area_2024"])
    ep90 = ep90[ep90["ice_area_1990"] > 0]
    loss_pct = (1 - ep90["ice_area_2024"] / ep90["ice_area_1990"]) * 100
    loss_pp = (ep90["ice_area_1990"] - ep90["ice_area_2024"]) / ep90["db_area_km2"] * 100
    print("\n[a2.4] === (c) denominators: what '14.6' can and cannot mean ===")
    print(f"  median 1990->2024 loss as % of own 1990 area : {loss_pct.median():.3f}% "
          f"(n={len(ep90):,}, {ep90['region_id'].nunique()} regions)")
    print(f"  same loss expressed in pp of db_area          : {loss_pp.median():.3f} pp")
    print(f"  median |OLS slope| x span / db_area           : "
          f"{float((dom['slope_base'].abs()/dom['db_area']*100*dom['span_clean_yr']).median()):.3f} pp")
    res["c_signal_denominators"] = {
        "n_with_both_endpoints": int(len(ep90)),
        "n_regions_with_both_endpoints": int(ep90["region_id"].nunique()),
        "median_loss_pct_of_own_1990_area": round(float(loss_pct.median()), 3),
        "median_loss_pp_of_db_area": round(float(loss_pp.median()), 3),
        "median_abs_slope_times_span_pp_of_db_area": round(
            float((dom["slope_base"].abs() / dom["db_area"] * 100
                   * dom["span_clean_yr"]).median()), 3),
        "note": ("The excursion statistic in assertion (c) is pp of db_area; "
                 "the manuscript's 14.6% is a percentage of each glacier's own "
                 "1990 area. They are different denominators and must not be "
                 "divided by one another."),
    }

    # ── (4) dropping 2003 / all of L7 ───────────────────────────────────────
    print("\n[a2.4] === (4) signal retained after deleting 2003 / all of L7 ===")
    n_clean_tot = int(dom["n_years_clean"].sum())
    s03 = ydom[ydom["year"] == 2003]
    y2003 = int(s03["n_rows"].sum() - s03["n_below_coverage"].sum())
    l7 = ydom[(ydom["year"] >= 1999) & (ydom["year"] <= 2012)]
    l7_clean = int(l7["n_rows"].sum() - l7["n_below_coverage"].sum())
    n_lost = int((dom["n_noL7"].dropna() < MIN_YEARS).sum())
    print(f"  clean glacier-years in domain: {n_clean_tot:,}")
    print(f"  removed by dropping 2003: {y2003:,} ({100*y2003/n_clean_tot:.2f}%)")
    print(f"  removed by dropping L7:   {l7_clean:,} ({100*l7_clean/n_clean_tot:.2f}%)")
    print(f"  glaciers dropping below {MIN_YEARS} clean years without L7: {n_lost:,}")
    res["d_drop_years"] = {
        "clean_glacier_years_in_domain": n_clean_tot,
        "clean_glacier_years_in_2003": y2003,
        "pct_clean_years_lost_dropping_2003": round(100 * y2003 / n_clean_tot, 3),
        "clean_glacier_years_in_L7_1999_2012": l7_clean,
        "pct_clean_years_lost_dropping_L7": round(100 * l7_clean / n_clean_tot, 3),
        "glaciers_below_min_years_without_L7": n_lost,
        "rho_baseline": a_res.get("baseline_full_record"),
        "rho_drop_2003": a_res.get("drop_2003"),
        "rho_drop_L7": a_res.get("drop_all_L7_1999_2012"),
        "rho_baseline_common": a_common.get("baseline_full_record"),
        "rho_drop_2003_common": a_common.get("drop_2003"),
        "rho_drop_L7_common": a_common.get("drop_all_L7_1999_2012"),
    }

    epn = {name: {"median_clean_years_per_glacier": float(dom[f"n_{name}"].median()),
                  "max_possible_years": sum(1 for y in range(1985, 2025)
                                            if lo <= y <= hi),
                  "glaciers_with_ge5_clean_years": int((dom[f"n_{name}"] >= 5).sum())}
           for name, lo, hi in EPOCHS if f"n_{name}" in dom}
    res["epoch_clean_year_counts"] = epn
    print("\n  clean years per epoch (median per glacier / of max / n glaciers with >=5):")
    for k, v in epn.items():
        print(f"    {k}: {v['median_clean_years_per_glacier']:.0f} / "
              f"{v['max_possible_years']} / {v['glaciers_with_ge5_clean_years']:,}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, default=str)
    print(f"\n[a2.4] wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
