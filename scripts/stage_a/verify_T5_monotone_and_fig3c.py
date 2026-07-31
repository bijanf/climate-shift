#!/usr/bin/env python3
"""Adversarial verification of Stage A / T5 (t5_monotone_and_fig3c).

Independent re-derivation, deliberately by different routes where one exists:

(a) decile table built with pandas.qcut on the RAW rate (not searchsorted on
    percentile ranks); decile-median intervals from the distribution-free
    order-statistic (binomial) rule instead of a bootstrap; decile-1-vs-3 by
    permutation of medians instead of bootstrap; the Fig. 2B conditional median
    obtained by IMPORTING make_fig2_decoupling.conditional_median rather than
    reimplementing it; Kendall concordance from exact C/D/tie counts instead of
    the (1+tau_b)/2 shortcut.

(a2) the operation main:302-304 actually names, tested under the qualifier the
     same sentence carries ("and its regional coherence"): within-region and
     within-2-degree-cell flagging, plus a threshold sweep.

(b) Fig. 3B/C bins obtained by IMPORTING make_fig3_drivers.binned_medians;
    spatial demeaning at 5/2/1 degree cells applied to BOTH the warming and the
    size relation -- the test T5 applies to the paper but not to its own
    within-region warming number.

(c) subregion join re-done and checked geographically (centroid lat/lon) rather
    than trusting the O1/O2 codes blind.

Read-only.  Never touches paper/*.tex.
Writes glacier_outputs/stage_a/verify_T5_monotone_and_fig3c.json.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
COMBINED = PAPER / "global_results_combined.csv"
RGI_STATS = ROOT / "glacier_data/hugonnet/rgi62_stats.csv"
OUT = ROOT / "glacier_outputs/stage_a/verify_T5_monotone_and_fig3c.json"

RNG = np.random.default_rng(11071904)


def git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def spearman(x, y):
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def median_ci_order_stat(v, alpha=0.05):
    """Distribution-free CI for a median from the binomial order statistics."""
    v = np.sort(np.asarray(v, float))
    n = len(v)
    lo_i = stats.binom.ppf(alpha / 2, n, 0.5)
    hi_i = stats.binom.ppf(1 - alpha / 2, n, 0.5)
    lo_i = int(max(0, lo_i - 1))
    hi_i = int(min(n - 1, hi_i))
    return [float(v[lo_i]), float(v[hi_i])]


def demean_corr(x, y, g, rank=True):
    xx = stats.rankdata(x) if rank else np.asarray(x, float)
    yy = stats.rankdata(y) if rank else np.asarray(y, float)
    d = pd.DataFrame({"x": xx, "y": yy, "g": np.asarray(g)})
    d["x"] -= d.groupby("g")["x"].transform("mean")
    d["y"] -= d.groupby("g")["y"].transform("mean")
    if d["x"].std() == 0 or d["y"].std() == 0:
        return float("nan")
    return float(np.corrcoef(d["x"], d["y"])[0, 1])


def cell_id(lat, lon, size):
    return (np.floor(np.asarray(lat) / size).astype(int) * 100000
            + np.floor(np.asarray(lon) / size).astype(int))


# ---------------------------------------------------------------- data
def load_pairs():
    df = pd.read_csv(MATCHED, low_memory=False)
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac", "dmdtda"])
    df = df[np.isfinite(df["frac"]) & np.isfinite(df["dmdtda"])]
    return df.reset_index(drop=True)


def load_fig3():
    df = pd.read_csv(COMBINED, low_memory=False)
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    full = df.dropna(subset=["frac", "db_area_km2", "warming_rate_c_per_decade"])
    full = full[np.isfinite(full["frac"])]
    ylo, yhi = np.percentile(full["frac"], [1, 99])
    sub = full[(full["frac"] >= ylo) & (full["frac"] <= yhi)]
    return sub.reset_index(drop=True), full.reset_index(drop=True)


# ---------------------------------------------------------------- part a
def part_a(p):
    out = {}
    x = p["frac"].to_numpy()
    y = p["dmdtda"].to_numpy()
    n = len(x)
    out["n_pairs"] = int(n)
    out["n_matched_rows_total"] = int(len(pd.read_csv(MATCHED, usecols=["glac_id"])))
    rho, pv = spearman(x, y)
    out["spearman_rho"] = rho
    out["spearman_p"] = pv
    out["ols_r2"] = float(stats.linregress(x, y).rvalue ** 2)
    out["n_ties_in_frac"] = int(n - pd.Series(x).nunique())
    out["n_ties_in_dmdtda"] = int(n - pd.Series(y).nunique())

    # --- deciles by qcut on the RAW rate --------------------------------
    dec = pd.qcut(pd.Series(x).rank(method="first"), 10, labels=False)
    ypct = stats.rankdata(y) / n * 100.0
    rows = []
    for d in range(10):
        m = (dec == d).to_numpy()
        rows.append({
            "decile": d + 1,
            "n": int(m.sum()),
            "median_area_rate_pct_yr": float(np.median(x[m])),
            "median_mass_percentile": float(np.median(ypct[m])),
            "median_mass_percentile_ci95_orderstat":
                median_ci_order_stat(ypct[m]),
            "mean_mass_percentile": float(np.mean(ypct[m])),
            "median_dmdtda": float(np.median(y[m])),
            "mean_dmdtda": float(np.mean(y[m])),
        })
    out["decile_table"] = rows
    med = np.array([r["median_mass_percentile"] for r in rows])
    dif = np.diff(med)
    out["decile_medians_rounded"] = [round(v, 1) for v in med]
    out["n_decreasing_steps"] = int((dif < 0).sum())
    out["is_monotone_nondecreasing"] = bool(np.all(dif >= 0))
    out["decreasing_steps"] = [
        {"from": int(i + 1), "to": int(i + 2), "drop": float(dif[i])}
        for i in range(9) if dif[i] < 0
    ]
    # the same table on the mean, and on the raw dmdtda median
    mean_seq = np.array([r["mean_mass_percentile"] for r in rows])
    out["mean_sequence_monotone"] = bool(np.all(np.diff(mean_seq) >= 0))
    out["mean_sequence"] = [round(v, 2) for v in mean_seq]
    raw_seq = np.array([r["median_dmdtda"] for r in rows])
    out["median_dmdtda_sequence"] = [round(v, 4) for v in raw_seq]
    out["median_dmdtda_sequence_monotone"] = bool(np.all(np.diff(raw_seq) >= 0))

    # --- decile 1 vs decile 3 by permutation ----------------------------
    m1 = (dec == 0).to_numpy()
    m3 = (dec == 2).to_numpy()
    obs = float(np.median(ypct[m1]) - np.median(ypct[m3]))
    pool = np.concatenate([ypct[m1], ypct[m3]])
    n1 = int(m1.sum())
    nperm = 5000
    cnt = 0
    for _ in range(nperm):
        pr = RNG.permutation(pool)
        if (np.median(pr[:n1]) - np.median(pr[n1:])) >= obs:
            cnt += 1
    out["d1_vs_d3"] = {
        "obs_diff_mass_percentile": obs,
        "perm_p_one_sided_ge": (cnt + 1) / (nperm + 1),
        "mannwhitney_p_on_dmdtda": float(
            stats.mannwhitneyu(y[m1], y[m3], alternative="two-sided").pvalue),
        "median_dmdtda_d1": float(np.median(y[m1])),
        "median_dmdtda_d3": float(np.median(y[m3])),
        "mean_dmdtda_d1": float(np.mean(y[m1])),
        "mean_dmdtda_d3": float(np.mean(y[m3])),
    }

    # --- Fig 2B conditional median via the project's OWN function -------
    fig2 = load_module(ROOT / "scripts/make_fig2_decoupling.py", "mk2")
    rx = stats.rankdata(x) / n * 100.0
    ry = stats.rankdata(y) / n * 100.0
    cx, cy = fig2.conditional_median(rx, ry)
    dcy = np.diff(cy)
    out["fig2b_drawn_curve"] = {
        "n_points": int(len(cy)),
        "values": [round(float(v), 3) for v in cy],
        "n_decreasing_steps": int((dcy < 0).sum()),
        "n_steps": int(len(dcy)),
        "first": float(cy[0]),
        "min": float(cy.min()),
        "argmin_1indexed": int(cy.argmin() + 1),
        "imported_from": "scripts/make_fig2_decoupling.py::conditional_median",
    }

    # --- tail / body ------------------------------------------------------
    thr = float(np.percentile(x, 30))
    t = x <= thr
    rt, pt = spearman(x[t], y[t])
    rb, pb = spearman(x[~t], y[~t])
    out["split30"] = {
        "threshold": thr, "n_tail": int(t.sum()), "n_body": int((~t).sum()),
        "rho_tail": rt, "p_tail": pt, "rho_body": rb, "p_body": pb,
    }
    sweep = []
    for q in (5, 10, 15, 20, 25, 30, 35, 40, 50):
        tt = x <= np.percentile(x, q)
        r_, p_ = spearman(x[tt], y[tt])
        sweep.append({"tail_pct": q, "n": int(tt.sum()), "rho": r_, "p": p_})
    out["tail_sweep"] = sweep

    # --- Kendall done exactly --------------------------------------------
    kt = stats.kendalltau(x, y)
    n0 = n * (n - 1) / 2
    tx = pd.Series(x).value_counts().to_numpy()
    ty = pd.Series(y).value_counts().to_numpy()
    n1_t = float((tx * (tx - 1) / 2).sum())
    n2_t = float((ty * (ty - 1) / 2).sum())
    both = pd.DataFrame({"x": x, "y": y}).value_counts().to_numpy()
    nxy = float((both * (both - 1) / 2).sum())
    cmd = float(kt.statistic) * np.sqrt((n0 - n1_t) * (n0 - n2_t))  # C - D
    cpd = n0 - n1_t - n2_t + nxy                                    # C + D
    C = (cmd + cpd) / 2
    out["kendall"] = {
        "tau_b": float(kt.statistic),
        "n0_pairs": float(n0), "ties_x": n1_t, "ties_y": n2_t, "ties_both": nxy,
        "C_minus_D": cmd, "C_plus_D": cpd,
        "P_concordant_given_untied": float(C / cpd),
        "P_concordant_all_pairs": float(C / n0),
        "one_plus_taub_over_2": float((1 + kt.statistic) / 2),
    }
    for lab, mask in (("tail30", t), ("body70", ~t)):
        kk = stats.kendalltau(x[mask], y[mask])
        nn = int(mask.sum())
        nn0 = nn * (nn - 1) / 2
        txx = pd.Series(x[mask]).value_counts().to_numpy()
        tyy = pd.Series(y[mask]).value_counts().to_numpy()
        a1 = float((txx * (txx - 1) / 2).sum())
        a2 = float((tyy * (tyy - 1) / 2).sum())
        bb = pd.DataFrame({"x": x[mask], "y": y[mask]}).value_counts().to_numpy()
        a3 = float((bb * (bb - 1) / 2).sum())
        cm = float(kk.statistic) * np.sqrt((nn0 - a1) * (nn0 - a2))
        cp = nn0 - a1 - a2 + a3
        out["kendall"][lab] = {
            "tau_b": float(kk.statistic),
            "P_concordant_given_untied": float(((cm + cp) / 2) / cp),
            "one_plus_taub_over_2": float((1 + kk.statistic) / 2),
        }

    # --- the recommended operation, POOLED and WITHIN REGION -------------
    p = p.copy()
    p["ypct"] = ypct
    p["dec"] = dec.to_numpy()
    worst = ypct <= 10.0
    op_pooled = []
    for d in range(10):
        m = (dec == d).to_numpy()
        op_pooled.append({
            "decile": d + 1, "n": int(m.sum()),
            "precision_worst_mass_decile": float(worst[m].mean()),
            "lift": float(worst[m].mean() / 0.10),
        })
    # Clopper-Pearson interval on the flagged decile's precision -> lift CI.
    # T5 reports lift 0.95 as a point estimate with no interval.
    k1 = int((ypct[(dec == 0).to_numpy()] <= 10.0).sum())
    n1_ = int((dec == 0).sum())
    cp = stats.binomtest(k1, n1_, 0.10).proportion_ci(0.95, method="exact")
    k3 = int((ypct[(dec == 2).to_numpy()] <= 10.0).sum())
    n3_ = int((dec == 2).sum())
    out["operation_flagged_decile_inference"] = {
        "k_hits": k1, "n_flagged": n1_,
        "precision": k1 / n1_,
        "precision_ci95_clopper_pearson": [float(cp.low), float(cp.high)],
        "lift_ci95": [float(cp.low / 0.10), float(cp.high / 0.10)],
        "binomial_p_vs_null_0.10_two_sided": float(
            stats.binomtest(k1, n1_, 0.10).pvalue),
        "lift_ci_includes_1": bool(cp.low <= 0.10 <= cp.high),
        "d1_vs_d3_fisher_p": float(stats.fisher_exact(
            [[k1, n1_ - k1], [k3, n3_ - k3]]).pvalue),
        "d3_precision": k3 / n3_,
    }
    out["operation_pooled"] = op_pooled
    out["operation_pooled_flagged_decile_lift"] = op_pooled[0]["lift"]
    out["operation_pooled_best_decile"] = int(
        1 + int(np.argmax([e["lift"] for e in op_pooled])))

    # within region: rank inside region, flag fastest 10% of the region,
    # target = worst 10% of dmdtda inside the SAME region
    p["r_area_in"] = p.groupby("glacier_region")["frac"].rank(pct=True)
    p["r_mass_in"] = p.groupby("glacier_region")["dmdtda"].rank(pct=True)
    within = []
    for q in (0.05, 0.10, 0.20, 0.30):
        flag = p["r_area_in"] <= q
        tgt = p["r_mass_in"] <= q
        kk = int(tgt[flag].sum())
        nn = int(flag.sum())
        ci = stats.binomtest(kk, nn, q).proportion_ci(0.95, method="exact")
        within.append({
            "flag_fraction": q,
            "n_flagged": nn,
            "precision": float(tgt[flag].mean()),
            "lift": float(tgt[flag].mean() / q),
            "lift_ci95": [float(ci.low / q), float(ci.high / q)],
        })
    out["operation_within_region"] = within
    # per-region decile lift for the flagged (fastest) decile
    per_reg_lift = []
    for r, s in p.groupby("glacier_region"):
        if len(s) < 200:
            continue
        f = s["frac"].rank(pct=True) <= 0.10
        g = s["dmdtda"].rank(pct=True) <= 0.10
        per_reg_lift.append({"region": r, "n": int(len(s)),
                             "lift": float(g[f].mean() / 0.10)})
    out["operation_per_region_decile_lift"] = per_reg_lift
    out["n_regions_lift_gt_1"] = sum(1 for e in per_reg_lift if e["lift"] > 1)

    # within 2-degree cell
    p["cell2"] = cell_id(p["lat"], p["lon"], 2.0)
    cnt2 = p.groupby("cell2")["frac"].transform("size")
    pc = p[cnt2 >= 30].copy()
    pc["ra"] = pc.groupby("cell2")["frac"].rank(pct=True)
    pc["rm"] = pc.groupby("cell2")["dmdtda"].rank(pct=True)
    fl = pc["ra"] <= 0.10
    tg = pc["rm"] <= 0.10
    out["operation_within_2deg_cell"] = {
        "n_used": int(len(pc)), "n_cells": int(pc["cell2"].nunique()),
        "n_flagged": int(fl.sum()),
        "precision": float(tg[fl].mean()),
        "lift": float(tg[fl].mean() / 0.10),
    }

    # pooled operation over other flag sizes (is decile 1 special?)
    tsweep = []
    for q in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30):
        fl = x <= np.percentile(x, q * 100)
        tg = ypct <= q * 100
        tsweep.append({"flag_fraction": q, "n_flagged": int(fl.sum()),
                       "precision": float(tg[fl].mean()),
                       "lift": float(tg[fl].mean() / q)})
    out["operation_pooled_threshold_sweep"] = tsweep

    # --- structure of the tail -------------------------------------------
    reg = p["glacier_region"].to_numpy()
    out["tail_structure"] = {
        "rho_pooled": rt,
        "rho_region_demeaned": demean_corr(x[t], y[t], reg[t], rank=True),
        "rho_2deg_demeaned": None,
    }
    tp = p[t]
    c2 = cell_id(tp["lat"], tp["lon"], 2.0)
    out["tail_structure"]["rho_2deg_demeaned"] = demean_corr(
        tp["frac"].to_numpy(), tp["dmdtda"].to_numpy(), c2, rank=True)
    out["tail_structure"]["region_shares"] = (
        pd.Series(reg[t]).value_counts(normalize=True).head(5).round(4).to_dict())

    # --- diagnostics of the flagged decile --------------------------------
    d1 = (dec == 0).to_numpy()
    diag = {}
    for col in ("n_years_clean", "retreat_r2", "db_area_km2", "err_dmdtda",
                "perc_area_meas", "valid_obs", "n_years_raw"):
        if col in p.columns:
            diag[f"d1_median_{col}"] = float(p.loc[d1, col].median())
            diag[f"all_median_{col}"] = float(p[col].median())
    diag["d1_frac_tidewater"] = float(
        p.loc[d1, "is_tidewater"].astype("boolean").fillna(False).mean())
    diag["all_frac_tidewater"] = float(
        p["is_tidewater"].astype("boolean").fillna(False).mean())
    diag["d1_regions"] = (
        p.loc[d1, "glacier_region"].value_counts(normalize=True).head(5)
        .round(4).to_dict())
    # implied total fractional loss over the record for decile 1
    diag["d1_median_implied_40yr_loss_pct"] = float(
        np.median(x[d1]) * 40.0)
    diag["d1_frac_implied_loss_over_100pct"] = float(
        (x[d1] * 40.0 <= -100.0).mean())
    diag["all_frac_implied_loss_over_100pct"] = float((x * 40.0 <= -100.0).mean())
    out["flagged_decile_diagnostics"] = diag

    return out


# ---------------------------------------------------------------- part b
def part_b(sub, full):
    fig3 = load_module(ROOT / "scripts/make_fig3_drivers.py", "mk3")
    out = {"n_sub": int(len(sub)), "n_full": int(len(full)),
           "binned_medians_imported_from": "scripts/make_fig3_drivers.py"}
    w = sub["warming_rate_c_per_decade"].to_numpy()
    a = sub["db_area_km2"].to_numpy()
    f = sub["frac"].to_numpy()
    reg = sub["glacier_region"].to_numpy()

    bC = fig3.binned_medians(w, f, 10)      # (center, q1, med, q3, n)
    bB = fig3.binned_medians(np.log10(a), f, 10)
    medC = bC[:, 2]
    medB = bB[:, 2]
    out["fig3C_medians"] = [round(float(v), 4) for v in medC]
    out["fig3B_medians"] = [round(float(v), 4) for v in medB]
    out["fig3C_is_monotone"] = bool(np.all(np.diff(medC) <= 0)
                                    or np.all(np.diff(medC) >= 0))
    out["fig3C_bins_1to9_is_monotone"] = bool(
        np.all(np.diff(medC[:9]) <= 0) or np.all(np.diff(medC[:9]) >= 0))
    out["fig3B_is_monotone_decreasing"] = bool(np.all(np.diff(medB) <= 0))
    out["fig3C_n_direction_changes_bins1to9"] = int(
        (np.diff(np.sign(np.diff(medC[:9]))) != 0).sum())
    out["fig3B_swing"] = float(medB.max() - medB.min())
    out["fig3C_swing_all"] = float(medC.max() - medC.min())
    out["fig3C_bin1_to_bin9"] = float(medC[8] - medC[0])

    # bin composition, recomputed independently of their mask bookkeeping
    edges = np.unique(np.percentile(w, np.linspace(2, 98, 11)))
    comp = []
    for i in range(len(edges) - 1):
        m = (w >= edges[i]) & (w < edges[i + 1])
        if m.sum() < 50:
            continue
        vc = pd.Series(reg[m]).value_counts(normalize=True)
        comp.append({"bin": i + 1, "n": int(m.sum()),
                     "median_frac": float(np.median(f[m])),
                     "top_region": vc.index[0],
                     "top_share": float(vc.iloc[0])})
    out["fig3C_bin_composition"] = comp
    top = (w >= edges[-2]) & (w < edges[-1])
    ca = reg == "Central Asia"
    out["top_bin"] = {
        "n": int(top.sum()),
        "central_asia_share": float(ca[top].mean()),
        "median_all": float(np.median(f[top])),
        "median_excl_CA": float(np.median(f[top & ~ca])),
        "n_excl_CA": int((top & ~ca).sum()),
    }

    # eta^2
    def eta2(v, g):
        d = pd.DataFrame({"v": v, "g": g})
        gm = d.groupby("g")["v"].transform("mean")
        return float(((gm - d["v"].mean()) ** 2).sum()
                     / ((d["v"] - d["v"].mean()) ** 2).sum())
    out["eta2_between_region"] = {
        "warming": eta2(w, reg), "log_area": eta2(np.log10(a), reg),
        "frac_rate": eta2(f, reg)}

    # pooled vs demeaned at region and at spatial cells -------------------
    lat = sub["lat"].to_numpy()
    lon = sub["lon"].to_numpy()
    la = np.log10(a)
    rows = []
    grps = {"region": reg}
    for s in (5.0, 2.0, 1.0):
        grps[f"{s:g}deg_cell"] = cell_id(lat, lon, s)
    rows.append({"grouping": "pooled (none)",
                 "n_groups": 1,
                 "rho_warming": spearman(w, f)[0],
                 "rho_log_area": spearman(la, f)[0]})
    for k, g in grps.items():
        rows.append({"grouping": k,
                     "n_groups": int(pd.Series(g).nunique()),
                     "rho_warming": demean_corr(w, f, g, rank=True),
                     "rho_log_area": demean_corr(la, f, g, rank=True)})
    # region + cell nested: demean within 1-degree cells with >=30 members
    for s in (2.0, 1.0):
        g = cell_id(lat, lon, s)
        keep = pd.Series(g).groupby(g).transform("size").to_numpy() >= 30
        rows.append({"grouping": f"{s:g}deg_cell n>=30 only",
                     "n_groups": int(pd.Series(g[keep]).nunique()),
                     "n_used": int(keep.sum()),
                     "rho_warming": demean_corr(w[keep], f[keep], g[keep], True),
                     "rho_log_area": demean_corr(la[keep], f[keep], g[keep], True)})
    out["demeaning_ladder"] = rows

    # distinct warming values -> is warming a spatial label?
    out["warming_resolution"] = {
        "n_distinct_global": int(pd.Series(w).nunique()),
        "n_glaciers": int(len(w)),
        "median_glaciers_per_distinct_value": float(
            pd.Series(w).value_counts().median()),
        "eta2_warming_explained_by_1deg_cell": eta2(w, cell_id(lat, lon, 1.0)),
        "eta2_warming_explained_by_0.5deg_cell": eta2(w, cell_id(lat, lon, 0.5)),
    }

    # per-region
    per = []
    for r in sorted(set(reg)):
        m = reg == r
        if m.sum() < 30:
            continue
        rw, pw = spearman(w[m], f[m])
        ra, pa = spearman(la[m], f[m])
        per.append({"region": r, "n": int(m.sum()), "rho_warming": rw,
                    "p_warming": pw, "rho_log_area": ra, "p_log_area": pa,
                    "n_distinct_warming": int(pd.Series(w[m]).nunique()),
                    "warming_beats_size": bool(abs(rw) > abs(ra))})
    out["per_region"] = per
    out["per_region_summary"] = {
        "n_regions": len(per),
        "n_warming_negative": sum(1 for e in per if e["rho_warming"] < 0),
        "n_warming_neg_sig": sum(1 for e in per
                                 if e["rho_warming"] < 0 and e["p_warming"] < 0.05),
        "n_warming_pos_sig": sum(1 for e in per
                                 if e["rho_warming"] > 0 and e["p_warming"] < 0.05),
        "n_warming_beats_size": sum(1 for e in per if e["warming_beats_size"]),
    }

    # per-region, warming beats size AFTER 1-degree-cell demeaning
    beats_cell = 0
    per_cell = []
    for r in sorted(set(reg)):
        m = reg == r
        if m.sum() < 200:
            continue
        g = cell_id(lat[m], lon[m], 1.0)
        rw = demean_corr(w[m], f[m], g, True)
        ra = demean_corr(la[m], f[m], g, True)
        per_cell.append({"region": r, "n": int(m.sum()),
                         "rho_warming_1deg_demeaned": rw,
                         "rho_log_area_1deg_demeaned": ra})
        if abs(rw) > abs(ra):
            beats_cell += 1
    out["per_region_1deg_demeaned"] = per_cell
    out["n_regions_warming_beats_size_after_1deg"] = beats_cell
    out["n_regions_tested_1deg"] = len(per_cell)

    # T5 claims the region-demeaned panel shows "a weak gradient of the
    # physically expected sign".  Redo it, and redo it again at 2-degree cells.
    demeaned_panels = {}
    for lab, g in (("region", reg), ("2deg_cell", cell_id(lat, lon, 2.0))):
        gs = pd.Series(g)
        wd = w - pd.Series(w).groupby(gs).transform("mean").to_numpy()
        fd = f - pd.Series(f).groupby(gs).transform("mean").to_numpy()
        ld = la - pd.Series(la).groupby(gs).transform("mean").to_numpy()
        bw = fig3.binned_medians(wd, fd, 10)
        bl = fig3.binned_medians(ld, fd, 10)
        demeaned_panels[lab] = {
            "warming_panel_medians": [round(float(v), 4) for v in bw[:, 2]],
            "warming_panel_spearman_bin_vs_median": float(
                stats.spearmanr(np.arange(len(bw)), bw[:, 2]).statistic),
            "warming_panel_monotone": bool(np.all(np.diff(bw[:, 2]) <= 0)
                                           or np.all(np.diff(bw[:, 2]) >= 0)),
            "size_panel_medians": [round(float(v), 4) for v in bl[:, 2]],
            "size_panel_spearman_bin_vs_median": float(
                stats.spearmanr(np.arange(len(bl)), bl[:, 2]).statistic),
        }
    out["demeaned_panels"] = demeaned_panels

    # R2 of the two within-region relations, to size the "4-7x larger" claim
    out["r2_equivalents"] = {
        "region_demeaned_warming_r2": demean_corr(w, f, reg, True) ** 2,
        "region_demeaned_size_r2": demean_corr(la, f, reg, True) ** 2,
        "pooled_size_r2": spearman(la, f)[0] ** 2,
    }
    return out


# ---------------------------------------------------------------- part c
def part_c(p):
    main = (ROOT / "paper/main_sciadv.tex").read_text()
    si = (ROOT / "paper/SI_sciadv.tex").read_text()
    terms = ["karakoram", "kun ?lun", "pamir", "surg", "anomal", "14-02", "13-05",
             "subregion", "second-order"]
    mentions = {t: {"main": len(re.findall(t, main, flags=re.I)),
                    "SI": len(re.findall(t, si, flags=re.I))} for t in terms}

    rgi = pd.read_csv(RGI_STATS, usecols=["RGIId", "O1Region", "O2Region",
                                          "CenLat", "CenLon", "Surging", "Name"],
                      dtype={"O1Region": str, "O2Region": str}, low_memory=False)
    rgi["subregion"] = rgi["O1Region"].str.zfill(2) + "-" + rgi["O2Region"].str.zfill(2)
    rgi = rgi.rename(columns={"CenLat": "rgi_cenlat", "CenLon": "rgi_cenlon"})
    d = p.merge(rgi[["RGIId", "subregion", "Surging", "rgi_cenlat", "rgi_cenlon"]],
                left_on="rgi_id", right_on="RGIId", how="left")
    out = {"manuscript_mentions": mentions,
           "n_no_subregion": int(d["subregion"].isna().sum()),
           "n_with_subregion": int(d["subregion"].notna().sum())}
    d = d.dropna(subset=["subregion"])
    d["blind"] = (d["retreat_p"] >= 0.05) & (d["dmdtda"].abs() > 0.25)
    out["blind_fraction_all_pairs"] = float(d["blind"].mean())
    out["blind_count_all_pairs"] = int(d["blind"].sum())

    tab = {}
    for sr in ("14-02", "13-05"):
        s = d[d["subregion"] == sr]
        rho, pv = spearman(s["frac"].to_numpy(), s["dmdtda"].to_numpy())
        tab[sr] = {
            "n": int(len(s)),
            "centroid_lat": float(s["rgi_cenlat"].median()),
            "centroid_lon": float(s["rgi_cenlon"].median()),
            "median_frac_pct_yr": float(s["frac"].median()),
            "median_dmdtda": float(s["dmdtda"].median()),
            "frac_positive_dmdtda": float((s["dmdtda"] > 0).mean()),
            "rho": rho, "p": pv,
            "blind_fraction": float(s["blind"].mean()),
            "frac_surging_flagged": float(s["Surging"].isin([1, 2, 3]).mean()),
            "mean_dmdtda": float(s["dmdtda"].mean()),
        }
    out["named_subregions"] = tab

    # pooled -> within O1 -> within O2 (restricted to n>=50 subregions, as T5)
    keep = d.groupby("subregion")["glac_id"].transform("size") >= 50
    dd = d[keep]
    out["decomposition"] = {
        "pooled_all_pairs": spearman(p["frac"].to_numpy(),
                                     p["dmdtda"].to_numpy())[0],
        "n_used": int(len(dd)),
        "pooled_on_n_used": spearman(dd["frac"].to_numpy(),
                                     dd["dmdtda"].to_numpy())[0],
        "within_O1": demean_corr(dd["frac"].to_numpy(), dd["dmdtda"].to_numpy(),
                                 dd["glacier_region"].to_numpy(), True),
        "within_O2": demean_corr(dd["frac"].to_numpy(), dd["dmdtda"].to_numpy(),
                                 dd["subregion"].to_numpy(), True),
        "n_O2_subregions": int(dd["subregion"].nunique()),
    }
    # Central Asia internal spread across subregions
    ca = dd[dd["glacier_region"] == "Central Asia"]
    rows = []
    for sr, s in ca.groupby("subregion"):
        rows.append({"subregion": sr, "n": int(len(s)),
                     "rho": spearman(s["frac"].to_numpy(),
                                     s["dmdtda"].to_numpy())[0],
                     "median_frac": float(s["frac"].median()),
                     "median_dmdtda": float(s["dmdtda"].median())})
    out["central_asia_subregions"] = sorted(rows, key=lambda r: r["subregion"])
    out["central_asia_region_rho"] = spearman(
        p.loc[p["glacier_region"] == "Central Asia", "frac"].to_numpy(),
        p.loc[p["glacier_region"] == "Central Asia", "dmdtda"].to_numpy())[0]
    return out


# ---------------------------------------------------------------- part d
def part_d(p):
    """T5's untested caveat #5: the area rate is fitted 1985-2024 while dmdtda
    covers 2000-2020.  Refit the area trend on 2000-2020 with the repository's
    own coverage rule (refit_with_coverage_filter.refit_region) and re-run the
    tail test on period-matched rates."""
    ids = set(p["glac_id"])
    reg_of = dict(zip(p["glac_id"], p["region_id"].astype(int)))
    regions = sorted(set(reg_of.values()))
    recs = []
    for r in regions:
        f = PAPER / f"global_areas_region_{r:02d}.csv"
        if not f.exists():
            continue
        own = {g for g, rr in reg_of.items() if rr == r}
        ad = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2", "db_area"],
                         low_memory=False)
        ad = ad[ad["glac_id"].isin(own)].dropna(subset=["ice_area_km2", "db_area"])
        if ad.empty:
            continue
        ad = ad.drop_duplicates(subset=["glac_id", "year"])
        thr = ad.groupby("glac_id")["db_area"].first() * 0.30
        ad["_t"] = ad["glac_id"].map(thr)
        ad = ad[ad["ice_area_km2"] >= ad["_t"]]
        for gid, s in ad.groupby("glac_id"):
            s = s.sort_values("year")
            rec = {"glac_id": gid, "n_clean_full": int(len(s))}
            if len(s) >= 10:
                fit = stats.linregress(s["year"].astype(float),
                                       s["ice_area_km2"].astype(float))
                rec["rate_full_refit"] = float(fit.slope)
            w = s[(s["year"] >= 2000) & (s["year"] <= 2020)]
            rec["n_clean_0020"] = int(len(w))
            if len(w) >= 10:
                fw = stats.linregress(w["year"].astype(float),
                                      w["ice_area_km2"].astype(float))
                rec["rate_0020"] = float(fw.slope)
                rec["p_0020"] = float(fw.pvalue)
            recs.append(rec)
    ref = pd.DataFrame(recs)
    n_dup = int(ref["glac_id"].duplicated().sum())
    m = p.merge(ref, on="glac_id", how="left")

    out = {"n_matched": int(len(p)), "n_with_series": int(ref["glac_id"].nunique()),
           "n_duplicate_series_rows": n_dup}
    ok = m["rate_full_refit"].notna()
    out["full_refit_check"] = {
        "n": int(ok.sum()),
        "max_abs_diff_vs_published_rate": float(
            (m.loc[ok, "rate_full_refit"] - m.loc[ok, "retreat_rate_km2_per_year"])
            .abs().max()),
        "corr_with_published": float(np.corrcoef(
            m.loc[ok, "rate_full_refit"], m.loc[ok, "retreat_rate_km2_per_year"])[0, 1]),
    }
    m2 = m[m["rate_0020"].notna() & (m["db_area_km2"] > 0)].copy()
    m2["frac_0020"] = m2["rate_0020"] / m2["db_area_km2"] * 100.0
    x2 = m2["frac_0020"].to_numpy()
    y2 = m2["dmdtda"].to_numpy()
    xf = m2["frac"].to_numpy()
    out["period_matched"] = {
        "n": int(len(m2)),
        "rho_full_record_rate_on_this_subset": spearman(xf, y2)[0],
        "rho_2000_2020_rate": spearman(x2, y2)[0],
        "corr_between_the_two_rates_spearman": spearman(xf, x2)[0],
    }
    for lab, xv in (("full_record", xf), ("2000_2020", x2)):
        t = xv <= np.percentile(xv, 30)
        rt, pt = spearman(xv[t], y2[t])
        rb, _ = spearman(xv[~t], y2[~t])
        dec = pd.qcut(pd.Series(xv).rank(method="first"), 10, labels=False).to_numpy()
        yp = stats.rankdata(y2) / len(y2) * 100.0
        meds = [round(float(np.median(yp[dec == d])), 1) for d in range(10)]
        worst = yp <= 10.0
        lifts = [round(float(worst[dec == d].mean() / 0.10), 3) for d in range(10)]
        out["period_matched"][lab] = {
            "rho_tail30": rt, "p_tail30": pt, "rho_body70": rb,
            "decile_medians": meds,
            "monotone_nondecreasing": bool(np.all(np.diff(meds) >= 0)),
            "n_decreasing_steps": int((np.diff(meds) < 0).sum()),
            "operation_lifts": lifts,
        }

    # physical plausibility of the flagged decile's fitted rate
    x = p["frac"].to_numpy()
    dec_all = pd.qcut(pd.Series(x).rank(method="first"), 10, labels=False).to_numpy()
    d1 = dec_all == 0
    obs = (p["ice_area_2024"] - p["ice_area_1990"]) / p["db_area_km2"] * 100.0
    out["plausibility"] = {
        "d1_median_fitted_frac_pct_yr": float(np.median(x[d1])),
        "d1_median_observed_1990_2024_frac_pct": float(obs[d1].median()),
        "d1_implied_1990_2024_frac_pct_from_fit": float(np.median(x[d1]) * 34),
        "all_median_observed_1990_2024_frac_pct": float(obs.median()),
        "d1_frac_fitted_span_loss_exceeds_100pct": float(
            (x[d1] * p.loc[d1, "n_years_clean"].to_numpy() <= -100).mean()),
        "all_frac_fitted_span_loss_exceeds_100pct": float(
            (x * p["n_years_clean"].to_numpy() <= -100).mean()),
        "d1_frac_ice_area_1990_zero": float((p.loc[d1, "ice_area_1990"] == 0).mean()),
        "all_frac_ice_area_1990_zero": float((p["ice_area_1990"] == 0).mean()),
    }
    return out


# ---------------------------------------------------------------- main
def main():
    p = load_pairs()
    sub, full = load_fig3()
    res = {
        "task": "adversarial verification of T5_monotone_and_fig3c",
        "git_sha": git_sha(),
        "md5_main_tex": md5(ROOT / "paper/main_sciadv.tex"),
        "md5_si_tex": md5(ROOT / "paper/SI_sciadv.tex"),
        "rng_seed": 11071904,
        "a": part_a(p),
        "b": part_b(sub, full),
        "c": part_c(p),
        "d": part_d(p),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=float) + "\n")

    a, b, c = res["a"], res["b"], res["c"]
    print("=" * 78)
    print("VERIFY T5   git", res["git_sha"])
    print("md5 main", res["md5_main_tex"], " SI", res["md5_si_tex"])
    print("=" * 78)
    print(f"(a) n={a['n_pairs']:,} rho={a['spearman_rho']:.4f} R2={a['ols_r2']:.4f}")
    print("  decile medians (qcut route):", a["decile_medians_rounded"])
    print("  monotone?", a["is_monotone_nondecreasing"],
          " decreasing steps:", a["n_decreasing_steps"], a["decreasing_steps"])
    print("  mean sequence:", a["mean_sequence"], "monotone",
          a["mean_sequence_monotone"])
    print("  median dmdtda sequence:", a["median_dmdtda_sequence"], "monotone",
          a["median_dmdtda_sequence_monotone"])
    for r in a["decile_table"]:
        print(f"    d{r['decile']:>2} n={r['n']} med={r['median_mass_percentile']:.2f} "
              f"CI(orderstat)={[round(v,2) for v in r['median_mass_percentile_ci95_orderstat']]}")
    print("  d1-d3:", a["d1_vs_d3"])
    fb = a["fig2b_drawn_curve"]
    print(f"  Fig2B drawn: {fb['n_decreasing_steps']}/{fb['n_steps']} decreasing, "
          f"first {fb['first']:.2f}, min {fb['min']:.2f} at {fb['argmin_1indexed']}")
    print("  split30:", {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in a["split30"].items()})
    print("  kendall:", json.dumps(a["kendall"], indent=2, default=float))
    print("  operation pooled lifts:",
          [round(e["lift"], 3) for e in a["operation_pooled"]])
    print("  operation pooled threshold sweep:", a["operation_pooled_threshold_sweep"])
    print("  operation within region:", a["operation_within_region"])
    print("  per-region decile lift:", a["operation_per_region_decile_lift"])
    print("  within 2deg cell:", a["operation_within_2deg_cell"])
    print("  tail structure:", a["tail_structure"])
    print("  flagged decile diagnostics:",
          json.dumps(a["flagged_decile_diagnostics"], indent=2, default=float))

    print("\n(b) n_sub", b["n_sub"], "n_full", b["n_full"])
    print("  3C medians", b["fig3C_medians"], "monotone", b["fig3C_is_monotone"],
          "bins1-9 monotone", b["fig3C_bins_1to9_is_monotone"],
          "direction changes", b["fig3C_n_direction_changes_bins1to9"])
    print("  3B medians", b["fig3B_medians"], "monotone dec",
          b["fig3B_is_monotone_decreasing"])
    print("  top bin", b["top_bin"])
    print("  eta2", b["eta2_between_region"])
    print("  warming resolution", b["warming_resolution"])
    print("  demeaning ladder:")
    for r in b["demeaning_ladder"]:
        print(f"    {r['grouping']:<24} groups={r['n_groups']:>6}  "
              f"warm {r['rho_warming']:+.4f}  size {r['rho_log_area']:+.4f}")
    print("  per region:")
    for e in b["per_region"]:
        print(f"    {e['region']:<24} n={e['n']:>6} warm {e['rho_warming']:+.4f} "
              f"(P={e['p_warming']:.1e}, {e['n_distinct_warming']} distinct) "
              f"size {e['rho_log_area']:+.4f} beats={e['warming_beats_size']}")
    print("  summary", b["per_region_summary"])
    print("  after 1deg demeaning, warming beats size in "
          f"{b['n_regions_warming_beats_size_after_1deg']}/{b['n_regions_tested_1deg']}")
    for e in b["per_region_1deg_demeaned"]:
        print(f"    {e['region']:<24} warm {e['rho_warming_1deg_demeaned']:+.4f} "
              f"size {e['rho_log_area_1deg_demeaned']:+.4f}")
    print("  r2 equivalents", b["r2_equivalents"])

    print("\n(c) mentions", c["manuscript_mentions"])
    print("  no subregion:", c["n_no_subregion"], " with:", c["n_with_subregion"])
    print("  blind all pairs:", c["blind_count_all_pairs"],
          round(c["blind_fraction_all_pairs"], 4))
    print("  named:", json.dumps(c["named_subregions"], indent=2, default=float))
    print("  decomposition:", c["decomposition"])
    print("  CA subregions:", c["central_asia_subregions"])

    print("\n(d) period matching")
    print("  ", json.dumps(res["d"], indent=2, default=float))
    print("\nwrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
