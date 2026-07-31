#!/usr/bin/env python3
"""Stage A / T5 — the word "monotone", and the operation the Discussion recommends.

(a) main:171 and the Fig. 2B/C caption call the area-to-mass ordering "monotone".
    Recompute the decile medians of mass-balance percentile against area-rate
    percentile with intervals, the conditional median as Fig. 2B actually draws
    it, and the tail/body split correlation.  Then test the operation the
    Discussion recommends at main:302-304 ("flagging outlier glaciers") directly.

(b) Fig. 3C: reproduce make_fig3_drivers.binned_medians exactly, report per-bin
    regional composition, and test whether the warming panel is a between-region
    composition effect the way A1.2b showed the adjacent size panel is.

(c) Karakoram (RGI 14-02) and West Kun Lun (RGI 13-05): the manuscript quotes no
    figure for either (grep), so check the numbers the AI panel asserted.

Writes glacier_outputs/stage_a/t5_monotone_and_fig3c.json.
Reads only.  Never touches paper/*.tex.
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

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
COMBINED = PAPER / "global_results_combined.csv"
RGI_STATS = ROOT / "glacier_data/hugonnet/rgi62_stats.csv"
OUT = ROOT / "glacier_outputs/stage_a/t5_monotone_and_fig3c.json"

RNG = np.random.default_rng(20260731)
N_BOOT = 2000


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def pct(a: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 100], the transform make_fig2_decoupling.py uses."""
    return stats.rankdata(a) / len(a) * 100.0


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def boot_ci(vals: np.ndarray, lo: float = 2.5, hi: float = 97.5) -> list[float]:
    v = vals[np.isfinite(vals)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]


def demeaned_corr(x: np.ndarray, y: np.ndarray, g: np.ndarray, rank: bool) -> float:
    """Correlation of x,y after removing group means.  rank=True -> ranks first."""
    xx = stats.rankdata(x) if rank else np.asarray(x, float)
    yy = stats.rankdata(y) if rank else np.asarray(y, float)
    d = pd.DataFrame({"x": xx, "y": yy, "g": g})
    d["x"] -= d.groupby("g")["x"].transform("mean")
    d["y"] -= d.groupby("g")["y"].transform("mean")
    if d["x"].std() == 0 or d["y"].std() == 0:
        return float("nan")
    return float(np.corrcoef(d["x"], d["y"])[0, 1])


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_pairs() -> pd.DataFrame:
    """Exactly make_fig2_decoupling.load_pairs()."""
    df = pd.read_csv(MATCHED, low_memory=False)
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_area_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_area_pct_yr", "dmdtda"])
    df = df[np.isfinite(df["frac_area_pct_yr"]) & np.isfinite(df["dmdtda"])]
    return df.reset_index(drop=True)


def load_fig3_sub() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exactly make_fig3_drivers.main()'s `sub`, plus the unclipped frame."""
    df = pd.read_csv(COMBINED, low_memory=False)
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    full = df.dropna(
        subset=["frac_rate_pct_yr", "db_area_km2", "warming_rate_c_per_decade"]
    )
    full = full[np.isfinite(full["frac_rate_pct_yr"])]
    ylo, yhi = np.percentile(full["frac_rate_pct_yr"], [1, 99])
    sub = full[
        (full["frac_rate_pct_yr"] >= ylo) & (full["frac_rate_pct_yr"] <= yhi)
    ]
    return sub.reset_index(drop=True), full.reset_index(drop=True)


# --------------------------------------------------------------------------
# (a) monotone
# --------------------------------------------------------------------------
def part_a(pairs: pd.DataFrame) -> dict:
    x = pairs["frac_area_pct_yr"].to_numpy()
    y = pairs["dmdtda"].to_numpy()
    n = len(x)
    rho, p = spearman(x, y)
    fit = stats.linregress(x, y)

    rx, ry = pct(x), pct(y)

    # --- decile table (decile 1 = fastest area loss = most negative %/yr) ----
    edges = np.percentile(rx, np.arange(0, 101, 10))
    dec = np.clip(np.searchsorted(edges, rx, side="right") - 1, 0, 9)

    rows = []
    for d in range(10):
        m = dec == d
        rows.append(
            {
                "decile": d + 1,
                "n": int(m.sum()),
                "area_rate_pct_yr_range": [
                    float(x[m].min()),
                    float(x[m].max()),
                ],
                "median_area_rate_pct_yr": float(np.median(x[m])),
                "median_mass_percentile": float(np.median(ry[m])),
                "median_dmdtda_m_we_yr": float(np.median(y[m])),
                "mean_mass_percentile": float(np.mean(ry[m])),
            }
        )

    # --- bootstrap the whole pipeline (resample pairs, re-rank, re-bin) -----
    boot_med = np.empty((N_BOOT, 10))
    boot_tail = np.empty(N_BOOT)
    boot_body = np.empty(N_BOOT)
    boot_d1_minus_d3 = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        bx, by = x[idx], y[idx]
        brx, bry = pct(bx), pct(by)
        be = np.percentile(brx, np.arange(0, 101, 10))
        bd = np.clip(np.searchsorted(be, brx, side="right") - 1, 0, 9)
        for d in range(10):
            boot_med[b, d] = np.median(bry[bd == d])
        boot_d1_minus_d3[b] = boot_med[b, 0] - boot_med[b, 2]
        thr = np.percentile(bx, 30)
        t = bx <= thr
        boot_tail[b] = stats.spearmanr(bx[t], by[t]).statistic
        boot_body[b] = stats.spearmanr(bx[~t], by[~t]).statistic

    for d in range(10):
        rows[d]["median_mass_percentile_ci95"] = boot_ci(boot_med[:, d])

    med = np.array([r["median_mass_percentile"] for r in rows])
    diffs = np.diff(med)
    violations = [
        {
            "from_decile": int(i + 1),
            "to_decile": int(i + 2),
            "drop": float(diffs[i]),
            "p_increase_under_bootstrap": float(
                np.mean(boot_med[:, i + 1] > boot_med[:, i])
            ),
        }
        for i in range(9)
        if diffs[i] < 0
    ]

    # decile 1 vs decile 3 formally
    m1, m3 = dec == 0, dec == 2
    mw = stats.mannwhitneyu(y[m1], y[m3], alternative="two-sided")
    d1_d3 = {
        "median_mass_percentile_d1": float(np.median(ry[m1])),
        "median_mass_percentile_d3": float(np.median(ry[m3])),
        "difference_d1_minus_d3": float(np.median(ry[m1]) - np.median(ry[m3])),
        "difference_ci95": boot_ci(boot_d1_minus_d3),
        "p_bootstrap_d1_le_d3": float(np.mean(boot_d1_minus_d3 <= 0)),
        "mannwhitney_u_p_on_dmdtda": float(mw.pvalue),
        "median_dmdtda_d1": float(np.median(y[m1])),
        "median_dmdtda_d3": float(np.median(y[m3])),
    }

    # --- the conditional median exactly as Fig. 2B draws it (20 bins) -------
    cm_edges = np.unique(np.percentile(rx, np.linspace(0.5, 99.5, 21)))
    cm = []
    for a, bb in zip(cm_edges[:-1], cm_edges[1:]):
        mm = (rx >= a) & (rx < bb)
        if mm.sum() >= 30:
            cm.append((float(np.median(rx[mm])), float(np.median(ry[mm])), int(mm.sum())))
    cm_y = np.array([c[1] for c in cm])
    cm_diffs = np.diff(cm_y)
    fig2b_conditional_median = {
        "n_bins_drawn": len(cm),
        "centers_x_percentile": [c[0] for c in cm],
        "median_y_percentile": [c[1] for c in cm],
        "n_decreasing_steps": int((cm_diffs < 0).sum()),
        "n_steps": int(len(cm_diffs)),
        "first_value": float(cm_y[0]),
        "minimum_value": float(cm_y.min()),
        "argmin_bin_1indexed": int(cm_y.argmin() + 1),
        "total_dip_from_first_to_min": float(cm_y[0] - cm_y.min()),
    }

    # --- split correlation --------------------------------------------------
    thr30 = float(np.percentile(x, 30))
    tail = x <= thr30
    rho_tail, p_tail = spearman(x[tail], y[tail])
    rho_body, p_body = spearman(x[~tail], y[~tail])
    split = {
        "threshold_area_rate_pct_yr": thr30,
        "tail_definition": "fastest-retreating 30% = lowest 30% of frac_area_pct_yr",
        "n_tail": int(tail.sum()),
        "n_body": int((~tail).sum()),
        "rho_tail": rho_tail,
        "p_tail": p_tail,
        "rho_tail_ci95": boot_ci(boot_tail),
        "rho_body": rho_body,
        "p_body": p_body,
        "rho_body_ci95": boot_ci(boot_body),
    }

    # --- where does the sign flip?  threshold sweep -------------------------
    sweep = []
    for q in (5, 10, 15, 20, 25, 30, 35, 40, 50):
        t = x <= np.percentile(x, q)
        r_t, pv_t = spearman(x[t], y[t])
        r_b, pv_b = spearman(x[~t], y[~t])
        sweep.append(
            {
                "tail_pct": q,
                "n_tail": int(t.sum()),
                "rho_tail": r_t,
                "p_tail": pv_t,
                "rho_rest": r_b,
                "p_rest": pv_b,
            }
        )

    # --- is the tail reversal itself a composition effect? -------------------
    reg = pairs["glacier_region"].to_numpy()
    tail_struct = {
        "rho_tail_pooled": rho_tail,
        "rho_tail_region_demeaned_ranks": demeaned_corr(
            x[tail], y[tail], reg[tail], rank=True
        ),
        "rho_body_region_demeaned_ranks": demeaned_corr(
            x[~tail], y[~tail], reg[~tail], rank=True
        ),
        "per_region_tail": [],
    }
    for r in sorted(set(reg[tail])):
        m = tail & (reg == r)
        if m.sum() >= 50:
            rr, pp = spearman(x[m], y[m])
            tail_struct["per_region_tail"].append(
                {"region": r, "n": int(m.sum()), "rho": rr, "p": pp}
            )
    tail_struct["n_regions_ge50_in_tail"] = len(tail_struct["per_region_tail"])
    tail_struct["n_negative"] = sum(
        1 for e in tail_struct["per_region_tail"] if e["rho"] < 0
    )

    # --- the recommended operation: flag outlier glaciers --------------------
    # A user flags the fastest-area-loss decile.  What do they actually get?
    worst_mass_decile = ry <= 10.0  # bottom 10% of dmdtda = fastest mass loss
    worst_mass_quintile = ry <= 20.0
    op = {"note": "flagging by fastest area loss; target = fastest mass loss"}
    op["by_area_decile"] = []
    for d in range(10):
        m = dec == d
        op["by_area_decile"].append(
            {
                "decile": d + 1,
                "n": int(m.sum()),
                "frac_in_worst_mass_decile": float(worst_mass_decile[m].mean()),
                "lift_vs_random_decile": float(worst_mass_decile[m].mean() / 0.10),
                "frac_in_worst_mass_quintile": float(worst_mass_quintile[m].mean()),
                "lift_vs_random_quintile": float(worst_mass_quintile[m].mean() / 0.20),
                "median_dmdtda": float(np.median(y[m])),
            }
        )
    # rank-ordering quality inside the flagged tail vs. inside the body
    op["tail_is_anti_informative"] = bool(rho_tail < 0)
    op["best_decile_for_finding_worst_mass"] = int(
        1 + int(np.argmax([e["frac_in_worst_mass_decile"] for e in op["by_area_decile"]]))
    )

    # --- "very likely losing mass faster" — the concordance probability ------
    kt = stats.kendalltau(x, y)
    kt_tail = stats.kendalltau(x[tail], y[tail])
    kt_body = stats.kendalltau(x[~tail], y[~tail])
    concord = {
        "note": (
            "main:172-175 'a glacier losing area faster than its peers is very "
            "likely losing mass faster than its peers'. For a random discordant-"
            "free pair, P(concordant) = (1 + tau_b) / 2."
        ),
        "kendall_tau_b_global": float(kt.statistic),
        "p_concordant_global": float((1 + kt.statistic) / 2),
        "kendall_tau_b_tail30": float(kt_tail.statistic),
        "p_concordant_tail30": float((1 + kt_tail.statistic) / 2),
        "kendall_tau_b_body70": float(kt_body.statistic),
        "p_concordant_body70": float((1 + kt_body.statistic) / 2),
    }

    # --- what is in the fastest-retreating decile? --------------------------
    d1 = dec == 0
    diag_cols = {
        "median_n_years_clean": "n_years_clean",
        "median_retreat_r2": "retreat_r2",
        "median_db_area_km2": "db_area_km2",
    }
    diag = {"n": int(d1.sum())}
    for label, col in diag_cols.items():
        if col in pairs.columns:
            diag[label] = float(pairs.loc[d1, col].median())
            diag[label.replace("median", "median_allpairs")] = float(
                pairs[col].median()
            )
    if "ice_area_1990" in pairs.columns:
        diag["frac_ice_area_1990_exactly_zero"] = float(
            (pairs.loc[d1, "ice_area_1990"] == 0).mean()
        )
        diag["frac_ice_area_1990_exactly_zero_allpairs"] = float(
            (pairs["ice_area_1990"] == 0).mean()
        )
    if "is_tidewater" in pairs.columns:
        diag["frac_tidewater"] = float(
            pairs.loc[d1, "is_tidewater"].astype("boolean").fillna(False).mean()
        )
    diag["region_composition_top5"] = (
        pairs.loc[d1, "glacier_region"]
        .value_counts(normalize=True)
        .head(5)
        .round(4)
        .to_dict()
    )
    diag["frac_area_gain_positive_rate"] = float((x[d1] > 0).mean())
    diag["tail30_region_composition_top5"] = (
        pairs.loc[tail, "glacier_region"]
        .value_counts(normalize=True)
        .head(5)
        .round(4)
        .to_dict()
    )
    diag["tail30_median_retreat_r2"] = float(pairs.loc[tail, "retreat_r2"].median())
    diag["tail30_median_n_years_clean"] = float(
        pairs.loc[tail, "n_years_clean"].median()
    )
    diag["tail30_median_db_area_km2"] = float(pairs.loc[tail, "db_area_km2"].median())
    diag["tail30_frac_tidewater"] = float(
        pairs.loc[tail, "is_tidewater"].astype("boolean").fillna(False).mean()
    )
    diag["allpairs_frac_tidewater"] = float(
        pairs["is_tidewater"].astype("boolean").fillna(False).mean()
    )
    diag["tail30_median_err_dmdtda"] = float(pairs.loc[tail, "err_dmdtda"].median())
    diag["allpairs_median_err_dmdtda"] = float(pairs["err_dmdtda"].median())
    diag["tail30_median_perc_area_meas"] = float(
        pairs.loc[tail, "perc_area_meas"].median()
    )
    diag["allpairs_median_perc_area_meas"] = float(pairs["perc_area_meas"].median())

    # --- robustness: the Methods' stated >= 25-valid-year population --------
    rob = {}
    for label, mask in (
        ("n_years_clean >= 25 (Methods' stated rule)", pairs["n_years_clean"] >= 25),
        ("retreat_p < 0.05 (significant trends only)", pairs["retreat_p"] < 0.05),
        ("db_area_km2 >= 5", pairs["db_area_km2"] >= 5),
        ("land-terminating only", ~pairs["is_tidewater"].astype("boolean").fillna(False)),
    ):
        mk = mask.to_numpy()
        xs, ys = x[mk], y[mk]
        if len(xs) < 500:
            continue
        rys = pct(ys)
        e = np.percentile(pct(xs), np.arange(0, 101, 10))
        dd = np.clip(np.searchsorted(e, pct(xs), side="right") - 1, 0, 9)
        meds = [float(np.median(rys[dd == k])) for k in range(10)]
        t = xs <= np.percentile(xs, 30)
        rt, pt_ = spearman(xs[t], ys[t])
        rb, pb_ = spearman(xs[~t], ys[~t])
        rob[label] = {
            "n": int(mk.sum()),
            "decile_medians": [round(v, 1) for v in meds],
            "is_monotone_nondecreasing": bool(np.all(np.diff(meds) >= 0)),
            "rho_tail30": rt,
            "p_tail30": pt_,
            "rho_body70": rb,
            "rho_overall": spearman(xs, ys)[0],
        }

    return {
        "robustness": rob,
        "n_pairs": int(n),
        "spearman_rho_global": rho,
        "spearman_p_global": p,
        "ols_r2_global": float(fit.rvalue**2),
        "decile_table": rows,
        "monotonicity": {
            "sequence": [round(v, 1) for v in med],
            "is_monotone_nondecreasing": bool(np.all(diffs >= 0)),
            "n_decreasing_steps": int((diffs < 0).sum()),
            "violations": violations,
        },
        "decile1_vs_decile3": d1_d3,
        "fig2b_conditional_median_as_drawn": fig2b_conditional_median,
        "split_correlation": split,
        "threshold_sweep": sweep,
        "tail_structure": tail_struct,
        "concordance": concord,
        "recommended_operation_flag_outliers": op,
        "fastest_decile_diagnostics": diag,
    }


# --------------------------------------------------------------------------
# (b) Fig. 3C
# --------------------------------------------------------------------------
def binned_medians_with_index(x: np.ndarray, y: np.ndarray, n_bins: int = 10):
    """make_fig3_drivers.binned_medians, but also returning the bin masks."""
    edges = np.unique(np.percentile(x, np.linspace(2, 98, n_bins + 1)))
    out = []
    for i in range(len(edges) - 1):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.sum() >= 50:
            q1, q2, q3 = np.percentile(y[m], [25, 50, 75])
            out.append(
                {
                    "lo": float(edges[i]),
                    "hi": float(edges[i + 1]),
                    "x_center": float(np.median(x[m])),
                    "q1": float(q1),
                    "median": float(q2),
                    "q3": float(q3),
                    "n": int(m.sum()),
                    "mask": m,
                }
            )
    return out


def part_b(sub: pd.DataFrame, full: pd.DataFrame) -> dict:
    w = sub["warming_rate_c_per_decade"].to_numpy()
    a = sub["db_area_km2"].to_numpy()
    f = sub["frac_rate_pct_yr"].to_numpy()
    reg = sub["glacier_region"].to_numpy()

    res: dict = {"n_binned_panel_population": int(len(sub)),
                 "n_unclipped_population": int(len(full))}

    # --- panel C bins, with composition -------------------------------------
    bc = binned_medians_with_index(w, f, 10)
    binsC = []
    for i, b in enumerate(bc):
        comp = (
            pd.Series(reg[b["mask"]]).value_counts(normalize=True).head(3).round(4)
        )
        binsC.append(
            {
                "bin": i + 1,
                "warming_range_c_per_decade": [b["lo"], b["hi"]],
                "median_frac_rate_pct_yr": b["median"],
                "iqr": [b["q1"], b["q3"]],
                "n": b["n"],
                "top3_regions": comp.to_dict(),
                "top_region_share": float(comp.iloc[0]),
                "n_regions_present": int(pd.Series(reg[b["mask"]]).nunique()),
                "low_latitudes_share": float(
                    (pd.Series(reg[b["mask"]]) == "Low Latitudes").mean()
                ),
            }
        )
    medC = np.array([b["median_frac_rate_pct_yr"] for b in binsC])
    res["fig3C_bins"] = binsC
    res["fig3C_gradient"] = {
        "medians": [round(v, 4) for v in medC],
        "swing_all_bins": float(medC.max() - medC.min()),
        "swing_bins_1_to_9": float(medC[:9].max() - medC[:9].min()),
        "first_to_ninth": [float(medC[0]), float(medC[8])],
        "top_bin_median": float(medC[-1]),
        "is_monotone": bool(np.all(np.diff(medC) <= 0) or np.all(np.diff(medC) >= 0)),
        "spearman_bin_index_vs_median": float(
            stats.spearmanr(np.arange(len(medC)), medC).statistic
        ),
    }

    # --- panel B bins, for the side-by-side --------------------------------
    bb = binned_medians_with_index(np.log10(a), f, 10)
    binsB = []
    for i, b in enumerate(bb):
        comp = pd.Series(reg[b["mask"]]).value_counts(normalize=True).head(3).round(4)
        binsB.append(
            {
                "bin": i + 1,
                "area_range_km2": [float(10 ** b["lo"]), float(10 ** b["hi"])],
                "median_frac_rate_pct_yr": b["median"],
                "n": b["n"],
                "top3_regions": comp.to_dict(),
                "top_region_share": float(comp.iloc[0]),
            }
        )
    medB = np.array([b["median_frac_rate_pct_yr"] for b in binsB])
    res["fig3B_bins"] = binsB
    res["fig3B_gradient"] = {
        "medians": [round(v, 4) for v in medB],
        "swing_all_bins": float(medB.max() - medB.min()),
        "is_monotone_decreasing": bool(np.all(np.diff(medB) <= 0)),
    }
    res["swing_ratio_C_over_B_bins1to9"] = float(
        (medC[:9].max() - medC[:9].min()) / (medB.max() - medB.min())
    )

    # --- pooled vs region-demeaned -----------------------------------------
    def pooled_block(x, y, g, label):
        rho, p = spearman(x, y)
        return {
            "population": label,
            "n": int(len(x)),
            "spearman_pooled": rho,
            "p_pooled": p,
            "pearson_pooled": float(np.corrcoef(x, y)[0, 1]),
            "region_demeaned_ranks": demeaned_corr(x, y, g, rank=True),
            "region_demeaned_values": demeaned_corr(x, y, g, rank=False),
        }

    res["warming_vs_frac_rate"] = [
        pooled_block(w, f, reg, "fig3 binned population (1-99% y-clip)"),
        pooled_block(
            full["warming_rate_c_per_decade"].to_numpy(),
            full["frac_rate_pct_yr"].to_numpy(),
            full["glacier_region"].to_numpy(),
            "unclipped population",
        ),
    ]

    # --- alternative within-region estimators, to bracket the asserted -0.082
    dfw = pd.DataFrame({"w": w, "f": f, "g": reg})
    dfw["rw"] = stats.rankdata(dfw["w"])
    dfw["rf"] = stats.rankdata(dfw["f"])
    # (i) ranks recomputed inside each region, then pooled Pearson
    dfw["rw_in"] = dfw.groupby("g")["w"].rank(pct=True)
    dfw["rf_in"] = dfw.groupby("g")["f"].rank(pct=True)
    within_rank = float(np.corrcoef(dfw["rw_in"], dfw["rf_in"])[0, 1])
    # (ii) n-weighted mean of per-region Spearman
    per = [
        (int(m.sum()), spearman(w[m], f[m])[0])
        for m in (reg == r for r in sorted(set(reg)))
        if m.sum() >= 30
    ]
    wmean = float(np.average([p[1] for p in per], weights=[p[0] for p in per]))
    umean = float(np.mean([p[1] for p in per]))
    res["warming_within_region_estimators"] = {
        "rank_then_demean_pooled (headline)": demeaned_corr(w, f, reg, rank=True),
        "demean_values_pooled": demeaned_corr(w, f, reg, rank=False),
        "rank_within_region_then_pool": within_rank,
        "n_weighted_mean_per_region_spearman": wmean,
        "unweighted_mean_per_region_spearman": umean,
        "note": "the AI panel asserted -0.082; all five estimators are reported",
    }

    # --- the R3 ordering: does size still beat warming within region? -------
    la = np.log10(a)
    dfa = pd.DataFrame({"a": la, "f": f, "g": reg})
    dfa["ra_in"] = dfa.groupby("g")["a"].rank(pct=True)
    dfa["rf_in"] = dfa.groupby("g")["f"].rank(pct=True)
    size_within_rank = float(np.corrcoef(dfa["ra_in"], dfa["rf_in"])[0, 1])
    n_warm_beats_size = sum(
        1
        for e in ([] if "per_region" not in res else res["per_region"])
        if abs(e["rho_warming"]) > abs(e["rho_log_area"])
    )
    res["r3_ordering"] = {
        "pooled_abs_rho_size": abs(demeaned_corr(la, f, np.zeros(len(f)), rank=True)),
        "pooled_spearman_size": spearman(la, f)[0],
        "pooled_spearman_warming": spearman(w, f)[0],
        "region_demeaned_rank_size": demeaned_corr(la, f, reg, rank=True),
        "region_demeaned_rank_warming": demeaned_corr(w, f, reg, rank=True),
        "rank_within_region_size": size_within_rank,
        "rank_within_region_warming": within_rank,
        "note": (
            "pooled, |size| >> |warming|; region-demeaned the ordering flips. "
            "n_regions_where_warming_beats_size filled after per_region is built."
        ),
        "n_regions_where_warming_beats_size": n_warm_beats_size,
    }

    # --- does a gradient appear once region means are removed? --------------
    wd = w - pd.Series(w).groupby(pd.Series(reg)).transform("mean").to_numpy()
    fd = f - pd.Series(f).groupby(pd.Series(reg)).transform("mean").to_numpy()
    bd = binned_medians_with_index(wd, fd, 10)
    res["fig3C_region_demeaned_bins"] = [
        {
            "bin": i + 1,
            "demeaned_warming_range": [b["lo"], b["hi"]],
            "median_demeaned_frac_rate": b["median"],
            "n": b["n"],
        }
        for i, b in enumerate(bd)
    ]
    mdm = np.array([b["median"] for b in bd])
    res["fig3C_region_demeaned_gradient"] = {
        "medians": [round(v, 4) for v in mdm],
        "swing": float(mdm.max() - mdm.min()),
        "is_monotone_decreasing": bool(np.all(np.diff(mdm) <= 0)),
        "spearman_bin_index_vs_median": float(
            stats.spearmanr(np.arange(len(mdm)), mdm).statistic
        ),
    }

    # --- the top bin without Central Asia; Central Asia's own gradient ------
    top = bc[-1]["mask"]
    not_ca = top & (reg != "Central Asia")
    res["top_bin_dissection"] = {
        "n": int(top.sum()),
        "central_asia_share": float((reg[top] == "Central Asia").mean()),
        "median_frac_rate_all": float(np.median(f[top])),
        "median_frac_rate_central_asia": float(
            np.median(f[top & (reg == "Central Asia")])
        ),
        "median_frac_rate_excluding_central_asia": float(np.median(f[not_ca])),
        "n_excluding_central_asia": int(not_ca.sum()),
        "regions_excluding_central_asia": pd.Series(reg[not_ca])
        .value_counts()
        .head(5)
        .to_dict(),
    }
    ca = reg == "Central Asia"
    res["central_asia_internal"] = {
        "n": int(ca.sum()),
        "warming_range": [float(w[ca].min()), float(w[ca].max())],
        "share_of_top_bin": float((reg[top] == "Central Asia").mean()),
        "share_of_central_asia_in_top_bin": float(top[ca].mean()),
        "median_frac_rate": float(np.median(f[ca])),
        "median_frac_rate_all_regions": float(np.median(f)),
        "rho_warming_internal": spearman(w[ca], f[ca])[0],
    }

    # --- gradient over bins 1-9 the way the AI panel measured it ------------
    res["fig3C_gradient"]["bin1_to_bin9_change"] = float(medC[8] - medC[0])
    res["fig3C_gradient"]["ratio_bin1to9_change_over_3B_swing"] = float(
        abs(medC[8] - medC[0]) / (medB.max() - medB.min())
    )
    res["size_vs_frac_rate_for_contrast"] = [
        pooled_block(np.log10(a), f, reg, "fig3 binned population (1-99% y-clip)"),
        pooled_block(
            np.log10(full["db_area_km2"].to_numpy()),
            full["frac_rate_pct_yr"].to_numpy(),
            full["glacier_region"].to_numpy(),
            "unclipped population",
        ),
    ]

    # --- per-region sign ----------------------------------------------------
    per_region = []
    for r in sorted(set(reg)):
        m = reg == r
        if m.sum() < 30:
            continue
        rw, pw = spearman(w[m], f[m])
        ra, pa = spearman(np.log10(a[m]), f[m])
        per_region.append(
            {
                "region": r,
                "n": int(m.sum()),
                "rho_warming": rw,
                "p_warming": pw,
                "n_distinct_warming_values": int(pd.Series(w[m]).nunique()),
                "rho_log_area": ra,
                "p_log_area": pa,
            }
        )
    res["per_region"] = per_region
    res["r3_ordering"]["n_regions_where_warming_beats_size"] = sum(
        1 for e in per_region if abs(e["rho_warming"]) > abs(e["rho_log_area"])
    )
    res["r3_ordering"]["n_regions"] = len(per_region)
    res["per_region_summary"] = {
        "n_regions": len(per_region),
        "n_warming_negative": sum(1 for e in per_region if e["rho_warming"] < 0),
        "n_warming_negative_significant": sum(
            1 for e in per_region if e["rho_warming"] < 0 and e["p_warming"] < 0.05
        ),
        "n_warming_positive_significant": sum(
            1 for e in per_region if e["rho_warming"] > 0 and e["p_warming"] < 0.05
        ),
        "n_area_negative": sum(1 for e in per_region if e["rho_log_area"] < 0),
    }

    # --- how much of warming variance is between-region? ---------------------
    def eta2(v, g):
        d = pd.DataFrame({"v": v, "g": g})
        gm = d.groupby("g")["v"].transform("mean")
        ss_between = float(((gm - d["v"].mean()) ** 2).sum())
        ss_total = float(((d["v"] - d["v"].mean()) ** 2).sum())
        return ss_between / ss_total

    res["between_region_variance_share"] = {
        "warming_rate": eta2(w, reg),
        "log_area": eta2(np.log10(a), reg),
        "frac_rate": eta2(f, reg),
    }
    res["n_distinct_warming_values_global"] = int(
        pd.Series(w).nunique()
    )

    return res


# --------------------------------------------------------------------------
# (c) Karakoram / West Kun Lun
# --------------------------------------------------------------------------
def part_c(pairs: pd.DataFrame) -> dict:
    main = (ROOT / "paper/main_sciadv.tex").read_text()
    si = (ROOT / "paper/SI_sciadv.tex").read_text()
    terms = ["karakoram", "kun lun", "kunlun", "pamir", "surge", "surging",
             "anomaly", "14-02", "13-05"]
    mentions = {
        t: {
            "main_sciadv.tex": len(re.findall(t, main, flags=re.I)),
            "SI_sciadv.tex": len(re.findall(t, si, flags=re.I)),
        }
        for t in terms
    }

    rgi = pd.read_csv(
        RGI_STATS,
        usecols=["RGIId", "O1Region", "O2Region", "Surging", "Name"],
        low_memory=False,
    )
    rgi["subregion"] = (
        rgi["O1Region"].astype(str).str.zfill(2)
        + "-"
        + rgi["O2Region"].astype(str).str.zfill(2)
    )
    d = pairs.merge(
        rgi[["RGIId", "subregion", "Surging"]],
        left_on="rgi_id",
        right_on="RGIId",
        how="left",
    )
    n_unmatched = int(d["subregion"].isna().sum())
    d = d.dropna(subset=["subregion"])

    d["blind"] = (d["retreat_p"] >= 0.05) & (d["dmdtda"].abs() > 0.25)

    rows = []
    for sr, s in d.groupby("subregion"):
        if len(s) < 50:
            continue
        rho, p = spearman(
            s["frac_area_pct_yr"].to_numpy(), s["dmdtda"].to_numpy()
        )
        rows.append(
            {
                "subregion": sr,
                "n": int(len(s)),
                "median_area_rate_pct_yr": float(s["frac_area_pct_yr"].median()),
                "median_dmdtda_m_we_yr": float(s["dmdtda"].median()),
                "frac_positive_dmdtda": float((s["dmdtda"] > 0).mean()),
                "rho_area_mass": rho,
                "p_area_mass": p,
                "blind_fraction": float(s["blind"].mean()),
                "frac_surging_flagged": float((s["Surging"].isin([1, 2, 3])).mean()),
            }
        )
    rows.sort(key=lambda r: r["subregion"])

    hma = [r for r in rows if r["subregion"].startswith(("13-", "14-", "15-"))]

    # region-level for the three HMA O1 regions
    region_level = []
    for r in ("Central Asia", "South Asia West", "South Asia East"):
        s = pairs[pairs["glacier_region"] == r]
        if len(s) < 50:
            continue
        rho, p = spearman(
            s["frac_area_pct_yr"].to_numpy(), s["dmdtda"].to_numpy()
        )
        region_level.append(
            {"region": r, "n": int(len(s)), "rho_area_mass": rho, "p": p,
             "median_area_rate_pct_yr": float(s["frac_area_pct_yr"].median()),
             "median_dmdtda_m_we_yr": float(s["dmdtda"].median())}
        )

    # within-subregion pooled rho (Simpson check)
    sub_ok = d.groupby("subregion")["glac_id"].transform("size") >= 50
    dd = d[sub_ok]
    return {
        "manuscript_mentions": mentions,
        "manuscript_quotes_any_karakoram_or_kunlun_figure": False,
        "n_pairs_without_rgi_subregion": n_unmatched,
        "n_pairs_with_subregion": int(len(d)),
        "subregion_table_n_ge_50": rows,
        "hma_subregions": hma,
        "named_targets": {
            "14-02_Karakoram": next(
                (r for r in rows if r["subregion"] == "14-02"), None
            ),
            "13-05_West_Kun_Lun": next(
                (r for r in rows if r["subregion"] == "13-05"), None
            ),
        },
        "hma_region_level": region_level,
        "pooled_vs_within_subregion": {
            "pooled_spearman_all_pairs": spearman(
                pairs["frac_area_pct_yr"].to_numpy(), pairs["dmdtda"].to_numpy()
            )[0],
            "n_used": int(len(dd)),
            "within_o1_region_demeaned_ranks": demeaned_corr(
                dd["frac_area_pct_yr"].to_numpy(),
                dd["dmdtda"].to_numpy(),
                dd["glacier_region"].to_numpy(),
                rank=True,
            ),
            "within_o2_subregion_demeaned_ranks": demeaned_corr(
                dd["frac_area_pct_yr"].to_numpy(),
                dd["dmdtda"].to_numpy(),
                dd["subregion"].to_numpy(),
                rank=True,
            ),
        },
    }


# --------------------------------------------------------------------------
def main() -> int:
    pairs = load_pairs()
    sub, full = load_fig3_sub()

    a = part_a(pairs)
    b = part_b(sub, full)
    c = part_c(pairs)

    out = {
        "task": "T5 — 'monotone', Fig. 3C composition, Karakoram/Kun Lun",
        "git_sha": git_sha(),
        "n_boot": N_BOOT,
        "rng_seed": 20260731,
        "definitions": {
            "frac_area_pct_yr": "retreat_rate_km2_per_year / db_area_km2 * 100",
            "percentile": "scipy.stats.rankdata(v)/n*100 (make_fig2_decoupling.py)",
            "fastest_retreating": "most negative frac_area_pct_yr",
            "blind": "retreat_p >= 0.05 and |dmdtda| > 0.25 (main:271-273)",
        },
        "a_monotone": a,
        "b_fig3c_composition": b,
        "c_karakoram_kunlun": c,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, default=float) + "\n")

    # ---------------- printed summary ----------------
    print("=" * 78)
    print("T5  git", out["git_sha"])
    print("=" * 78)
    print(f"\n(a) n = {a['n_pairs']:,}  rho = {a['spearman_rho_global']:.4f}  "
          f"R2 = {a['ols_r2_global']:.4f}")
    print("\n  decile |      n | area rate %/yr (median) | median mass pctile [95% CI]")
    for r in a["decile_table"]:
        lo, hi = r["median_mass_percentile_ci95"]
        print(f"    {r['decile']:>4} | {r['n']:>6} | {r['median_area_rate_pct_yr']:>+22.3f} "
              f"| {r['median_mass_percentile']:>6.1f} [{lo:.1f}, {hi:.1f}]")
    print(f"\n  monotone non-decreasing? {a['monotonicity']['is_monotone_nondecreasing']}  "
          f"({a['monotonicity']['n_decreasing_steps']} decreasing steps)")
    for v in a["monotonicity"]["violations"]:
        print(f"    decile {v['from_decile']} -> {v['to_decile']}: {v['drop']:+.2f} pctile")
    d13 = a["decile1_vs_decile3"]
    print(f"  decile 1 - decile 3 = {d13['difference_d1_minus_d3']:+.2f} pctile "
          f"CI {d13['difference_ci95']}  P(<=0) = {d13['p_bootstrap_d1_le_d3']:.4f}")
    cm = a["fig2b_conditional_median_as_drawn"]
    print(f"  Fig.2B conditional median as drawn: {cm['n_decreasing_steps']}/{cm['n_steps']} "
          f"steps decrease; starts {cm['first_value']:.1f}, min {cm['minimum_value']:.1f} "
          f"at bin {cm['argmin_bin_1indexed']}")
    s = a["split_correlation"]
    print(f"\n  fastest 30% (n={s['n_tail']:,}): rho = {s['rho_tail']:+.4f} "
          f"CI {[round(v,4) for v in s['rho_tail_ci95']]}  P = {s['p_tail']:.2e}")
    print(f"  remaining 70% (n={s['n_body']:,}): rho = {s['rho_body']:+.4f} "
          f"CI {[round(v,4) for v in s['rho_body_ci95']]}  P = {s['p_body']:.2e}")
    print("\n  threshold sweep (tail%, rho_tail, P, rho_rest):")
    for e in a["threshold_sweep"]:
        print(f"    {e['tail_pct']:>3}%  n={e['n_tail']:>6}  {e['rho_tail']:+.4f}  "
              f"P={e['p_tail']:.2e}  rest {e['rho_rest']:+.4f}")
    ts = a["tail_structure"]
    print(f"\n  tail rho region-demeaned: {ts['rho_tail_region_demeaned_ranks']:+.4f} "
          f"(body {ts['rho_body_region_demeaned_ranks']:+.4f}); "
          f"{ts['n_negative']}/{ts['n_regions_ge50_in_tail']} regions negative in tail")
    for e in ts["per_region_tail"]:
        print(f"      {e['region']:<26} n={e['n']:>5}  rho {e['rho']:+.4f}  P={e['p']:.2e}")
    cc = a["concordance"]
    print(f"\n  'very likely': Kendall tau_b = {cc['kendall_tau_b_global']:+.4f} "
          f"-> P(concordant pair) = {cc['p_concordant_global']*100:.1f}% "
          f"(tail30 {cc['p_concordant_tail30']*100:.1f}%, "
          f"body70 {cc['p_concordant_body70']*100:.1f}%)")
    print("\n  the recommended operation (flag the fastest-area-loss decile):")
    for e in a["recommended_operation_flag_outliers"]["by_area_decile"]:
        print(f"    decile {e['decile']:>2}: {e['frac_in_worst_mass_decile']*100:>5.1f}% "
              f"land in worst mass decile (lift {e['lift_vs_random_decile']:.2f}), "
              f"median dmdtda {e['median_dmdtda']:+.3f}")
    fd = a["fastest_decile_diagnostics"]
    print(f"\n  fastest decile: median n_years_clean {fd.get('median_n_years_clean')}, "
          f"median retreat_r2 {fd.get('median_retreat_r2'):.3f} "
          f"(all pairs {fd.get('median_allpairs_retreat_r2'):.3f}), "
          f"regions {fd['region_composition_top5']}")
    print(f"  tail 30%: r2 {fd['tail30_median_retreat_r2']:.3f}, "
          f"n_years {fd['tail30_median_n_years_clean']:.0f}, "
          f"area {fd['tail30_median_db_area_km2']:.2f} km2, "
          f"tidewater {fd['tail30_frac_tidewater']:.3f} "
          f"(all {fd['allpairs_frac_tidewater']:.3f}), "
          f"err_dmdtda {fd['tail30_median_err_dmdtda']:.3f} "
          f"(all {fd['allpairs_median_err_dmdtda']:.3f})")
    print(f"  tail regions: {fd['tail30_region_composition_top5']}")
    print("\n  robustness (decile medians / tail rho):")
    for k, v in a["robustness"].items():
        print(f"    {k}  n={v['n']:,}  monotone={v['is_monotone_nondecreasing']}")
        print(f"      {v['decile_medians']}")
        print(f"      tail30 rho {v['rho_tail30']:+.4f} (P={v['p_tail30']:.2e}), "
              f"body {v['rho_body70']:+.4f}, overall {v['rho_overall']:+.4f}")

    print("\n" + "=" * 78)
    print(f"(b) Fig. 3 binned population n = {b['n_binned_panel_population']:,} "
          f"(unclipped {b['n_unclipped_population']:,})")
    print("\n  bin | warming range      |  median %/yr |      n | dominant region")
    for e in b["fig3C_bins"]:
        lo, hi = e["warming_range_c_per_decade"]
        top = list(e["top3_regions"].items())[0]
        print(f"  {e['bin']:>3} | {lo:>+6.3f} – {hi:>+6.3f} | {e['median_frac_rate_pct_yr']:>+11.3f} "
              f"| {e['n']:>6} | {top[0]} {top[1]*100:.0f}%")
    g = b["fig3C_gradient"]
    print(f"\n  swing all bins {g['swing_all_bins']:.3f}, bins 1-9 {g['swing_bins_1_to_9']:.3f}; "
          f"3B swing {b['fig3B_gradient']['swing_all_bins']:.3f}; "
          f"ratio {b['swing_ratio_C_over_B_bins1to9']:.2f}")
    for blk in b["warming_vs_frac_rate"]:
        print(f"  rho(warming, frac) [{blk['population']}] n={blk['n']:,}: "
              f"pooled {blk['spearman_pooled']:+.4f}, "
              f"region-demeaned ranks {blk['region_demeaned_ranks']:+.4f}, "
              f"values {blk['region_demeaned_values']:+.4f}")
    for blk in b["size_vs_frac_rate_for_contrast"]:
        print(f"  rho(log area, frac) [{blk['population']}] : pooled {blk['spearman_pooled']:+.4f}, "
              f"region-demeaned ranks {blk['region_demeaned_ranks']:+.4f}")
    print("  within-region estimators for rho(warming, frac):")
    for k, v in b["warming_within_region_estimators"].items():
        if isinstance(v, float):
            print(f"    {k:<42} {v:+.4f}")
    dg = b["fig3C_region_demeaned_gradient"]
    print(f"  region-demeaned binned medians: {dg['medians']}  "
          f"monotone_decreasing={dg['is_monotone_decreasing']}  swing {dg['swing']:.3f}")
    td = b["top_bin_dissection"]
    print(f"  top bin: {td['central_asia_share']*100:.1f}% Central Asia; "
          f"median all {td['median_frac_rate_all']:+.3f}, CA "
          f"{td['median_frac_rate_central_asia']:+.3f}, excl-CA "
          f"{td['median_frac_rate_excluding_central_asia']:+.3f} "
          f"(n={td['n_excluding_central_asia']})")
    ci = b["central_asia_internal"]
    print(f"  Central Asia: n={ci['n']:,}, {ci['share_of_central_asia_in_top_bin']*100:.0f}% "
          f"of it sits in the top bin, internal rho(warming) "
          f"{ci['rho_warming_internal']:+.4f}")
    print(f"  bin1->bin9 change {b['fig3C_gradient']['bin1_to_bin9_change']:+.3f} "
          f"= {b['fig3C_gradient']['ratio_bin1to9_change_over_3B_swing']*100:.0f}% of the 3B swing")
    r3 = b["r3_ordering"]
    print("\n  R3 ordering (|rho| with fractional area rate):")
    print(f"    pooled          size {r3['pooled_spearman_size']:+.4f}   "
          f"warming {r3['pooled_spearman_warming']:+.4f}")
    print(f"    region-demeaned size {r3['region_demeaned_rank_size']:+.4f}   "
          f"warming {r3['region_demeaned_rank_warming']:+.4f}")
    print(f"    rank-within-reg size {r3['rank_within_region_size']:+.4f}   "
          f"warming {r3['rank_within_region_warming']:+.4f}")
    print(f"    warming beats size in {r3['n_regions_where_warming_beats_size']}"
          f"/{r3['n_regions']} regions")
    print("\n  per-region rho(warming, frac) / rho(log area, frac):")
    for e in b["per_region"]:
        print(f"    {e['region']:<26} n={e['n']:>6}  warm {e['rho_warming']:+.4f} "
              f"(P={e['p_warming']:.1e}, {e['n_distinct_warming_values']:>4} distinct T)"
              f"   size {e['rho_log_area']:+.4f}")
    ps = b["per_region_summary"]
    print(f"  per region: {ps['n_warming_negative']}/{ps['n_regions']} negative "
          f"({ps['n_warming_negative_significant']} significantly), "
          f"{ps['n_warming_positive_significant']} significantly positive")
    print(f"  between-region variance share: warming "
          f"{b['between_region_variance_share']['warming_rate']:.3f}, "
          f"log area {b['between_region_variance_share']['log_area']:.3f}, "
          f"frac rate {b['between_region_variance_share']['frac_rate']:.3f}")

    print("\n" + "=" * 78)
    print("(c) manuscript mentions:",
          {k: v for k, v in c["manuscript_mentions"].items()})
    print(f"  pairs without RGI subregion: {c['n_pairs_without_rgi_subregion']}")
    print("\n  subregion | n | median %/yr | median dmdtda | rho | blind")
    for r in c["hma_subregions"]:
        print(f"    {r['subregion']} | {r['n']:>5} | {r['median_area_rate_pct_yr']:>+8.3f} "
              f"| {r['median_dmdtda_m_we_yr']:>+8.3f} | {r['rho_area_mass']:>+6.3f} "
              f"| {r['blind_fraction']:.3f}")
    pw = c["pooled_vs_within_subregion"]
    print(f"\n  pooled {pw['pooled_spearman_all_pairs']:+.4f} -> "
          f"within-O1 {pw['within_o1_region_demeaned_ranks']:+.4f} -> "
          f"within-O2 {pw['within_o2_subregion_demeaned_ranks']:+.4f}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
