#!/usr/bin/env python3
"""
Independent adversarial verification of Stage A item A2.1 (incremental R^2).

LENS: CROSS-VALIDATION VALIDITY.

The claim under test asserts (a) that cross-validated R^2 for Hugonnet dmdtda
from static geometry + location is ~0.56 under random k-fold, (b) that under
geographically honest hold-outs that number collapses, and (c) -- decisively --
that the incremental R^2 of the per-glacier fractional area-change trend GROWS
MONOTONICALLY with the honesty of the hold-out, from +0.002 (random 10-fold) to
+0.026 (100 km buffered) and +0.026 (leave-one-region-out), and that this proves
"the area record does carry transferable information".

This script does NOT import or re-run their code. Everything is re-derived from
the column definitions in the audit brief. It attacks the CV design on five
fronts:

  1. PROVENANCE. n, the exact drop accounting, identical rows and identical fold
     vectors across every paired comparison, dmdt (total) vs dmdtda (specific),
     any unstated filter.

  2. HOW LEAKY IS EACH SCHEME, MEASURED DIRECTLY. For every CV scheme, the
     haversine distance from each TEST glacier to its nearest TRAINING glacier.
     A "blocked" scheme that still leaves a training glacier a few km away is
     not blocked. Plus the empirical decay of the dmdtda pair correlation with
     separation distance, which says how large a buffer would have to be for the
     hold-out to be honest.

  3. BUFFER RADIUS SWEEP. 0/25/50/100/200/400 km hard exclusion radii around
     every test glacier, same folds, same rows. The claim's own caveat concedes
     this was never swept. If the increment is not monotone in the radius, the
     "grows with honesty" ladder is an artefact of one arbitrary radius.
     Also: the same 100 km buffer under a DIFFERENT assignment of 10-degree
     cells to folds, to see how fold-construction-dependent the number is.

  4. LEAVE-ONE-REGION-OUT, scored pooled and within-fold, per region.

  5. THE DECISIVE PLACEBO, which nobody has run. Their headline is that the
     trend adds +0.026 under a buffered hold-out. Their own caveat 3 concedes
     the trend may just be a proxy for the spatial position the buffered model
     can no longer look up. That is directly testable:
       (a) split trend = (2-degree cell mean) + (within-cell anomaly) and add
           each block separately;
       (b) re-run the whole increment with the trend PERMUTED WITHIN 2-DEGREE
           CELLS -- which preserves its spatial field exactly and destroys only
           the glacier-level pairing.
     If the buffered increment survives that permutation it is a smuggled
     coordinate, not area information. If it dies, the area record really does
     carry glacier-level information that geometry and location do not.

Definitions fixed by the audit and used verbatim:
  fractional area change rate (%/yr) = retreat_rate_km2_per_year/db_area_km2*100
  Bahr (1997) mean thickness (m)     = 1000 * 0.034 * area_km2 ** 0.375

Output: glacier_outputs/stage_a/verify_A2.1_incremental_r2_1.json
"""
from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_A2.1_incremental_r2_1.json"

SEED = 42
EARTH_R_KM = 6371.0

GEOM = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
        "elevation_median_m", "log10_area_km2"]
LOC = ["CenLat", "CenLon"]
TREND = ["frac_area_change_pct_yr"]


def sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------
# 1. data -- coded from the brief, not from their loader
# --------------------------------------------------------------------------
def load():
    raw = pd.read_csv(MATCHED, low_memory=False)
    prov = {"rows_in_file": int(len(raw))}

    d = raw.copy()
    d["elev_range_m"] = d["elevation_max_m"] - d["elevation_min_m"]
    d["bahr_thickness_m"] = 1000.0 * 0.034 * d["db_area_km2"] ** 0.375
    d["log10_area_km2"] = np.log10(d["db_area_km2"])
    d["frac_area_change_pct_yr"] = (
        d["retreat_rate_km2_per_year"] / d["db_area_km2"] * 100.0)

    prov["n_finite_dmdtda"] = int(np.isfinite(d["dmdtda"]).sum())
    prov["n_lmax_le_zero_all_rows"] = int((d["lmax_m"] <= 0).sum())
    prov["lmax_sentinel_values"] = sorted(
        float(v) for v in d.loc[d["lmax_m"] <= 0, "lmax_m"].unique())
    prov["n_lmax_le_zero_with_finite_target"] = int(
        ((d["lmax_m"] <= 0) & np.isfinite(d["dmdtda"])).sum())
    d.loc[d["lmax_m"] <= 0, "lmax_m"] = np.nan

    cols = GEOM + LOC + TREND
    ok_y = np.isfinite(d["dmdtda"]).to_numpy()
    ok_x = np.isfinite(d[cols].to_numpy(float)).all(axis=1)
    prov["per_predictor_nonfinite_given_finite_target"] = {
        c: int((ok_y & ~np.isfinite(d[c].astype(float)).to_numpy()).sum())
        for c in cols
        if int((ok_y & ~np.isfinite(d[c].astype(float)).to_numpy()).sum()) > 0}
    df = d.loc[ok_y & ok_x].reset_index(drop=True)

    prov["n_analysis"] = int(len(df))
    prov["n_regions"] = int(df["glacier_region"].nunique())
    prov["region_counts"] = {str(k): int(v) for k, v
                             in df["glacier_region"].value_counts().items()}
    prov["dup_glac_id"] = int(df["glac_id"].duplicated().sum())
    prov["dup_rgiid"] = int(df["rgiid"].duplicated().sum())
    prov["distinct_periods"] = sorted(str(p) for p in df["period"].unique())
    prov["dmdtda_mean"] = float(df["dmdtda"].mean())
    prov["dmdtda_sd"] = float(df["dmdtda"].std(ddof=1))

    # Is dmdtda really the SPECIFIC balance and dmdt the TOTAL, as the brief says?
    sub = df[np.isfinite(df["dmdt"]) & np.isfinite(df["area"])]
    implied = (sub["dmdt"] / (sub["area"] / 1e6)).to_numpy()   # `area` is m^2
    prov["variable_identity_check"] = {
        "n": int(len(sub)),
        "corr_dmdt_raw_vs_dmdtda": float(
            np.corrcoef(sub["dmdt"], sub["dmdtda"])[0, 1]),
        "corr_dmdt_over_area_km2_vs_dmdtda": float(
            np.corrcoef(implied, sub["dmdtda"])[0, 1]),
        "median_abs_diff_dmdt_over_area_vs_dmdtda": float(
            np.median(np.abs(implied - sub["dmdtda"].to_numpy()))),
        "note": ("dmdt/(area/1e6) reproduces dmdtda; raw dmdt correlates with "
                 "dmdtda only weakly. The audited target is the SPECIFIC "
                 "balance, as named."),
    }
    # predictors are normalised by db_area_km2, the target by Hugonnet's RGI area
    ra = (sub["area"] / 1e6).to_numpy()
    dba = sub["db_area_km2"].to_numpy()
    prov["area_normalisation_mismatch"] = {
        "median_db_area_km2": float(np.median(dba)),
        "median_hugonnet_area_km2": float(np.median(ra)),
        "median_ratio_db_over_hugonnet": float(np.median(dba / ra)),
        "share_abs_rel_diff_gt_25pct": float(np.mean(np.abs(dba - ra) / ra > 0.25)),
    }

    for s in (2, 10):
        df[f"cell{s}"] = (np.floor(df["CenLat"] / s).astype(int).astype(str) + "_"
                          + np.floor(df["CenLon"] / s).astype(int).astype(str))
        prov[f"n_cells_{s}deg"] = int(df[f"cell{s}"].nunique())
    return df, prov


# --------------------------------------------------------------------------
# learners and CV plumbing
# --------------------------------------------------------------------------
def fit_predict(learner, Xtr, ytr, Xte, early_stopping="auto"):
    if learner == "hgb":
        m = HistGradientBoostingRegressor(random_state=0,
                                          early_stopping=early_stopping)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner == "ridge":
        p = Pipeline([("sc", StandardScaler()),
                      ("est", RidgeCV(alphas=np.logspace(-3, 4, 15)))])
        p.fit(Xtr, ytr)
        return p.predict(Xte)
    raise ValueError(learner)


def run_cv(frame, y, cols, folds, learner="hgb", early_stopping="auto"):
    X = frame[cols].to_numpy(float)
    pred = np.full(len(frame), np.nan)
    fid = np.full(len(frame), -1)
    labels = []
    for k, (tr, te, lab) in enumerate(folds):
        pred[te] = fit_predict(learner, X[tr], y[tr], X[te], early_stopping)
        fid[te] = k
        labels.append(lab)
    assert np.isfinite(pred[fid >= 0]).all()
    return pred, fid, labels


def scored(y, pred, fid, labels):
    m = fid >= 0
    out = {"pooled_r2": float(r2_score(y[m], pred[m])), "n_scored": int(m.sum())}
    fr, nm = [], []
    for k, lab in enumerate(labels):
        s = fid == k
        if s.sum() < 5 or np.std(y[s]) == 0:
            continue
        fr.append(round(float(r2_score(y[s], pred[s])), 6))
        nm.append(lab)
    out["fold_r2"] = fr
    out["fold_labels"] = nm
    out["fold_r2_mean"] = float(np.mean(fr)) if fr else float("nan")
    return out


def delta(y, pa, pb, fid, labels):
    """Paired increment of model B over model A on identical rows and folds."""
    m = fid >= 0
    base = float(r2_score(y[m], pa[m]))
    dp = float(r2_score(y[m], pb[m]) - base)
    per = []
    for k in range(len(labels)):
        s = fid == k
        if s.sum() < 5 or np.std(y[s]) == 0:
            continue
        per.append(round(float(r2_score(y[s], pb[s]) - r2_score(y[s], pa[s])), 6))
    return {
        "r2_base": base,
        "r2_full": float(r2_score(y[m], pb[m])),
        "delta_pooled": dp,
        "delta_share_of_base_residual": float(dp / (1.0 - base)),
        "delta_within_fold_mean": float(np.mean(per)) if per else float("nan"),
        "delta_within_fold": per,
        "n_folds_positive": int(sum(v > 0 for v in per)),
        "n_folds": len(per),
    }


def folds_random(n, k=10, seed=SEED):
    cv = KFold(n_splits=k, shuffle=True, random_state=seed)
    return [(tr, te, f"fold{i}")
            for i, (tr, te) in enumerate(cv.split(np.arange(n)))]


def _greedy(sizes, k):
    load = np.zeros(k, dtype=int)
    a = {}
    for g, sz in sizes.sort_values(ascending=False).items():
        j = int(np.argmin(load))
        a[str(g)] = j
        load[j] += int(sz)
    return a


def _random_assign(sizes, k, seed):
    rng = np.random.default_rng(seed)
    g = [str(x) for x in sizes.index]
    rng.shuffle(g)
    return {x: i % k for i, x in enumerate(g)}


def folds_cells(frame, col, k=10, mode="greedy", seed=7):
    sizes = frame.groupby(col).size()
    a = _greedy(sizes, k) if mode == "greedy" else _random_assign(sizes, k, seed)
    fo = frame[col].map(a).to_numpy()
    idx = np.arange(len(frame))
    return [(idx[fo != j], idx[fo == j], f"fold{j}") for j in range(k)]


def folds_loro(frame):
    idx = np.arange(len(frame))
    out = []
    for r in sorted(frame["glacier_region"].unique()):
        m = (frame["glacier_region"] == r).to_numpy()
        out.append((idx[~m], idx[m], str(r)))
    return out


def buffer_folds(frame, base_folds, radius_km):
    """Delete every training glacier within radius_km of ANY test glacier."""
    if radius_km <= 0:
        return [(tr.copy(), te.copy(), lab) for tr, te, lab in base_folds]
    rad = np.radians(frame[["CenLat", "CenLon"]].to_numpy(float))
    r = radius_km / EARTH_R_KM
    out = []
    for tr, te, lab in base_folds:
        tree = BallTree(rad[tr], metric="haversine")
        keep = np.ones(len(tr), bool)
        for i in range(0, len(te), 500):
            for h in tree.query_radius(rad[te[i:i + 500]], r=r):
                if len(h):
                    keep[h] = False
        out.append((tr[keep], te, lab))
    return out


def leak_profile(frame, folds):
    """Distance from each TEST glacier to its nearest TRAINING glacier (km)."""
    rad = np.radians(frame[["CenLat", "CenLon"]].to_numpy(float))
    d = []
    for tr, te, _ in folds:
        if len(tr) == 0 or len(te) == 0:
            continue
        t = BallTree(rad[tr], metric="haversine")
        dd, _ = t.query(rad[te], k=1)
        d.append(dd[:, 0] * EARTH_R_KM)
    d = np.concatenate(d)
    return {
        "n_test_points": int(len(d)),
        "min_km": float(d.min()),
        "p10_km": float(np.percentile(d, 10)),
        "median_km": float(np.median(d)),
        "p90_km": float(np.percentile(d, 90)),
        "share_train_neighbour_within_2km": float(np.mean(d <= 2)),
        "share_train_neighbour_within_10km": float(np.mean(d <= 10)),
        "share_train_neighbour_within_50km": float(np.mean(d <= 50)),
        "share_train_neighbour_within_100km": float(np.mean(d <= 100)),
        "mean_train_frac": float(np.mean([len(tr) for tr, _, _ in folds])
                                 / len(frame)),
    }


# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "script": "scripts/stage_a/verify_A2.1_incremental_r2_1.py",
        "git_sha": sha(),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "item_under_test": "A2.1_incremental_r2",
        "lens": "cross-validation validity",
        "input": "glacier_outputs/paper/validation/hugonnet_matched.csv",
    }

    df, prov = load()
    y = df["dmdtda"].to_numpy(float)
    res["provenance"] = prov
    n = len(df)
    print(f"[data] n={n}  regions={prov['n_regions']}  dropped "
          f"{prov['rows_in_file'] - prov['n_finite_dmdtda']} non-finite target + "
          f"{prov['n_lmax_le_zero_with_finite_target']} lmax=-9 sentinels")
    print(f"[data] dmdt/area vs dmdtda r="
          f"{prov['variable_identity_check']['corr_dmdt_over_area_km2_vs_dmdtda']:.6f}, "
          f"raw dmdt vs dmdtda r="
          f"{prov['variable_identity_check']['corr_dmdt_raw_vs_dmdtda']:.4f}")

    # ---- 2a. spatial structure and the true decorrelation length ------------
    rad = np.radians(df[["CenLat", "CenLon"]].to_numpy(float))
    tree = BallTree(rad, metric="haversine")
    dd, nb = tree.query(rad, k=2)
    nn_km = dd[:, 1] * EARTH_R_KM
    spatial = {
        "nn_median_km": float(np.median(nn_km)),
        "share_nn_within_10km": float(np.mean(nn_km <= 10)),
        "pearson_dmdtda_with_nearest_neighbour": float(
            np.corrcoef(y, y[nb[:, 1]])[0, 1]),
    }
    rng = np.random.default_rng(SEED)
    edges = [0, 2, 5, 10, 25, 50, 100, 200, 400, 800]
    samp = rng.choice(n, size=min(n, 5000), replace=False)
    prof = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx_hi = tree.query_radius(rad[samp], r=hi / EARTH_R_KM)
        idx_lo = tree.query_radius(rad[samp], r=lo / EARTH_R_KM)
        a, b = [], []
        for i, s in enumerate(samp):
            cand = np.setdiff1d(idx_hi[i], idx_lo[i])
            cand = cand[cand != s]
            if len(cand) == 0:
                continue
            j = int(cand[rng.integers(len(cand))])
            a.append(y[s])
            b.append(y[j])
        prof[f"{lo}-{hi}km"] = {
            "n_pairs": len(a),
            "pearson": float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else None}
        print(f"[pair] dmdtda corr at {lo:>4d}-{hi:<4d} km  "
              f"n={len(a):6d}  r={prof[f'{lo}-{hi}km']['pearson']}")
    spatial["dmdtda_pair_correlation_by_separation"] = prof
    res["spatial_structure"] = spatial

    # ---- 2b. leakage audit of every CV scheme -------------------------------
    f_rand = folds_random(n)
    f_b2 = folds_cells(df, "cell2", 10, "greedy")
    f_b10 = folds_cells(df, "cell10", 10, "greedy")
    f_b10r = folds_cells(df, "cell10", 10, "random", seed=7)
    f_loro = folds_loro(df)
    schemes = {
        "random10": f_rand,
        "block2deg": f_b2,
        "block10deg": f_b10,
        "buf10deg_000km": buffer_folds(df, f_b10, 0),
        "buf10deg_025km": buffer_folds(df, f_b10, 25),
        "buf10deg_050km": buffer_folds(df, f_b10, 50),
        "buf10deg_100km": buffer_folds(df, f_b10, 100),
        "buf10deg_200km": buffer_folds(df, f_b10, 200),
        "buf10deg_400km": buffer_folds(df, f_b10, 400),
        "buf10deg_100km_altfolds": buffer_folds(df, f_b10r, 100),
        "loro": f_loro,
        "loro_buf100km": buffer_folds(df, f_loro, 100),
    }
    res["leakage_audit"] = {k: leak_profile(df, v) for k, v in schemes.items()}
    print("\n[leak] scheme                  median_km_to_nearest_TRAIN  %<10km"
          "  train_frac")
    for k_, v in res["leakage_audit"].items():
        print(f"       {k_:26s} {v['median_km']:12.2f}"
              f"{100 * v['share_train_neighbour_within_10km']:10.1f}"
              f"{v['mean_train_frac']:12.3f}")

    # ---- 3/4. the model grid ------------------------------------------------
    MODELS = {"geom": GEOM, "loc": LOC, "geom_loc": GEOM + LOC,
              "geom_loc_trend": GEOM + LOC + TREND, "trend": TREND}
    grid, oof = {}, {}
    print()
    for sc, fl in schemes.items():
        for mn, cols in MODELS.items():
            p, f, lab = run_cv(df, y, cols, fl, "hgb")
            oof[(sc, "hgb", mn)] = (p, f, lab)
            grid[f"{sc}|hgb|{mn}"] = scored(y, p, f, lab)
            g = grid[f"{sc}|hgb|{mn}"]
            print(f"  {sc:26s} hgb {mn:15s} pooled={g['pooled_r2']:+.4f} "
                  f"within={g['fold_r2_mean']:+.4f}")
    for sc in ["random10", "buf10deg_100km", "buf10deg_400km", "loro"]:
        for mn in ["geom_loc", "geom_loc_trend"]:
            p, f, lab = run_cv(df, y, MODELS[mn], schemes[sc], "ridge")
            oof[(sc, "ridge", mn)] = (p, f, lab)
            grid[f"{sc}|ridge|{mn}"] = scored(y, p, f, lab)
    res["grid_pooled_r2"] = grid

    inc = {}
    for sc in schemes:
        pa, fa, lab = oof[(sc, "hgb", "geom_loc")]
        pb, fb, _ = oof[(sc, "hgb", "geom_loc_trend")]
        assert (fa == fb).all(), "fold vectors must match for a paired delta"
        inc[f"{sc}|hgb"] = delta(y, pa, pb, fa, lab)
    for sc in ["random10", "buf10deg_100km", "buf10deg_400km", "loro"]:
        pa, fa, lab = oof[(sc, "ridge", "geom_loc")]
        pb, _, _ = oof[(sc, "ridge", "geom_loc_trend")]
        inc[f"{sc}|ridge"] = delta(y, pa, pb, fa, lab)
    res["increment_trend_over_geom_loc"] = inc

    print("\n[increment] scheme                delta_pooled  share_resid  "
          "within_fold  folds+")
    for k_, v in inc.items():
        print(f"            {k_:28s} {v['delta_pooled']:+.4f}"
              f"{100 * v['delta_share_of_base_residual']:11.2f}%"
              f"{v['delta_within_fold_mean']:+13.4f}  "
              f"{v['n_folds_positive']}/{v['n_folds']}")

    # ---- monotonicity, as literally claimed --------------------------------
    ladder = ["random10", "block2deg", "block10deg", "buf10deg_100km", "loro"]
    seq = [inc[f"{s}|hgb"]["delta_pooled"] for s in ladder]
    shr = [inc[f"{s}|hgb"]["delta_share_of_base_residual"] for s in ladder]
    radii = ["buf10deg_000km", "buf10deg_025km", "buf10deg_050km",
             "buf10deg_100km", "buf10deg_200km", "buf10deg_400km"]
    rseq = [inc[f"{s}|hgb"]["delta_pooled"] for s in radii]
    res["monotonicity_check"] = {
        "ladder": ladder,
        "delta_pooled_sequence": seq,
        "share_of_residual_sequence": shr,
        "ladder_is_monotone_increasing_pooled": bool(
            all(b > a for a, b in zip(seq, seq[1:]))),
        "ladder_is_monotone_increasing_share": bool(
            all(b > a for a, b in zip(shr, shr[1:]))),
        "n_decreases_in_ladder_pooled": int(sum(b <= a for a, b in zip(seq, seq[1:]))),
        "buffer_radii_km": [0, 25, 50, 100, 200, 400],
        "delta_pooled_vs_buffer_radius": rseq,
        "delta_is_monotone_in_buffer_radius": bool(
            all(b > a for a, b in zip(rseq, rseq[1:]))),
        "argmax_buffer_radius_km": [0, 25, 50, 100, 200, 400][int(np.argmax(rseq))],
    }

    # ---- 5a. decompose the trend into spatial field + glacier anomaly -------
    cm = df.groupby("cell2")["frac_area_change_pct_yr"].transform("mean").to_numpy()
    df["trend_cellmean2"] = cm
    df["trend_anom2"] = df["frac_area_change_pct_yr"].to_numpy() - cm
    res["trend_variance_split"] = {
        "share_of_trend_variance_between_2deg_cells": float(
            np.var(cm, ddof=0) / np.var(df["frac_area_change_pct_yr"], ddof=0)),
        "corr_trend_cellmean_with_dmdtda": float(np.corrcoef(cm, y)[0, 1]),
        "corr_trend_anomaly_with_dmdtda": float(
            np.corrcoef(df["trend_anom2"], y)[0, 1]),
    }
    dec = {}
    print()
    for sc in ["random10", "buf10deg_100km", "buf10deg_400km", "loro"]:
        pa, fa, lab = oof[(sc, "hgb", "geom_loc")]
        for tag, extra in [("cellmean_only", ["trend_cellmean2"]),
                           ("anomaly_only", ["trend_anom2"]),
                           ("both", ["trend_cellmean2", "trend_anom2"])]:
            pb, fb, _ = run_cv(df, y, GEOM + LOC + extra, schemes[sc], "hgb")
            assert (fa == fb).all()
            dec[f"{sc}|{tag}"] = delta(y, pa, pb, fa, lab)
            print(f"  [decomp] {sc:18s} {tag:14s} "
                  f"delta={dec[f'{sc}|{tag}']['delta_pooled']:+.4f}")
    res["trend_decomposition"] = dec

    # ---- 5b. THE DECISIVE PLACEBO: permute the trend WITHIN spatial groups --
    def permute_within(frame, gcol, rgen):
        v = frame["frac_area_change_pct_yr"].to_numpy().copy()
        g = frame[gcol].to_numpy()
        order = np.argsort(g, kind="stable")
        gs = g[order]
        bounds = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            sl = order[a:b]
            v[sl] = v[rgen.permutation(sl)]
        return v

    NPERM = 6
    perm = {}
    print()
    for sc, gcol, gname in [("buf10deg_100km", "cell2", "within_2deg_cell"),
                            ("buf10deg_100km", "glacier_region", "within_region"),
                            ("loro", "cell2", "within_2deg_cell"),
                            ("random10", "cell2", "within_2deg_cell")]:
        pa, fa, lab = oof[(sc, "hgb", "geom_loc")]
        base = float(r2_score(y[fa >= 0], pa[fa >= 0]))
        ds = []
        rgen = np.random.default_rng(1234)
        tmp = df.copy()
        for _ in range(NPERM):
            tmp["frac_area_change_pct_yr"] = permute_within(df, gcol, rgen)
            pb, fb, _ = run_cv(tmp, y, GEOM + LOC + TREND, schemes[sc], "hgb")
            ds.append(float(r2_score(y[fa >= 0], pb[fa >= 0]) - base))
        obs = inc[f"{sc}|hgb"]["delta_pooled"]
        perm[f"{sc}|{gname}"] = {
            "observed_delta": obs,
            "permuted_deltas": [round(v, 6) for v in ds],
            "permuted_mean": float(np.mean(ds)),
            "permuted_sd": float(np.std(ds, ddof=1)),
            "excess_over_permuted_mean": float(obs - np.mean(ds)),
            "share_of_observed_delta_reproduced_by_permutation": (
                float(np.mean(ds) / obs) if obs != 0 else None),
            "n_perm_ge_observed": int(sum(d >= obs for d in ds)),
            "n_perm": NPERM,
            "note": ("the permutation preserves the trend's spatial field at the "
                     f"{gname} scale and destroys ONLY the glacier-level "
                     "pairing; if the observed delta is reproduced by this null "
                     "the increment is a smuggled coordinate, not area "
                     "information"),
        }
        print(f"  [perm] {sc:18s} {gname:18s} observed={obs:+.4f}  "
              f"null={np.mean(ds):+.4f} +/- {np.std(ds, ddof=1):.4f}")
    res["within_group_permutation_null"] = perm

    # ---- 6. sensitivity: HGB capacity / early stopping ----------------------
    sens = {}
    for sc in ["random10", "buf10deg_100km", "loro"]:
        pa, fa, lab = run_cv(df, y, GEOM + LOC, schemes[sc], "hgb",
                             early_stopping=False)
        pb, _, _ = run_cv(df, y, GEOM + LOC + TREND, schemes[sc], "hgb",
                          early_stopping=False)
        sens[f"{sc}|hgb_no_early_stopping"] = delta(y, pa, pb, fa, lab)
        print(f"  [sens] {sc:18s} no-early-stop base="
              f"{sens[f'{sc}|hgb_no_early_stopping']['r2_base']:+.4f} delta="
              f"{sens[f'{sc}|hgb_no_early_stopping']['delta_pooled']:+.4f}")
    res["sensitivity"] = sens

    # ---- 7. leave-one-region-out detail ------------------------------------
    pa, fa, lab = oof[("loro", "hgb", "geom_loc")]
    pb, _, _ = oof[("loro", "hgb", "geom_loc_trend")]
    per_region = {}
    for k, r in enumerate(lab):
        m = fa == k
        if m.sum() < 5 or np.std(y[m]) == 0:
            per_region[r] = {"n": int(m.sum()), "skipped": True}
            continue
        per_region[r] = {
            "n": int(m.sum()),
            "within_r2_geom_loc": float(r2_score(y[m], pa[m])),
            "within_r2_geom_loc_trend": float(r2_score(y[m], pb[m])),
            "within_delta": float(r2_score(y[m], pb[m]) - r2_score(y[m], pa[m])),
        }
    res["loro_per_region"] = per_region

    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"\n[write] {OUT}  ({res['runtime_s']} s)")


if __name__ == "__main__":
    main()
