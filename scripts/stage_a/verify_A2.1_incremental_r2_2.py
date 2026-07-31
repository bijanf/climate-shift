#!/usr/bin/env python3
"""Adversarial verification of Stage A item A2.1 (incremental R^2).

LENS: MODEL COMPARISON FAIRNESS.

The result under test asserts that cross-validated R^2 against Hugonnet
specific mass balance (dmdtda) from static geometry + location is ~0.559
(prof1 claimed 0.562) and that adding the per-glacier fractional area trend
leaves it at ~0.561 (prof1 claimed 0.561), i.e. delta R^2 ~ 0.

I do NOT re-read their code's numbers.  I rebuild the design matrix, the
folds, the learners and the increment from the CSV, and then I attack the
comparison itself:

  F1  Are both models fit on IDENTICAL rows?  (hash the row index)
  F2  Are both models scored on IDENTICAL folds?  (hash the fold vector)
  F3  Is the preprocessing identical, and does it matter?
  F4  Is the delta stable, or is +0.0022 a single-seed artefact?
      -> 5 independent repetitions of 10-fold CV, paired deltas.
  F5  Is the delta CI honest?  Their bootstrap holds the out-of-fold
      predictions FIXED and resamples rows, so it captures only sampling
      noise in the *evaluation*, not fold-assignment or learner noise.
      -> analytic cluster-robust paired interval on e_A^2 - e_B^2 at three
         cluster scales, plus the repeated-CV spread.
  F6  Is the area-change predictor entered in a form that could carry
      information?  -> capacity sweep (default HGB vs a high-capacity HGB
      with early stopping off), a richer area-change block, and a
      quantile-transformed / spline linear learner.
  F7  Is "zero increment" a property of the data or of a saturated learner
      that already holds a fine-grained map?  -> permutation test on the
      trend column inside the full model.
  F8  Does the 8-row lmax=-9 drop matter?  -> rerun keeping n = 24,941 with
      lmax = NaN (HGB is natively NaN-aware).
  F9  Is lat/lon-only power large-scale climate structure or fine-scale
      autocorrelation?  -> smooth separable spatial model and smooth 2-D
      tensor spatial model vs kNN, under random and blocked CV.
  F10 Within-region association done properly (per-region Spearman, not
      Spearman-of-region-demeaned-values).

Output: glacier_outputs/stage_a/verify_A2.1_incremental_r2_2.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)
from sklearn.compose import ColumnTransformer

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_A2.1_incremental_r2_2.json"

SEED = 42
GEOM = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
        "elevation_median_m", "log10_area_km2"]
LOC = ["CenLat", "CenLon"]
TREND = ["frac_area_change_pct_yr"]
# a deliberately GENEROUS area-change block: everything the area record knows
TREND_RICH = ["frac_area_change_pct_yr", "retreat_rate_km2_per_year",
              "retreat_r2", "log_area_ratio_1990_2024", "n_years_clean"]


def sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def h(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()[:16]


# ---------------------------------------------------------------- data
def build():
    raw = pd.read_csv(MATCHED, low_memory=False)
    prov = {"rows_in_file": int(len(raw)),
            "unique_glac_id": int(raw.glac_id.nunique()),
            "unique_rgiid": int(raw.rgiid.nunique()),
            "period_values": sorted(raw.period.astype(str).unique().tolist()),
            "n_finite_dmdtda": int(np.isfinite(raw.dmdtda).sum())}

    d = raw.copy()
    d["elev_range_m"] = d.elevation_max_m - d.elevation_min_m
    d["bahr_thickness_m"] = 1000.0 * 0.034 * d.db_area_km2 ** 0.375
    d["log10_area_km2"] = np.log10(d.db_area_km2)
    d["frac_area_change_pct_yr"] = d.retreat_rate_km2_per_year / d.db_area_km2 * 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        d["log_area_ratio_1990_2024"] = np.log(d.ice_area_2024 / d.ice_area_1990)
    d["log_area_ratio_1990_2024"] = d["log_area_ratio_1990_2024"].replace(
        [np.inf, -np.inf], np.nan)

    # sentinel audit across every predictor actually used
    prov["sentinels"] = {
        "lmax_m_le0": int((d.lmax_m <= 0).sum()),
        "lmax_m_values_le0": sorted(pd.unique(d.loc[d.lmax_m <= 0, "lmax_m"]).tolist()),
        "slope_deg_eq0": int((d.slope_deg == 0).sum()),
        "elevation_min_m_eq0": int((d.elevation_min_m == 0).sum()),
        "elev_range_le0": int((d.elev_range_m <= 0).sum()),
        "aspect_deg_lt0": int((d.aspect_deg < 0).sum()),
        "db_area_km2_min": float(d.db_area_km2.min()),
        "log_area_ratio_nonfinite": int((~np.isfinite(d.log_area_ratio_1990_2024)).sum()),
    }

    d["lmax_clean"] = d.lmax_m.where(d.lmax_m > 0, np.nan)

    fin = np.isfinite(d.dmdtda)
    # THEIR sample: lmax sentinel -> NaN -> dropped
    base_cols = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_clean",
                 "elevation_median_m", "log10_area_km2", "CenLat", "CenLon",
                 "frac_area_change_pct_yr"]
    ok = np.isfinite(d[base_cols].to_numpy(float)).all(axis=1)
    prov["n_their_sample"] = int((fin & ok).sum())
    prov["n_keeping_lmax_sentinels"] = int(fin.sum())
    prov["n_dropped_by_lmax_sentinel"] = int((fin & ~ok).sum())

    df = d.loc[fin & ok].copy().reset_index(drop=True)
    df["lmax_m"] = df["lmax_clean"]
    for s in (2, 10):
        df[f"cell{s}"] = (np.floor(df.CenLat / s).astype(int).astype(str) + "_"
                          + np.floor(df.CenLon / s).astype(int).astype(str))
    prov["n_cells_2deg"] = int(df.cell2.nunique())
    prov["n_cells_10deg"] = int(df.cell10.nunique())
    prov["n_regions"] = int(df.glacier_region.nunique())
    prov["row_id_sha_glac_id"] = h(np.sort(df.glac_id.to_numpy().astype("U32")))

    # the alternative sample that KEEPS the 8 sentinels as NaN (n=24941)
    dfk = d.loc[fin].copy().reset_index(drop=True)
    dfk["lmax_m"] = dfk["lmax_clean"]
    for s in (2, 10):
        dfk[f"cell{s}"] = (np.floor(dfk.CenLat / s).astype(int).astype(str) + "_"
                           + np.floor(dfk.CenLon / s).astype(int).astype(str))
    return df, dfk, prov


# ------------------------------------------------------------- learners
def learner(name):
    if name == "hgb":
        return HistGradientBoostingRegressor(random_state=0)
    if name == "hgb_big":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                             max_leaf_nodes=63, l2_regularization=1.0,
                                             early_stopping=False, random_state=0)
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 4, 15))
    raise ValueError(name)


def pipe(name, num_cols, use_region=False):
    blocks = []
    if num_cols:
        if name == "ridge_spline":
            blocks.append(("num", Pipeline([
                ("q", QuantileTransformer(output_distribution="normal",
                                          n_quantiles=1000, random_state=0)),
                ("sp", SplineTransformer(n_knots=8, degree=3,
                                         include_bias=False)),
            ]), num_cols))
        elif name.startswith("hgb"):
            # trees are scale-invariant AND natively NaN-aware; StandardScaler
            # would reject the NaNs in the generous area-change block
            blocks.append(("num", "passthrough", num_cols))
        else:
            blocks.append(("num", StandardScaler(), num_cols))
    if use_region:
        blocks.append(("reg", OneHotEncoder(handle_unknown="ignore",
                                            sparse_output=False), ["glacier_region"]))
    est = RidgeCV(alphas=np.logspace(-3, 4, 15)) if name == "ridge_spline" else learner(name)
    return Pipeline([("prep", ColumnTransformer(blocks)), ("est", est)])


# ------------------------------------------------------------- CV folds
def folds(scheme, df, seed=SEED):
    idx = np.arange(len(df))
    if scheme == "random10":
        return list(KFold(10, shuffle=True, random_state=seed).split(idx))
    if scheme in ("block2deg", "block10deg"):
        g = df["cell2" if scheme == "block2deg" else "cell10"].to_numpy()
        try:
            return list(GroupKFold(10, shuffle=True, random_state=seed).split(idx, groups=g))
        except TypeError:
            return list(GroupKFold(10).split(idx, groups=g))
    if scheme == "loro":
        return [(idx[(df.glacier_region != r).to_numpy()],
                 idx[(df.glacier_region == r).to_numpy()])
                for r in sorted(df.glacier_region.unique())]
    raise ValueError(scheme)


def oof(df, y, cols, lname, sp, use_region=False):
    p = np.full(len(df), np.nan)
    f = np.full(len(df), -1)
    for k, (tr, te) in enumerate(sp):
        m = pipe(lname, cols, use_region)
        m.fit(df.iloc[tr], y[tr])
        p[te] = m.predict(df.iloc[te])
        f[te] = k
    assert np.isfinite(p).all()
    return p, f


# --------------------------------------------------- paired delta stats
def paired_delta(y, pa, pb, cluster):
    """delta R^2 = (SSE_A - SSE_B)/SST, with a cluster-robust interval on the
    paired per-row quantity e_A^2 - e_B^2.  Denominator SST is common to both
    models and is treated as fixed (it is, given the rows)."""
    ea2 = (y - pa) ** 2
    eb2 = (y - pb) ** 2
    d = ea2 - eb2
    sst = float(np.sum((y - y.mean()) ** 2))
    delta = float(d.sum() / sst)
    uniq, inv = np.unique(cluster, return_inverse=True)
    G = len(uniq)
    S = np.bincount(inv, weights=d, minlength=G)          # per-cluster sums
    Sbar = S.mean()
    var_sum = G / max(G - 1, 1) * np.sum((S - Sbar) ** 2)  # cluster-robust
    se = float(np.sqrt(var_sum) / sst)
    tcrit = float(stats.t.ppf(0.975, max(G - 1, 1)))
    return {"delta_r2": delta, "cluster_se": se, "n_clusters": int(G),
            "ci95": [delta - tcrit * se, delta + tcrit * se]}


def per_fold_delta(y, pa, pb, f):
    out = []
    for k in np.unique(f):
        m = f == k
        if m.sum() < 5 or np.std(y[m]) == 0:
            continue
        out.append(float(r2_score(y[m], pb[m]) - r2_score(y[m], pa[m])))
    return out


def main():
    t0 = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = {"script": "scripts/stage_a/verify_A2.1_incremental_r2_2.py",
           "git_sha": sha(),
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "input": str(MATCHED.relative_to(ROOT)),
           "target": "dmdtda (specific mass balance, m w.e. yr^-1)"}

    df, dfk, prov = build()
    res["provenance"] = prov
    y = df.dmdtda.to_numpy(float)
    print(f"[F1] n = {len(df)}  (keeping lmax sentinels would give {prov['n_keeping_lmax_sentinels']})")
    print(f"[F1] rows are a COMMON sample: every model below is fit on the same "
          f"{len(df)} rows, including the trend-free ones.")

    # ---------------- F2: fold identity ----------------------------------
    sp42 = folds("random10", df)
    fvec = np.full(len(df), -1)
    for k, (_, te) in enumerate(sp42):
        fvec[te] = k
    res["F2_fold_identity"] = {
        "fold_vector_sha": h(fvec),
        "fold_sizes": np.bincount(fvec).tolist(),
        "note": ("folds depend only on n and seed, not on the predictor set, so "
                 "both models in every increment are scored on byte-identical folds; "
                 "verified by hashing the fold vector"),
    }

    # ---------------- F3/F4: reproduce + seed stability -------------------
    main_block = {}
    for lname in ["hgb", "hgb_big", "ridge", "ridge_spline"]:
        pa, fa = oof(df, y, GEOM + LOC, lname, sp42)
        pb, fb = oof(df, y, GEOM + LOC + TREND, lname, sp42)
        assert (fa == fb).all()
        pd_ = paired_delta(y, pa, pb, df.cell2.to_numpy())
        pd10 = paired_delta(y, pa, pb, df.cell10.to_numpy())
        pdr = paired_delta(y, pa, pb, df.glacier_region.to_numpy())
        main_block[lname] = {
            "r2_geom_loc": float(r2_score(y, pa)),
            "r2_geom_loc_trend": float(r2_score(y, pb)),
            "delta_r2": pd_["delta_r2"],
            "ci95_cluster2deg": pd_["ci95"],
            "ci95_cluster10deg": pd10["ci95"],
            "ci95_cluster_region": pdr["ci95"],
            "per_fold_delta": per_fold_delta(y, pa, pb, fa),
        }
        print(f"[F3] random10 {lname:12s} geom_loc={main_block[lname]['r2_geom_loc']:+.4f} "
              f"+trend={main_block[lname]['r2_geom_loc_trend']:+.4f} "
              f"delta={pd_['delta_r2']:+.4f} CI2deg={pd_['ci95'][0]:+.4f},{pd_['ci95'][1]:+.4f}")
    res["F3_random10_by_learner"] = main_block

    # repeated CV: 5 independent 10-fold repetitions, HGB default
    reps = []
    for s in [42, 0, 1, 2, 3]:
        sp = folds("random10", df, seed=s)
        pa, fa = oof(df, y, GEOM + LOC, "hgb", sp)
        pb, fb = oof(df, y, GEOM + LOC + TREND, "hgb", sp)
        reps.append({"seed": s, "r2_geom_loc": float(r2_score(y, pa)),
                     "r2_geom_loc_trend": float(r2_score(y, pb)),
                     "delta_r2": float(r2_score(y, pb) - r2_score(y, pa))})
        print(f"[F4] seed {s:3d} geom_loc={reps[-1]['r2_geom_loc']:+.4f} "
              f"delta={reps[-1]['delta_r2']:+.4f}")
    dl = np.array([r["delta_r2"] for r in reps])
    bl = np.array([r["r2_geom_loc"] for r in reps])
    res["F4_repeated_cv"] = {
        "reps": reps,
        "r2_geom_loc_mean": float(bl.mean()), "r2_geom_loc_sd": float(bl.std(ddof=1)),
        "delta_mean": float(dl.mean()), "delta_sd": float(dl.std(ddof=1)),
        "delta_min": float(dl.min()), "delta_max": float(dl.max()),
        "n_reps_positive": int((dl > 0).sum()),
    }

    # ---------------- F6: richer area-change block ------------------------
    # log_area_ratio has missingness; use a NaN-tolerant learner and record it
    rich_cols = TREND_RICH
    nan_rich = int((~np.isfinite(df[rich_cols].to_numpy(float))).any(axis=1).sum())
    pa, fa = oof(df, y, GEOM + LOC, "hgb", sp42)
    pr, fr = oof(df, y, GEOM + LOC + rich_cols, "hgb", sp42)
    prd = paired_delta(y, pa, pr, df.cell2.to_numpy())
    res["F6_rich_area_block"] = {
        "columns": rich_cols,
        "rows_with_any_nan_in_rich_block": nan_rich,
        "note": ("HistGradientBoosting is natively NaN-aware, so the rich block is "
                 "entered without imputation; its missingness pattern is itself a "
                 "potential information channel and is reported here"),
        "r2_geom_loc": float(r2_score(y, pa)),
        "r2_geom_loc_richtrend": float(r2_score(y, pr)),
        "delta_r2": prd["delta_r2"], "ci95_cluster2deg": prd["ci95"],
    }
    print(f"[F6] rich area block delta = {prd['delta_r2']:+.4f} "
          f"CI {prd['ci95'][0]:+.4f},{prd['ci95'][1]:+.4f}  (nan rows {nan_rich})")

    # missingness-only control: does the NaN pattern alone predict?
    miss = (~np.isfinite(df["log_area_ratio_1990_2024"].to_numpy(float))).astype(float)
    dfm = df.copy(); dfm["miss_area_ratio"] = miss
    pm, _ = oof(dfm, y, GEOM + LOC + ["miss_area_ratio"], "hgb", sp42)
    res["F6_rich_area_block"]["r2_geom_loc_plus_missingness_indicator_only"] = float(
        r2_score(y, pm))

    # ---------------- F7: permutation test on the trend column ------------
    rng = np.random.default_rng(SEED)
    perm_deltas = []
    for i in range(20):
        dfp = df.copy()
        dfp["frac_area_change_pct_yr"] = rng.permutation(
            df.frac_area_change_pct_yr.to_numpy())
        pp, _ = oof(dfp, y, GEOM + LOC + TREND, "hgb", sp42)
        perm_deltas.append(float(r2_score(y, pp) - r2_score(y, pa)))
    pdv = np.array(perm_deltas)
    obs = main_block["hgb"]["delta_r2"]
    res["F7_permutation_null"] = {
        "n_permutations": len(pdv),
        "null_delta_mean": float(pdv.mean()), "null_delta_sd": float(pdv.std(ddof=1)),
        "null_delta_q025": float(np.percentile(pdv, 2.5)),
        "null_delta_q975": float(np.percentile(pdv, 97.5)),
        "observed_delta": obs,
        "p_one_sided": float((np.sum(pdv >= obs) + 1) / (len(pdv) + 1)),
        "note": ("null = the SAME model with the trend column shuffled; this "
                 "isolates the cost of handing HGB one extra pure-noise column, "
                 "which is the correct baseline for a delta of +0.002"),
    }
    print(f"[F7] permuted-trend delta null mean={pdv.mean():+.4f} sd={pdv.std(ddof=1):.4f} "
          f"observed={obs:+.4f} p={res['F7_permutation_null']['p_one_sided']:.3f}")

    # ---------------- F8: keep the 8 lmax sentinels (n = 24941) ------------
    yk = dfk.dmdtda.to_numpy(float)
    spk = folds("random10", dfk)
    pak, _ = oof(dfk, yk, GEOM + LOC, "hgb", spk)
    pbk, _ = oof(dfk, yk, GEOM + LOC + TREND, "hgb", spk)
    res["F8_n24941_lmax_nan_kept"] = {
        "n": int(len(dfk)),
        "r2_geom_loc": float(r2_score(yk, pak)),
        "r2_geom_loc_trend": float(r2_score(yk, pbk)),
        "delta_r2": float(r2_score(yk, pbk) - r2_score(yk, pak)),
    }
    print(f"[F8] n=24941 geom_loc={res['F8_n24941_lmax_nan_kept']['r2_geom_loc']:+.4f} "
          f"delta={res['F8_n24941_lmax_nan_kept']['delta_r2']:+.4f}")

    # ---------------- F5/F9: all schemes, key models ----------------------
    schemes = ["random10", "block2deg", "block10deg", "loro"]
    grid = {}
    inc = {}
    for scheme in schemes:
        sp = folds(scheme, df)
        store = {}
        for tag, cols, lname, ureg in [
            ("geom_loc|hgb", GEOM + LOC, "hgb", False),
            ("geom_loc_trend|hgb", GEOM + LOC + TREND, "hgb", False),
            ("loc|hgb", LOC, "hgb", False),
            ("geom|hgb", GEOM, "hgb", False),
            ("trend|hgb", TREND, "hgb", False),
            ("region|hgb", [], "hgb", True),
            ("region_trend|hgb", TREND, "hgb", True),
            ("geom_loc|ridge_spline", GEOM + LOC, "ridge_spline", False),
            ("geom_loc_trend|ridge_spline", GEOM + LOC + TREND, "ridge_spline", False),
        ]:
            p, f = oof(df, y, cols, lname, sp, ureg)
            store[tag] = (p, f)
            fold_r2 = [float(r2_score(y[f == k], p[f == k]))
                       for k in np.unique(f) if (f == k).sum() >= 5]
            grid[f"{scheme}|{tag}"] = {"pooled_r2": float(r2_score(y, p)),
                                       "fold_r2_mean": float(np.mean(fold_r2))}
            print(f"  [{scheme:10s}] {tag:28s} pooled={grid[f'{scheme}|{tag}']['pooled_r2']:+.4f}")
        for base, full, note in [
            ("geom_loc|hgb", "geom_loc_trend|hgb", "trend over geom+loc, HGB"),
            ("geom_loc|ridge_spline", "geom_loc_trend|ridge_spline",
             "trend over geom+loc, quantile+spline ridge"),
            ("region|hgb", "region_trend|hgb", "trend over region FE, HGB"),
            ("loc|hgb", "geom_loc|hgb", "geometry over location, HGB"),
        ]:
            pa_, fa_ = store[base]; pb_, fb_ = store[full]
            assert (fa_ == fb_).all(), "fold mismatch"
            r = paired_delta(y, pa_, pb_, df.cell2.to_numpy())
            r["ci95_cluster10deg"] = paired_delta(y, pa_, pb_, df.cell10.to_numpy())["ci95"]
            r["note"] = note
            r["per_fold"] = per_fold_delta(y, pa_, pb_, fa_)
            r["n_folds_positive"] = int(sum(v > 0 for v in r["per_fold"]))
            inc[f"{scheme}|{full}_minus_{base}"] = r

        # spatial controls under this scheme (skip loro: no spatial neighbours)
        if scheme != "loro":
            for k_nb in (5, 25):
                p = np.full(len(df), np.nan)
                for tr, te in sp:
                    mdl = Pipeline([("s", StandardScaler()),
                                    ("k", KNeighborsRegressor(n_neighbors=k_nb))])
                    mdl.fit(df.iloc[tr][LOC], y[tr])
                    p[te] = mdl.predict(df.iloc[te][LOC])
                grid[f"{scheme}|knn{k_nb}_latlon"] = {"pooled_r2": float(r2_score(y, p))}
            # SMOOTH spatial models: how much is large-scale climate structure?
            for nk, tag in [(4, "smooth4"), (8, "smooth8"), (16, "smooth16")]:
                p = np.full(len(df), np.nan)
                for tr, te in sp:
                    mdl = Pipeline([
                        ("sp", SplineTransformer(n_knots=nk, degree=3, include_bias=False)),
                        ("r", RidgeCV(alphas=np.logspace(-3, 4, 15)))])
                    mdl.fit(df.iloc[tr][LOC], y[tr])
                    p[te] = mdl.predict(df.iloc[te][LOC])
                grid[f"{scheme}|additive_spline_latlon_{tag}"] = {
                    "pooled_r2": float(r2_score(y, p))}
    res["F5_grid"] = grid
    res["F5_increments"] = inc

    # ---------------- F9b: how fine is the spatial structure? -------------
    # nearest-neighbour separation and NN correlation of dmdtda
    from sklearn.neighbors import NearestNeighbors
    latlon = np.radians(df[["CenLat", "CenLon"]].to_numpy(float))
    nn = NearestNeighbors(n_neighbors=2, metric="haversine").fit(latlon)
    dist, ind = nn.kneighbors(latlon)
    dkm = dist[:, 1] * 6371.0
    ynn = y[ind[:, 1]]
    res["F9_spatial_scale"] = {
        "nn_distance_km_median": float(np.median(dkm)),
        "nn_distance_km_p10": float(np.percentile(dkm, 10)),
        "nn_distance_km_p90": float(np.percentile(dkm, 90)),
        "pearson_dmdtda_with_nearest_neighbour": float(np.corrcoef(y, ynn)[0, 1]),
        "note": ("if median nearest-neighbour separation is a few km and the "
                 "neighbour correlation is high, random k-fold necessarily leaks: "
                 "almost every test glacier has a near-touching training twin"),
    }
    print(f"[F9] median NN separation {np.median(dkm):.2f} km, "
          f"NN correlation of dmdtda = {np.corrcoef(y, ynn)[0, 1]:.4f}")

    # ---------------- F10: within-region association, done properly -------
    from scipy.stats import pearsonr, spearmanr
    t = df.frac_area_change_pct_yr.to_numpy(float)
    per_region = {}
    ws, n_tot = 0.0, 0
    for r_, g in df.groupby("glacier_region"):
        if len(g) < 30:
            per_region[str(r_)] = {"n": int(len(g)), "spearman": None}
            continue
        rho = float(spearmanr(g.frac_area_change_pct_yr, g.dmdtda)[0])
        per_region[str(r_)] = {"n": int(len(g)), "spearman": rho}
        ws += rho * len(g); n_tot += len(g)
    regmean_y = df.groupby("glacier_region").dmdtda.transform("mean").to_numpy()
    regmean_t = df.groupby("glacier_region").frac_area_change_pct_yr.transform("mean").to_numpy()
    cellmean_y = df.groupby("cell2").dmdtda.transform("mean").to_numpy()
    cellmean_t = df.groupby("cell2").frac_area_change_pct_yr.transform("mean").to_numpy()
    res["F10_within_region"] = {
        "raw_spearman": float(spearmanr(t, y)[0]),
        "raw_pearson": float(pearsonr(t, y)[0]),
        "raw_pearson_r2": float(pearsonr(t, y)[0] ** 2),
        "spearman_of_region_demeaned_values": float(spearmanr(t - regmean_t, y - regmean_y)[0]),
        "size_weighted_mean_within_region_spearman": float(ws / n_tot),
        "per_region_spearman": per_region,
        "pearson_within_region_demeaned": float(pearsonr(t - regmean_t, y - regmean_y)[0]),
        "pearson_within_2deg_cell_demeaned": float(pearsonr(t - cellmean_t, y - cellmean_y)[0]),
        "spearman_within_2deg_cell_demeaned": float(spearmanr(t - cellmean_t, y - cellmean_y)[0]),
        "between_region_share_of_dmdtda_variance": float(r2_score(y, regmean_y)),
        "between_2deg_cell_share_of_dmdtda_variance": float(r2_score(y, cellmean_y)),
    }
    print(f"[F10] raw rho={res['F10_within_region']['raw_spearman']:.4f}; "
          f"size-weighted within-region rho="
          f"{res['F10_within_region']['size_weighted_mean_within_region_spearman']:.4f}; "
          f"rho of region-demeaned values="
          f"{res['F10_within_region']['spearman_of_region_demeaned_values']:.4f}")

    # ---------------- headline ------------------------------------------
    g = lambda k: grid[k]["pooled_r2"]
    res["headline"] = {
        "n": int(len(df)),
        "random10_hgb_geom_loc": g("random10|geom_loc|hgb"),
        "random10_hgb_geom_loc_trend": g("random10|geom_loc_trend|hgb"),
        "delta_hgb_random10": inc["random10|geom_loc_trend|hgb_minus_geom_loc|hgb"]["delta_r2"],
        "delta_hgb_random10_ci95_2deg": inc["random10|geom_loc_trend|hgb_minus_geom_loc|hgb"]["ci95"],
        "delta_hgb_random10_ci95_10deg": inc["random10|geom_loc_trend|hgb_minus_geom_loc|hgb"]["ci95_cluster10deg"],
        "delta_across_5_cv_seeds_mean": res["F4_repeated_cv"]["delta_mean"],
        "delta_across_5_cv_seeds_sd": res["F4_repeated_cv"]["delta_sd"],
        "random10_hgb_loc_only": g("random10|loc|hgb"),
        "random10_knn5_latlon": g("random10|knn5_latlon"),
        "random10_additive_spline_latlon_smooth8": g("random10|additive_spline_latlon_smooth8"),
        "block10deg_hgb_geom_loc": g("block10deg|geom_loc|hgb"),
        "loro_hgb_geom_loc": g("loro|geom_loc|hgb"),
        "random10_ridge_spline_geom_loc": g("random10|geom_loc|ridge_spline"),
        "delta_ridge_spline_random10": inc[
            "random10|geom_loc_trend|ridge_spline_minus_geom_loc|ridge_spline"]["delta_r2"],
        "delta_ridge_spline_random10_ci95": inc[
            "random10|geom_loc_trend|ridge_spline_minus_geom_loc|ridge_spline"]["ci95"],
    }
    addendum(df, y, res)
    measurement_error_block(df, y, res)

    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=2))
    print("\n=== HEADLINE ===")
    for k, v in res["headline"].items():
        print(f"  {k:44s} {v}")
    print(f"wrote {OUT}")


# ======================================================================
# ADDENDUM
#   F11  specification sweep: what range of numbers can a hostile referee
#        get from "static geometry plus location"?  prof1 named FIVE
#        geometry variables (Bahr H, slope, elevation range, L_max, median
#        elevation) and did NOT name log10(area); the result under test
#        added log10(area) as a sixth.  Also sweep fold count and learner.
#   F12  mediation / collinearity: how much of the area trend is itself
#        predictable from geometry + location?  If the conditioning set
#        already reconstructs the trend, a null increment is arithmetic,
#        not evidence about the area record.
# ======================================================================
GEOM5 = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
         "elevation_median_m"]          # prof1's literal list


def addendum(df, y, res):
    from sklearn.ensemble import RandomForestRegressor

    sweep = {}
    for gname, gcols in [("geom5_prof1_literal", GEOM5),
                         ("geom6_with_log10area", GEOM)]:
        for nf in (5, 10, 20):
            sp = list(KFold(nf, shuffle=True, random_state=SEED).split(np.arange(len(df))))
            pa, fa = oof(df, y, gcols + LOC, "hgb", sp)
            pb, fb = oof(df, y, gcols + LOC + TREND, "hgb", sp)
            k = f"hgb|{gname}|kfold{nf}"
            sweep[k] = {"r2_geom_loc": float(r2_score(y, pa)),
                        "r2_geom_loc_trend": float(r2_score(y, pb)),
                        "delta_r2": float(r2_score(y, pb) - r2_score(y, pa))}
            print(f"[F11] {k:38s} {sweep[k]['r2_geom_loc']:+.4f} "
                  f"delta={sweep[k]['delta_r2']:+.4f}")
    sp = folds("random10", df)
    for lab, est in [("rf200", RandomForestRegressor(n_estimators=200, n_jobs=-1,
                                                     random_state=0, min_samples_leaf=2))]:
        pa = np.full(len(df), np.nan); pb = np.full(len(df), np.nan)
        for tr, te in sp:
            A = est.fit(df.iloc[tr][GEOM + LOC], y[tr]); pa[te] = A.predict(df.iloc[te][GEOM + LOC])
            B = est.fit(df.iloc[tr][GEOM + LOC + TREND], y[tr])
            pb[te] = B.predict(df.iloc[te][GEOM + LOC + TREND])
        sweep[f"{lab}|geom6|kfold10"] = {
            "r2_geom_loc": float(r2_score(y, pa)),
            "r2_geom_loc_trend": float(r2_score(y, pb)),
            "delta_r2": float(r2_score(y, pb) - r2_score(y, pa))}
        print(f"[F11] {lab} geom6 kfold10 {sweep[f'{lab}|geom6|kfold10']['r2_geom_loc']:+.4f} "
              f"delta={sweep[f'{lab}|geom6|kfold10']['delta_r2']:+.4f}")
    vals = [v["r2_geom_loc"] for v in sweep.values()]
    res["F11_specification_sweep"] = {
        "specs": sweep,
        "r2_geom_loc_min": float(min(vals)), "r2_geom_loc_max": float(max(vals)),
        "note": ("prof1 named five geometry variables and no learner, no fold "
                 "count.  This is the spread of 'the' number across defensible "
                 "readings of that under-specified recipe."),
    }

    # ---- F12 mediation: is the trend already reconstructible? -------------
    t = df.frac_area_change_pct_yr.to_numpy(float)
    that, _ = oof(df, t, GEOM + LOC, "hgb", sp)
    yhat, _ = oof(df, y, GEOM + LOC, "hgb", sp)
    tl, _ = oof(df, t, LOC, "hgb", sp)
    ry, rt = y - yhat, t - that
    res["F12_mediation"] = {
        "cv_r2_predicting_trend_from_geom_loc": float(r2_score(t, that)),
        "cv_r2_predicting_trend_from_loc_only": float(r2_score(t, tl)),
        "cv_r2_predicting_dmdtda_from_geom_loc": float(r2_score(y, yhat)),
        "partial_pearson_resid_trend_vs_resid_dmdtda": float(
            stats.pearsonr(rt, ry)[0]),
        "partial_spearman_resid_trend_vs_resid_dmdtda": float(
            stats.spearmanr(rt, ry)[0]),
        "implied_partial_r2": float(stats.pearsonr(rt, ry)[0] ** 2),
        "implied_delta_r2_from_partial": float(
            stats.pearsonr(rt, ry)[0] ** 2 * (1.0 - r2_score(y, yhat))),
        "note": ("delta R^2 for a linearly-entered extra predictor is bounded "
                 "above by partial_r2 * (1 - R^2_base).  If geometry+location "
                 "already reconstruct most of the trend, a null increment is "
                 "a statement about the conditioning set, not about the area "
                 "record."),
    }
    print(f"[F12] CV R^2 predicting the TREND from geom+loc = "
          f"{res['F12_mediation']['cv_r2_predicting_trend_from_geom_loc']:.4f}; "
          f"partial r(resid trend, resid dmdtda) = "
          f"{res['F12_mediation']['partial_pearson_resid_trend_vs_resid_dmdtda']:.4f}; "
          f"implied delta R^2 ceiling = "
          f"{res['F12_mediation']['implied_delta_r2_from_partial']:.4f}")


# ======================================================================
# F13  Is the loss function fair?  err_dmdtda is in the file and unused by
#      the manuscript, by prof1 and by the result under test.  The target is
#      strongly heteroscedastic; a handful of essentially unmeasured rows
#      supply a large share of the sum of squares that every R^2 here is
#      normalised by.  If a few rows dominate SST, "R^2 = 0.56" and any
#      delta computed against it are hostage to them.
# ======================================================================
def measurement_error_block(df, y, res):
    err = df.err_dmdtda.to_numpy(float)
    sst_terms = (y - y.mean()) ** 2
    sst = sst_terms.sum()
    order = np.argsort(-sst_terms)
    blk = {
        "err_dmdtda_median": float(np.median(err)),
        "err_dmdtda_mean": float(err.mean()),
        "err_dmdtda_max": float(err.max()),
        "var_dmdtda": float(np.var(y, ddof=1)),
        "mean_err_squared": float(np.mean(err ** 2)),
        "reliability_1_minus_noise_over_var": float(1 - np.mean(err ** 2) / np.var(y, ddof=1)),
        "sst_share_top1_row": float(sst_terms[order[0]] / sst),
        "sst_share_top10_rows": float(sst_terms[order[:10]].sum() / sst),
        "sst_share_top100_rows": float(sst_terms[order[:100]].sum() / sst),
        "top1_row": {
            "glacier_region": str(df.glacier_region.iloc[order[0]]),
            "dmdtda": float(y[order[0]]), "err_dmdtda": float(err[order[0]]),
            "db_area_km2": float(df.db_area_km2.iloc[order[0]]),
        },
        "note": ("reliability is the share of dmdtda variance that is not "
                 "reported measurement error; it is the ceiling any predictor "
                 "of TRUE specific mass balance can reach against this target"),
    }
    sp = folds("random10", df)
    # (a) drop rows Hugonnet themselves flag as barely measured
    for thr in (0.5, 0.3):
        m = err <= thr
        sub = df.loc[m].reset_index(drop=True)
        ys = y[m]
        spm = folds("random10", sub)
        pa, _ = oof(sub, ys, GEOM + LOC, "hgb", spm)
        pb, _ = oof(sub, ys, GEOM + LOC + TREND, "hgb", spm)
        pl, _ = oof(sub, ys, LOC, "hgb", spm)
        pt, _ = oof(sub, ys, TREND, "hgb", spm)
        blk[f"err_le_{thr}"] = {
            "n": int(m.sum()),
            "r2_geom_loc": float(r2_score(ys, pa)),
            "r2_geom_loc_trend": float(r2_score(ys, pb)),
            "delta_r2": float(r2_score(ys, pb) - r2_score(ys, pa)),
            "r2_loc_only": float(r2_score(ys, pl)),
            "r2_trend_only": float(r2_score(ys, pt)),
            "reliability": float(1 - np.mean(err[m] ** 2) / np.var(ys, ddof=1)),
        }
        print(f"[F13] err<= {thr}: n={int(m.sum())} geom_loc="
              f"{blk[f'err_le_{thr}']['r2_geom_loc']:+.4f} "
              f"delta={blk[f'err_le_{thr}']['delta_r2']:+.4f} "
              f"loc_only={blk[f'err_le_{thr}']['r2_loc_only']:+.4f}")
    # (b) inverse-variance weighted loss and weighted R^2 on the full sample
    w = 1.0 / np.maximum(err, 1e-6) ** 2
    w = w / w.mean()
    pa = np.full(len(df), np.nan); pb = np.full(len(df), np.nan)
    for tr, te in sp:
        for cols, dest in [(GEOM + LOC, pa), (GEOM + LOC + TREND, pb)]:
            mdl = pipe("hgb", cols)
            mdl.fit(df.iloc[tr], y[tr], est__sample_weight=w[tr])
            dest[te] = mdl.predict(df.iloc[te])
    ybar_w = np.average(y, weights=w)
    r2w = lambda p: 1 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - ybar_w) ** 2)
    blk["inverse_variance_weighted"] = {
        "r2_geom_loc_weighted": float(r2w(pa)),
        "r2_geom_loc_trend_weighted": float(r2w(pb)),
        "delta_r2_weighted": float(r2w(pb) - r2w(pa)),
        "note": "fit and scored with weights 1/err_dmdtda^2 (mean-normalised)",
    }
    print(f"[F13] inverse-variance weighted geom_loc="
          f"{blk['inverse_variance_weighted']['r2_geom_loc_weighted']:+.4f} "
          f"delta={blk['inverse_variance_weighted']['delta_r2_weighted']:+.4f}")
    res["F13_measurement_error"] = blk


if __name__ == "__main__":
    main()
