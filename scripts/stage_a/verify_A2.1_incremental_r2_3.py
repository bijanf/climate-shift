#!/usr/bin/env python3
"""INDEPENDENT REPLICATION of Stage A item A2.1 (incremental R^2 of the area
record over static geometry + location, target = Hugonnet dmdtda).

This script does NOT import, read or reuse scripts/stage_a/a2_1_incremental_r2.py.
Everything is rebuilt from the CSV with different tooling:

  learner        parent used sklearn HistGradientBoosting / RidgeCV
                 here: LightGBM (leaf-wise GBDT, different library),
                       statsmodels OLS (unpenalised linear, different library),
                       sklearn RandomForest (bagged trees, different estimator)
  folds          parent used sklearn KFold/GroupKFold with seed 42 and
                 floor(lat/2), floor(lat/10) degree cells
                 here: hand-rolled fold vectors at seeds 7/11/13/17/23, and
                       spatial blocks from KMeans clusters on the 3-D unit
                       sphere (not lat/lon boxes)
  neighbours     parent used sklearn BallTree haversine
                 here: scipy cKDTree on 3-D chord distance
  metric         computed by hand as 1 - SSE/SST, not sklearn.metrics.r2_score

New tests the parent did not run (its own caveats flag both as untested):
  * BUFFER RADIUS SWEEP 0/25/50/100/200/400 km - the parent used a single
    arbitrary 100 km radius and could not say how its +0.0263 varies.
  * WITHIN-CELL PERMUTATION NULL - permuting the area trend inside 1- and
    2-degree cells preserves its spatial structure exactly and destroys only
    the glacier-level information. If the buffered increment survives that,
    the trend is acting as a spatial proxy and the parent's "the area record
    carries transferable information" does not follow.
  * a global permutation null under the BUFFERED scheme (the parent ran its
    noise-column null only under leaky random 10-fold).
  * geom+trend WITHOUT location, to test whether the buffered increment is the
    trend adding information or location actively hurting under extrapolation.
  * the fractional trend renormalised by Hugonnet's own RGI area instead of
    db_area_km2 (the parent flagged the area mismatch and did not test it).

Output: glacier_outputs/stage_a/verify_A2.1_incremental_r2_3.json
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr

import lightgbm as lgb
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs" / "paper"
MATCHED = PAPER / "validation" / "hugonnet_matched.csv"
POPULATION = PAPER / "global_results_combined.csv"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_A2.1_incremental_r2_3.json"

EARTH_R_KM = 6371.0
GEOM = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
        "elevation_median_m", "log10_area_km2"]
LOC = ["CenLat", "CenLon"]
TREND = ["frac_area_change_pct_yr"]

MODELS = {
    "geom": GEOM,
    "loc": LOC,
    "geom_loc": GEOM + LOC,
    "geom_loc_trend": GEOM + LOC + TREND,
    "geom_trend": GEOM + TREND,
    "trend": TREND,
    "loc_trend": LOC + TREND,
}

# parent's headline numbers, for a side-by-side table only
PARENT = {
    "random10_hgb_geom_loc": 0.55902184021623,
    "random10_hgb_geom_loc_trend": 0.5612351725368059,
    "random10_hgb_delta": 0.002213332320575856,
    "random10_hgb_loc": 0.4570882747811891,
    "random10_hgb_geom": 0.28783383536809815,
    "random10_hgb_trend": 0.1460295267199342,
    "random10_ridge_geom_loc": 0.21455349762101628,
    "random10_ridge_spline_geom_loc": 0.35956255918719116,
    "block2deg_hgb_geom_loc": 0.46559502703221367,
    "block2deg_hgb_delta": -0.00717,
    "block10deg_hgb_geom_loc": 0.34758569475738665,
    "block10deg_hgb_delta": 0.00537,
    "buf100km_hgb_geom_loc": 0.2602829901085846,
    "buf100km_hgb_delta": 0.02625,
    "buf100km_hgb_loc": 0.06994414605785626,
    "buf100km_hgb_geom": 0.1455398674911974,
    "loro_hgb_geom_loc": 0.23549022740323222,
    "loro_hgb_delta": 0.02573,
    "knn5_random10": 0.48610675178434104,
    "knn5_buf100km": 0.0995612610995188,
    "nn_median_km": 2.13,
    "neighbour_corr": 0.622,
    "meas_err_ceiling": 0.7212045709921009,
    "mediation_trend_from_geomloc": 0.589582831064398,
    "mediation_ceiling": 0.001121997753873722,
    "raw_pearson": 0.2962,
    "within_region_pearson": 0.1406,
    "within_2deg_pearson": 0.0670,
}


def sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- metrics
def r2(y: np.ndarray, p: np.ndarray) -> float:
    """Pooled R^2 with the GLOBAL mean as baseline, computed by hand."""
    sse = float(np.sum((y - p) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - sse / sst


def r2_local(y: np.ndarray, p: np.ndarray) -> float:
    """Within-fold R^2: baseline is the fold's own mean."""
    sse = float(np.sum((y - p) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - sse / sst if sst > 0 else float("nan")


# ---------------------------------------------------------------- data
def load():
    raw = pd.read_csv(MATCHED, low_memory=False)
    checks = {"rows_in_file": int(len(raw))}

    # --- independent audit of the parent's row filter -------------------
    fin = np.isfinite(pd.to_numeric(raw["dmdtda"], errors="coerce").to_numpy())
    checks["n_finite_dmdtda"] = int(fin.sum())
    checks["n_nonfinite_dmdtda"] = int((~fin).sum())

    # sentinel / missingness sweep over EVERY column that enters a model, and
    # over the columns that could have carried an unflagged sentinel
    sentinel_scan = {}
    for c in ["db_area_km2", "slope_deg", "elevation_min_m", "elevation_max_m",
              "elevation_median_m", "lmax_m", "CenLat", "CenLon", "aspect_deg",
              "retreat_rate_km2_per_year", "rgi_area_km2", "n_years_clean"]:
        v = pd.to_numeric(raw[c], errors="coerce").to_numpy(dtype=float)
        sentinel_scan[c] = {
            "n_nonfinite": int((~np.isfinite(v)).sum()),
            "n_nonfinite_given_finite_target": int((fin & ~np.isfinite(v)).sum()),
            "n_eq_minus9_given_finite_target": int((fin & (v == -9)).sum()),
            "n_le_zero_given_finite_target": int((fin & (v <= 0)).sum()),
            "min": float(np.nanmin(v)), "max": float(np.nanmax(v)),
        }
    checks["sentinel_scan"] = sentinel_scan

    df = raw.copy()
    df["elev_range_m"] = df["elevation_max_m"] - df["elevation_min_m"]
    df["bahr_thickness_m"] = 1000.0 * 0.034 * df["db_area_km2"] ** 0.375
    df["log10_area_km2"] = np.log10(df["db_area_km2"])
    df["frac_area_change_pct_yr"] = (
        df["retreat_rate_km2_per_year"] / df["db_area_km2"] * 100.0)
    # alternative normalisation by Hugonnet's own area (m^2 in the file)
    df["frac_area_change_pct_yr_hugarea"] = (
        df["retreat_rate_km2_per_year"] / (df["area"] / 1e6) * 100.0)

    keep = fin & (df["lmax_m"].to_numpy(dtype=float) > 0)
    for c in GEOM + LOC + TREND:
        keep &= np.isfinite(pd.to_numeric(df[c], errors="coerce").to_numpy(float))
    out = df.loc[keep].reset_index(drop=True)
    checks["n_analysis_independent"] = int(len(out))
    checks["n_dropped_lmax_sentinel"] = int(
        (fin & (df["lmax_m"].to_numpy(dtype=float) <= 0)).sum())
    checks["n_regions"] = int(out["glacier_region"].nunique())
    checks["duplicate_glac_id"] = int(out["glac_id"].duplicated().sum())
    checks["duplicate_rgiid"] = int(out["rgiid"].duplicated().sum())
    checks["periods"] = sorted(str(p) for p in out["period"].unique())

    # --- is dmdtda really the SPECIFIC balance and dmdt the total? -------
    a_m2 = pd.to_numeric(out["area"], errors="coerce").to_numpy(dtype=float)
    dmdt = pd.to_numeric(out["dmdt"], errors="coerce").to_numpy(dtype=float)
    dmdtda = out["dmdtda"].to_numpy(dtype=float)
    ok = np.isfinite(a_m2) & np.isfinite(dmdt)
    implied = dmdt[ok] * 1e9 / a_m2[ok]          # Gt/yr -> m w.e./yr
    checks["variable_identity"] = {
        "n_with_area_and_dmdt": int(ok.sum()),
        "max_abs_diff_dmdtda_vs_dmdt_times_1e9_over_area_m2":
            float(np.max(np.abs(implied - dmdtda[ok]))),
        "median_abs_diff": float(np.median(np.abs(implied - dmdtda[ok]))),
        "corr_dmdt_dmdtda": float(np.corrcoef(dmdt[ok], dmdtda[ok])[0, 1]),
        "corr_log10area_dmdt": float(np.corrcoef(
            out["log10_area_km2"].to_numpy()[ok], dmdt[ok])[0, 1]),
        "corr_log10area_dmdtda": float(np.corrcoef(
            out["log10_area_km2"].to_numpy()[ok], dmdtda[ok])[0, 1]),
        "note": ("dmdtda = dmdt * 1e9 / area_m2 confirms dmdt is TOTAL (Gt/yr) "
                 "and dmdtda SPECIFIC (m w.e./yr); the target used is the "
                 "specific one, as the manuscript needs"),
    }
    # area basis mismatch (parent caveat 6, untested there)
    frac_diff = np.abs(out["db_area_km2"].to_numpy(dtype=float)
                       / (a_m2 / 1e6) - 1.0)
    checks["area_basis_mismatch"] = {
        "n_comparable": int(np.isfinite(frac_diff).sum()),
        "share_abs_rel_diff_gt_25pct": float(np.nanmean(frac_diff > 0.25)),
        "share_abs_rel_diff_gt_10pct": float(np.nanmean(frac_diff > 0.10)),
        "median_abs_rel_diff": float(np.nanmedian(frac_diff)),
    }

    y = out["dmdtda"].to_numpy(dtype=float)
    checks["target"] = {"mean": float(y.mean()), "sd": float(y.std(ddof=1)),
                        "min": float(y.min()), "max": float(y.max())}
    return out, y, checks


# ---------------------------------------------------------------- folds
def random_folds(n: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    f = np.empty(n, dtype=int)
    f[perm] = np.arange(n) % k
    return f


def greedy_balance(labels: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Pack contiguous spatial clusters into k folds, largest cluster first."""
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    load = np.zeros(k, dtype=int)
    fold_of = {}
    for i in order:
        j = int(np.argmin(load))
        fold_of[uniq[i]] = j
        load[j] += counts[i]
    return np.array([fold_of[v] for v in labels], dtype=int)


def xyz(df: pd.DataFrame) -> np.ndarray:
    la = np.radians(df["CenLat"].to_numpy(dtype=float))
    lo = np.radians(df["CenLon"].to_numpy(dtype=float))
    return np.column_stack([np.cos(la) * np.cos(lo),
                            np.cos(la) * np.sin(lo),
                            np.sin(la)]) * EARTH_R_KM


def spatial_folds(df: pd.DataFrame, k: int = 10, n_clusters: int = 60,
                  seed: int = 7) -> np.ndarray:
    """KMeans clusters on the 3-D sphere, greedily packed into k balanced folds.

    Deliberately NOT the parent's lat/lon degree boxes: if the collapse is real
    it must not depend on how the blocks are drawn.
    """
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    lab = km.fit_predict(xyz(df))
    return greedy_balance(lab, k, seed)


def buffered_train(idx_tr: np.ndarray, idx_te: np.ndarray, P: np.ndarray,
                   radius_km: float) -> np.ndarray:
    """Drop candidate training rows within radius_km (great-circle) of any test
    row. Implemented with a scipy cKDTree on 3-D chords, not a BallTree."""
    if radius_km <= 0:
        return idx_tr
    chord = 2.0 * EARTH_R_KM * np.sin(radius_km / (2.0 * EARTH_R_KM))
    tree = cKDTree(P[idx_te])
    near = tree.query_ball_point(P[idx_tr], r=chord, return_length=True)
    return idx_tr[near == 0]


# ---------------------------------------------------------------- learners
def fit_predict(learner: str, Xtr: np.ndarray, ytr: np.ndarray,
                Xte: np.ndarray, seed: int = 0) -> np.ndarray:
    if learner == "lgbm":
        m = lgb.LGBMRegressor(n_estimators=100, num_leaves=31,
                              learning_rate=0.1, random_state=seed,
                              n_jobs=8, verbose=-1)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner == "lgbm_big":
        m = lgb.LGBMRegressor(n_estimators=600, num_leaves=127,
                              learning_rate=0.05, min_child_samples=10,
                              random_state=seed, n_jobs=8, verbose=-1)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner == "ols":
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        A = sm.add_constant((Xtr - mu) / sd, has_constant="add")
        B = sm.add_constant((Xte - mu) / sd, has_constant="add")
        res = sm.OLS(ytr, A).fit()
        return res.predict(B)
    if learner == "rf":
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                  random_state=seed, n_jobs=12)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner.startswith("knn"):
        k = int(learner[3:])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        tree = cKDTree((Xtr - mu) / sd)
        _, ii = tree.query((Xte - mu) / sd, k=min(k, len(Xtr)))
        ii = np.atleast_2d(ii)
        return ytr[ii].mean(axis=1)
    raise ValueError(learner)


def cv_predict(df: pd.DataFrame, y: np.ndarray, cols: list[str], learner: str,
               fold: np.ndarray, P: np.ndarray | None = None,
               radius_km: float = 0.0, seed: int = 0,
               train_override: dict | None = None) -> np.ndarray:
    X = df[cols].to_numpy(dtype=float)
    pred = np.full(len(df), np.nan)
    idx = np.arange(len(df))
    for f in np.unique(fold):
        te = idx[fold == f]
        if train_override is not None:
            tr = train_override[f]
        else:
            tr = idx[fold != f]
            if radius_km > 0:
                tr = buffered_train(tr, te, P, radius_km)
        pred[te] = fit_predict(learner, X[tr], y[tr], X[te], seed=seed)
    assert np.isfinite(pred).all()
    return pred


def train_sets(fold: np.ndarray, P: np.ndarray, radius_km: float) -> dict:
    idx = np.arange(len(fold))
    out = {}
    for f in np.unique(fold):
        te = idx[fold == f]
        tr = idx[fold != f]
        out[f] = buffered_train(tr, te, P, radius_km) if radius_km > 0 else tr
    return out


def per_fold(y, pa, pb, fold):
    d, la, lb = [], [], []
    for f in np.unique(fold):
        m = fold == f
        if m.sum() < 5 or np.std(y[m]) == 0:
            continue
        a, b = r2_local(y[m], pa[m]), r2_local(y[m], pb[m])
        la.append(a); lb.append(b); d.append(b - a)
    return d, la, lb


def block_bootstrap_delta(y, pa, pb, cluster, n_boot=2000, seed=3):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(cluster, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    out = np.empty(n_boot)
    for b in range(n_boot):
        sel = np.concatenate([members[i] for i in
                              rng.integers(0, len(uniq), len(uniq))])
        yy = y[sel]
        sst = np.sum((yy - yy.mean()) ** 2)
        out[b] = ((np.sum((yy - pa[sel]) ** 2) - np.sum((yy - pb[sel]) ** 2))
                  / sst) if sst > 0 else np.nan
    o = out[np.isfinite(out)]
    return [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))]


# ---------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    df, y, checks = load()
    n = len(df)
    P = xyz(df)
    print(f"[data] n = {n}  regions = {checks['n_regions']}  "
          f"(file {checks['rows_in_file']}, finite dmdtda "
          f"{checks['n_finite_dmdtda']}, lmax sentinels "
          f"{checks['n_dropped_lmax_sentinel']})")
    print(f"[data] |dmdtda - dmdt*1e9/area| max = "
          f"{checks['variable_identity']['max_abs_diff_dmdtda_vs_dmdt_times_1e9_over_area_m2']:.2e}"
          f" -> dmdtda is the SPECIFIC balance")

    df["cell2"] = (np.floor(df["CenLat"] / 2).astype(int).astype(str) + "_"
                   + np.floor(df["CenLon"] / 2).astype(int).astype(str))
    df["cell1"] = (np.floor(df["CenLat"]).astype(int).astype(str) + "_"
                   + np.floor(df["CenLon"]).astype(int).astype(str))
    cluster2 = df["cell2"].to_numpy()

    out: dict = {
        "script": "scripts/stage_a/verify_A2.1_incremental_r2_3.py",
        "git_sha": sha(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lens": "independent replication - different libraries, estimators, folds",
        "input": str(MATCHED.relative_to(ROOT)),
        "versions": {"lightgbm": lgb.__version__,
                     "statsmodels": sm.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "data_checks": checks,
        "parent_values_for_comparison": PARENT,
    }

    # ---- spatial structure, my own kd-tree ------------------------------
    tree = cKDTree(P)
    dd, ii = tree.query(P, k=2)
    nn_km = 2 * EARTH_R_KM * np.arcsin(np.clip(dd[:, 1] / (2 * EARTH_R_KM), 0, 1))
    spatial = {
        "nn_km_median": float(np.median(nn_km)),
        "nn_km_p90": float(np.percentile(nn_km, 90)),
        "share_nn_within_10km": float(np.mean(nn_km <= 10)),
        "pearson_dmdtda_nearest_neighbour": float(np.corrcoef(y, y[ii[:, 1]])[0, 1]),
    }
    print(f"[spatial] median NN {spatial['nn_km_median']:.2f} km, "
          f"{100*spatial['share_nn_within_10km']:.1f}% within 10 km, "
          f"neighbour corr {spatial['pearson_dmdtda_nearest_neighbour']:.3f}")
    out["spatial_structure"] = spatial

    # ---- 1. random 10-fold, my folds, my learners -----------------------
    print("\n[1] random 10-fold CV (my fold vectors, seeds 7/11/13/17/23)")
    rand = {}
    for learner in ["lgbm", "ols", "rf", "lgbm_big"]:
        seeds = [7, 11, 13, 17, 23] if learner == "lgbm" else [7]
        for s in seeds:
            fold = random_folds(n, 10, s)
            preds = {m: cv_predict(df, y, c, learner, fold)
                     for m, c in MODELS.items()}
            for m, p in preds.items():
                rand[f"{learner}|seed{s}|{m}"] = float(r2(y, p))
            d = r2(y, preds["geom_loc_trend"]) - r2(y, preds["geom_loc"])
            rand[f"{learner}|seed{s}|delta_trend"] = float(d)
            if learner == "lgbm" and s == 7:
                dd_, _, _ = per_fold(y, preds["geom_loc"],
                                     preds["geom_loc_trend"], fold)
                rand["lgbm|seed7|delta_per_fold"] = [float(v) for v in dd_]
                rand["lgbm|seed7|delta_ci95_block_boot"] = block_bootstrap_delta(
                    y, preds["geom_loc"], preds["geom_loc_trend"], cluster2)
            print(f"  {learner:9s} seed{s:3d}  geom={r2(y,preds['geom']):+.4f} "
                  f"loc={r2(y,preds['loc']):+.4f} "
                  f"geom_loc={r2(y,preds['geom_loc']):+.4f} "
                  f"+trend={r2(y,preds['geom_loc_trend']):+.4f} "
                  f"delta={d:+.5f} trend_only={r2(y,preds['trend']):+.4f}")
    dl = [rand[f"lgbm|seed{s}|geom_loc"] for s in [7, 11, 13, 17, 23]]
    rand["lgbm_geom_loc_mean_over_5_seeds"] = float(np.mean(dl))
    rand["lgbm_geom_loc_sd_over_5_seeds"] = float(np.std(dl, ddof=1))
    ddl = [rand[f"lgbm|seed{s}|delta_trend"] for s in [7, 11, 13, 17, 23]]
    rand["lgbm_delta_mean_over_5_seeds"] = float(np.mean(ddl))
    rand["lgbm_delta_sd_over_5_seeds"] = float(np.std(ddl, ddof=1))
    rand["lgbm_delta_n_positive_of_5"] = int(sum(v > 0 for v in ddl))
    for k in (5, 25):
        fold = random_folds(n, 10, 7)
        p = cv_predict(df, y, LOC, f"knn{k}", fold)
        rand[f"knn{k}_latlon_only"] = float(r2(y, p))
        print(f"  knn{k} on lat/lon only   = {rand[f'knn{k}_latlon_only']:+.4f}")
    out["random10"] = rand

    # ---- 2. spatial ladder with MY blocks + radius sweep ----------------
    print("\n[2] spatial blocks (KMeans on the sphere) with a buffer sweep")
    sfold = spatial_folds(df, k=10, n_clusters=60, seed=7)
    out["spatial_fold_sizes"] = [int((sfold == f).sum()) for f in np.unique(sfold)]
    ladder = {}
    tsets100 = None
    for radius in [0, 25, 50, 100, 200, 400]:
        tsets = train_sets(sfold, P, radius)
        if radius == 100:
            tsets100 = tsets
        frac = float(np.mean([len(v) for v in tsets.values()]) / n)
        for learner in ["lgbm", "ols"]:
            preds = {m: cv_predict(df, y, c, learner, sfold,
                                   train_override=tsets)
                     for m, c in MODELS.items()}
            base, full = preds["geom_loc"], preds["geom_loc_trend"]
            d, la, lb = per_fold(y, base, full, sfold)
            key = f"buf{radius}km|{learner}"
            ladder[key] = {
                "radius_km": radius,
                "train_frac_mean": frac,
                **{f"r2_{m}": float(r2(y, p)) for m, p in preds.items()},
                "delta_trend_pooled": float(r2(y, full) - r2(y, base)),
                "delta_share_of_residual": float(
                    (r2(y, full) - r2(y, base)) / (1 - r2(y, base))),
                "delta_per_fold": [float(v) for v in d],
                "delta_fold_mean": float(np.mean(d)),
                "n_folds_positive": int(sum(v > 0 for v in d)),
                "n_folds": len(d),
                "within_fold_r2_base_mean": float(np.mean(la)),
                "within_fold_r2_full_mean": float(np.mean(lb)),
            }
            if learner == "lgbm":
                ladder[key]["delta_ci95_block_boot"] = block_bootstrap_delta(
                    y, base, full, cluster2)
            print(f"  r={radius:4d} km {learner:5s} train={100*frac:5.1f}%  "
                  f"geom_loc={r2(y,base):+.4f} +trend={r2(y,full):+.4f} "
                  f"delta={r2(y,full)-r2(y,base):+.5f} "
                  f"loc={r2(y,preds['loc']):+.4f} geom={r2(y,preds['geom']):+.4f} "
                  f"trend={r2(y,preds['trend']):+.4f} "
                  f"geom_trend={r2(y,preds['geom_trend']):+.4f}")
    out["buffer_radius_sweep"] = ladder

    out["knn5_latlon_blocked100km"] = float(
        r2(y, cv_predict(df, y, LOC, "knn5", sfold, train_override=tsets100)))
    print(f"  knn5 lat/lon only, 100 km buffered = "
          f"{out['knn5_latlon_blocked100km']:+.4f}")

    # ---- 3. leave-one-region-out ----------------------------------------
    print("\n[3] leave-one-region-out")
    regs = sorted(df["glacier_region"].unique())
    rfold = df["glacier_region"].map({r: i for i, r in enumerate(regs)}).to_numpy()
    loro = {}
    for learner in ["lgbm", "ols"]:
        preds = {m: cv_predict(df, y, c, learner, rfold)
                 for m, c in MODELS.items()}
        d, la, lb = per_fold(y, preds["geom_loc"], preds["geom_loc_trend"], rfold)
        loro[learner] = {
            **{f"r2_{m}": float(r2(y, p)) for m, p in preds.items()},
            "delta_trend_pooled": float(r2(y, preds["geom_loc_trend"])
                                        - r2(y, preds["geom_loc"])),
            "within_fold_r2_base_mean": float(np.mean(la)),
            "within_fold_r2_full_mean": float(np.mean(lb)),
            "delta_per_fold": [float(v) for v in d],
            "n_folds_positive": int(sum(v > 0 for v in d)),
            "n_folds": len(d),
        }
        print(f"  {learner:5s} geom_loc={loro[learner]['r2_geom_loc']:+.4f} "
              f"(within-fold mean {loro[learner]['within_fold_r2_base_mean']:+.4f}) "
              f"delta={loro[learner]['delta_trend_pooled']:+.5f} "
              f"{loro[learner]['n_folds_positive']}/{loro[learner]['n_folds']} folds+")
    out["loro"] = loro

    # ---- 4. THE DECISIVE NULLS -----------------------------------------
    print("\n[4] permutation nulls under the 100 km-buffered blocked scheme")
    base_p = cv_predict(df, y, GEOM + LOC, "lgbm", sfold, train_override=tsets100)
    r2_base = r2(y, base_p)
    obs_full = cv_predict(df, y, GEOM + LOC + TREND, "lgbm", sfold,
                          train_override=tsets100)
    obs_delta = r2(y, obs_full) - r2_base
    nulls = {"r2_base": float(r2_base), "observed_delta": float(obs_delta),
             "n_permutations": 15,
             "note": ("global permutation destroys everything; within-cell "
                      "permutation keeps the trend's spatial field intact and "
                      "destroys only glacier-level content, so the excess over "
                      "the within-cell null is the transferable GLACIER-LEVEL "
                      "information the parent claims to have found")}
    rng = np.random.default_rng(11)
    t_raw = df["frac_area_change_pct_yr"].to_numpy(dtype=float)
    for tag, keycol in [("global_permutation", None),
                        ("within_2deg_cell_permutation", "cell2"),
                        ("within_1deg_cell_permutation", "cell1")]:
        deltas = []
        d2 = df.copy()
        groups = None if keycol is None else list(d2.groupby(keycol).indices.values())
        for _ in range(15):
            if keycol is None:
                d2["frac_area_change_pct_yr"] = rng.permutation(t_raw)
            else:
                v = t_raw.copy()
                for g in groups:
                    if len(g) > 1:
                        v[g] = rng.permutation(t_raw[g])
                d2["frac_area_change_pct_yr"] = v
            p = cv_predict(d2, y, GEOM + LOC + TREND, "lgbm", sfold,
                           train_override=tsets100)
            deltas.append(float(r2(y, p) - r2_base))
        nulls[tag] = {
            "mean": float(np.mean(deltas)), "sd": float(np.std(deltas, ddof=1)),
            "min": float(np.min(deltas)), "max": float(np.max(deltas)),
            "p_one_sided": float((1 + sum(d >= obs_delta for d in deltas)) / 16),
            "observed_minus_null_mean": float(obs_delta - np.mean(deltas)),
            "deltas": deltas,
        }
        print(f"  {tag:32s} null delta = {np.mean(deltas):+.5f} "
              f"+/- {np.std(deltas, ddof=1):.5f}  observed {obs_delta:+.5f} "
              f"excess {obs_delta-np.mean(deltas):+.5f} "
              f"p={nulls[tag]['p_one_sided']:.3f}")
    out["buffered_permutation_nulls"] = nulls

    # ---- 5. is it the trend adding, or location hurting? ----------------
    print("\n[5] decomposition: trend vs location under extrapolation")
    inc = {}
    for radius in [0, 100]:
        ts = tsets100 if radius == 100 else train_sets(sfold, P, 0)
        pg = cv_predict(df, y, GEOM, "lgbm", sfold, train_override=ts)
        pgl = cv_predict(df, y, GEOM + LOC, "lgbm", sfold, train_override=ts)
        pgt = cv_predict(df, y, GEOM + TREND, "lgbm", sfold, train_override=ts)
        pglt = cv_predict(df, y, GEOM + LOC + TREND, "lgbm", sfold,
                          train_override=ts)
        inc[f"radius{radius}"] = {
            "geom": float(r2(y, pg)), "geom_loc": float(r2(y, pgl)),
            "geom_trend": float(r2(y, pgt)), "geom_loc_trend": float(r2(y, pglt)),
            "trend_added_to_geom": float(r2(y, pgt) - r2(y, pg)),
            "trend_added_to_geom_loc": float(r2(y, pglt) - r2(y, pgl)),
            "loc_added_to_geom": float(r2(y, pgl) - r2(y, pg)),
            "loc_added_to_geom_trend": float(r2(y, pglt) - r2(y, pgt)),
        }
        print(f"  radius {radius:3d} km: {inc[f'radius{radius}']}")
    out["decomposition"] = inc

    # ---- 6. alternative fractional normalisation (Hugonnet's own area) ---
    print("\n[6] fractional trend normalised by Hugonnet's own area")
    d3 = df.copy()
    d3["frac_area_change_pct_yr"] = d3["frac_area_change_pct_yr_hugarea"]
    ok = np.isfinite(d3["frac_area_change_pct_yr"].to_numpy(dtype=float))
    alt = {"n_with_hugonnet_area": int(ok.sum())}
    d3 = d3.loc[ok].reset_index(drop=True)
    y3 = d3["dmdtda"].to_numpy(dtype=float)
    sf3 = sfold[ok]
    P3 = P[ok]
    ts3 = train_sets(sf3, P3, 100)
    b3 = cv_predict(d3, y3, GEOM + LOC, "lgbm", sf3, train_override=ts3)
    f3 = cv_predict(d3, y3, GEOM + LOC + TREND, "lgbm", sf3, train_override=ts3)
    alt.update({"buffered100_geom_loc": float(r2(y3, b3)),
                "buffered100_geom_loc_trend": float(r2(y3, f3)),
                "buffered100_delta": float(r2(y3, f3) - r2(y3, b3))})
    print(f"  buffered delta with Hugonnet-area normalisation = "
          f"{alt['buffered100_delta']:+.5f} (n={alt['n_with_hugonnet_area']})")
    out["alt_area_normalisation"] = alt

    # ---- 7. mediation ceiling, checked as a claim ------------------------
    print("\n[7] mediation / detectability ceiling")
    fold7 = random_folds(n, 10, 7)
    t_hat = cv_predict(df, t_raw, GEOM + LOC, "lgbm", fold7)
    bp = cv_predict(df, y, GEOM + LOC, "lgbm", fold7)
    pr = float(pearsonr(t_raw - t_hat, y - bp)[0])
    r2b = r2(y, bp)
    med = {
        "cv_r2_predicting_trend_from_geom_loc": float(r2(t_raw, t_hat)),
        "partial_pearson": pr,
        "implied_ceiling_linear_formula": float(pr ** 2 * (1 - r2b)),
        "observed_random10_delta_same_folds": float(
            r2(y, cv_predict(df, y, GEOM + LOC + TREND, "lgbm", fold7)) - r2b),
        "note": ("partial_r2*(1-R2_base) is a LINEAR in-sample identity; check "
                 "whether the observed nonlinear CV delta respects it"),
    }
    med["observed_exceeds_claimed_ceiling"] = bool(
        med["observed_random10_delta_same_folds"]
        > med["implied_ceiling_linear_formula"])
    print(f"  trend from geom+loc R^2={med['cv_r2_predicting_trend_from_geom_loc']:.4f}, "
          f"partial r={pr:.4f}, ceiling={med['implied_ceiling_linear_formula']:+.5f}, "
          f"observed={med['observed_random10_delta_same_folds']:+.5f}, "
          f"exceeds={med['observed_exceeds_claimed_ceiling']}")
    out["mediation_check"] = med

    # ---- 8. correlations, variance decomposition, ceilings, coverage -----
    corr = {
        "raw_pearson_trend_dmdtda": float(pearsonr(t_raw, y)[0]),
        "raw_spearman_trend_dmdtda": float(spearmanr(t_raw, y)[0]),
    }
    for key, lab in [("glacier_region", "region"), ("cell2", "2deg"),
                     ("cell1", "1deg")]:
        ym = df.groupby(key)["dmdtda"].transform("mean").to_numpy()
        tm = df.groupby(key)["frac_area_change_pct_yr"].transform("mean").to_numpy()
        corr[f"within_{lab}_pearson"] = float(pearsonr(t_raw - tm, y - ym)[0])
        corr[f"within_{lab}_spearman"] = float(spearmanr(t_raw - tm, y - ym)[0])
        corr[f"between_{lab}_share_of_dmdtda_variance"] = float(r2(y, ym))
    err = df["err_dmdtda"].to_numpy(dtype=float)
    corr["measurement_error_ceiling"] = float(
        1 - np.mean(err ** 2) / np.var(y, ddof=1))
    print(f"\n[8] raw r={corr['raw_pearson_trend_dmdtda']:.4f} "
          f"within-region {corr['within_region_pearson']:.4f} "
          f"within-2deg {corr['within_2deg_pearson']:.4f}; "
          f"meas-err ceiling {corr['measurement_error_ceiling']:.4f}")
    out["correlations_and_ceilings"] = corr

    pop = pd.read_csv(POPULATION, low_memory=False,
                      usecols=["glac_id", "glacier_region"])
    out["coverage"] = {"n_population": int(len(pop)), "n_analysed": int(n),
                       "pct": float(100.0 * n / len(pop))}

    # ---- verdict --------------------------------------------------------
    lad = out["buffer_radius_sweep"]
    seq = [(r, lad[f"buf{r}km|lgbm"]["delta_trend_pooled"])
           for r in [0, 25, 50, 100, 200, 400]]
    lvl = [(r, lad[f"buf{r}km|lgbm"]["r2_geom_loc"])
           for r in [0, 25, 50, 100, 200, 400]]
    v = {
        "n_matches_parent": bool(checks["n_analysis_independent"] == 24933),
        "random10_lgbm_geom_loc": rand["lgbm|seed7|geom_loc"],
        "random10_lgbm_geom_loc_trend": rand["lgbm|seed7|geom_loc_trend"],
        "random10_lgbm_geom_loc_5seed_mean": rand["lgbm_geom_loc_mean_over_5_seeds"],
        "random10_rf_geom_loc": rand["rf|seed7|geom_loc"],
        "random10_lgbm_big_geom_loc": rand["lgbm_big|seed7|geom_loc"],
        "random10_ols_geom_loc": rand["ols|seed7|geom_loc"],
        "random10_lgbm_loc_only": rand["lgbm|seed7|loc"],
        "random10_lgbm_geom_only": rand["lgbm|seed7|geom"],
        "loc_share_of_geom_loc": rand["lgbm|seed7|loc"] / rand["lgbm|seed7|geom_loc"],
        "blocked_unbuffered_lgbm_geom_loc": lad["buf0km|lgbm"]["r2_geom_loc"],
        "buffered100_lgbm_geom_loc": lad["buf100km|lgbm"]["r2_geom_loc"],
        "buffered400_lgbm_geom_loc": lad["buf400km|lgbm"]["r2_geom_loc"],
        "loro_lgbm_geom_loc": loro["lgbm"]["r2_geom_loc"],
        "loro_lgbm_geom_loc_withinfold": loro["lgbm"]["within_fold_r2_base_mean"],
        "delta_ladder_by_radius": seq,
        "level_ladder_by_radius": lvl,
        "delta_monotone_in_radius": bool(
            all(seq[i + 1][1] >= seq[i][1] for i in range(len(seq) - 1))),
        "buffered100_delta": lad["buf100km|lgbm"]["delta_trend_pooled"],
        "buffered100_delta_ci95": lad["buf100km|lgbm"]["delta_ci95_block_boot"],
        "buffered100_delta_excess_over_within2deg_permutation": (
            nulls["observed_delta"] - nulls["within_2deg_cell_permutation"]["mean"]),
        "buffered100_delta_excess_over_global_permutation": (
            nulls["observed_delta"] - nulls["global_permutation"]["mean"]),
    }
    out["verdict"] = v
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2))

    print("\n=== SIDE BY SIDE (mine | parent's) ===")
    print(f"n                       {checks['n_analysis_independent']} | 24933")
    print(f"random10 geom+loc       {v['random10_lgbm_geom_loc']:+.4f} (lgbm) | "
          f"{PARENT['random10_hgb_geom_loc']:+.4f} (hgb)   [prof1 0.562]")
    print(f"random10 +trend         {v['random10_lgbm_geom_loc_trend']:+.4f} | "
          f"{PARENT['random10_hgb_geom_loc_trend']:+.4f}   [prof1 0.561]")
    print(f"random10 loc only       {v['random10_lgbm_loc_only']:+.4f} | "
          f"{PARENT['random10_hgb_loc']:+.4f}")
    print(f"random10 geom only      {v['random10_lgbm_geom_only']:+.4f} | "
          f"{PARENT['random10_hgb_geom']:+.4f}")
    print(f"blocked (no buffer)     {v['blocked_unbuffered_lgbm_geom_loc']:+.4f} | "
          f"{PARENT['block10deg_hgb_geom_loc']:+.4f} (10-deg blocks)")
    print(f"blocked + 100 km buffer {v['buffered100_lgbm_geom_loc']:+.4f} | "
          f"{PARENT['buf100km_hgb_geom_loc']:+.4f}")
    print(f"leave-one-region-out    {v['loro_lgbm_geom_loc']:+.4f} | "
          f"{PARENT['loro_hgb_geom_loc']:+.4f}")
    print(f"delta trend, buffered   {v['buffered100_delta']:+.5f} "
          f"{v['buffered100_delta_ci95']} | {PARENT['buf100km_hgb_delta']:+.5f}")
    print(f"delta ladder by radius  {[(r, round(d,5)) for r,d in seq]}")
    print(f"monotone in radius?     {v['delta_monotone_in_radius']}")
    print(f"\nwrote {OUT}  ({out['runtime_s']} s)")


if __name__ == "__main__":
    main()
