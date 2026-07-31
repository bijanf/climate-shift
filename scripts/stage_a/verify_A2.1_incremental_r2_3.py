#!/usr/bin/env python3
"""Stage A / verification of A2.1 - INDEPENDENT REPLICATION.

The result under test (prof1, checked by a first auditor):

    cross-validated R^2 against Hugonnet specific mass balance (dmdtda) from
    static geometry (Bahr thickness, slope, elevation range, L_max, median
    elevation) plus location, with no area-change information, = 0.562, and
    adding the per-glacier area trend leaves it at 0.561.

    The auditor reproduced 0.5590 / 0.5612 with sklearn's
    HistGradientBoostingRegressor + KFold(10, shuffle, random_state=42), and
    then argued the number is mostly spatial autocorrelation of the Hugonnet
    field (lat/lon alone -> 0.4571; k-NN(5) on lat/lon -> 0.4861; blocked CV ->
    0.4656 / 0.3476; leave-one-region-out -> 0.2355).

This script ignores their code. Different libraries, different estimators,
different fold construction, hand-written metric:

  learners   lgbm   LightGBM 4.6 LGBMRegressor (not sklearn HistGB)
             lgbm_big  LightGBM, 500 trees @ lr 0.05 (capacity probe)
             rf     sklearn RandomForestRegressor (bagging, not boosting)
             ols    statsmodels OLS, unregularised (not sklearn RidgeCV)
  folds      hand-written numpy permutation k-fold (seeds 42/7/2026, k=5 and 10)
             scipy.cluster.vq.kmeans2 spatial clusters, leave-one-cluster-out
             10-degree grid folds WITH a 100 km training buffer (their caveat:
             they used no buffer at all)
             leave-one-region-out
  metric     pooled R^2 = 1 - SSE/SST written out by hand, plus within-fold R^2
  k-NN       scipy cKDTree on 3-D unit-sphere coordinates (true geographic
             neighbours), not sklearn k-NN on standardised lat/lon

Added, because neither prof1 nor the first auditor computed it: the MEASUREMENT
NOISE CEILING implied by Hugonnet's own err_dmdtda. If mean(err^2) is a large
share of var(dmdtda), no predictor of the true mass balance can reach a high
R^2 against the observed dmdtda, and any model that does is tracking the error
field, not the glaciers.

Output: glacier_outputs/stage_a/verify_A2.1_incremental_r2_3.json
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr, t as tdist

import lightgbm as lgb
import statsmodels
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "verify_A2.1_incremental_r2_3.json"

SEED = 42
N_BOOT = 2000

GEOM = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
        "elevation_median_m", "log10_area_km2"]
LOC = ["CenLat", "CenLon"]
TREND = ["frac_area_change_pct_yr"]

MODELS = {
    "geom":            (GEOM, False),
    "loc":             (LOC, False),
    "geom_loc":        (GEOM + LOC, False),
    "geom_loc_trend":  (GEOM + LOC + TREND, False),
    "trend":           (TREND, False),
    "region":          ([], True),
    "region_trend":    (TREND, True),
    "region_geom_loc": (GEOM + LOC, True),
}

INCREMENTS = [
    ("geom_loc", "geom_loc_trend", "area trend added to geometry+location"),
    ("loc", "geom_loc", "static geometry added to location"),
    ("geom", "geom_loc", "location added to static geometry"),
    ("region", "region_trend", "area trend added to region fixed effects"),
    ("geom_loc", "region_geom_loc", "region fixed effects added to geom+loc"),
]


def spatial_scale_ladder(df: pd.DataFrame, y: np.ndarray) -> dict:
    """How much of dmdtda variance is explainable by position ALONE, as a
    function of spatial scale, plus how tightly packed the sample is.

    The in-sample cell-mean R^2 is an upper bound (it fits one mean per cell),
    so it is reported alongside the honest out-of-fold k-NN numbers, not
    instead of them. Neither prof1 nor the first auditor computed this ladder;
    the first auditor computed only the 14-region version (0.196).
    """
    out: dict = {}
    for s in (10, 5, 2, 1, 0.5):
        key = (np.floor(df["CenLat"] / s).astype(int).astype(str) + "_"
               + np.floor(df["CenLon"] / s).astype(int).astype(str))
        m = df.groupby(key)["dmdtda"].transform("mean").to_numpy()
        out[f"between_cell_{s}deg_share_of_dmdtda_variance"] = r2_pooled(y, m)
        out[f"n_cells_{s}deg"] = int(key.nunique())
    xyz = df[["_x", "_y", "_z"]].to_numpy(dtype=float)
    d, _ = cKDTree(xyz).query(xyz, k=2)
    km = 2.0 * 6371.0 * np.arcsin(np.clip(d[:, 1] / 2.0, 0, 1))
    out["nn_distance_km_pct"] = {p: float(np.percentile(km, p))
                                 for p in (1, 5, 25, 50, 75, 95, 99)}
    out["share_with_neighbour_within_2km"] = float((km < 2).mean())
    out["share_with_neighbour_within_5km"] = float((km < 5).mean())
    out["share_with_neighbour_within_10km"] = float((km < 10).mean())
    return out


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- data -----
def load(drop_lmax_sentinel: bool = True) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(MATCHED, low_memory=False)
    prov = {"rows_in_file": int(len(raw))}

    # independent identity checks on the target
    fin = raw[np.isfinite(raw["dmdtda"])]
    prov["n_finite_dmdtda"] = int(len(fin))
    prov["dup_glac_id"] = int(raw["glac_id"].duplicated().sum())
    prov["dup_rgiid"] = int(raw["rgiid"].duplicated().sum())
    prov["n_periods"] = int(raw["period"].nunique())
    prov["period"] = str(raw["period"].iloc[0])
    # dmdtda should equal total dmdt (Gt/yr) x 1e9 / area (m^2)
    implied = fin["dmdt"] * 1e9 / fin["area"]
    prov["dmdtda_is_specific_check_median_abs_diff_vs_dmdt_over_area"] = float(
        np.median(np.abs(implied - fin["dmdtda"])))
    prov["corr_dmdt_total_vs_dmdtda_specific"] = float(
        np.corrcoef(fin["dmdt"], fin["dmdtda"])[0, 1])

    df = raw.copy()
    df["elev_range_m"] = df["elevation_max_m"] - df["elevation_min_m"]
    df["bahr_thickness_m"] = 1000.0 * 0.034 * df["db_area_km2"] ** 0.375
    df["log10_area_km2"] = np.log10(df["db_area_km2"])
    df["frac_area_change_pct_yr"] = (
        df["retreat_rate_km2_per_year"] / df["db_area_km2"] * 100.0)

    prov["n_lmax_sentinel_le0"] = int((df["lmax_m"] <= 0).sum())
    if drop_lmax_sentinel:
        df.loc[df["lmax_m"] <= 0, "lmax_m"] = np.nan

    cols = GEOM + LOC + TREND
    keep = np.isfinite(df["dmdtda"].to_numpy(dtype=float)) & np.isfinite(
        df[cols].to_numpy(dtype=float)).all(axis=1)
    out = df.loc[keep].reset_index(drop=True)
    prov["n_analysis"] = int(len(out))
    prov["n_regions"] = int(out["glacier_region"].nunique())

    # geometry for spatial blocking: 3-D unit sphere, so distances are real
    lat = np.radians(out["CenLat"].to_numpy(dtype=float))
    lon = np.radians(out["CenLon"].to_numpy(dtype=float))
    out["_x"] = np.cos(lat) * np.cos(lon)
    out["_y"] = np.cos(lat) * np.sin(lon)
    out["_z"] = np.sin(lat)
    out["cell2"] = (np.floor(out["CenLat"] / 2).astype(int).astype(str) + "_"
                    + np.floor(out["CenLon"] / 2).astype(int).astype(str))
    out["cell10"] = (np.floor(out["CenLat"] / 10).astype(int).astype(str) + "_"
                     + np.floor(out["CenLon"] / 10).astype(int).astype(str))
    prov["n_cells_2deg"] = int(out["cell2"].nunique())
    prov["n_cells_10deg"] = int(out["cell10"].nunique())

    # measurement-noise ceiling from Hugonnet's own 1-sigma
    e = out["err_dmdtda"].to_numpy(dtype=float)
    y = out["dmdtda"].to_numpy(dtype=float)
    prov["mean_err_dmdtda"] = float(np.mean(e))
    prov["median_err_dmdtda"] = float(np.median(e))
    prov["mean_err2"] = float(np.mean(e ** 2))
    prov["var_dmdtda"] = float(np.var(y, ddof=1))
    prov["noise_share_of_variance"] = float(np.mean(e ** 2) / np.var(y, ddof=1))
    prov["implied_max_r2_if_errors_independent"] = float(
        1.0 - np.mean(e ** 2) / np.var(y, ddof=1))
    # robust variant: trim the dmdtda tails before the same calculation
    m = np.abs(y - np.median(y)) < 3.0
    prov["noise_share_of_variance_trimmed3"] = float(
        np.mean(e[m] ** 2) / np.var(y[m], ddof=1))
    return out, prov


# ------------------------------------------------------------- folds -------
def folds_random(n: int, k: int, seed: int) -> np.ndarray:
    """Hand-written shuffled k-fold: returns fold id per row."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fid = np.empty(n, dtype=int)
    for i, part in enumerate(np.array_split(perm, k)):
        fid[part] = i
    return fid


def folds_kmeans_spatial(df: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    """Leave-one-spatial-cluster-out; clusters from scipy kmeans2 on the sphere."""
    xyz = df[["_x", "_y", "_z"]].to_numpy(dtype=float)
    _, lab = kmeans2(xyz, k, minit="++", seed=seed, iter=50)
    return lab.astype(int)


def folds_from_groups_balanced(groups: np.ndarray, k: int) -> np.ndarray:
    """Deterministic greedy balancing of whole groups into k folds."""
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    load = np.zeros(k, dtype=int)
    assign = {}
    for i in order:
        j = int(np.argmin(load))
        assign[uniq[i]] = j
        load[j] += counts[i]
    return np.array([assign[g] for g in groups], dtype=int)


def folds_region(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    regs = sorted(df["glacier_region"].unique())
    m = {r: i for i, r in enumerate(regs)}
    return df["glacier_region"].map(m).to_numpy(dtype=int), [str(r) for r in regs]


def buffered_train_index(df: pd.DataFrame, fid: np.ndarray, k: int,
                         buffer_km: float) -> dict[int, np.ndarray]:
    """Training rows for each fold, EXCLUDING any training glacier within
    buffer_km of any test glacier (chord distance on a 6371 km sphere)."""
    xyz = df[["_x", "_y", "_z"]].to_numpy(dtype=float)
    chord = 2.0 * np.sin(buffer_km / (2.0 * 6371.0))  # chord for a great-circle arc
    out = {}
    for f in range(k):
        te = np.where(fid == f)[0]
        tr = np.where(fid != f)[0]
        tree = cKDTree(xyz[te])
        d, _ = tree.query(xyz[tr], k=1)
        out[f] = tr[d > chord]
    return out


# ---------------------------------------------------------- estimators -----
def design(df: pd.DataFrame, num_cols: list[str], use_region: bool,
           region_levels: list[str] | None = None) -> np.ndarray:
    parts = []
    if num_cols:
        parts.append(df[num_cols].to_numpy(dtype=float))
    if use_region:
        lev = region_levels if region_levels is not None else sorted(
            df["glacier_region"].unique())
        r = df["glacier_region"].to_numpy()
        parts.append(np.column_stack([(r == l).astype(float) for l in lev]))
    if not parts:
        raise ValueError("empty design")
    return np.column_stack(parts)


def fit_predict(learner: str, Xtr: np.ndarray, ytr: np.ndarray,
                Xte: np.ndarray) -> np.ndarray:
    if learner == "lgbm":
        m = lgb.LGBMRegressor(random_state=7, verbose=-1, n_jobs=4)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner == "lgbm_big":
        m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63,
                              random_state=7, verbose=-1, n_jobs=4)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner == "rf":
        m = RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                  random_state=7, n_jobs=4)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if learner == "ols":
        A = sm.add_constant(Xtr, has_constant="add")
        B = sm.add_constant(Xte, has_constant="add")
        res = sm.OLS(ytr, A).fit()
        return res.predict(B)
    raise ValueError(learner)


def oof(df: pd.DataFrame, y: np.ndarray, model: str, learner: str,
        fid: np.ndarray, k: int,
        train_idx: dict[int, np.ndarray] | None = None) -> np.ndarray:
    num_cols, use_region = MODELS[model]
    levels = sorted(df["glacier_region"].unique())
    X = design(df, num_cols, use_region, levels)
    pred = np.full(len(df), np.nan)
    for f in range(k):
        te = np.where(fid == f)[0]
        if len(te) == 0:
            continue
        tr = train_idx[f] if train_idx is not None else np.where(fid != f)[0]
        pred[te] = fit_predict(learner, X[tr], y[tr], X[te])
    assert np.isfinite(pred).all(), f"unpredicted rows for {model}/{learner}"
    return pred


# ------------------------------------------------------------- metric ------
def r2_pooled(y: np.ndarray, p: np.ndarray) -> float:
    """Written out by hand: 1 - SSE / SST about the GLOBAL mean."""
    sse = float(np.sum((y - p) ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - sse / sst


def r2_within(y: np.ndarray, p: np.ndarray, fid: np.ndarray, k: int) -> list[float]:
    out = []
    for f in range(k):
        m = fid == f
        if m.sum() < 5:
            continue
        yy, pp = y[m], p[m]
        sst = float(np.sum((yy - yy.mean()) ** 2))
        if sst <= 0:
            continue
        out.append(1.0 - float(np.sum((yy - pp) ** 2)) / sst)
    return out


def summarise(y: np.ndarray, p: np.ndarray, fid: np.ndarray, k: int) -> dict:
    fr = r2_within(y, p, fid, k)
    return {
        "pooled_r2": r2_pooled(y, p),
        "fold_r2_mean": float(np.mean(fr)) if fr else float("nan"),
        "fold_r2_sd": float(np.std(fr, ddof=1)) if len(fr) > 1 else float("nan"),
        "fold_r2_min": float(np.min(fr)) if fr else float("nan"),
        "n_folds_scored": len(fr),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
    }


def t_ci(v: list[float]) -> list[float]:
    a = np.asarray(v, dtype=float)
    if len(a) < 2:
        return [float("nan"), float("nan")]
    h = tdist.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return [float(a.mean() - h), float(a.mean() + h)]


def cluster_boot_delta(y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                       cluster: np.ndarray, rng) -> list[float]:
    uniq, inv = np.unique(cluster, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    b = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[b[i]:b[i + 1]] for i in range(len(uniq))]
    d = np.empty(N_BOOT)
    for i in range(N_BOOT):
        sel = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        yy = y[sel]
        sst = np.sum((yy - yy.mean()) ** 2)
        if sst <= 0:
            d[i] = np.nan
            continue
        d[i] = (np.sum((yy - pa[sel]) ** 2) - np.sum((yy - pb[sel]) ** 2)) / sst
    d = d[np.isfinite(d)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# ------------------------------------------------------------- k-NN --------
def knn_latlon_only(df: pd.DataFrame, y: np.ndarray, fid: np.ndarray, k: int,
                    n_nb: int, train_idx=None) -> np.ndarray:
    """Mean of the n_nb geographically nearest TRAINING glaciers. Contains no
    information whatever about the glacier being predicted beyond where it is."""
    xyz = df[["_x", "_y", "_z"]].to_numpy(dtype=float)
    pred = np.full(len(df), np.nan)
    for f in range(k):
        te = np.where(fid == f)[0]
        if len(te) == 0:
            continue
        tr = train_idx[f] if train_idx is not None else np.where(fid != f)[0]
        tree = cKDTree(xyz[tr])
        _, idx = tree.query(xyz[te], k=min(n_nb, len(tr)))
        idx = np.asarray(idx).reshape(len(te), -1)  # k=1 returns a 1-D index
        pred[te] = y[tr][idx].mean(axis=1)
    return pred


# ------------------------------------------------------------- main --------
def main(extras_only: bool = False) -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df, prov = load()

    if extras_only:
        # cheap add-on pass: recompute only the position-alone diagnostics and
        # merge them into an existing JSON, so the ~1 h model grid need not be
        # repeated. A full run (no flag) computes everything from scratch.
        y = df["dmdtda"].to_numpy(dtype=float)
        ladder = spatial_scale_ladder(df, y)
        payload = json.loads(OUT_JSON.read_text())
        payload["spatial_scale_ladder"] = ladder
        payload["known_degenerate_cells"] = (
            "Any results key matching '<blocked scheme>|ols|region*' is NUMERICALLY "
            "DEGENERATE and must not be read: under blocked or leave-one-region-out "
            "folds a held-out region's one-hot column is all-zero in training, which "
            "makes the intercept-plus-dummies design rank deficient; the pseudo-inverse "
            "then returns enormous offsetting coefficients (R^2 of order -1e18). The "
            "tree learners are unaffected, and 'random10_s42|ols|region' (+0.1938) is "
            "well posed.")
        # region-composition of the matched subsample vs the analysis population
        pop = pd.read_csv(ROOT / "glacier_outputs" / "paper" /
                          "global_results_combined.csv", low_memory=False,
                          usecols=["glac_id", "glacier_region"])
        m = df.groupby("glacier_region").size()
        p = pop.groupby("glacier_region").size()
        payload["matched_subsample_coverage"] = {
            "n_population": int(len(pop)),
            "n_matched_analysed": int(len(df)),
            "overall_match_pct": float(100.0 * len(df) / len(pop)),
            "per_region_match_pct": {str(k): float(100.0 * m.get(k, 0) / v)
                                     for k, v in p.items()},
            "note": ("prof1's 0.562 and every number in this file are computed on the "
                     "51.6% of the analysis population that matched Hugonnet, and that "
                     "subsample is geographically distorted (Caucasus 0%, Svalbard "
                     "0.9%, South Asia East 9.6% vs Scandinavia 93%, Arctic Canada "
                     "South 84%). It is not the manuscript's population."),
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2))
        for k, v in ladder.items():
            print(f"  [ladder] {k}: {v}")
        print(f"merged extras into {OUT_JSON}")
        return
    y = df["dmdtda"].to_numpy(dtype=float)
    n = len(df)
    print(f"[data] n={n}  regions={prov['n_regions']}  "
          f"finite dmdtda={prov['n_finite_dmdtda']}  lmax sentinels dropped="
          f"{prov['n_lmax_sentinel_le0']}")
    print(f"[data] dup glac_id={prov['dup_glac_id']} dup rgiid={prov['dup_rgiid']} "
          f"periods={prov['n_periods']} ({prov['period']})")
    print(f"[data] dmdtda == dmdt*1e9/area to {prov['dmdtda_is_specific_check_median_abs_diff_vs_dmdt_over_area']:.2e} "
          f"m w.e./yr (median) -> the target IS specific, not total")
    print(f"[noise] mean(err_dmdtda^2)={prov['mean_err2']:.4f}  var(dmdtda)="
          f"{prov['var_dmdtda']:.4f}  noise share={prov['noise_share_of_variance']:.3f} "
          f"-> max attainable R^2 if errors were independent = "
          f"{prov['implied_max_r2_if_errors_independent']:.3f}")

    # ---- fold constructions ------------------------------------------------
    schemes: dict[str, dict] = {}
    schemes["random10_s42"] = {"fid": folds_random(n, 10, 42), "k": 10, "tr": None}
    schemes["random10_s7"] = {"fid": folds_random(n, 10, 7), "k": 10, "tr": None}
    schemes["random5_s42"] = {"fid": folds_random(n, 5, 42), "k": 5, "tr": None}
    schemes["kmeans10_spatial"] = {"fid": folds_kmeans_spatial(df, 10, 42), "k": 10,
                                   "tr": None}
    g10 = folds_from_groups_balanced(df["cell10"].to_numpy(), 10)
    schemes["grid10deg"] = {"fid": g10, "k": 10, "tr": None}
    schemes["grid10deg_buf100km"] = {
        "fid": g10, "k": 10,
        "tr": buffered_train_index(df, g10, 10, 100.0)}
    rfid, rlabels = folds_region(df)
    schemes["loro"] = {"fid": rfid, "k": len(rlabels), "tr": None}

    for name, s in schemes.items():
        sizes = np.bincount(s["fid"], minlength=s["k"])
        note = ""
        if s["tr"] is not None:
            note = (f"  train sizes after buffer: "
                    f"{min(len(v) for v in s['tr'].values())}-"
                    f"{max(len(v) for v in s['tr'].values())} of {n-max(sizes)}..")
        print(f"[folds] {name:22s} k={s['k']:2d} test sizes "
              f"{sizes.min()}-{sizes.max()}{note}")
    schemes["loro"]["labels"] = rlabels

    # ---- main grid ---------------------------------------------------------
    core = ["random10_s42", "kmeans10_spatial", "grid10deg", "grid10deg_buf100km",
            "loro"]
    learners_full = ["lgbm", "ols"]
    results, store = {}, {}
    for sc in core:
        s = schemes[sc]
        for lr in learners_full:
            for mdl in MODELS:
                key = f"{sc}|{lr}|{mdl}"
                p = oof(df, y, mdl, lr, s["fid"], s["k"], s["tr"])
                store[key] = p
                results[key] = summarise(y, p, s["fid"], s["k"])
                results[key].update({"scheme": sc, "learner": lr, "model": mdl})
                print(f"  {key:46s} pooled={results[key]['pooled_r2']:+.4f} "
                      f"foldmean={results[key]['fold_r2_mean']:+.4f}")

    # capacity / estimator-family probes on the headline models. Random forest
    # is restricted to the random-CV schemes (it is only there to show the
    # headline is not an artefact of one boosting implementation); LightGBM at
    # higher capacity is run under blocking as well.
    probe_schemes = {
        "lgbm_big": ["random10_s42", "random10_s7", "random5_s42", "grid10deg", "loro"],
        "rf": ["random10_s42", "random10_s7", "random5_s42"],
    }
    for lr, scs in probe_schemes.items():
        for sc in scs:
            s = schemes[sc]
            for mdl in ["loc", "geom", "geom_loc", "geom_loc_trend"]:
                key = f"{sc}|{lr}|{mdl}"
                if key in store:
                    continue
                p = oof(df, y, mdl, lr, s["fid"], s["k"], s["tr"])
                store[key] = p
                results[key] = summarise(y, p, s["fid"], s["k"])
                results[key].update({"scheme": sc, "learner": lr, "model": mdl})
                print(f"  {key:46s} pooled={results[key]['pooled_r2']:+.4f}")
    # lgbm under the alternate random seeds / 5-fold, for the two headline models
    for sc in ["random10_s7", "random5_s42"]:
        s = schemes[sc]
        for mdl in ["geom_loc", "geom_loc_trend", "loc", "trend", "region"]:
            key = f"{sc}|lgbm|{mdl}"
            p = oof(df, y, mdl, "lgbm", s["fid"], s["k"], s["tr"])
            store[key] = p
            results[key] = summarise(y, p, s["fid"], s["k"])
            results[key].update({"scheme": sc, "learner": "lgbm", "model": mdl})
            print(f"  {key:46s} pooled={results[key]['pooled_r2']:+.4f}")

    # ---- increments --------------------------------------------------------
    cluster2 = df["cell2"].to_numpy()
    cluster10 = df["cell10"].to_numpy()
    increments = {}
    for sc in core:
        s = schemes[sc]
        for lr in learners_full:
            for base, full, note in INCREMENTS:
                kb, kf = f"{sc}|{lr}|{base}", f"{sc}|{lr}|{full}"
                pa, pb = store[kb], store[kf]
                per_fold = []
                for f in range(s["k"]):
                    m = s["fid"] == f
                    if m.sum() < 5:
                        continue
                    yy = y[m]
                    sst = np.sum((yy - yy.mean()) ** 2)
                    if sst <= 0:
                        continue
                    per_fold.append(float(
                        (np.sum((yy - pa[m]) ** 2) - np.sum((yy - pb[m]) ** 2)) / sst))
                d = r2_pooled(y, pb) - r2_pooled(y, pa)
                increments[f"{sc}|{lr}|{full}_minus_{base}"] = {
                    "scheme": sc, "learner": lr, "note": note,
                    "r2_base": r2_pooled(y, pa), "r2_full": r2_pooled(y, pb),
                    "delta_r2_pooled": float(d),
                    "ci95_cluster_boot_2deg": cluster_boot_delta(y, pa, pb, cluster2, rng),
                    "ci95_cluster_boot_10deg": cluster_boot_delta(y, pa, pb, cluster10, rng),
                    "delta_per_fold": per_fold,
                    "delta_fold_mean": float(np.mean(per_fold)) if per_fold else float("nan"),
                    "ci95_fold_t": t_ci(per_fold),
                    "n_folds_positive": int(sum(x > 0 for x in per_fold)),
                    "n_folds": len(per_fold),
                }
                print(f"  [inc] {sc}|{lr}|{full}-{base}: {d:+.4f} "
                      f"CI2deg {increments[f'{sc}|{lr}|{full}_minus_{base}']['ci95_cluster_boot_2deg']}")

    # ---- k-NN map-memorisation control (scipy, true spherical neighbours) ---
    knn = {}
    for sc in ["random10_s42", "kmeans10_spatial", "grid10deg", "grid10deg_buf100km"]:
        s = schemes[sc]
        for nb in (1, 5, 25):
            p = knn_latlon_only(df, y, s["fid"], s["k"], nb, s["tr"])
            knn[f"{sc}|knn{nb}"] = summarise(y, p, s["fid"], s["k"])
            print(f"  [knn] {sc:22s} k={nb:2d} pooled="
                  f"{knn[f'{sc}|knn{nb}']['pooled_r2']:+.4f}")

    # ---- between vs within region ------------------------------------------
    regmean = df.groupby("glacier_region")["dmdtda"].transform("mean").to_numpy()
    tr_v = df["frac_area_change_pct_yr"].to_numpy(dtype=float)
    trmean = df.groupby("glacier_region")["frac_area_change_pct_yr"].transform("mean").to_numpy()
    between = {
        "between_region_share_of_dmdtda_variance": r2_pooled(y, regmean),
        "raw_pearson_trend_dmdtda": float(pearsonr(tr_v, y)[0]),
        "raw_spearman_trend_dmdtda": float(spearmanr(tr_v, y)[0]),
        "within_region_pearson": float(pearsonr(tr_v - trmean, y - regmean)[0]),
        "within_region_spearman": float(spearmanr(tr_v - trmean, y - regmean)[0]),
    }
    between["raw_r2_linear"] = between["raw_pearson_trend_dmdtda"] ** 2
    between["within_region_r2_linear"] = between["within_region_pearson"] ** 2
    # same split at a finer spatial scale
    for cell in ["cell10", "cell2"]:
        ym = df.groupby(cell)["dmdtda"].transform("mean").to_numpy()
        tm = df.groupby(cell)["frac_area_change_pct_yr"].transform("mean").to_numpy()
        between[f"between_{cell}_share_of_dmdtda_variance"] = r2_pooled(y, ym)
        between[f"within_{cell}_pearson"] = float(pearsonr(tr_v - tm, y - ym)[0])
        between[f"within_{cell}_spearman"] = float(spearmanr(tr_v - tm, y - ym)[0])
    between.update(spatial_scale_ladder(df, y))
    print("[between] region share of dmdtda variance = "
          f"{between['between_region_share_of_dmdtda_variance']:.4f}; "
          f"10-deg cells {between['between_cell10_share_of_dmdtda_variance']:.4f}; "
          f"2-deg cells {between['between_cell2_share_of_dmdtda_variance']:.4f}")

    # ---- sensitivities -----------------------------------------------------
    sens = {}
    # (a) keep the 8 L_max = -9 sentinels (the audit's n = 24,941)
    df2, prov2 = load(drop_lmax_sentinel=False)
    y2 = df2["dmdtda"].to_numpy(dtype=float)
    f2 = folds_random(len(df2), 10, 42)
    e = {"n": int(len(df2))}
    for mdl in ["geom_loc", "geom_loc_trend"]:
        e[mdl] = r2_pooled(y2, oof(df2, y2, mdl, "lgbm", f2, 10))
    e["delta_trend"] = e["geom_loc_trend"] - e["geom_loc"]
    sens["keep_lmax_sentinels_n24941"] = e
    print(f"  [sens] keep sentinels n={e['n']} geom_loc={e['geom_loc']:+.4f} "
          f"+trend={e['geom_loc_trend']:+.4f}")

    # (b) >= 25 valid years, (c) trimmed target, (d) winsorised trend
    variants = {
        "n_years_clean_ge25": df["n_years_clean"].to_numpy() >= 25,
        "abs_dmdtda_le3": np.abs(y) <= 3,
    }
    for tag, mask in variants.items():
        sub = df.loc[mask].reset_index(drop=True)
        ys = sub["dmdtda"].to_numpy(dtype=float)
        e = {"n": int(len(sub))}
        for scn, (fidx, kk) in {
            "random10": (folds_random(len(sub), 10, 42), 10),
            "grid10deg": (folds_from_groups_balanced(sub["cell10"].to_numpy(), 10), 10),
        }.items():
            for mdl in ["geom_loc", "geom_loc_trend", "loc", "trend"]:
                e[f"{scn}|{mdl}"] = r2_pooled(ys, oof(sub, ys, mdl, "lgbm", fidx, kk))
            e[f"{scn}|delta_trend"] = e[f"{scn}|geom_loc_trend"] - e[f"{scn}|geom_loc"]
        sens[tag] = e
        print(f"  [sens] {tag} n={e['n']} random10 geom_loc={e['random10|geom_loc']:+.4f} "
              f"grid10deg geom_loc={e['grid10deg|geom_loc']:+.4f} "
              f"delta_trend(rand)={e['random10|delta_trend']:+.4f}")

    # (e) OLS trend increment with the trend winsorised at 1/99 pct - is the
    #     "linear learner sees a positive increment" result an outlier artefact?
    lo, hi = np.percentile(tr_v, [1, 99])
    dfw = df.copy()
    dfw["frac_area_change_pct_yr"] = np.clip(tr_v, lo, hi)
    fw = schemes["random10_s42"]["fid"]
    a = r2_pooled(y, oof(dfw, y, "geom_loc", "ols", fw, 10))
    b = r2_pooled(y, oof(dfw, y, "geom_loc_trend", "ols", fw, 10))
    sens["ols_trend_increment_winsorised_1_99"] = {
        "r2_base": a, "r2_full": b, "delta": b - a,
        "winsor_limits_pct_per_yr": [float(lo), float(hi)]}
    print(f"  [sens] OLS winsorised trend increment = {b - a:+.4f}")

    # ---- headline ----------------------------------------------------------
    def g(k):
        return results[k]["pooled_r2"]

    v = {
        "claim_geom_loc": 0.562,
        "claim_geom_loc_trend": 0.561,
        "auditor_geom_loc": 0.5590,
        "auditor_geom_loc_trend": 0.5612,
        "mine_lgbm_random10_geom_loc": g("random10_s42|lgbm|geom_loc"),
        "mine_lgbm_random10_geom_loc_trend": g("random10_s42|lgbm|geom_loc_trend"),
        "mine_lgbm_random10_loc_only": g("random10_s42|lgbm|loc"),
        "mine_lgbm_random10_geom_only": g("random10_s42|lgbm|geom"),
        "mine_lgbm_random10_trend_only": g("random10_s42|lgbm|trend"),
        "mine_lgbm_random10_region_only": g("random10_s42|lgbm|region"),
        "mine_ols_random10_geom_loc": g("random10_s42|ols|geom_loc"),
        "mine_rf_random10_geom_loc": g("random10_s42|rf|geom_loc"),
        "mine_lgbmbig_random10_geom_loc": g("random10_s42|lgbm_big|geom_loc"),
        "mine_lgbm_random10_s7_geom_loc": g("random10_s7|lgbm|geom_loc"),
        "mine_lgbm_random5_geom_loc": g("random5_s42|lgbm|geom_loc"),
        "mine_lgbm_kmeans_geom_loc": g("kmeans10_spatial|lgbm|geom_loc"),
        "mine_lgbm_grid10deg_geom_loc": g("grid10deg|lgbm|geom_loc"),
        "mine_lgbm_grid10deg_buf100km_geom_loc": g("grid10deg_buf100km|lgbm|geom_loc"),
        "mine_lgbm_loro_geom_loc": g("loro|lgbm|geom_loc"),
        "mine_lgbm_loro_geom_loc_foldmean": results["loro|lgbm|geom_loc"]["fold_r2_mean"],
        "knn5_random10": knn["random10_s42|knn5"]["pooled_r2"],
        "knn5_grid10deg": knn["grid10deg|knn5"]["pooled_r2"],
        "knn5_grid10deg_buf100km": knn["grid10deg_buf100km|knn5"]["pooled_r2"],
        "loc_share_of_geom_loc_random10": (g("random10_s42|lgbm|loc")
                                           / g("random10_s42|lgbm|geom_loc")),
        "delta_trend_lgbm_random10": increments[
            "random10_s42|lgbm|geom_loc_trend_minus_geom_loc"]["delta_r2_pooled"],
        "delta_trend_ols_random10": increments[
            "random10_s42|ols|geom_loc_trend_minus_geom_loc"]["delta_r2_pooled"],
        "noise_ceiling_r2": prov["implied_max_r2_if_errors_independent"],
    }
    print("\n=== HEADLINE (mine | auditor's | prof1's) ===")
    print(f"geom+loc random 10-fold : {v['mine_lgbm_random10_geom_loc']:+.4f} | "
          f"{v['auditor_geom_loc']:+.4f} | 0.562")
    print(f"+ area trend            : {v['mine_lgbm_random10_geom_loc_trend']:+.4f} | "
          f"{v['auditor_geom_loc_trend']:+.4f} | 0.561")
    print(f"lat/lon only            : {v['mine_lgbm_random10_loc_only']:+.4f} | 0.4571 | -")
    print(f"k-NN(5) lat/lon only    : {v['knn5_random10']:+.4f} | 0.4861 | -")
    print(f"linear on same features : {v['mine_ols_random10_geom_loc']:+.4f} (OLS) | "
          f"0.2146 (ridge) | -")
    print(f"spatially blocked (10deg): {v['mine_lgbm_grid10deg_geom_loc']:+.4f} | 0.3476 | -")
    print(f"blocked + 100 km buffer : {v['mine_lgbm_grid10deg_buf100km_geom_loc']:+.4f} | "
          "not computed | -")
    print(f"leave-one-region-out    : {v['mine_lgbm_loro_geom_loc']:+.4f} | 0.2355 | -")
    print(f"Hugonnet noise ceiling  : {v['noise_ceiling_r2']:+.4f} "
          "(max R^2 attainable against dmdtda if err_dmdtda were independent)")

    payload = {
        "script": "scripts/stage_a/verify_A2.1_incremental_r2_3.py",
        "verifies": "A2.1_incremental_r2",
        "lens": "independent replication - different libraries, estimators, folds",
        "git_sha": git_sha(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": {"lightgbm": lgb.__version__, "statsmodels": statsmodels.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "provenance": prov,
        "fold_schemes": {
            "random10_s42": "hand-written numpy permutation 10-fold, seed 42",
            "random10_s7": "hand-written numpy permutation 10-fold, seed 7",
            "random5_s42": "hand-written numpy permutation 5-fold, seed 42",
            "kmeans10_spatial": "scipy kmeans2 on 3-D unit sphere, 10 clusters, LOCO",
            "grid10deg": "10-degree cells greedily balanced into 10 folds",
            "grid10deg_buf100km": "same folds, training glaciers within 100 km of any "
                                  "test glacier EXCLUDED (buffered blocking)",
            "loro": "leave-one-glacier_region-out, 14 folds",
        },
        "models": {k: {"numeric": mv[0], "region_fe": mv[1]} for k, mv in MODELS.items()},
        "results": results,
        "increments": increments,
        "knn_control": knn,
        "between_within_region": between,
        "sensitivity": sens,
        "headline": v,
        "runtime_s": None,
    }
    payload["runtime_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT_JSON}  ({payload['runtime_s']} s)")


if __name__ == "__main__":
    import sys
    main(extras_only="--extras-only" in sys.argv)
