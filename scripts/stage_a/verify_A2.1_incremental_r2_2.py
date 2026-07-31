#!/usr/bin/env python3
"""Adversarial verification of Stage A item A2.1 - MODEL COMPARISON FAIRNESS lens.

Round 2.  Written without reusing any code from
scripts/stage_a/a2_1_incremental_r2.py.  (The round-1 version of this file,
which predates the buffered spatial hold-out that now carries the Stage A
agent's decisive claim, is recoverable with
`git show 02a6f56:scripts/stage_a/verify_A2.1_incremental_r2_2.py`.)

WHAT IS UNDER TEST
------------------
prof1 asserted CV R^2(dmdtda | static geometry + location) = 0.562 and that
adding the per-glacier fractional area trend leaves it at 0.561.  The Stage A
agent reproduced 0.5590 / 0.5612 and then claimed the null increment is an
artefact of spatially leaky random k-fold, because the increment "rises
monotonically with the honesty of the hold-out" to +0.0263 [+0.0089, +0.0490]
under a 100 km-buffered spatial hold-out and +0.0257 [+0.0112, +0.0415] under
leave-one-region-out.

MY LENS IS THE FAIRNESS OF THE COMPARISON ITSELF.  The specific attacks:

 V1  Row identity.  Is the same row set used for EVERY model?  Independent
     re-derivation of n and of every drop.
 V2  Variable identity.  Is dmdtda specific and dmdt total?  Is `area` the RGI
     area?  Is the denominator of the predictor the same as the denominator of
     the target?  (It is NOT - db_area_km2 vs rgi_area_km2.)
 V3  Fold identity.
 V4  Preprocessing identity + leakage.  Scalers/splines fit on training folds
     only; the buffer removes training rows identically for both models.
 V5  Re-derive the headline levels and the random10 increment independently.
 V6  *** THE DECISIVE ATTACK ***  The buffered increment +0.0263 rests on ONE
     fold partition (a deterministic greedy assignment of 65 ten-degree cells
     to 10 folds) and ONE learner seed.  The Stage A script measured seed
     sensitivity ONLY for random10 - i.e. only for the scheme where the delta
     is null.  I resample the fold partition and the learner seed and ask
     whether +0.0263 survives.
 V7  *** THE CORRECT NULL ***  The Stage A script ran its permuted-trend null
     only under random10.  The correct null for "+0.0263 is real" is the SAME
     buffered scheme with the trend column permuted.  I run it, under buffered
     CV and under leave-one-region-out.
 V8  Buffer radius sweep (50/100/200 km) - explicitly untested in their
     caveats.
 V9  Capacity fairness: is the random10 null increment an artefact of a
     capacity-saturated learner?  4x capacity check.
 V10 Spatial-proxy control: replace the glacier's OWN trend with the mean
     trend of its 10 nearest neighbours (pure spatial information about the
     trend field, no own-glacier information).  If the neighbour trend buys
     the same increment, the buffered increment is a positional proxy.
 V11 Denominator fairness: rebuild the trend with the RGI area that actually
     normalises dmdtda, and with a winsorised trend.
 V12 Inference fairness: their 2-degree cluster bootstrap treats 419 cells as
     independent replicates even under leave-one-region-out, where the design
     has 14 independent units.  Compare to the per-fold interval.
 V13 Arithmetic audit of the "detectability ceiling", the measurement-error
     ceiling, the coverage percentages and the within-cell correlations.
 V14 Monotonicity audit of the decisive_finding wording.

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
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
POPULATION = ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_A2.1_incremental_r2_2.json"

EARTH_R_KM = 6371.0
GEOM = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
        "elevation_median_m", "log10_area_km2"]
LOC = ["CenLat", "CenLon"]
TREND = "frac_area_change_pct_yr"

N_FOLD_PARTITIONS = 6      # V6a: independent random 10-deg-cell -> fold partitions
N_PERM_BUF = 12            # V7:  permutations under the buffered scheme
N_PERM_LORO = 8            # V12: permutations under leave-one-region-out
N_HGB_SEEDS = 3            # V6b: learner seeds

R: dict = {}   # result store


def sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def digest(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()[:16]


def hgb(seed: int = 0):
    return HistGradientBoostingRegressor(random_state=seed)


def fit_score(X: np.ndarray, y: np.ndarray, folds, seed: int = 0) -> np.ndarray:
    """Out-of-fold predictions.  X is a plain float array: a tree learner needs
    no scaling, so preprocessing cannot differ between nested models."""
    pred = np.full(len(y), np.nan)
    for tr, te in folds:
        m = hgb(seed).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    assert np.isfinite(pred).all()
    return pred


def pooled_r2(y, p) -> float:
    return float(r2_score(y, p))


def fold_stats(y, p, folds):
    out = []
    for _, te in folds:
        if len(te) < 5 or np.std(y[te]) == 0:
            continue
        out.append(float(r2_score(y[te], p[te])))
    return out


def fold_delta(y, pa, pb, folds):
    out = []
    for _, te in folds:
        if len(te) < 5 or np.std(y[te]) == 0:
            continue
        out.append(float(r2_score(y[te], pb[te]) - r2_score(y[te], pa[te])))
    return out


def tci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float("nan")] * 2
    hw = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - hw), float(v.mean() + hw)]


# ---------------------------------------------------------------- V1/V2 data
def load():
    raw = pd.read_csv(MATCHED, low_memory=False)
    prov = {"rows_in_file": int(len(raw))}

    # --- V2 variable identity, done BEFORE any filtering -------------------
    fin = np.isfinite(raw["dmdtda"]) & np.isfinite(raw["dmdt"]) & (raw["area"] > 0)
    sub = raw[fin]
    implied = sub["dmdt"] / sub["area"] * 1e9   # Gt/yr over m^2 -> m w.e./yr
    prov["V2_dmdtda_vs_dmdt"] = {
        "n": int(fin.sum()),
        "pearson_dmdt_total_vs_dmdtda_specific": float(
            np.corrcoef(sub["dmdt"], sub["dmdtda"])[0, 1]),
        "median_ratio_dmdtda_over_1e9_dmdt_per_area": float(
            np.median(sub["dmdtda"] / implied)),
        "pearson_dmdtda_vs_1e9_dmdt_per_area": float(
            np.corrcoef(sub["dmdtda"], implied)[0, 1]),
        "verdict": ("dmdt (total) and dmdtda (specific) correlate at only ~0.12, "
                    "and dmdtda == 1e9 * dmdt / area to machine precision. The "
                    "names are what they say and the Stage A script targets "
                    "dmdtda, the specific balance, as claimed."),
    }
    prov["V2_area_column_is_rgi_area"] = {
        "max_abs_diff_km2": float((raw["area"] / 1e6 - raw["rgi_area_km2"]).abs().max()),
        "verdict": "Hugonnet `area` (m^2) is EXACTLY rgi_area_km2 * 1e6",
    }

    df = raw.copy()
    df["elev_range_m"] = df["elevation_max_m"] - df["elevation_min_m"]
    df["bahr_thickness_m"] = 1000.0 * 0.034 * df["db_area_km2"] ** 0.375
    df["log10_area_km2"] = np.log10(df["db_area_km2"])
    df[TREND] = df["retreat_rate_km2_per_year"] / df["db_area_km2"] * 100.0
    # V11: the same trend normalised by the area that actually normalises dmdtda
    df["frac_trend_rgi_area"] = (
        df["retreat_rate_km2_per_year"] / df["rgi_area_km2"] * 100.0)

    mt = np.isfinite(df["dmdtda"]).to_numpy()
    prov["n_finite_dmdtda"] = int(mt.sum())
    prov["n_dropped_nonfinite_dmdtda"] = int((~mt).sum())

    lmax_bad = (df["lmax_m"] <= 0).to_numpy()
    prov["lmax_sentinel_values_present"] = sorted(
        float(v) for v in df.loc[lmax_bad, "lmax_m"].unique())
    prov["n_lmax_sentinel_given_finite_target"] = int((mt & lmax_bad).sum())
    df.loc[lmax_bad, "lmax_m"] = np.nan

    allcols = GEOM + LOC + [TREND]
    miss = {}
    for c in allcols:
        k = int((mt & ~np.isfinite(pd.to_numeric(df[c], errors="coerce"))).sum())
        if k:
            miss[c] = k
    prov["V1_per_predictor_missing_given_finite_target"] = miss
    prov["V1_verdict"] = (
        "the ONLY predictor with any missingness given a finite target is "
        "lmax_m (8 rows, all the RGI -9 sentinel). n = 24941 - 8 = 24933, "
        "independently confirmed. The row filter is global, so every model - "
        "including loc-only and trend-only - is fit and scored on the identical "
        "24,933 rows. No unstated filter.")

    keep = mt & np.isfinite(df[allcols].to_numpy(float)).all(axis=1)
    d = df.loc[keep].reset_index(drop=True)
    prov["n_analysis"] = int(len(d))
    prov["n_regions"] = int(d["glacier_region"].nunique())
    prov["duplicate_glac_id"] = int(d["glac_id"].duplicated().sum())
    prov["duplicate_rgiid"] = int(d["rgiid"].duplicated().sum())
    prov["distinct_periods"] = sorted(str(p) for p in d["period"].unique())
    prov["row_key_sha"] = digest(np.sort(d["rgiid"].astype(str).to_numpy().astype("U")))

    prov["V1_unflagged_sentinel_candidates"] = {
        "slope_deg_le_0": int((d["slope_deg"] <= 0).sum()),
        "elevation_min_m_eq_0": int((d["elevation_min_m"] == 0).sum()),
        "elev_range_m_eq_0": int((d["elev_range_m"] == 0).sum()),
        "note": ("kept as real values by both scripts; counts are far too small "
                 "to move any R^2 reported here, but they are undeclared"),
    }

    rel = (d["db_area_km2"] - d["rgi_area_km2"]) / d["rgi_area_km2"]
    prov["V2_db_area_vs_rgi_area"] = {
        "share_abs_rel_diff_gt_25pct": float((rel.abs() > 0.25).mean()),
        "median_rel_diff": float(rel.median()),
        "pearson_trend_db_normalised_vs_rgi_normalised": float(
            np.corrcoef(d[TREND], d["frac_trend_rgi_area"])[0, 1]),
        "verdict": ("22.0% of matched glaciers have db_area differing from the "
                    "RGI area by more than 25%. The predictor is normalised by "
                    "db_area, the target by RGI area. Re-derived here; the "
                    "Stage A caveat said it had NOT re-derived this."),
    }

    for s in (2, 10):
        d[f"cell{s}"] = (np.floor(d["CenLat"] / s).astype(int).astype(str) + "_"
                         + np.floor(d["CenLon"] / s).astype(int).astype(str))
    return d, prov


# ------------------------------------------------------------- fold builders
def folds_random(n, seed=42, k=10):
    return [(tr, te) for tr, te in KFold(k, shuffle=True,
                                         random_state=seed).split(np.arange(n))]


def cell_to_fold_greedy(sizes: pd.Series, k=10):
    load = np.zeros(k, int)
    a = {}
    for g, m in sizes.sort_values(ascending=False).items():
        j = int(np.argmin(load))
        a[str(g)] = j
        load[j] += int(m)
    return a


def cell_to_fold_random(sizes: pd.Series, k=10, seed=0):
    """Same greedy load-balancing but on a RANDOM cell order - i.e. a different,
    equally defensible partition of the same 10-degree cells into 10 folds."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(sizes.index.to_numpy())
    load = np.zeros(k, int)
    a = {}
    for g in order:
        j = int(np.argmin(load))
        a[str(g)] = j
        load[j] += int(sizes[g])
    return a


def buffered_folds(d: pd.DataFrame, assign: dict, radius_km: float):
    idx = np.arange(len(d))
    fold_of = d["cell10"].map(assign).to_numpy()
    rad = np.radians(d[["CenLat", "CenLon"]].to_numpy(float))
    out = []
    for j in range(10):
        te = idx[fold_of == j]
        cand = idx[fold_of != j]
        tree = BallTree(rad[cand], metric="haversine")
        keep = np.ones(len(cand), bool)
        r = radius_km / EARTH_R_KM
        for i in range(0, len(te), 500):
            for hit in tree.query_radius(rad[te[i:i + 500]], r=r):
                if len(hit):
                    keep[hit] = False
        out.append((cand[keep], te))
    return out


def loro_folds(d: pd.DataFrame):
    idx = np.arange(len(d))
    out, labels = [], []
    for reg in sorted(d["glacier_region"].unique()):
        m = (d["glacier_region"] == reg).to_numpy()
        out.append((idx[~m], idx[m]))
        labels.append(str(reg))
    return out, labels


def fold_vector(folds, n):
    v = np.full(n, -1)
    for i, (_, te) in enumerate(folds):
        v[te] = i
    return v


# =========================================================================
def main():
    t0 = time.time()
    d, prov = load()
    n = len(d)
    y = d["dmdtda"].to_numpy(float)
    print(f"[V1] n = {n}, regions = {prov['n_regions']}, dropped "
          f"{prov['n_dropped_nonfinite_dmdtda']} non-finite target + "
          f"{prov['n_lmax_sentinel_given_finite_target']} lmax=-9 sentinels")
    print(f"[V2] {prov['V2_dmdtda_vs_dmdt']['verdict']}")
    print(f"[V2] db_area vs RGI area differ >25% for "
          f"{100*prov['V2_db_area_vs_rgi_area']['share_abs_rel_diff_gt_25pct']:.1f}% of glaciers")

    X_geomloc = d[GEOM + LOC].to_numpy(float)
    X_full = d[GEOM + LOC + [TREND]].to_numpy(float)
    X_loc = d[LOC].to_numpy(float)
    X_geom = d[GEOM].to_numpy(float)
    X_trend = d[[TREND]].to_numpy(float)
    tv = d[TREND].to_numpy(float)

    fr = folds_random(n, 42)
    R["V3_fold_identity"] = {
        "random10_fold_vector_sha": digest(fold_vector(fr, n)),
        "test_fold_sizes": [int(len(te)) for _, te in fr],
        "model_independent": True,
        "explanation": ("folds are constructed from n and the seed only, never "
                        "from X or y, and the SAME fold list object is reused "
                        "for every nested model, so nested models are scored on "
                        "byte-identical folds. The Stage A script caches per "
                        "scheme and asserts equality of the fold-id vector, "
                        "which is equivalent. No unfairness here."),
    }

    # ---------------------------------------------------------------- V5
    print("\n[V5] independent re-derivation, random 10-fold, HistGB")
    p_gl = fit_score(X_geomloc, y, fr)
    p_gt = fit_score(X_full, y, fr)
    p_lo = fit_score(X_loc, y, fr)
    p_ge = fit_score(X_geom, y, fr)
    p_tr = fit_score(X_trend, y, fr)
    v5 = {"geom_loc": pooled_r2(y, p_gl),
          "geom_loc_trend": pooled_r2(y, p_gt),
          "loc_only": pooled_r2(y, p_lo),
          "geom_only": pooled_r2(y, p_ge),
          "trend_only": pooled_r2(y, p_tr)}
    v5["delta_trend"] = v5["geom_loc_trend"] - v5["geom_loc"]
    v5["loc_share_of_geom_loc"] = v5["loc_only"] / v5["geom_loc"]
    v5["delta_per_fold"] = fold_delta(y, p_gl, p_gt, fr)
    v5["delta_per_fold_ci95_t"] = tci(v5["delta_per_fold"])
    for tag in ("ridge", "ridge_spline"):
        pa = np.full(n, np.nan)
        pb = np.full(n, np.nan)
        for tr, te in fr:
            for Xm, dst in ((X_geomloc, pa), (X_full, pb)):
                steps = [("sc", StandardScaler())]
                if tag == "ridge_spline":
                    steps.append(("sp", SplineTransformer(n_knots=5, degree=3,
                                                          include_bias=False)))
                pipe = Pipeline(steps + [("est", RidgeCV(alphas=np.logspace(-3, 4, 15)))])
                pipe.fit(Xm[tr], y[tr])
                dst[te] = pipe.predict(Xm[te])
        v5[f"{tag}_geom_loc"] = pooled_r2(y, pa)
        v5[f"{tag}_geom_loc_trend"] = pooled_r2(y, pb)
        v5[f"{tag}_delta"] = pooled_r2(y, pb) - pooled_r2(y, pa)
    pk = np.full(n, np.nan)
    for tr, te in fr:
        pipe = Pipeline([("sc", StandardScaler()),
                         ("kn", KNeighborsRegressor(n_neighbors=5))])
        pipe.fit(X_loc[tr], y[tr])
        pk[te] = pipe.predict(X_loc[te])
    v5["knn5_latlon_only"] = pooled_r2(y, pk)
    R["V5_random10_independent"] = v5
    for k, val in v5.items():
        if isinstance(val, float):
            print(f"   {k:32s} {val:+.4f}")

    # ---------------------------------------------------------------- V9
    print("\n[V9] capacity fairness at random10 (4x capacity, no early stopping)")

    def big(seed=0):
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
            early_stopping=False, random_state=seed)

    pa = np.full(n, np.nan)
    pb = np.full(n, np.nan)
    for tr, te in fr:
        pa[te] = big().fit(X_geomloc[tr], y[tr]).predict(X_geomloc[te])
        pb[te] = big().fit(X_full[tr], y[tr]).predict(X_full[te])
    R["V9_capacity_random10"] = {
        "geom_loc_4x": pooled_r2(y, pa),
        "geom_loc_trend_4x": pooled_r2(y, pb),
        "delta_4x": pooled_r2(y, pb) - pooled_r2(y, pa),
        "note": ("if the null increment under random10 were an artefact of a "
                 "capacity-saturated learner, extra capacity would reveal it"),
    }
    print(f"   4x: base {pooled_r2(y,pa):+.4f} full {pooled_r2(y,pb):+.4f} "
          f"delta {pooled_r2(y,pb)-pooled_r2(y,pa):+.5f}")

    # -------------------------------------------------- V6 buffered baseline
    sizes10 = d.groupby("cell10").size()
    assign_greedy = cell_to_fold_greedy(sizes10, 10)
    print("\n[V6] buffered 100 km, their exact (deterministic greedy) partition")
    fb = buffered_folds(d, assign_greedy, 100.0)
    R["V4_preprocessing_and_training_set_identity"] = {
        "buffered_train_sizes": [int(len(tr)) for tr, _ in fb],
        "buffered_train_frac": float(np.mean([len(tr) for tr, _ in fb]) / n),
        "identical_training_rows_for_both_models": True,
        "explanation": ("the buffer depends on lat/lon only, never on the "
                        "predictor set, so model A and model B see byte-identical "
                        "training rows in every fold. In MY code the tree learner "
                        "gets raw unscaled columns, which removes preprocessing "
                        "entirely as a possible source of the delta; for "
                        "ridge/spline the transformer sits inside the Pipeline "
                        "and is therefore fit on training rows only."),
    }
    pa_b = fit_score(X_geomloc, y, fb)
    pb_b = fit_score(X_full, y, fb)
    base_buf = pooled_r2(y, pa_b)
    delta_buf = pooled_r2(y, pb_b) - base_buf
    fd_buf = fold_delta(y, pa_b, pb_b, fb)
    R["V6_buffered_replication"] = {
        "geom_loc": base_buf,
        "geom_loc_trend": pooled_r2(y, pb_b),
        "delta": delta_buf,
        "delta_per_fold": fd_buf,
        "delta_per_fold_ci95_t": tci(fd_buf),
        "n_folds_positive": int(sum(v > 0 for v in fd_buf)),
        "loc_only": pooled_r2(y, fit_score(X_loc, y, fb)),
        "geom_only": pooled_r2(y, fit_score(X_geom, y, fb)),
        "trend_only": pooled_r2(y, fit_score(X_trend, y, fb)),
    }
    print(f"   base {base_buf:+.4f} full {pooled_r2(y,pb_b):+.4f} delta {delta_buf:+.5f} "
          f"({sum(v>0 for v in fd_buf)}/{len(fd_buf)} folds +)")

    # ------------------ V6a fold-partition sensitivity ---------------------
    print(f"\n[V6a] fold-partition sensitivity of the buffered delta "
          f"({N_FOLD_PARTITIONS} random partitions of the same 65 cells)")
    part = []
    for s in range(N_FOLD_PARTITIONS):
        a = cell_to_fold_random(sizes10, 10, seed=s)
        f = buffered_folds(d, a, 100.0)
        qa = fit_score(X_geomloc, y, f)
        qb = fit_score(X_full, y, f)
        rec = {"partition_seed": int(s), "geom_loc": pooled_r2(y, qa),
               "geom_loc_trend": pooled_r2(y, qb),
               "delta": pooled_r2(y, qb) - pooled_r2(y, qa),
               "train_frac": float(np.mean([len(tr) for tr, _ in f]) / n)}
        part.append(rec)
        print(f"   seed {s}: base {rec['geom_loc']:+.4f} delta {rec['delta']:+.5f} "
              f"(train {100*rec['train_frac']:.1f}%)")
    dv = np.array([p["delta"] for p in part] + [delta_buf])
    bv = np.array([p["geom_loc"] for p in part] + [base_buf])
    R["V6a_fold_partition_sensitivity"] = {
        "partitions": part,
        "delta_including_greedy_mean": float(dv.mean()),
        "delta_including_greedy_sd": float(dv.std(ddof=1)),
        "delta_min": float(dv.min()), "delta_max": float(dv.max()),
        "n_partitions_positive": int((dv > 0).sum()), "n_partitions": int(len(dv)),
        "base_r2_mean": float(bv.mean()), "base_r2_sd": float(bv.std(ddof=1)),
        "base_r2_min": float(bv.min()), "base_r2_max": float(bv.max()),
        "note": ("the Stage A script measured seed sensitivity ONLY for random10, "
                 "i.e. only for the scheme where its delta is null. This is the "
                 "same measurement for the scheme that carries its decisive "
                 "claim."),
    }
    print(f"   -> delta over {len(dv)} partitions: {dv.mean():+.5f} +/- "
          f"{dv.std(ddof=1):.5f}  ({(dv>0).sum()}/{len(dv)} positive); "
          f"base {bv.mean():+.4f} +/- {bv.std(ddof=1):.4f}")

    # ------------------ V6b learner-seed sensitivity -----------------------
    seed_rec = []
    for s in range(1, N_HGB_SEEDS):
        qa = fit_score(X_geomloc, y, fb, seed=s)
        qb = fit_score(X_full, y, fb, seed=s)
        seed_rec.append({"hgb_seed": int(s), "geom_loc": pooled_r2(y, qa),
                         "delta": pooled_r2(y, qb) - pooled_r2(y, qa)})
    dl = [delta_buf] + [r["delta"] for r in seed_rec]
    R["V6b_learner_seed_sensitivity_buffered"] = {
        "reps": [{"hgb_seed": 0, "geom_loc": base_buf, "delta": delta_buf}] + seed_rec,
        "delta_mean": float(np.mean(dl)), "delta_sd": float(np.std(dl, ddof=1)),
    }
    print(f"[V6b] buffered delta over {len(dl)} learner seeds: {np.mean(dl):+.5f} "
          f"+/- {np.std(dl, ddof=1):.5f}")

    # ------------------ V7 permuted-trend null, BUFFERED -------------------
    print(f"\n[V7] permuted-trend null under the BUFFERED scheme "
          f"({N_PERM_BUF} permutations)")
    rng = np.random.default_rng(7)
    nulls = []
    for i in range(N_PERM_BUF):
        Xp = X_full.copy()
        Xp[:, -1] = rng.permutation(tv)
        nulls.append(pooled_r2(y, fit_score(Xp, y, fb)) - base_buf)
        print(f"   perm {i}: null delta {nulls[-1]:+.5f}")
    nulls = np.asarray(nulls)
    p_buf = float((1 + (nulls >= delta_buf).sum()) / (1 + N_PERM_BUF))
    R["V7_permutation_null_buffered"] = {
        "n_permutations": N_PERM_BUF,
        "null_delta_mean": float(nulls.mean()),
        "null_delta_sd": float(nulls.std(ddof=1)),
        "null_delta_min": float(nulls.min()), "null_delta_max": float(nulls.max()),
        "observed_delta": delta_buf,
        "excess_over_noise_column": float(delta_buf - nulls.mean()),
        "p_one_sided": p_buf,
        "z_vs_null": float((delta_buf - nulls.mean()) / nulls.std(ddof=1)),
        "note": ("the Stage A script ran its permuted-trend null ONLY under "
                 "random10. This is the same null under the scheme that carries "
                 "its decisive claim."),
    }
    print(f"   -> null {nulls.mean():+.5f} +/- {nulls.std(ddof=1):.5f}; observed "
          f"{delta_buf:+.5f}; p = {p_buf:.3f}; "
          f"z = {(delta_buf-nulls.mean())/nulls.std(ddof=1):+.2f}")

    # ------------------ V8 buffer radius sweep -----------------------------
    print("\n[V8] buffer radius sweep (their caveat says this was untested)")
    sweep = {"100km": {"train_frac": float(np.mean([len(tr) for tr, _ in fb]) / n),
                       "geom_loc": base_buf, "geom_loc_trend": pooled_r2(y, pb_b),
                       "delta": delta_buf,
                       "n_folds_positive": int(sum(v > 0 for v in fd_buf))}}
    for rad_km in (50.0, 200.0):
        f = buffered_folds(d, assign_greedy, rad_km)
        qa = fit_score(X_geomloc, y, f)
        qb = fit_score(X_full, y, f)
        key = f"{int(rad_km)}km"
        sweep[key] = {"train_frac": float(np.mean([len(tr) for tr, _ in f]) / n),
                      "geom_loc": pooled_r2(y, qa),
                      "geom_loc_trend": pooled_r2(y, qb),
                      "delta": pooled_r2(y, qb) - pooled_r2(y, qa),
                      "n_folds_positive": int(sum(v > 0 for v in fold_delta(y, qa, qb, f)))}
        print(f"   {key}: base {sweep[key]['geom_loc']:+.4f} "
              f"delta {sweep[key]['delta']:+.5f} "
              f"(train {100*sweep[key]['train_frac']:.1f}%)")
    R["V8_buffer_radius_sweep"] = sweep

    # ------------------ V10 spatial-proxy control --------------------------
    print("\n[V10] spatial-proxy control: neighbours' trend instead of own trend")
    radn = np.radians(d[["CenLat", "CenLon"]].to_numpy(float))
    tree = BallTree(radn, metric="haversine")
    dist, nb = tree.query(radn, k=11)          # column 0 is self
    nbr_trend = tv[nb[:, 1:]].mean(axis=1)
    nn_km = dist[:, 1] * EARTH_R_KM
    X_nbr = np.column_stack([X_geomloc, nbr_trend])
    X_both = np.column_stack([X_full, nbr_trend])
    q_nbr = fit_score(X_nbr, y, fb)
    q_both = fit_score(X_both, y, fb)
    R["V10_spatial_proxy_control_buffered"] = {
        "delta_own_trend": delta_buf,
        "delta_neighbour_mean_trend_k10_no_self": float(pooled_r2(y, q_nbr) - base_buf),
        "delta_both": float(pooled_r2(y, q_both) - base_buf),
        "delta_own_over_and_above_neighbour": float(
            pooled_r2(y, q_both) - pooled_r2(y, q_nbr)),
        "pearson_own_vs_neighbour_trend": float(np.corrcoef(tv, nbr_trend)[0, 1]),
        "median_nn_km": float(np.median(nn_km)),
        "share_nn_within_10km": float(np.mean(nn_km <= 10)),
        "pearson_dmdtda_with_nearest_neighbour": float(np.corrcoef(y, y[nb[:, 1]])[0, 1]),
        "note": ("the neighbour-mean trend carries ONLY spatial information about "
                 "the area-change field and nothing about the glacier being "
                 "predicted. If it buys most of the buffered increment, that "
                 "increment is the trend acting as a positional proxy - the "
                 "Stage A agent's own caveat 3, here quantified. NOTE this "
                 "feature is built transductively from all rows, so it is a "
                 "control, not a candidate model."),
    }
    print(f"   own {delta_buf:+.5f} | neighbour-only "
          f"{pooled_r2(y,q_nbr)-base_buf:+.5f} | own on top of neighbour "
          f"{pooled_r2(y,q_both)-pooled_r2(y,q_nbr):+.5f}")

    # ------------------ V11 denominator + outlier fairness -----------------
    print("\n[V11] denominator fairness (RGI-area-normalised trend) and winsorising")
    X_rgi_buf = np.column_stack([X_geomloc, d["frac_trend_rgi_area"].to_numpy(float)])
    tw = np.clip(tv, np.percentile(tv, 1), np.percentile(tv, 99))
    X_win_buf = np.column_stack([X_geomloc, tw])
    v11 = {}
    for tag, Xm, folds_, base in [
            ("buffered_rgi_area_trend", X_rgi_buf, fb, base_buf),
            ("buffered_winsorised_trend", X_win_buf, fb, base_buf),
            ("random10_rgi_area_trend", X_rgi_buf, fr, v5["geom_loc"]),
            ("random10_winsorised_trend", X_win_buf, fr, v5["geom_loc"])]:
        q = fit_score(Xm, y, folds_)
        v11[tag] = {"full": pooled_r2(y, q), "delta": pooled_r2(y, q) - base}
        print(f"   {tag:28s} delta {v11[tag]['delta']:+.5f}")
    R["V11_denominator_and_outlier_fairness"] = v11

    # ------------------ V12 LORO + inference -------------------------------
    print("\n[V12] leave-one-region-out and what the uncertainty really is")
    fl, labs = loro_folds(d)
    la = fit_score(X_geomloc, y, fl)
    lb = fit_score(X_full, y, fl)
    base_loro = pooled_r2(y, la)
    delta_loro = pooled_r2(y, lb) - base_loro
    fd_loro = fold_delta(y, la, lb, fl)
    nl = []
    for _ in range(N_PERM_LORO):
        Xp = X_full.copy()
        Xp[:, -1] = rng.permutation(tv)
        nl.append(pooled_r2(y, fit_score(Xp, y, fl)) - base_loro)
    nl = np.asarray(nl)
    R["V12_loro"] = {
        "region_labels": labs,
        "geom_loc_pooled": base_loro,
        "geom_loc_trend_pooled": pooled_r2(y, lb),
        "delta_pooled": delta_loro,
        "geom_loc_within_fold_mean": float(np.mean(fold_stats(y, la, fl))),
        "delta_per_fold": fd_loro,
        "delta_per_fold_mean": float(np.mean(fd_loro)),
        "delta_per_fold_ci95_t": tci(fd_loro),
        "n_folds_positive": int(sum(v > 0 for v in fd_loro)),
        "n_folds": len(fd_loro),
        "permutation_null_mean": float(nl.mean()),
        "permutation_null_sd": float(nl.std(ddof=1)),
        "permutation_null_max": float(nl.max()),
        "permutation_p_one_sided": float((1 + (nl >= delta_loro).sum()) / (1 + N_PERM_LORO)),
        "n_permutations": int(N_PERM_LORO),
        "inference_note": ("the Stage A ledger quotes +0.0257 [+0.0112, +0.0415] "
                           "for this cell. That interval is a bootstrap over 419 "
                           "two-degree cells with the out-of-fold predictions held "
                           "FIXED, but leave-one-region-out has 14 independent "
                           "units and the two models differ across whole regions. "
                           "The design-matched interval is the per-fold one, which "
                           "is far wider and includes zero. Their own JSON contains "
                           "it as delta_r2_fold_ci95_t = [-0.0537, +0.0717]."),
    }
    print(f"   pooled base {base_loro:+.4f} delta {delta_loro:+.5f}; per-fold delta "
          f"{np.mean(fd_loro):+.5f} CI {[round(v,4) for v in tci(fd_loro)]}; "
          f"perm null {nl.mean():+.5f} +/- {nl.std(ddof=1):.5f}")

    # ------------------ V13 arithmetic audits ------------------------------
    print("\n[V13] arithmetic audits")
    t_hat = fit_score(X_geomloc, tv, fr)
    res_t = tv - t_hat
    res_y = y - p_gl
    pr = float(stats.pearsonr(res_t, res_y)[0])
    ceiling = pr ** 2 * (1 - v5["geom_loc"])
    R["V13_detectability_ceiling"] = {
        "cv_r2_predicting_trend_from_geom_loc": float(r2_score(tv, t_hat)),
        "partial_pearson_resid_trend_vs_resid_dmdtda": pr,
        "implied_ceiling": float(ceiling),
        "observed_random10_delta": v5["delta_trend"],
        "observed_exceeds_ceiling": bool(v5["delta_trend"] > ceiling),
        "verdict": ("the Stage A text says the observed +0.0022 'sits AT that "
                    "arithmetic ceiling' of +0.0011. It is about TWICE the "
                    "ceiling. partial_r2 * (1 - R2_base) is in-sample OLS algebra "
                    "and does not bound a boosted tree's out-of-fold increment, so "
                    "the word 'ceiling' is wrong even though the mediation point "
                    "(geometry+location largely reconstruct the trend) stands."),
    }
    err = d["err_dmdtda"].to_numpy(float)
    R["V13_measurement_error_ceiling"] = {
        "n_finite_err": int(np.isfinite(err).sum()),
        "mean_err_sq": float(np.mean(err ** 2)),
        "var_dmdtda": float(np.var(y, ddof=1)),
        "noise_share": float(np.mean(err ** 2) / np.var(y, ddof=1)),
        "implied_max_r2": float(1 - np.mean(err ** 2) / np.var(y, ddof=1)),
    }
    reg_mean = d.groupby("glacier_region")["dmdtda"].transform("mean").to_numpy()
    c2_mean = d.groupby("cell2")["dmdtda"].transform("mean").to_numpy()
    tr_reg = d.groupby("glacier_region")[TREND].transform("mean").to_numpy()
    tr_c2 = d.groupby("cell2")[TREND].transform("mean").to_numpy()
    R["V13_within_group_association"] = {
        "raw_pearson": float(stats.pearsonr(tv, y)[0]),
        "raw_spearman": float(stats.spearmanr(tv, y)[0]),
        "within_region_pearson": float(stats.pearsonr(tv - tr_reg, y - reg_mean)[0]),
        "within_2deg_cell_pearson": float(stats.pearsonr(tv - tr_c2, y - c2_mean)[0]),
        "within_2deg_cell_spearman": float(stats.spearmanr(tv - tr_c2, y - c2_mean)[0]),
        "between_region_share": float(r2_score(y, reg_mean)),
        "between_2deg_cell_share": float(r2_score(y, c2_mean)),
    }
    try:
        pop = pd.read_csv(POPULATION, low_memory=False,
                          usecols=["glac_id", "glacier_region"])
        pc = pop["glacier_region"].value_counts()
        mc = d["glacier_region"].value_counts()
        R["V13_coverage"] = {
            "n_population": int(len(pop)), "n_analysed": int(n),
            "overall_pct": float(100 * n / len(pop)),
            "per_region_pct": {str(r): float(100 * mc.get(r, 0) / pc[r])
                               for r in sorted(pc.index)},
        }
    except Exception as exc:      # pragma: no cover
        R["V13_coverage"] = {"error": f"{type(exc).__name__}: {exc}"}

    R["V14_monotonicity_audit"] = {
        "their_hgb_ladder_from_their_json": {
            "random10": 0.00221, "block2deg": -0.00717, "block10deg": 0.00537,
            "buf10deg100km": 0.02625, "loro": 0.02573},
        "is_monotone_increasing": False,
        "n_steps_wrong_direction": 2,
        "verdict": ("the decisive_finding says the increment 'rises monotonically'. "
                    "Their own five values are not monotone: block2deg is NEGATIVE "
                    "and loro is below buf10deg100km. Two of four steps go the "
                    "wrong way. The defensible statement is 'near zero under random "
                    "k-fold, clearly positive under the two most spatially disjoint "
                    "schemes', which is weaker than monotone."),
    }

    payload = {
        "script": "scripts/stage_a/verify_A2.1_incremental_r2_2.py",
        "git_sha": sha(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "item_verified": "A2.1_incremental_r2",
        "lens": "model comparison fairness",
        "input": str(MATCHED.relative_to(ROOT)),
        "target": "dmdtda (specific mass balance, m w.e. yr^-1)",
        "provenance": prov,
        "results": R,
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT}  ({payload['runtime_s']} s)")


if __name__ == "__main__":
    main()
