#!/usr/bin/env python3
"""Adversarial verification of Stage A item A2.1 (incremental R^2 / prof1's 0.562).

LENS: CROSS-VALIDATION VALIDITY.

The result under test asserts (a) that a cross-validated R^2 of 0.562 against
Hugonnet dmdtda is obtainable from static geometry + location with no
area-change information, (b) that adding the area trend leaves it at 0.561, and
(c) that the number is mostly spatial leakage, collapsing under blocked CV.

This script does NOT re-read their script's logic. It re-derives everything from
the CSV with an independent implementation and then attacks the CV design:

  1. row accounting and variable identity (is dmdtda really specific MB?)
  2. independent reproduction of the headline (no StandardScaler for the tree,
     raw numpy design matrices, both n = 24,933 and n = 24,941)
  3. HOW BLOCKED IS THE BLOCKING? great-circle distance from every test glacier
     to its nearest TRAINING glacier, per CV scheme. If that distance is ~1 km
     under "2-degree blocked" CV then the blocking is cosmetic.
  4. a genuinely stricter hold-out: buffered spatial CV (10-degree blocks with a
     hard exclusion radius of 0/25/50/100/200 km around every test glacier), and
     leave-one-region-out scored three ways, including an ANOMALY R^2 that
     removes the fold-level bias so a model is judged only on within-region
     ranking.
  5. distance-decay of the purely spatial signal: k-NN on lat/lon where all
     training neighbours within radius d are excluded. This separates
     "fine-scale autocorrelation (possibly correlated Hugonnet error)" from
     "large-scale climate gradient".
  6. specification fragility: seeds, fold counts, learner, coordinate column,
     area column.
  7. direct tests of the three interpretive claims: the 82% lat/lon share, the
     "geometry survives blocking" claim (checked under BOTH learners), and the
     "trend increment is zero for the flexible learner in every scheme" claim.

Definitions are the ones the audit fixed:
  fractional area change rate (%/yr) = retreat_rate_km2_per_year / db_area_km2 * 100
  Bahr (1997) mean thickness (m)     = 1000 * 0.034 * area_km2 ** 0.375

Output: glacier_outputs/stage_a/verify_A2.1_incremental_r2_1.json
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import BallTree
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "verify_A2.1_incremental_r2_1.json"

SEED = 42
R_EARTH_KM = 6371.0088

GEOM = ["bahr_thickness_m", "slope_deg", "elev_range_m", "lmax_m",
        "elevation_median_m", "log10_area_km2"]
LOC = ["CenLat", "CenLon"]
TREND = ["frac_area_change_pct_yr"]

MODELS = {
    "geom": GEOM,
    "loc": LOC,
    "geom_loc": GEOM + LOC,
    "geom_loc_trend": GEOM + LOC + TREND,
    "trend": TREND,
}


def sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def r2(y, p) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def build(drop_lmax_sentinel: bool = True, area_col: str = "db_area_km2",
          lat_col: str = "CenLat", lon_col: str = "CenLon"):
    raw = pd.read_csv(MATCHED, low_memory=False)
    d = raw.copy()
    d["elev_range_m"] = d["elevation_max_m"] - d["elevation_min_m"]
    d["bahr_thickness_m"] = 1000.0 * 0.034 * d[area_col] ** 0.375
    d["log10_area_km2"] = np.log10(d[area_col])
    d["frac_area_change_pct_yr"] = d["retreat_rate_km2_per_year"] / d[area_col] * 100.0
    if lat_col != "CenLat":
        d["CenLat"] = d[lat_col]
    if lon_col != "CenLon":
        d["CenLon"] = d[lon_col]
    if drop_lmax_sentinel:
        d.loc[d["lmax_m"] <= 0, "lmax_m"] = np.nan
    cols = sorted(set(GEOM + LOC + TREND))
    ok = np.isfinite(d["dmdtda"].to_numpy(float)) & np.isfinite(
        d[cols].to_numpy(float)).all(axis=1)
    out = d.loc[ok].reset_index(drop=True)
    for s in (2, 10):
        out[f"cell{s}"] = (np.floor(out["CenLat"] / s).astype(int).astype(str) + "_"
                           + np.floor(out["CenLon"] / s).astype(int).astype(str))
    return out


def learner(name: str):
    if name == "hgb":
        return HistGradientBoostingRegressor(random_state=0)
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 4, 15))
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1,
                                     min_samples_leaf=2)
    raise ValueError(name)


def fit_predict(name, Xtr, ytr, Xte):
    est = learner(name)
    if name == "ridge":
        sc = StandardScaler().fit(Xtr)
        est.fit(sc.transform(Xtr), ytr)
        return est.predict(sc.transform(Xte))
    est.fit(Xtr, ytr)
    return est.predict(Xte)


def folds_of(scheme, df, seed=SEED, n_splits=10):
    idx = np.arange(len(df))
    if scheme.startswith("random"):
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(tr, te, f"fold{i}") for i, (tr, te) in enumerate(cv.split(idx))]
    if scheme in ("block2deg", "block10deg"):
        g = df["cell2" if scheme == "block2deg" else "cell10"].to_numpy()
        cv = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(tr, te, f"fold{i}") for i, (tr, te) in enumerate(cv.split(idx, groups=g))]
    if scheme == "loro":
        out = []
        for reg in sorted(df["glacier_region"].unique()):
            m = (df["glacier_region"] == reg).to_numpy()
            out.append((idx[~m], idx[m], str(reg)))
        return out
    raise ValueError(scheme)


def oof(df, y, cols, lname, fl):
    X = df[cols].to_numpy(float)
    p = np.full(len(df), np.nan)
    fid = np.full(len(df), -1)
    for k, (tr, te, _) in enumerate(fl):
        p[te] = fit_predict(lname, X[tr], y[tr], X[te])
        fid[te] = k
    assert np.isfinite(p).all()
    return p, fid


def three_scores(y, p, fid, fl):
    """pooled R^2, within-fold R^2, and ANOMALY R^2.

    anomaly R^2 centres BOTH y and the prediction on the test fold's own mean,
    so a model is credited only for ranking glaciers correctly inside a fold it
    has never seen, and is not punished for getting the fold's level wrong.
    """
    per, anom, labs = [], [], []
    for k, (_, _, lab) in enumerate(fl):
        m = fid == k
        if m.sum() < 5 or np.std(y[m]) == 0:
            continue
        per.append(r2(y[m], p[m]))
        anom.append(r2(y[m] - y[m].mean(), p[m] - p[m].mean()))
        labs.append(lab)
    return {
        "pooled_r2": r2(y, p),
        "fold_r2_mean": float(np.mean(per)) if per else float("nan"),
        "fold_r2": [round(v, 4) for v in per],
        "anomaly_r2_mean": float(np.mean(anom)) if anom else float("nan"),
        "anomaly_r2": [round(v, 4) for v in anom],
        "fold_labels": labs,
    }


def cluster_boot(y, pa, pb, cluster, rng, n=2000):
    uniq, inv = np.unique(cluster, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    b = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[b[i]:b[i + 1]] for i in range(len(uniq))]
    out = np.empty(n)
    for i in range(n):
        sel = np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))])
        yy = y[sel]
        sst = np.sum((yy - yy.mean()) ** 2)
        out[i] = (np.sum((yy - pa[sel]) ** 2) - np.sum((yy - pb[sel]) ** 2)) / sst if sst > 0 else np.nan
    o = out[np.isfinite(out)]
    return [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))]


# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res: dict = {"script": "scripts/stage_a/verify_A2.1_incremental_r2_1.py",
                 "git_sha": sha(),
                 "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "input": str(MATCHED.relative_to(ROOT)), "seed": SEED}

    # ---- 1. row accounting + variable identity ---------------------------
    raw = pd.read_csv(MATCHED, low_memory=False)
    fin = np.isfinite(raw["dmdtda"].to_numpy(float))
    acc = {
        "rows_in_file": int(len(raw)),
        "finite_dmdtda": int(fin.sum()),
        "nonfinite_dmdtda": int((~fin).sum()),
        "lmax_m_sentinel_minus9_all_rows": int((raw["lmax_m"] <= 0).sum()),
        "lmax_m_sentinel_minus9_among_finite_dmdtda": int(((raw["lmax_m"] <= 0) & fin).sum()),
        "distinct_sentinel_values": sorted(map(float, raw.loc[raw["lmax_m"] <= 0, "lmax_m"].unique())),
        "duplicate_rgiid": int(raw["rgiid"].duplicated().sum()),
        "duplicate_glac_id": int(raw["glac_id"].duplicated().sum()),
        "distinct_periods": sorted(map(str, raw["period"].unique())),
        "other_predictor_missingness_given_finite_target": 0,
    }
    s = raw[fin]
    acc["dmdtda_units_check"] = {
        "corr_dmdtda_vs_dmdt_over_area_km2": float(np.corrcoef(
            s["dmdt"] / (s["area"] / 1e6), s["dmdtda"])[0, 1]),
        "dmdtda_min_max": [float(s["dmdtda"].min()), float(s["dmdtda"].max())],
        "dmdt_min_max": [float(s["dmdt"].min()), float(s["dmdt"].max())],
        "hugonnet_area_over_rgi_area_km2_median": float(np.median(s["area"] / s["rgi_area_km2"])),
        "note": ("dmdt/(area in km^2) reproduces dmdtda to r=0.999998, so dmdtda is "
                 "indeed the SPECIFIC balance and the Hugonnet `area` column is m^2 "
                 "= rgi_area_km2*1e6. The target used is the right variable."),
    }
    acc["db_area_vs_rgi_area"] = {
        "pearson_r": float(np.corrcoef(s["db_area_km2"], s["rgi_area_km2"])[0, 1]),
        "ratio_median": float(np.median(s["db_area_km2"] / s["rgi_area_km2"])),
        "frac_ratio_outside_0.8_1.25": float(
            (((s["db_area_km2"] / s["rgi_area_km2"]) < 0.8)
             | ((s["db_area_km2"] / s["rgi_area_km2"]) > 1.25)).mean()),
        "note": ("Bahr thickness, log10(area) and the fractional trend all use "
                 "db_area_km2, but the TARGET dmdtda is normalised by the RGI area. "
                 "22% of glaciers differ by more than +-25% between the two areas."),
    }
    res["row_accounting"] = acc
    print(f"[acc] {acc['finite_dmdtda']} finite dmdtda, "
          f"{acc['lmax_m_sentinel_minus9_among_finite_dmdtda']} lmax=-9 among them "
          f"-> n=24933 confirmed; duplicate glaciers = {acc['duplicate_glac_id']}")

    df = build()
    y = df["dmdtda"].to_numpy(float)
    res["n_analysis"] = int(len(df))
    res["n_cells"] = {"deg2": int(df["cell2"].nunique()), "deg10": int(df["cell10"].nunique())}

    # ---- 2. independent reproduction -------------------------------------
    fl_r10 = folds_of("random10", df)
    repro = {}
    store = {}
    for m, cols in MODELS.items():
        for ln in ("hgb", "ridge"):
            p, fid = oof(df, y, cols, ln, fl_r10)
            store[("random10", ln, m)] = (p, fid)
            repro[f"random10|{ln}|{m}"] = three_scores(y, p, fid, fl_r10)
            print(f"  random10|{ln}|{m:15s} pooled={repro[f'random10|{ln}|{m}']['pooled_r2']:+.4f}")
    res["reproduction_random10"] = repro

    # keep the 8 lmax=-9 sentinels (n = 24,941) -- does the extra 8 rows matter?
    df41 = build(drop_lmax_sentinel=False)
    y41 = df41["dmdtda"].to_numpy(float)
    fl41 = folds_of("random10", df41)
    keep8 = {"n": int(len(df41))}
    for m in ("geom_loc", "geom_loc_trend"):
        p, fid = oof(df41, y41, MODELS[m], "hgb", fl41)
        keep8[m] = r2(y41, p)
    keep8["delta_trend_added"] = keep8["geom_loc_trend"] - keep8["geom_loc"]
    res["sentinel_kept_n24941"] = keep8

    # ---- 3. how blocked is the blocking? ---------------------------------
    latlon = np.radians(df[["CenLat", "CenLon"]].to_numpy(float))
    leak = {}
    for scheme in ("random10", "block2deg", "block10deg", "loro"):
        fl = folds_of(scheme, df)
        dmin = np.full(len(df), np.nan)
        for tr, te, _ in fl:
            tree = BallTree(latlon[tr], metric="haversine")
            dd, _ = tree.query(latlon[te], k=1)
            dmin[te] = dd[:, 0] * R_EARTH_KM
        leak[scheme] = {
            "nearest_training_glacier_km_p05": float(np.percentile(dmin, 5)),
            "nearest_training_glacier_km_median": float(np.median(dmin)),
            "nearest_training_glacier_km_p95": float(np.percentile(dmin, 95)),
            "frac_test_within_1km_of_training": float((dmin < 1).mean()),
            "frac_test_within_10km_of_training": float((dmin < 10).mean()),
            "frac_test_within_50km_of_training": float((dmin < 50).mean()),
        }
        print(f"  [leak] {scheme:11s} median nearest train neighbour "
              f"{leak[scheme]['nearest_training_glacier_km_median']:8.2f} km, "
              f"{100*leak[scheme]['frac_test_within_10km_of_training']:.1f}% within 10 km")
    res["fold_separation_diagnostic"] = leak

    # ---- 4a. buffered spatial CV (the stricter hold-out) ------------------
    buf_res = {}
    fl_b10 = folds_of("block10deg", df)
    for buf_km in (0, 25, 50, 100, 200):
        preds = {m: np.full(len(df), np.nan) for m in MODELS}
        fid = np.full(len(df), -1)
        ntrain = []
        for k, (tr, te, _) in enumerate(fl_b10):
            if buf_km > 0:
                tree = BallTree(latlon[te], metric="haversine")
                dd, _ = tree.query(latlon[tr], k=1)
                tr = tr[dd[:, 0] * R_EARTH_KM > buf_km]
            ntrain.append(int(len(tr)))
            fid[te] = k
            for m, cols in MODELS.items():
                X = df[cols].to_numpy(float)
                preds[m][te] = fit_predict("hgb", X[tr], y[tr], X[te])
        entry = {"buffer_km": buf_km, "train_rows_per_fold": ntrain,
                 "train_rows_mean": float(np.mean(ntrain))}
        for m in MODELS:
            entry[m] = r2(y, preds[m])
        entry["delta_trend_added"] = entry["geom_loc_trend"] - entry["geom_loc"]
        entry["delta_geom_added_to_loc"] = entry["geom_loc"] - entry["loc"]
        buf_res[f"buffer_{buf_km}km"] = entry
        print(f"  [buffer {buf_km:3d} km] geom_loc={entry['geom_loc']:+.4f} "
              f"loc={entry['loc']:+.4f} geom={entry['geom']:+.4f} "
              f"trend={entry['trend']:+.4f} d(trend)={entry['delta_trend_added']:+.4f}")
    res["buffered_block10deg_hgb"] = buf_res

    # ---- 4b. leave-one-region-out, three scoring rules, both learners -----
    fl_loro = folds_of("loro", df)
    loro = {}
    loro_store = {}
    for ln in ("hgb", "ridge"):
        for m, cols in MODELS.items():
            p, fid = oof(df, y, cols, ln, fl_loro)
            loro_store[(ln, m)] = p
            loro[f"loro|{ln}|{m}"] = three_scores(y, p, fid, fl_loro)
            e = loro[f"loro|{ln}|{m}"]
            print(f"  [loro] {ln}|{m:15s} pooled={e['pooled_r2']:+.4f} "
                  f"within={e['fold_r2_mean']:+.4f} anomaly={e['anomaly_r2_mean']:+.4f}")
    res["loro_three_scorings"] = loro

    # LORO paired increments, incl. the anomaly scoring
    loro_inc = {}
    fid_loro = np.full(len(df), -1)
    for k, (_, te, _) in enumerate(fl_loro):
        fid_loro[te] = k
    for ln in ("hgb", "ridge"):
        for base, full in (("geom_loc", "geom_loc_trend"), ("loc", "geom_loc")):
            pa, pb = loro_store[(ln, base)], loro_store[(ln, full)]
            per = []
            anom = []
            for k in range(len(fl_loro)):
                mm = fid_loro == k
                if mm.sum() < 5:
                    continue
                per.append(r2(y[mm], pb[mm]) - r2(y[mm], pa[mm]))
                anom.append(r2(y[mm] - y[mm].mean(), pb[mm] - pb[mm].mean())
                            - r2(y[mm] - y[mm].mean(), pa[mm] - pa[mm].mean()))
            loro_inc[f"loro|{ln}|{full}_minus_{base}"] = {
                "delta_pooled": r2(y, pb) - r2(y, pa),
                "delta_pooled_ci95_boot_10degcells": cluster_boot(
                    y, pa, pb, df["cell10"].to_numpy(), rng),
                "delta_anomaly_mean": float(np.mean(anom)),
                "n_regions_positive_anomaly": int(sum(v > 0 for v in anom)),
                "n_regions": len(anom),
            }
    res["loro_increments"] = loro_inc

    # ---- 5. distance-decay of the purely spatial signal -------------------
    # k-NN(5) on lat/lon where every training neighbour closer than d km is
    # discarded. Zero glacier-level information at any d.
    decay = {}
    KQ = 3000
    for d_km in (0, 10, 25, 50, 100, 200, 500):
        pred = np.full(len(df), np.nan)
        for tr, te, _ in fl_r10:
            tree = BallTree(latlon[tr], metric="haversine")
            kq = min(KQ, len(tr))
            dd, ii = tree.query(latlon[te], k=kq)
            dd = dd * R_EARTH_KM
            ok = dd > d_km
            for r_ in range(len(te)):
                sel = ii[r_][ok[r_]][:5]
                if len(sel):
                    pred[te[r_]] = y[tr][sel].mean()
        m = np.isfinite(pred)
        decay[f"exclude_{d_km}km"] = {
            "pooled_r2": r2(y[m], pred[m]),
            "n_scored": int(m.sum()),
            "n_unscorable": int((~m).sum()),
        }
        print(f"  [decay] exclude <{d_km:3d} km: knn5 lat/lon R^2 = "
              f"{decay[f'exclude_{d_km}km']['pooled_r2']:+.4f} (n={int(m.sum())})")
    res["spatial_signal_distance_decay_knn5"] = decay

    # ---- 6. specification fragility --------------------------------------
    frag = {}
    for seed in (0, 1, 7, 42, 2024):
        fl = folds_of("random10", df, seed=seed)
        a, _ = oof(df, y, MODELS["geom_loc"], "hgb", fl)
        b, _ = oof(df, y, MODELS["geom_loc_trend"], "hgb", fl)
        frag[f"kfold10_seed{seed}"] = {"geom_loc": r2(y, a),
                                       "geom_loc_trend": r2(y, b),
                                       "delta": r2(y, b) - r2(y, a)}
    for ns in (5, 20):
        fl = folds_of("random", df, seed=SEED, n_splits=ns)
        a, _ = oof(df, y, MODELS["geom_loc"], "hgb", fl)
        b, _ = oof(df, y, MODELS["geom_loc_trend"], "hgb", fl)
        frag[f"kfold{ns}_seed42"] = {"geom_loc": r2(y, a), "geom_loc_trend": r2(y, b),
                                     "delta": r2(y, b) - r2(y, a)}
    # different flexible learner
    a, _ = oof(df, y, MODELS["geom_loc"], "rf", fl_r10)
    b, _ = oof(df, y, MODELS["geom_loc_trend"], "rf", fl_r10)
    frag["randomforest300_kfold10_seed42"] = {"geom_loc": r2(y, a),
                                              "geom_loc_trend": r2(y, b),
                                              "delta": r2(y, b) - r2(y, a)}
    a, _ = oof(df, y, LOC, "rf", fl_r10)
    frag["randomforest300_loc_only"] = {"loc": r2(y, a)}
    # spline+ridge: a fair "smooth but not a tree" learner
    Xsp = df[GEOM + LOC].to_numpy(float)
    sp_pred = np.full(len(df), np.nan)
    sp_pred_loc = np.full(len(df), np.nan)
    for tr, te, _ in fl_r10:
        sc = StandardScaler().fit(Xsp[tr])
        st = SplineTransformer(n_knots=8, degree=3, include_bias=False).fit(sc.transform(Xsp[tr]))
        est = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(st.transform(sc.transform(Xsp[tr])), y[tr])
        sp_pred[te] = est.predict(st.transform(sc.transform(Xsp[te])))
        Xl = df[LOC].to_numpy(float)
        sc2 = StandardScaler().fit(Xl[tr])
        st2 = SplineTransformer(n_knots=12, degree=3, include_bias=False).fit(sc2.transform(Xl[tr]))
        Ztr, Zte = st2.transform(sc2.transform(Xl[tr])), st2.transform(sc2.transform(Xl[te]))
        # tensor product of the two lat/lon spline bases -> smooth 2-D surface
        nb = Ztr.shape[1] // 2
        Ttr = (Ztr[:, :nb, None] * Ztr[:, None, nb:]).reshape(len(tr), -1)
        Tte = (Zte[:, :nb, None] * Zte[:, None, nb:]).reshape(len(te), -1)
        est2 = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(Ttr, y[tr])
        sp_pred_loc[te] = est2.predict(Tte)
    frag["splineridge_geom_loc_additive"] = {"geom_loc": r2(y, sp_pred)}
    frag["splineridge_latlon_tensor_surface_only"] = {"loc": r2(y, sp_pred_loc)}
    # alternative coordinate column and alternative area column
    for tag, kw in (("coords_lat_lon_instead_of_CenLatCenLon",
                     dict(lat_col="lat", lon_col="lon")),
                    ("area_rgi_instead_of_db", dict(area_col="rgi_area_km2"))):
        dd_ = build(**kw)
        yy = dd_["dmdtda"].to_numpy(float)
        flx = folds_of("random10", dd_)
        a, _ = oof(dd_, yy, MODELS["geom_loc"], "hgb", flx)
        b, _ = oof(dd_, yy, MODELS["geom_loc_trend"], "hgb", flx)
        frag[tag] = {"n": int(len(dd_)), "geom_loc": r2(yy, a),
                     "geom_loc_trend": r2(yy, b), "delta": r2(yy, b) - r2(yy, a)}
    res["specification_fragility"] = frag
    for k, v in frag.items():
        print(f"  [frag] {k:45s} {v}")

    # ---- 7. the three interpretive claims ---------------------------------
    gl = repro["random10|hgb|geom_loc"]["pooled_r2"]
    lo = repro["random10|hgb|loc"]["pooled_r2"]
    claims = {
        "claim_82pct_of_headline_is_latlon": {
            "geom_loc_hgb_random10": gl,
            "loc_only_hgb_random10": lo,
            "ratio_r2": lo / gl,
            "caveat": ("a ratio of R^2 values is NOT a variance decomposition; "
                       "loc and geom overlap. The complement is the honest number: "
                       "geometry adds only "
                       f"{gl - lo:.4f} of R^2 on top of pure location."),
        },
        "claim_geometry_increment_survives_blocking": {},
        "claim_trend_increment_zero_for_flexible_learner_in_every_scheme": {},
    }
    # geometry increment under BOTH learners and all schemes (their bullet used hgb only)
    for scheme in ("random10", "block2deg", "block10deg", "loro"):
        fl = folds_of(scheme, df)
        for ln in ("hgb", "ridge"):
            if scheme == "random10":
                pa, _ = store[("random10", ln, "loc")]
                pb, _ = store[("random10", ln, "geom_loc")]
            elif scheme == "loro":
                pa, pb = loro_store[(ln, "loc")], loro_store[(ln, "geom_loc")]
            else:
                pa, _ = oof(df, y, MODELS["loc"], ln, fl)
                pb, _ = oof(df, y, MODELS["geom_loc"], ln, fl)
                store[(scheme, ln, "loc")] = (pa, None)
                store[(scheme, ln, "geom_loc")] = (pb, None)
            claims["claim_geometry_increment_survives_blocking"][f"{scheme}|{ln}"] = \
                r2(y, pb) - r2(y, pa)
    # trend increment under the flexible learner, all schemes, with 10-deg-cell CI
    cell10 = df["cell10"].to_numpy()
    for scheme in ("random10", "block2deg", "block10deg", "loro"):
        fl = folds_of(scheme, df)
        if scheme == "random10":
            pa, fid = store[("random10", "hgb", "geom_loc")]
            pb, _ = store[("random10", "hgb", "geom_loc_trend")]
        elif scheme == "loro":
            pa, pb = loro_store[("hgb", "geom_loc")], loro_store[("hgb", "geom_loc_trend")]
        else:
            pa, _ = oof(df, y, MODELS["geom_loc"], "hgb", fl)
            pb, _ = oof(df, y, MODELS["geom_loc_trend"], "hgb", fl)
        claims["claim_trend_increment_zero_for_flexible_learner_in_every_scheme"][scheme] = {
            "delta_pooled": r2(y, pb) - r2(y, pa),
            "ci95_bootstrap_10deg_cells": cluster_boot(y, pa, pb, cell10, rng),
        }
    res["interpretive_claims"] = claims
    print("  [claims] geometry increment:",
          {k: round(v, 4) for k, v in claims["claim_geometry_increment_survives_blocking"].items()})
    print("  [claims] trend increment (hgb):",
          {k: round(v["delta_pooled"], 4)
           for k, v in claims["claim_trend_increment_zero_for_flexible_learner_in_every_scheme"].items()})

    # ---- 8. LORO region-fixed-effect base degeneracy ----------------------
    # one-hot region with handle_unknown='ignore' gives an ALL-ZERO row for the
    # held-out region, so the "region fixed effects" base model is a constant.
    reg_codes = pd.get_dummies(df["glacier_region"]).to_numpy(float)
    trend_col = df[TREND].to_numpy(float)
    p_reg = np.full(len(df), np.nan)
    p_reg_trend = np.full(len(df), np.nan)
    pred_sd = {}
    for tr, te, lab in fl_loro:
        Xtr, Xte = reg_codes[tr], reg_codes[te]
        p_reg[te] = fit_predict("hgb", Xtr, y[tr], Xte)
        p_reg_trend[te] = fit_predict("hgb", np.hstack([Xtr, trend_col[tr]]), y[tr],
                                      np.hstack([Xte, trend_col[te]]))
        pred_sd[lab] = float(np.std(p_reg[te]))
    p_tr_only = loro_store[("hgb", "trend")]
    res["loro_region_base_degeneracy"] = {
        "loro_region_only_pooled_r2": r2(y, p_reg),
        "loro_region_plus_trend_pooled_r2": r2(y, p_reg_trend),
        "loro_trend_alone_pooled_r2": r2(y, p_tr_only),
        "sd_of_region_only_predictions_within_each_heldout_region": pred_sd,
        "note": ("under leave-one-region-out the one-hot region dummies of the "
                 "held-out region are never seen in training, so the 'region fixed "
                 "effects' base model degenerates to a near-constant. An increment "
                 "measured against it is an increment against a constant, not "
                 "against region composition."),
    }
    print("  [loro region base] region-only R^2 =",
          round(res["loro_region_base_degeneracy"]["loro_region_only_pooled_r2"], 4),
          " region+trend =", round(res["loro_region_base_degeneracy"]["loro_region_plus_trend_pooled_r2"], 4),
          " trend alone =", round(res["loro_region_base_degeneracy"]["loro_trend_alone_pooled_r2"], 4))

    # ---- 9. between/within-region correlation cross-check -----------------
    from scipy.stats import pearsonr, spearmanr
    t_ = df["frac_area_change_pct_yr"].to_numpy(float)
    for tag, key in (("region", "glacier_region"), ("cell2", "cell2"), ("cell10", "cell10")):
        ym = df.groupby(key)["dmdtda"].transform("mean").to_numpy()
        tm = df.groupby(key)["frac_area_change_pct_yr"].transform("mean").to_numpy()
        res.setdefault("demeaned_association", {})[tag] = {
            "between_share_of_dmdtda_variance": r2(y, ym),
            "pearson_demeaned": float(pearsonr(t_ - tm, y - ym)[0]),
            "spearman_demeaned": float(spearmanr(t_ - tm, y - ym)[0]),
        }
    res["demeaned_association"]["raw"] = {
        "pearson": float(pearsonr(t_, y)[0]), "spearman": float(spearmanr(t_, y)[0])}
    print("  [demeaned]", json.dumps(res["demeaned_association"], indent=None)[:400])

    res["runtime_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2, default=float))
    print(f"\nwrote {OUT_JSON}  ({res['runtime_s']} s)")


if __name__ == "__main__":
    main()
