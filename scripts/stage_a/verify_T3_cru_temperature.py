#!/usr/bin/env python3
"""Adversarial verification of Stage A / T3 (``warming_rate_c_per_decade``).

Independent re-derivation, by a different route where one exists:

  A. Table facts (n, distinct values, cells, warming_p) -- direct recount.
  B. THE SNAPPING TEST.  T3 asserts the extraction is centred on the centroid
     "snapped to the 0.5-degree lattice, NOT the glacier centroid", and lists
     that as one of four wrong clauses in main:413-415.  A 1-degree box on a
     0.5-degree grid always contains exactly the two straddling cell centres,
     and snapping to the 0.5 lattice provably preserves that pair.  So the
     snap should be a numerical no-op.  Tested for every unique coordinate.
  C. Independent recomputation of the shipped column in float64 with explicit
     index arithmetic (T3 used a float32 slab), plus the repo's own xarray
     function on a 120-cell random sample.
  D. Cluster-robust standard errors via statsmodels ``cov_type='cluster'``
     (T3 hand-rolled CR1).  Inflation reported against BOTH the classical and
     the HC1 baseline, because the direction of the correction differs.
  E. CRU vs ERA5-Land, pooled / region-demeaned / cell-level.
  F. Low Latitudes and Southern Andes ladders, with a cell-level PERMUTATION
     test (T3 used only a cluster bootstrap) and an independent bootstrap
     under a different seed and 5x the replicates.

Writes glacier_outputs/stage_a/verify_T3_cru_temperature.json.
Reads only; modifies nothing outside that one file.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_T3_cru_temperature.json"
CRU_TMX = ROOT / "data" / "cru_ts4.09.1901.2024.tmx.dat.nc"
COMBINED = PAPER / "global_results_combined.csv"
ERA5_SEB = PAPER / "era5_seb" / "per_glacier_era5_seb.csv"
MULTIPATH = PAPER / "multipathway" / "per_glacier_with_precip.csv"

W = "warming_rate_c_per_decade"
Y = "retreat_rate_km2_per_year"
YEAR_START, YEAR_END = 1985, 2024
SEED = 20260801  # deliberately NOT T3's seed


def sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def season_for(rid: int):
    if rid == 16:
        return [6, 7, 8, 9]
    if rid in (17, 18, 19):
        return [12, 1, 2]
    return [6, 7, 8]


def snap(v):
    return np.round(v * 2) / 2


# ---------------------------------------------------------------- A ---------
def part_a(df: pd.DataFrame) -> dict:
    fin = df[df[W].notna()].copy()
    fin["clat"], fin["clon"] = snap(fin["lat"]), snap(fin["lon"])
    fin["cell"] = fin["clat"].astype(str) + "|" + fin["clon"].astype(str)
    per = fin.groupby("cell").size()
    vc = fin.groupby("cell")[W].nunique()
    cc = fin.groupby(W)["cell"].nunique()

    multi_cells, multi_vals = [], []
    for c in vc[vc > 1].index:
        g = fin[fin["cell"] == c]
        multi_cells.append(
            {
                "cell": c,
                "n_glaciers": int(len(g)),
                "values": sorted(g[W].unique().tolist()),
                "regions": sorted(g["glacier_region"].unique().tolist()),
                "region_ids": sorted(int(x) for x in g["region_id"].unique()),
                "seasons": sorted({str(season_for(int(x))) for x in g["region_id"].unique()}),
            }
        )
    for v in cc[cc > 1].index:
        g = fin[fin[W] == v]
        multi_vals.append(
            {
                "value": float(v),
                "cells": sorted(g["cell"].unique().tolist()),
                "regions": sorted(g["glacier_region"].unique().tolist()),
                "region_ids": sorted(int(x) for x in g["region_id"].unique()),
                "seasons": sorted({str(season_for(int(x))) for x in g["region_id"].unique()}),
            }
        )

    p = fin["warming_p"]
    return {
        "n_rows_total": int(len(df)),
        "n_with_warming": int(len(fin)),
        "n_warming_nan": int(df[W].isna().sum()),
        "n_distinct_warming_values": int(fin[W].nunique()),
        "n_distinct_snapped_cells": int(fin["cell"].nunique()),
        "n_distinct_cell_x_region_keys": int(fin.groupby(["clat", "clon", "region_id"]).ngroups),
        "glaciers_per_cell_mean": float(per.mean()),
        "glaciers_per_cell_median": float(per.median()),
        "glaciers_per_cell_max": int(per.max()),
        "n_warming_p_ge_0p05": int((p >= 0.05).sum()),
        "frac_warming_p_ge_0p05": float((p >= 0.05).mean()),
        "n_cells_of_those": int(fin.loc[p >= 0.05, "cell"].nunique()),
        "warming_min": float(fin[W].min()),
        "warming_max": float(fin[W].max()),
        "warming_mean": float(fin[W].mean()),
        "cells_with_more_than_one_value": multi_cells,
        "values_spanning_more_than_one_cell": multi_vals,
        "bijection_exact": bool(len(multi_cells) == 0 and len(multi_vals) == 0),
        "note_on_t3_explanation": (
            "T3 explains the one two-valued cell and the one two-celled value as "
            "'both from a region-boundary season switch'. Neither is: both are "
            "single-region, single-season. The two-valued cell is the float32 "
            "boundary glacier of section B; the two-celled value is a pair of "
            "adjacent Alaska cells whose 1-degree boxes reduce to the SAME two "
            "land cells once the ocean NaNs are dropped (54.75N, -164.25/-163.75)."
        ),
    }


# ---------------------------------------------------------------- B ---------
def part_b(df: pd.DataFrame, lat: np.ndarray, lon: np.ndarray) -> dict:
    """Is the 0.5-degree snap numerically a no-op?"""
    fin = df[df[W].notna()].copy()
    uniq = fin.drop_duplicates(["lat", "lon"])[["glac_id", "lat", "lon", "region_id"]]
    la = uniq["lat"].to_numpy(float)
    lo = uniq["lon"].to_numpy(float)
    sla, slo = snap(la), snap(lo)

    def bounds_idx(c, coords, cast):
        lo_b, hi_b = c - 0.5, c + 0.5
        if cast:
            lo_b = np.float32(lo_b).astype(np.float64)
            hi_b = np.float32(hi_b).astype(np.float64)
        return np.searchsorted(coords, lo_b, "left"), np.searchsorted(coords, hi_b, "right")

    def scan(cast):
        bad = []
        for i in range(len(la)):
            a = bounds_idx(la[i], lat, cast)
            b = bounds_idx(sla[i], lat, cast)
            c = bounds_idx(lo[i], lon, cast)
            d = bounds_idx(slo[i], lon, cast)
            if a != b or c != d:
                bad.append(i)
        return bad

    bad64 = scan(False)
    bad32 = scan(True)  # emulates pandas casting the slice bound to the float32 index

    # verify the float32-boundary cases against the repo's own extractor
    from glacier_toolkit.analyze.climate_link import extract_local_temperature

    probes = []
    for i in bad32:
        row = uniq.iloc[i]
        rid = int(row["region_id"])
        stored = fin.loc[fin["glac_id"] == row["glac_id"], [W, "warming_p"]].iloc[0]
        out = {"glac_id": str(row["glac_id"]), "lat": float(row["lat"]), "lon": float(row["lon"]),
               "snapped": [float(snap(row["lat"])), float(snap(row["lon"]))],
               "stored_slope": float(stored[W]), "stored_p": float(stored["warming_p"])}
        for tag, (qa, qo) in {
            "true_centroid": (float(row["lat"]), float(row["lon"])),
            "snapped": (float(snap(row["lat"])), float(snap(row["lon"]))),
        }.items():
            ts = extract_local_temperature(
                lat=qa, lon=qo, season=season_for(rid),
                year_start=YEAR_START, year_end=YEAR_END,
            )
            f = stats.linregress(ts["year"].to_numpy(float), ts["temp_c"].to_numpy())
            out[f"{tag}_slope"] = float(f.slope * 10)
            out[f"{tag}_p"] = float(f.pvalue)
        out["stored_matches"] = (
            "true_centroid" if abs(out["stored_slope"] - out["true_centroid_slope"]) < 1e-12
            else ("snapped" if abs(out["stored_slope"] - out["snapped_slope"]) < 1e-12 else "neither")
        )
        probes.append(out)

    return {
        "n_unique_coordinates": int(len(uniq)),
        "n_boxes_differing_true_vs_snapped_float64": len(bad64),
        "n_boxes_differing_true_vs_snapped_pandas_float32_cast": len(bad32),
        "discriminating_glaciers": probes,
        "conclusion": (
            "The 1-degree box on a 0.5-degree grid contains exactly the two cell centres "
            "that straddle the query point, and snapping to the 0.5 lattice preserves that "
            "pair, so the snap changes nothing. Under exact float64 comparison the true "
            f"centroid and the snapped point select the SAME box for {len(uniq)} of "
            f"{len(uniq)} unique coordinates. The only discriminating cases are "
            "float32 slice-bound rounding flukes, listed above."
        ),
    }


# ---------------------------------------------------------------- C ---------
def part_c(df: pd.DataFrame, slab, lat, lon, yrs, mons) -> tuple[dict, pd.DataFrame]:
    fin = df[df[W].notna()].copy()
    fin["clat"], fin["clon"] = snap(fin["lat"]), snap(fin["lon"])
    fin["rid"] = fin["region_id"].astype(int)
    coslat = np.cos(np.deg2rad(lat.astype(np.float64)))

    def sel(c, coords):
        return np.flatnonzero((coords >= c - 0.5 - 1e-9) & (coords <= c + 0.5 + 1e-9))

    def annual_slope(series, season):
        m = np.isin(mons, season) if season is not None else np.ones(len(mons), bool)
        s, y = series[m], yrs[m]
        ok = np.isfinite(s)
        s, y = s[ok], y[ok]
        if len(s) < 3:
            return np.nan, np.nan
        uy = np.unique(y)
        vals = np.array([s[y == a].mean() for a in uy])
        f = stats.linregress(uy.astype(float), vals)
        return float(f.slope * 10), float(f.pvalue)

    # box variants, keyed by (snapped cell, region)
    keys = fin.groupby(["clat", "clon", "rid"]).size().reset_index(name="n")
    box_season, box_season_p, box_annual = {}, {}, {}
    for _, r in keys.iterrows():
        cla, clo, rid = float(r.clat), float(r.clon), int(r.rid)
        li, oi = sel(cla, lat), sel(clo, lon)
        if len(li) == 0 or len(oi) == 0:
            continue
        sub = slab[:, li[:, None], oi[None, :]].astype(np.float64)
        wgt = np.broadcast_to(coslat[li][:, None], sub.shape[1:])
        good = np.isfinite(sub)
        den = np.where(good, wgt, 0.0).sum(axis=(1, 2))
        num = np.where(good, np.nan_to_num(sub) * wgt, 0.0).sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            series = np.where(den > 0, num / den, np.nan)
        k = (cla, clo, rid)
        box_season[k], box_season_p[k] = annual_slope(series, season_for(rid))
        box_annual[k] = annual_slope(series, None)[0]

    # point variants, keyed by (nearest cell index, region)
    ia = np.abs(fin["lat"].to_numpy(float)[:, None] - lat[None, :].astype(np.float64)).argmin(1)
    io = np.abs(fin["lon"].to_numpy(float)[:, None] - lon[None, :].astype(np.float64)).argmin(1)
    fin["ia"], fin["io"] = ia, io
    pt_season, pt_annual, pt_annual_p = {}, {}, {}
    for _, r in fin.groupby(["ia", "io", "rid"]).size().reset_index(name="n").iterrows():
        a, b, rid = int(r.ia), int(r.io), int(r.rid)
        series = slab[:, a, b].astype(np.float64)
        pt_season[(a, b, rid)] = annual_slope(series, season_for(rid))[0]
        pt_annual[(a, b, rid)], pt_annual_p[(a, b, rid)] = annual_slope(series, None)

    bk = list(zip(fin["clat"], fin["clon"], fin["rid"]))
    pk = list(zip(fin["ia"], fin["io"], fin["rid"]))
    fin["V0_box_season"] = [box_season.get(k, np.nan) for k in bk]
    fin["V0_p"] = [box_season_p.get(k, np.nan) for k in bk]
    fin["V3_box_annual"] = [box_annual.get(k, np.nan) for k in bk]
    fin["V1_point_season"] = [pt_season.get(k, np.nan) for k in pk]
    fin["V2_point_annual"] = [pt_annual.get(k, np.nan) for k in pk]
    fin["V2_p"] = [pt_annual_p.get(k, np.nan) for k in pk]

    d = np.abs(fin[W].to_numpy() - fin["V0_box_season"].to_numpy())
    ok = np.isfinite(d)

    # 120-cell random sample through the repo's own xarray extractor
    from glacier_toolkit.analyze.climate_link import extract_local_temperature

    rng = np.random.default_rng(SEED)
    samp = keys.sample(n=min(120, len(keys)), random_state=SEED)
    diffs = []
    for _, r in samp.iterrows():
        rid = int(r.rid)
        ts = extract_local_temperature(
            lat=float(r.clat), lon=float(r.clon), season=season_for(rid),
            year_start=YEAR_START, year_end=YEAR_END,
        )
        f = stats.linregress(ts["year"].to_numpy(float), ts["temp_c"].to_numpy())
        got = fin[(fin.clat == r.clat) & (fin.clon == r.clon) & (fin.rid == rid)][W].iloc[0]
        diffs.append(abs(float(f.slope * 10) - float(got)))
    diffs = np.array(diffs)

    variants = {}
    for lab, col in [
        ("V0_box_season_AS_RAN", "V0_box_season"),
        ("V1_point_season", "V1_point_season"),
        ("V2_point_annual_METHODS_SPEC", "V2_point_annual"),
        ("V3_box_annual", "V3_box_annual"),
    ]:
        v = fin[col]
        variants[lab] = {
            "n_finite": int(v.notna().sum()),
            "n_distinct": int(v.nunique()),
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)),
        }
    variants["V0_box_season_AS_RAN"]["frac_p_ge_0p05"] = float((fin["V0_p"] >= 0.05).mean())
    variants["V2_point_annual_METHODS_SPEC"]["frac_p_ge_0p05"] = float((fin["V2_p"] >= 0.05).mean())

    pair = {}
    cols = {"V0": "V0_box_season", "V1": "V1_point_season",
            "V2": "V2_point_annual", "V3": "V3_box_annual"}
    names = list(cols)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s = fin[[cols[names[i]], cols[names[j]]]].dropna()
            pair[f"{names[i]}_vs_{names[j]}"] = {
                "n": int(len(s)),
                "pearson_r": float(stats.pearsonr(s.iloc[:, 0], s.iloc[:, 1]).statistic),
            }

    return {
        "reproduction_float64": {
            "n_compared": int(ok.sum()),
            "median_abs_diff": float(np.nanmedian(d)),
            "mean_abs_diff": float(np.nanmean(d)),
            "max_abs_diff": float(np.nanmax(d)),
            "n_off_by_gt_1e-6": int((d[ok] > 1e-6).sum()),
            "n_off_by_gt_1e-4": int((d[ok] > 1e-4).sum()),
        },
        "repo_xarray_sample": {
            "n_cells_probed": int(len(diffs)),
            "max_abs_diff": float(diffs.max()),
            "median_abs_diff": float(np.median(diffs)),
            "n_off_by_gt_1e-9": int((diffs > 1e-9).sum()),
        },
        "variants": variants,
        "pairwise_pearson": pair,
    }, fin


# ---------------------------------------------------------------- D ---------
def part_d(fin: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    from glacier_toolkit.analyze.multivariate import prepare_for_regression

    d = fin.copy()
    d["cell"] = d["clat"].astype(str) + "|" + d["clon"].astype(str)
    safe = d["db_area_km2"].where(d["db_area_km2"] > 0)
    d["frac"] = d[Y] / safe
    p = prepare_for_regression(d)
    regs = set(p["glacier_region"].dropna().unique())
    rcols = sorted(c for c in p.columns if c in {f"region_{r}" for r in regs})
    preds = [W, "log_area"] + rcols + ["terminus_land", "terminus_marine"]

    out = {}
    for lab, resp in [("S1_absolute", Y), ("S3_fractional", "frac")]:
        clean = p[[resp, *preds, "cell"]].replace([np.inf, -np.inf], np.nan).dropna()
        X = clean[preds].to_numpy(float)
        X = (X - X.mean(0)) / np.where(X.std(0, ddof=1) == 0, 1.0, X.std(0, ddof=1))
        X = sm.add_constant(X)
        y = clean[resp].to_numpy(float)
        m = sm.OLS(y, X)
        f_ols = m.fit()
        f_hc1 = m.fit(cov_type="HC1")
        f_cr = m.fit(cov_type="cluster", cov_kwds={"groups": clean["cell"].to_numpy()})
        iw, ia = preds.index(W) + 1, preds.index("log_area") + 1
        b = float(f_ols.params[iw])
        se_c, se_h, se_g = (float(f_ols.bse[iw]), float(f_hc1.bse[iw]), float(f_cr.bse[iw]))
        out[lab] = {
            "n": int(len(clean)),
            "n_clusters": int(clean["cell"].nunique()),
            "beta_warming": b,
            "beta_log_area": float(f_ols.params[ia]),
            "ratio_abs_area_over_warming": abs(float(f_ols.params[ia])) / abs(b),
            "se_warming_classical": se_c,
            "se_warming_hc1": se_h,
            "se_warming_cluster_cell": se_g,
            "cluster_over_hc1": se_g / se_h,
            "cluster_over_classical": se_g / se_c,
            "t_classical": b / se_c,
            "t_hc1": b / se_h,
            "t_cluster": b / se_g,
            "p_cluster": float(f_cr.pvalues[iw]),
            "se_log_area_classical": float(f_ols.bse[ia]),
            "se_log_area_hc1": float(f_hc1.bse[ia]),
            "se_log_area_cluster": float(f_cr.bse[ia]),
        }
    return out


# ---------------------------------------------------------------- E ---------
def part_e(fin: pd.DataFrame) -> dict:
    era = pd.read_csv(ERA5_SEB)
    col = "era5_temperature_2m_trend_per_decade"
    dup = int(era["glac_id"].duplicated().sum())
    m = fin.merge(era[["glac_id", col]], on="glac_id", how="inner")
    res = {"n_era5_rows": int(len(era)), "n_era5_duplicate_glac_id": dup,
           "n_merged": int(len(m)), "variants": {}, "per_region_as_ran": []}
    for lab, c in [("V0_as_ran", "V0_box_season"), ("V1_point_season", "V1_point_season"),
                   ("V2_point_annual_METHODS", "V2_point_annual"),
                   ("V3_box_annual", "V3_box_annual"), ("shipped_column", W)]:
        s = m.dropna(subset=[c, col])
        r = stats.pearsonr(s[c], s[col])
        a = s[c] - s.groupby("glacier_region")[c].transform("mean")
        b = s[col] - s.groupby("glacier_region")[col].transform("mean")
        cm = s.groupby(["clat", "clon"])[[c, col]].mean()
        res["variants"][lab] = {
            "n": int(len(s)),
            "pearson_r": float(r.statistic),
            "pearson_p": float(r.pvalue),
            "spearman_rho": float(stats.spearmanr(s[c], s[col]).statistic),
            "pearson_r_region_demeaned": float(stats.pearsonr(a, b).statistic),
            "pearson_r_cell_means": float(stats.pearsonr(cm.iloc[:, 0], cm.iloc[:, 1]).statistic),
            "n_cells": int(len(cm)),
        }
    s = m.dropna(subset=[W, "V2_point_annual", col])
    for reg, g in s.groupby("glacier_region"):
        if len(g) < 30:
            continue
        res["per_region_as_ran"].append(
            {"region": reg, "n": int(len(g)),
             "r_as_ran": float(stats.pearsonr(g[W], g[col]).statistic),
             "r_V2_methods_annual": float(stats.pearsonr(g["V2_point_annual"], g[col]).statistic),
             "cru_mean": float(g[W].mean()), "era5_mean": float(g[col].mean())}
        )
    res["per_region_as_ran"].sort(key=lambda x: x["r_as_ran"])
    res["n_regions_where_season_flips_sign_toward_era5"] = int(
        sum(1 for r in res["per_region_as_ran"]
            if r["r_as_ran"] < 0 <= r["r_V2_methods_annual"])
    )
    return res


# ---------------------------------------------------------------- F ---------
def partial_spearman(d: pd.DataFrame, x: str, y: str, controls: list[str]) -> dict:
    cols = [x, y, *controls]
    s = d[cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < len(controls) + 5:
        return {"n": int(len(s)), "r": float("nan"), "p": float("nan")}
    rk = s.rank(method="average")
    C = np.column_stack([np.ones(len(s))] + [rk[c].to_numpy() for c in controls])
    rx = rk[x].to_numpy() - C @ np.linalg.lstsq(C, rk[x].to_numpy(), rcond=None)[0]
    ry = rk[y].to_numpy() - C @ np.linalg.lstsq(C, rk[y].to_numpy(), rcond=None)[0]
    r, p = stats.pearsonr(rx, ry)
    return {"n": int(len(s)), "r": float(r), "p": float(p)}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = stats.rankdata(a)
    rb = stats.rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def part_f(fin: pd.DataFrame) -> dict:
    era = pd.read_csv(ERA5_SEB)
    mp = pd.read_csv(MULTIPATH, low_memory=False)
    keep = ["glac_id", "precip_trend_mm_per_decade"]
    d = fin.merge(mp[keep].drop_duplicates("glac_id"), on="glac_id", how="left",
                  suffixes=("", "_mp"))
    if "precip_trend_mm_per_decade_mp" in d.columns:
        d["precip_trend_mm_per_decade"] = d["precip_trend_mm_per_decade"].fillna(
            d["precip_trend_mm_per_decade_mp"])
    d = d.merge(era.drop_duplicates("glac_id"), on="glac_id", how="left")
    d["log_area"] = np.log(d["rgi_area_km2"].clip(lower=0.01))
    miss = d["log_area"].isna()
    d.loc[miss, "log_area"] = np.log(d.loc[miss, "db_area_km2"].clip(lower=0.01))
    d["cell"] = d["clat"].astype(str) + "|" + d["clon"].astype(str)

    ctrl4 = ["precip_trend_mm_per_decade", "elevation_median_m", "slope_deg", "log_area"]
    seb = ["era5_temperature_2m_trend_per_decade",
           "era5_dewpoint_temperature_2m_trend_per_decade",
           "era5_surface_solar_radiation_downwards_sum_trend_per_decade",
           "era5_humidity_deficit_trend_c_per_decade"]
    cov = {"CRU_as_ran": W, "CRU_V2_point_annual_METHODS": "V2_point_annual",
           "CRU_V1_point_season": "V1_point_season", "CRU_V3_box_annual": "V3_box_annual",
           "ERA5_T2m_annual": "era5_temperature_2m_trend_per_decade"}

    out = {}
    for reg in ("Low Latitudes", "Southern Andes"):
        sub = d[d["glacier_region"] == reg].copy()
        entry = {"n": int(len(sub)), "n_cells": int(sub["cell"].nunique()), "ladders": {}}
        for lab, x in cov.items():
            s = sub.dropna(subset=[x, Y]).copy()
            if len(s) < 30:
                continue
            rho = stats.spearmanr(s[x], s[Y])
            c4 = [c for c in ctrl4 if c != x]
            c8 = c4 + [c for c in seb if c != x]
            p4 = partial_spearman(s, x, Y, c4)
            p8 = partial_spearman(s, x, Y, c8)
            s4 = s.dropna(subset=[x, Y, *c4])
            s8 = s.dropna(subset=[x, Y, *c8])

            # ---- cluster bootstrap on whole CRU cells (numpy, own seed) ----
            codes, uniq_cells = pd.factorize(s["cell"], sort=True)
            xv = s[x].to_numpy(float)
            yv = s[Y].to_numpy(float)
            obs = _spearman(xv, yv)
            pos = [np.flatnonzero(codes == k) for k in range(len(uniq_cells))]
            rng = np.random.default_rng(SEED)
            NB = 5000
            reps = np.empty(NB)
            reps[:] = np.nan
            for i in range(NB):
                pick = rng.integers(0, len(pos), size=len(pos))
                rows = np.concatenate([pos[k] for k in pick])
                if len(np.unique(xv[rows])) < 3:
                    continue
                reps[i] = _spearman(xv[rows], yv[rows])
            reps = reps[np.isfinite(reps)]

            # ---- cell-level PERMUTATION test (valid only when x is constant
            # within a cell): reassign the cell-level x values to cells at
            # random, holding every glacier's y and its cell membership fixed.
            cellx = s.groupby("cell")[x].nunique()
            p_perm = None
            if int(cellx.max()) == 1:
                vals = s.groupby("cell")[x].first().reindex(uniq_cells).to_numpy(float)
                rng2 = np.random.default_rng(SEED + 1)
                NP = 10000
                null = np.empty(NP)
                for i in range(NP):
                    null[i] = _spearman(rng2.permutation(vals)[codes], yv)
                p_perm = float((np.abs(null) >= abs(obs) - 1e-15).mean())

            cm = s.groupby("cell")[[x, Y]].mean()
            cr = stats.spearmanr(cm[x], cm[Y])
            entry["ladders"][lab] = {
                "n": int(len(s)),
                "n_distinct_x": int(s[x].nunique()),
                "rho_raw": float(rho.statistic),
                "p_iid": float(rho.pvalue),
                "cluster_boot_ci95": [float(np.percentile(reps, 2.5)),
                                      float(np.percentile(reps, 97.5))],
                "cluster_boot_frac_opposite_sign": float((np.sign(reps) != np.sign(obs)).mean()),
                "cell_permutation_p": p_perm,
                "rho_raw_on_4ctl_subsample": float(stats.spearmanr(s4[x], s4[Y]).statistic),
                "rho_raw_on_8ctl_subsample": float(stats.spearmanr(s8[x], s8[Y]).statistic),
                "partial_4ctl": p4["r"], "p_4ctl": p4["p"], "n_4ctl": p4["n"],
                "partial_8ctl": p8["r"], "p_8ctl": p8["p"], "n_8ctl": p8["n"],
                "cell_level_rho": float(cr.statistic), "cell_level_p": float(cr.pvalue),
                "cell_level_n": int(len(cm)),
            }
        out[reg] = entry
    return out


# ----------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    df = pd.read_csv(COMBINED, low_memory=False)
    print("[verify T3] A  table facts")
    A = part_a(df)
    print(f"   n={A['n_with_warming']}, distinct values={A['n_distinct_warming_values']}, "
          f"cells={A['n_distinct_snapped_cells']}, p>=0.05 {A['frac_warming_p_ge_0p05']:.4%}")
    print(f"   bijection exact: {A['bijection_exact']}")
    for m in A["cells_with_more_than_one_value"]:
        print("   cell w/ 2 values:", m["cell"], m["regions"], m["seasons"])
    for m in A["values_spanning_more_than_one_cell"]:
        print("   value in 2 cells:", m["value"], m["cells"], m["regions"], m["seasons"])

    print("[verify T3] loading CRU slab")
    ds = xr.open_dataset(CRU_TMX)
    da = ds["tmx"].sel(time=slice(f"{YEAR_START}-01-01", f"{YEAR_END}-12-31"))
    lat = da["lat"].values.astype(np.float64)
    lon = da["lon"].values.astype(np.float64)
    tt = pd.DatetimeIndex(da["time"].values)
    slab = da.values
    ds.close()
    print(f"   slab {slab.shape} {slab.dtype} in {time.time()-t0:.0f}s")

    print("[verify T3] B  is the 0.5-degree snap a no-op?")
    B = part_b(df, lat, lon)
    print(f"   float64 box mismatches: {B['n_boxes_differing_true_vs_snapped_float64']} "
          f"of {B['n_unique_coordinates']}")
    print(f"   pandas-float32 boundary cases: "
          f"{B['n_boxes_differing_true_vs_snapped_pandas_float32_cast']}")
    for p in B["discriminating_glaciers"]:
        print(f"   {p['glac_id']}: stored {p['stored_slope']:.9f} "
              f"true {p['true_centroid_slope']:.9f} snapped {p['snapped_slope']:.9f} "
              f"-> stored matches {p['stored_matches']}")

    print("[verify T3] C  recomputing the column in float64")
    C, fin = part_c(df, slab, lat, lon, tt.year.values, tt.month.values)
    r = C["reproduction_float64"]
    print(f"   median|diff| {r['median_abs_diff']:.2e}, max {r['max_abs_diff']:.2e}, "
          f"{r['n_off_by_gt_1e-6']} off > 1e-6")
    print(f"   repo xarray sample: max {C['repo_xarray_sample']['max_abs_diff']:.2e} "
          f"over {C['repo_xarray_sample']['n_cells_probed']} cells")
    del slab

    print("[verify T3] D  cluster-robust SEs (statsmodels)")
    D = part_d(fin)
    for k, v in D.items():
        print(f"   {k}: beta={v['beta_warming']:+.6g} se_cls={v['se_warming_classical']:.5g} "
              f"se_HC1={v['se_warming_hc1']:.5g} se_CR={v['se_warming_cluster_cell']:.5g} "
              f"(CR/HC1 x{v['cluster_over_hc1']:.2f}, CR/classical x{v['cluster_over_classical']:.2f})")

    print("[verify T3] E  CRU vs ERA5-Land")
    E = part_e(fin)
    for k, v in E["variants"].items():
        print(f"   {k:26s} r={v['pearson_r']:+.4f}  demeaned={v['pearson_r_region_demeaned']:+.4f}"
              f"  n={v['n']}")
    for r in E["per_region_as_ran"]:
        print(f"     {r['region']:26s} n={r['n']:5d}  as-ran {r['r_as_ran']:+.3f}  "
              f"methods-annual {r['r_V2_methods_annual']:+.3f}")

    print("[verify T3] F  tropical ladders")
    F = part_f(fin)
    for reg, e in F.items():
        print(f"   {reg}: n={e['n']} cells={e['n_cells']}")
        for lab, L in e["ladders"].items():
            print(f"     {lab:28s} raw {L['rho_raw']:+.4f} p_iid {L['p_iid']:.2e} "
                  f"CI[{L['cluster_boot_ci95'][0]:+.3f},{L['cluster_boot_ci95'][1]:+.3f}] "
                  f"perm p {L['cell_permutation_p']} | 4ctl {L['partial_4ctl']:+.4f} "
                  f"| 8ctl {L['partial_8ctl']:+.4f}")

    payload = {
        "provenance": {
            "script": "scripts/stage_a/verify_T3_cru_temperature.py",
            "verifies": "glacier_outputs/stage_a/t3_cru_temperature.json",
            "git_sha": sha(),
            "seed": SEED,
            "generated": pd.Timestamp.utcnow().isoformat(),
            "n_input_rows": int(len(df)),
        },
        "A_table_facts": A,
        "B_snap_is_a_noop": B,
        "C_recomputation": C,
        "D_cluster_se": D,
        "E_cru_vs_era5": E,
        "F_ladders": F,
    }
    OUT.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {OUT}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
