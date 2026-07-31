#!/usr/bin/env python3
"""Stage-A audit A2.5 - per-region Hugonnet match rates, why the join fails,
and how much of it is repairable.

The manuscript validates its area-change record against Hugonnet et al. (2021)
per-glacier geodetic mass balance (``dmdtda``).  Internal reviews assert the
per-region match rate ranges from 0.0% (Caucasus and Middle East) through 0.9%
(Svalbard) to 93.1% (Scandinavia).  Nobody had checked.  This script:

  1. Recomputes per-region denominators (global_results_combined.csv) and
     numerators (validation/hugonnet_matched.csv), separating "row present"
     from "finite dmdtda", and reports Hugonnet's own quality flags
     (err_dmdtda, perc_area_meas, valid_obs) over the matched glaciers.
  2. Diagnoses WHY the poorly matched regions fail, distinguishing
       (a) no RGI link was ever made in the canonical index, from
       (b) the RGI link exists but Hugonnet carries no entry under that key, from
       (c) Hugonnet carries the glacier under a DIFFERENT key format.
  3. Attempts two independent repairs - an exact GLIMS-id key repair and a
     spatial nearest-neighbour repair - and quantifies both without adopting
     either as the headline.
  4. Reconciles the four region sets that circulate in the manuscript.

Outputs glacier_outputs/stage_a/a2_5_match_rates.json and prints everything.
Read-only with respect to every input.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "glacier_outputs" / "stage_a" / "a2_5_match_rates.json"

POP_CSV = ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv"
MATCHED_CSV = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
INDEX_CSV = ROOT / "glacier_outputs" / "paper" / "canonical_glacier_index.csv"
HUGONNET_CSV = (
    ROOT
    / "glacier_data"
    / "hugonnet"
    / "hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv"
)
RGI_STATS_CSV = ROOT / "glacier_data" / "hugonnet" / "rgi62_stats.csv"
PERM_JSON = ROOT / "glacier_outputs" / "paper" / "permutation_test_regions.json"
RESPONSE_CSV = ROOT / "glacier_outputs" / "paper" / "response_time_per_region.csv"
RESILIENCE_CSV = ROOT / "glacier_outputs" / "paper" / "glacier_resilience_metrics.csv"

PERIOD = "2000-01-01_2020-01-01"
MIN_MATCHED_FOR_REGION = 30  # the manuscript's own per-region floor
EARTH_R_KM = 6371.0088

GLIMS_ID_RE = re.compile(r"^G(\d{6})([EW])(\d{5})([NS])$")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - provenance must never crash the audit
        return "unknown"


def decode_glims_centroid(ids: pd.Series) -> pd.DataFrame:
    """GLIMS ids encode the polygon centroid: G<lon*1000><E|W><lat*1000><N|S>.

    Validated against the RGI-supplied CenLat in global_results_combined.csv:
    median |decoded - CenLat| = 1e-4 deg over the 25,545 glaciers that carry one.
    """
    m = ids.astype(str).str.extract(GLIMS_ID_RE)
    lon = pd.to_numeric(m[0], errors="coerce") / 1000.0
    lat = pd.to_numeric(m[2], errors="coerce") / 1000.0
    lon = lon.where(m[1] != "W", -lon)
    lat = lat.where(m[3] != "S", -lat)
    return pd.DataFrame({"glims_lat": lat.values, "glims_lon": lon.values}, index=ids.index)


def q(series: pd.Series) -> dict:
    """median / IQR summary that survives an all-NaN or empty input."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    return {
        "n": int(len(s)),
        "median": float(s.median()),
        "q25": float(s.quantile(0.25)),
        "q75": float(s.quantile(0.75)),
        "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
    }


def dist_summary(d_km: np.ndarray) -> dict:
    d = np.asarray(d_km, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0}
    return {
        "n": int(d.size),
        "min_km": float(d.min()),
        "p25_km": float(np.percentile(d, 25)),
        "median_km": float(np.median(d)),
        "p75_km": float(np.percentile(d, 75)),
        "p90_km": float(np.percentile(d, 90)),
        "p95_km": float(np.percentile(d, 95)),
        "p99_km": float(np.percentile(d, 99)),
        "max_km": float(d.max()),
    }


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


# --------------------------------------------------------------------------
# load
# --------------------------------------------------------------------------
print("=" * 78)
print("A2.5  per-region Hugonnet match rates, failure diagnosis, join repair")
print("=" * 78)

pop = pd.read_csv(
    POP_CSV,
    usecols=[
        "glac_id",
        "glacier_region",
        "region_id",
        "rgi_id",
        "lat",
        "lon",
        "CenLat",
        "CenLon",
        "db_area_km2",
        "rgi_area_km2",
    ],
    dtype={"glac_id": str, "glacier_region": str, "rgi_id": str},
    low_memory=False,
)
print(f"\npopulation                 : {len(pop):,} glaciers, {pop['glacier_region'].nunique()} regions")
assert pop["glac_id"].is_unique, "global_results_combined.csv glac_id is not unique"

matched = pd.read_csv(
    MATCHED_CSV,
    usecols=[
        "glac_id",
        "glacier_region",
        "rgi_id",
        "rgiid",
        "period",
        "dmdtda",
        "err_dmdtda",
        "perc_area_meas",
        "perc_area_res",
        "valid_obs",
        "area",
        "db_area_km2",
    ],
    dtype={"glac_id": str, "glacier_region": str, "rgi_id": str, "rgiid": str},
    low_memory=False,
)
print(f"hugonnet_matched.csv       : {len(matched):,} rows, periods={sorted(matched['period'].unique())}")
assert matched["glac_id"].is_unique, "hugonnet_matched.csv glac_id is not unique"

index = pd.read_csv(
    INDEX_CSV,
    usecols=[
        "glac_id",
        "glacier_region",
        "in_domain",
        "rgi_id",
        "n_rgi_candidates",
        "rgi_link_ambiguous",
        "db_area",
    ],
    dtype={"glac_id": str, "glacier_region": str, "rgi_id": str},
    low_memory=False,
)
print(f"canonical index            : {len(index):,} glaciers")

hug = pd.read_csv(
    HUGONNET_CSV,
    usecols=[
        "rgiid",
        "period",
        "reg",
        "area",
        "dmdtda",
        "err_dmdtda",
        "perc_area_meas",
        "valid_obs",
    ],
    dtype={"rgiid": str},
    low_memory=False,
)
hug = hug[hug["period"] == PERIOD].copy()
print(f"hugonnet source ({PERIOD}): {len(hug):,} entries, {hug['reg'].nunique()} RGI O1 regions")

rgi = pd.read_csv(
    RGI_STATS_CSV,
    usecols=["RGIId", "GLIMSId", "O1Region", "CenLat", "CenLon", "Area"],
    dtype={"RGIId": str, "GLIMSId": str},
    low_memory=False,
)
print(f"rgi62_stats.csv            : {len(rgi):,} polygons")

results: dict = {
    "provenance": {
        "script": "scripts/stage_a/a2_5_match_rates.py",
        "git_sha": git_sha(),
        "inputs": [
            str(POP_CSV.relative_to(ROOT)),
            str(MATCHED_CSV.relative_to(ROOT)),
            str(INDEX_CSV.relative_to(ROOT)),
            str(HUGONNET_CSV.relative_to(ROOT)),
            str(RGI_STATS_CSV.relative_to(ROOT)),
            str(PERM_JSON.relative_to(ROOT)),
            str(RESPONSE_CSV.relative_to(ROOT)),
            str(RESILIENCE_CSV.relative_to(ROOT)),
        ],
        "hugonnet_period": PERIOD,
        "n_population": int(len(pop)),
        "n_matched_rows": int(len(matched)),
    }
}

# --------------------------------------------------------------------------
# 1. per-region match rates
# --------------------------------------------------------------------------
print("\n" + "-" * 78)
print("1.  PER-REGION MATCH RATES")
print("-" * 78)

matched_flag = matched.set_index("glac_id")
pop_regions = sorted(pop["glacier_region"].unique())

rows = []
for region in pop_regions:
    p = pop[pop["glacier_region"] == region]
    m = matched[matched["glacier_region"] == region]
    m_fin = m[m["dmdtda"].notna()]
    n_pop = len(p)
    rows.append(
        {
            "region": region,
            "region_id": int(p["region_id"].mode().iloc[0]),
            "n_population": n_pop,
            "n_matched_rows": int(len(m)),
            "n_finite_dmdtda": int(len(m_fin)),
            "match_rate_rows_pct": round(100.0 * len(m) / n_pop, 3),
            "match_rate_finite_pct": round(100.0 * len(m_fin) / n_pop, 3),
            "err_dmdtda_m_we_yr": q(m_fin["err_dmdtda"]),
            "perc_area_meas": q(m_fin["perc_area_meas"]),
            "perc_area_res": q(m_fin["perc_area_res"]),
            "valid_obs": q(m_fin["valid_obs"]),
            "frac_perc_area_meas_lt_0p5": (
                None
                if len(m_fin) == 0
                else float((pd.to_numeric(m_fin["perc_area_meas"], errors="coerce") < 0.5).mean())
            ),
            "frac_err_dmdtda_gt_abs_dmdtda": (
                None
                if len(m_fin) == 0
                else float(
                    (
                        pd.to_numeric(m_fin["err_dmdtda"], errors="coerce")
                        > pd.to_numeric(m_fin["dmdtda"], errors="coerce").abs()
                    ).mean()
                )
            ),
            "meets_min_30_matched": bool(len(m_fin) >= MIN_MATCHED_FOR_REGION),
        }
    )

per_region = pd.DataFrame(rows).sort_values("match_rate_finite_pct")
hdr = (
    f"{'region':<26s} {'pop':>6s} {'rows':>6s} {'finite':>6s} {'rate%':>7s} "
    f"{'err_med':>8s} {'pam_med':>8s} {'pam<0.5':>8s} {'vobs_med':>9s}"
)
print(hdr)
print("-" * len(hdr))
for r in per_region.to_dict("records"):
    print(
        f"{r['region']:<26s} {r['n_population']:>6,d} {r['n_matched_rows']:>6,d} "
        f"{r['n_finite_dmdtda']:>6,d} {r['match_rate_finite_pct']:>7.1f} "
        f"{(r['err_dmdtda_m_we_yr']['median'] if r['err_dmdtda_m_we_yr']['median'] is not None else float('nan')):>8.3f} "
        f"{(r['perc_area_meas']['median'] if r['perc_area_meas']['median'] is not None else float('nan')):>8.3f} "
        f"{(r['frac_perc_area_meas_lt_0p5'] if r['frac_perc_area_meas_lt_0p5'] is not None else float('nan')):>8.3f} "
        f"{(r['valid_obs']['median'] if r['valid_obs']['median'] is not None else float('nan')):>9.2f}"
    )

glob_fin = matched[matched["dmdtda"].notna()]
global_row = {
    "n_population": int(len(pop)),
    "n_matched_rows": int(len(matched)),
    "n_finite_dmdtda": int(len(glob_fin)),
    "match_rate_rows_pct": round(100.0 * len(matched) / len(pop), 3),
    "match_rate_finite_pct": round(100.0 * len(glob_fin) / len(pop), 3),
    "err_dmdtda_m_we_yr": q(glob_fin["err_dmdtda"]),
    "perc_area_meas": q(glob_fin["perc_area_meas"]),
    "valid_obs": q(glob_fin["valid_obs"]),
}
print(
    f"\nGLOBAL: {global_row['n_finite_dmdtda']:,} finite of {global_row['n_population']:,} "
    f"= {global_row['match_rate_finite_pct']:.1f}%"
)

results["per_region_match_rates"] = per_region.to_dict("records")
results["global_match_rate"] = global_row

# Which side of the pair is actually missing in the 25,513 -> 24,941 drop?
# main_sciadv.tex:397-398 attributes it to "finite normalised area trends".
attr = pd.read_csv(
    MATCHED_CSV,
    usecols=["glac_id", "glacier_region", "retreat_rate_km2_per_year", "db_area_km2", "dmdtda"],
    dtype={"glac_id": str},
    low_memory=False,
)
attr["frac_pct_yr"] = attr["retreat_rate_km2_per_year"] / attr["db_area_km2"] * 100.0
drop_attr = {
    "n_rows": int(len(attr)),
    "n_missing_dmdtda": int(attr["dmdtda"].isna().sum()),
    "n_missing_fractional_area_trend": int(attr["frac_pct_yr"].isna().sum()),
    "n_both_finite": int((attr["dmdtda"].notna() & attr["frac_pct_yr"].notna()).sum()),
    "missing_dmdtda_by_region": {
        k: int(v)
        for k, v in attr[attr["dmdtda"].isna()]["glacier_region"].value_counts().to_dict().items()
    },
}
print(
    f"\n25,513 -> 24,941 attribution: {drop_attr['n_missing_dmdtda']} rows lack dmdtda, "
    f"{drop_attr['n_missing_fractional_area_trend']} lack a fractional area trend."
)
print(f"  missing dmdtda by region: {drop_attr['missing_dmdtda_by_region']}")
results["drop_attribution_25513_to_24941"] = drop_attr

# asserted values under audit
asserted = {"Caucasus and Middle East": 0.0, "Svalbard": 0.9, "Scandinavia": 93.1}
checks = []
for region, claim in asserted.items():
    got = float(per_region.loc[per_region["region"] == region, "match_rate_rows_pct"].iloc[0])
    got_fin = float(per_region.loc[per_region["region"] == region, "match_rate_finite_pct"].iloc[0])
    checks.append(
        {
            "region": region,
            "asserted_match_rate_pct": claim,
            "recomputed_rows_pct": got,
            "recomputed_finite_dmdtda_pct": got_fin,
            "verdict": "confirmed" if abs(got - claim) <= 0.15 else "differs",
        }
    )
    print(
        f"  asserted {region:<26s} {claim:>5.1f}%  ->  recomputed rows {got:>5.1f}%, "
        f"finite {got_fin:>5.1f}%  [{checks[-1]['verdict']}]"
    )
results["asserted_value_checks"] = checks

# --------------------------------------------------------------------------
# 2. why the join fails
# --------------------------------------------------------------------------
print("\n" + "-" * 78)
print("2.  WHY THE JOIN FAILS")
print("-" * 78)

# how Hugonnet keys each RGI O1 region
hug["key_is_rgi"] = hug["rgiid"].str.startswith("RGI")
key_style = (
    hug.groupby("reg")["key_is_rgi"]
    .agg(n="size", n_rgi_keyed="sum")
    .assign(n_glims_keyed=lambda d: d["n"] - d["n_rgi_keyed"])
    .reset_index()
)
print("\nHugonnet key format by RGI O1 region (2000-2020 period):")
for r in key_style.to_dict("records"):
    style = "RGI60-xx.xxxxx" if r["n_glims_keyed"] == 0 else ("GLIMS G-id" if r["n_rgi_keyed"] == 0 else "MIXED")
    flag = "   <-- not the RGI id format the code expects" if r["n_rgi_keyed"] == 0 else ""
    print(f"  reg {int(r['reg']):>2d}: {int(r['n']):>6,d} entries  {style:<15s}{flag}")
results["hugonnet_key_format_by_region"] = key_style.to_dict("records")

hug_rgi_keys = set(hug.loc[hug["key_is_rgi"], "rgiid"])
hug_glims_keys = set(hug.loc[~hug["key_is_rgi"], "rgiid"])
hug_all_keys = hug_rgi_keys | hug_glims_keys

# classify every population glacier
idx = index.set_index("glac_id")
pop_d = pop.copy()
for col in ("in_domain", "n_rgi_candidates", "rgi_link_ambiguous"):
    pop_d[col] = pop_d["glac_id"].map(idx[col])
pop_d["index_rgi_id"] = pop_d["glac_id"].map(idx["rgi_id"])
pop_d["has_rgi_link"] = pop_d["rgi_id"].notna()
pop_d["rgi_in_hugonnet"] = pop_d["rgi_id"].isin(hug_rgi_keys) & pop_d["has_rgi_link"]
pop_d["glacid_in_hugonnet"] = pop_d["glac_id"].isin(hug_all_keys)
pop_d["is_matched"] = pop_d["glac_id"].isin(set(matched["glac_id"]))


def classify(r):
    if r["is_matched"]:
        return "matched"
    if not r["has_rgi_link"]:
        if r["glacid_in_hugonnet"]:
            return "no_rgi_link_but_hugonnet_has_glims_key"
        return "no_rgi_link_ever_made"
    if r["glacid_in_hugonnet"] and not r["rgi_in_hugonnet"]:
        return "rgi_link_exists_but_hugonnet_keys_by_glims"
    if not r["rgi_in_hugonnet"]:
        return "rgi_link_exists_but_absent_from_hugonnet"
    return "rgi_link_in_hugonnet_but_still_unmatched"


pop_d["failure_class"] = pop_d.apply(classify, axis=1)

print("\nFailure class by region (counts):")
xt = pd.crosstab(pop_d["glacier_region"], pop_d["failure_class"])
with pd.option_context("display.width", 220, "display.max_columns", 20):
    print(xt.to_string())
results["failure_class_by_region"] = {
    region: {k: int(v) for k, v in row.items()} for region, row in xt.to_dict("index").items()
}
results["failure_class_global"] = {
    k: int(v) for k, v in pop_d["failure_class"].value_counts().to_dict().items()
}

# focused diagnosis for the badly matched regions
BAD = ["Caucasus and Middle East", "Svalbard", "South Asia East", "South Asia West", "Central Europe"]
diag = {}
print("\nFocused diagnosis (analysis population only):")
for region in BAD:
    s = pop_d[pop_d["glacier_region"] == region]
    d = {
        "n_population": int(len(s)),
        "n_with_rgi_link": int(s["has_rgi_link"].sum()),
        "pct_with_rgi_link": round(100.0 * s["has_rgi_link"].mean(), 2),
        "n_rgi_candidates_zero": int((s["n_rgi_candidates"].fillna(0) == 0).sum()),
        "n_rgi_link_ambiguous": int((s["rgi_link_ambiguous"] == True).sum()),  # noqa: E712
        "n_rgi_link_present_in_hugonnet": int(s["rgi_in_hugonnet"].sum()),
        "n_glac_id_present_in_hugonnet_keys": int(s["glacid_in_hugonnet"].sum()),
        "n_matched": int(s["is_matched"].sum()),
    }
    diag[region] = d
    print(
        f"  {region:<26s} n={d['n_population']:>5,d}  rgi_link={d['n_with_rgi_link']:>5,d} "
        f"({d['pct_with_rgi_link']:>5.1f}%)  n_cand==0={d['n_rgi_candidates_zero']:>5,d}  "
        f"ambiguous={d['n_rgi_link_ambiguous']:>2d}  rgi_id_in_hugonnet={d['n_rgi_link_present_in_hugonnet']:>5,d}  "
        f"glac_id_in_hugonnet={d['n_glac_id_present_in_hugonnet_keys']:>5,d}  matched={d['n_matched']:>5,d}"
    )
results["failure_diagnosis"] = diag

# is the whole-inventory RGI link failure a GLIMS-snapshot mismatch?
rgi_glims = set(rgi["GLIMSId"])
snapshot = []
for region in pop_regions:
    s = pop_d[pop_d["glacier_region"] == region]
    snapshot.append(
        {
            "region": region,
            "n_population": int(len(s)),
            "n_glac_id_in_rgi62_GLIMSId": int(s["glac_id"].isin(rgi_glims).sum()),
            "pct_glac_id_in_rgi62_GLIMSId": round(100.0 * s["glac_id"].isin(rgi_glims).mean(), 2),
        }
    )
print("\nRoot cause of a missing RGI link: our glac_id (a GLIMS id) is absent from")
print("rgi62_stats.csv GLIMSId, i.e. the two GLIMS snapshots disagree on the id:")
for r in sorted(snapshot, key=lambda x: x["pct_glac_id_in_rgi62_GLIMSId"]):
    print(
        f"  {r['region']:<26s} {r['n_glac_id_in_rgi62_GLIMSId']:>6,d}/{r['n_population']:>6,d} "
        f"= {r['pct_glac_id_in_rgi62_GLIMSId']:>5.1f}% of glac_ids resolve to an RGI polygon"
    )
results["glims_snapshot_agreement"] = snapshot

# --------------------------------------------------------------------------
# 3. repair attempts
# --------------------------------------------------------------------------
print("\n" + "-" * 78)
print("3.  JOIN REPAIR (reported, NOT adopted as headline)")
print("-" * 78)

unmatched = pop_d[~pop_d["is_matched"]].copy()

# --- 3a. exact key repair: our glac_id vs Hugonnet's GLIMS-keyed rows --------
hug_by_key = hug.set_index("rgiid")
rep_a = unmatched[unmatched["glac_id"].isin(hug_all_keys)].copy()
rep_a["dmdtda_repaired"] = rep_a["glac_id"].map(hug_by_key["dmdtda"])
rep_a["err_dmdtda_repaired"] = rep_a["glac_id"].map(hug_by_key["err_dmdtda"])
rep_a["perc_area_meas_repaired"] = rep_a["glac_id"].map(hug_by_key["perc_area_meas"])
rep_a["valid_obs_repaired"] = rep_a["glac_id"].map(hug_by_key["valid_obs"])
rep_a["hug_area_km2"] = rep_a["glac_id"].map(hug_by_key["area"]) / 1e6
# the repair is strictly 1:1 and cannot collide with the published join:
# glac_id is unique in the population, rgiid is unique in Hugonnet, and the keys
# recovered here are GLIMS-style ids the published RGI-format join never used.
assert rep_a["glac_id"].is_unique
assert not set(rep_a["glac_id"]) & set(matched["rgiid"].dropna())

print("\n3a. EXACT-KEY repair: match our glac_id (GLIMS id) against Hugonnet rgiid.")
print("    Hugonnet keys RGI O1 region 12 by GLIMS id; _normalize_rgi_id() in")
print("    glacier_toolkit/validate/hugonnet_validation.py returns None for any")
print("    key not starting with 'RGI', so those rows are dropped from BOTH sides.")
key_rows = []
for region in pop_regions:
    s = rep_a[rep_a["glacier_region"] == region]
    if len(s) == 0:
        continue
    n_pop = int((pop_d["glacier_region"] == region).sum())
    n_old = int(per_region.loc[per_region["region"] == region, "n_finite_dmdtda"].iloc[0])
    n_new = int(s["dmdtda_repaired"].notna().sum())
    key_rows.append(
        {
            "region": region,
            "n_population": n_pop,
            "n_recovered_rows": int(len(s)),
            "n_recovered_finite_dmdtda": n_new,
            "match_rate_finite_before_pct": round(100.0 * n_old / n_pop, 3),
            "match_rate_finite_after_pct": round(100.0 * (n_old + n_new) / n_pop, 3),
            "recovered_err_dmdtda": q(s["err_dmdtda_repaired"]),
            "recovered_perc_area_meas": q(s["perc_area_meas_repaired"]),
            "area_ratio_hug_over_db_median": (
                float((s["hug_area_km2"] / s["db_area_km2"]).median()) if len(s) else None
            ),
        }
    )
    print(
        f"    {region:<26s} +{n_new:>4,d} finite dmdtda  "
        f"({key_rows[-1]['match_rate_finite_before_pct']:.1f}% -> "
        f"{key_rows[-1]['match_rate_finite_after_pct']:.1f}%)  "
        f"median area ratio Hugonnet/db = {key_rows[-1]['area_ratio_hug_over_db_median']:.3f}"
    )
if not key_rows:
    print("    (nothing recovered)")
results["repair_a_exact_glims_key"] = {
    "description": (
        "Exact string match of our glac_id (a GLIMS id) against Hugonnet's rgiid "
        "column, restricted to glaciers the published rgi_id join did not match. "
        "One-to-one by construction (glac_id unique in the population, rgiid unique "
        "in Hugonnet, no overlap with the keys the published join consumed)."
    ),
    "root_cause": (
        "glacier_toolkit/validate/hugonnet_validation.py::_normalize_rgi_id returns "
        "None for any key that does not start with 'RGI'; match_glaciers_by_rgi then "
        "drops those rows from BOTH sides before the inner merge. Hugonnet keys RGI "
        "O1 region 12 (Caucasus and Middle East) by GLIMS id, so every region-12 row "
        "is discarded before the join is attempted."
    ),
    "n_recovered_total": int(len(rep_a)),
    "n_recovered_finite_dmdtda": int(rep_a["dmdtda_repaired"].notna().sum()),
    "per_region": key_rows,
}

# What the repaired Caucasus does to the headline area-mass relationship.
from scipy.stats import spearmanr  # noqa: E402

FRAC_DEF = "retreat_rate_km2_per_year / db_area_km2 * 100  (manuscript Fig. 3B)"
head = pd.read_csv(
    MATCHED_CSV,
    usecols=["glac_id", "glacier_region", "retreat_rate_km2_per_year", "db_area_km2", "dmdtda"],
    dtype={"glac_id": str},
    low_memory=False,
)
head["frac_pct_yr"] = head["retreat_rate_km2_per_year"] / head["db_area_km2"] * 100.0
base = head.dropna(subset=["frac_pct_yr", "dmdtda"])
rho_base, p_base = spearmanr(base["frac_pct_yr"], base["dmdtda"])

pop_full = pd.read_csv(
    POP_CSV,
    usecols=["glac_id", "glacier_region", "retreat_rate_km2_per_year", "db_area_km2"],
    dtype={"glac_id": str},
    low_memory=False,
)
add = pop_full[pop_full["glac_id"].isin(set(rep_a["glac_id"]))].copy()
add["dmdtda"] = add["glac_id"].map(hug_by_key["dmdtda"])
add["frac_pct_yr"] = add["retreat_rate_km2_per_year"] / add["db_area_km2"] * 100.0
add = add.dropna(subset=["frac_pct_yr", "dmdtda"])
rho_cauc, p_cauc = spearmanr(add["frac_pct_yr"], add["dmdtda"]) if len(add) > 2 else (np.nan, np.nan)
comb = pd.concat(
    [base[["frac_pct_yr", "dmdtda"]], add[["frac_pct_yr", "dmdtda"]]], ignore_index=True
)
rho_comb, p_comb = spearmanr(comb["frac_pct_yr"], comb["dmdtda"])
print(
    f"\n    headline Spearman rho(fractional area change, dmdtda):"
    f"\n      published matched set        rho = {rho_base:+.4f}  (n = {len(base):,})"
    f"\n      Caucasus recovered by 3a     rho = {rho_cauc:+.4f}  (n = {len(add):,})"
    f"\n      published + Caucasus         rho = {rho_comb:+.4f}  (n = {len(comb):,})"
)
results["repair_a_exact_glims_key"]["headline_effect"] = {
    "fractional_rate_definition": FRAC_DEF,
    "published": {"spearman_rho": float(rho_base), "p": float(p_base), "n": int(len(base))},
    "caucasus_recovered_only": {
        "spearman_rho": float(rho_cauc) if np.isfinite(rho_cauc) else None,
        "p": float(p_cauc) if np.isfinite(p_cauc) else None,
        "n": int(len(add)),
    },
    "published_plus_caucasus": {
        "spearman_rho": float(rho_comb),
        "p": float(p_comb),
        "n": int(len(comb)),
    },
}

# --- 3b. spatial nearest-neighbour repair -----------------------------------
from sklearn.neighbors import BallTree  # noqa: E402  (late import keeps top clean)

# Hugonnet centroids: RGI-keyed rows via rgi62_stats, GLIMS-keyed rows decoded.
rgi_cen = rgi.set_index("RGIId")[["CenLat", "CenLon", "Area"]]
hug_cen = hug.copy()
hug_cen["cen_lat"] = np.nan
hug_cen["cen_lon"] = np.nan
is_rgi = hug_cen["key_is_rgi"].values
hug_cen.loc[is_rgi, "cen_lat"] = hug_cen.loc[is_rgi, "rgiid"].map(rgi_cen["CenLat"]).values
hug_cen.loc[is_rgi, "cen_lon"] = hug_cen.loc[is_rgi, "rgiid"].map(rgi_cen["CenLon"]).values
dec = decode_glims_centroid(hug_cen.loc[~is_rgi, "rgiid"])
hug_cen.loc[~is_rgi, "cen_lat"] = dec["glims_lat"].values
hug_cen.loc[~is_rgi, "cen_lon"] = dec["glims_lon"].values
n_no_cen = int(hug_cen["cen_lat"].isna().sum())
hug_cen = hug_cen.dropna(subset=["cen_lat", "cen_lon"]).copy()
print(f"\n3b. SPATIAL nearest-neighbour repair.  Hugonnet entries with a centroid: "
      f"{len(hug_cen):,} ({n_no_cen} dropped).")

# our centroids: decode from glac_id (validated to 1e-4 deg against RGI CenLat)
ours_cen = decode_glims_centroid(pop_d["glac_id"])
pop_d["cen_lat"] = ours_cen["glims_lat"].values
pop_d["cen_lon"] = ours_cen["glims_lon"].values
n_pop_no_cen = int(pop_d["cen_lat"].isna().sum())
val = pop_d.dropna(subset=["CenLat", "CenLon"])
cen_check = {
    "n_with_rgi_centroid": int(len(val)),
    "median_abs_lat_error_deg": float((val["cen_lat"] - val["CenLat"]).abs().median()),
    "p99_abs_lat_error_deg": float((val["cen_lat"] - val["CenLat"]).abs().quantile(0.99)),
    "median_abs_lon_error_deg": float((val["cen_lon"] - val["CenLon"]).abs().median()),
    "p99_abs_lon_error_deg": float((val["cen_lon"] - val["CenLon"]).abs().quantile(0.99)),
    "n_population_without_decodable_centroid": n_pop_no_cen,
}
print(
    f"    GLIMS-id centroid decode validated: median |dlat| = "
    f"{cen_check['median_abs_lat_error_deg']:.5f} deg, "
    f"p99 = {cen_check['p99_abs_lat_error_deg']:.5f} deg (n={cen_check['n_with_rgi_centroid']:,})"
)
results["centroid_decode_validation"] = cen_check


def nn_within_region(sub_pop: pd.DataFrame, region_id: int) -> pd.DataFrame:
    """Nearest Hugonnet entry in the SAME RGI O1 region, haversine, in km."""
    cand = hug_cen[hug_cen["reg"] == region_id]
    if len(cand) == 0 or len(sub_pop) == 0:
        out = sub_pop[["glac_id"]].copy()
        out["nn_km"] = np.nan
        out["nn_rgiid"] = None
        out["nn_dmdtda"] = np.nan
        out["nn_area_km2"] = np.nan
        return out
    tree = BallTree(np.radians(cand[["cen_lat", "cen_lon"]].values), metric="haversine")
    d, i = tree.query(np.radians(sub_pop[["cen_lat", "cen_lon"]].values), k=1)
    out = sub_pop[["glac_id", "db_area_km2"]].copy()
    out["nn_km"] = d[:, 0] * EARTH_R_KM
    out["nn_rgiid"] = cand["rgiid"].values[i[:, 0]]
    out["nn_dmdtda"] = cand["dmdtda"].values[i[:, 0]]
    out["nn_area_km2"] = cand["area"].values[i[:, 0]] / 1e6
    return out


# Calibration: distance from our centroid to the centroid of the Hugonnet entry
# the PUBLISHED rgi_id join already selected.  This is the empirical distribution
# of a true match and is what the tolerance must be judged against.
pub = pop_d[pop_d["is_matched"] & pop_d["rgi_id"].notna()].copy()
pub["hug_lat"] = pub["rgi_id"].map(rgi_cen["CenLat"])
pub["hug_lon"] = pub["rgi_id"].map(rgi_cen["CenLon"])
pub = pub.dropna(subset=["hug_lat", "hug_lon", "cen_lat", "cen_lon"])
lat1, lon1, lat2, lon2 = (
    np.radians(pub["cen_lat"].values),
    np.radians(pub["cen_lon"].values),
    np.radians(pub["hug_lat"].values),
    np.radians(pub["hug_lon"].values),
)
hav = 2 * np.arcsin(
    np.sqrt(
        np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
)
true_match_km = hav * EARTH_R_KM
cal = dist_summary(true_match_km)
for t in (0.5, 1.0, 2.0, 5.0):
    cal[f"n_beyond_{t}km"] = int((true_match_km > t).sum())
print(
    f"    calibration on the {cal['n']:,} glaciers the published rgi_id join DID match: "
    f"median {cal['median_km']:.3f} km, p95 {cal['p95_km']:.3f} km, max {cal['max_km']:.2f} km; "
    f"{cal['n_beyond_1.0km']:,} accepted published matches are already >1 km apart"
)
results["spatial_calibration_on_published_matches"] = cal

nn_parts = []
for region in pop_regions:
    s = unmatched[unmatched["glacier_region"] == region]
    if len(s) == 0:
        continue
    s = s.merge(pop_d[["glac_id", "cen_lat", "cen_lon"]], on="glac_id", how="left")
    s = s.dropna(subset=["cen_lat", "cen_lon"])
    rid = int(pop.loc[pop["glacier_region"] == region, "region_id"].mode().iloc[0])
    part = nn_within_region(s, rid)
    part["glacier_region"] = region
    nn_parts.append(part)
nn = pd.concat(nn_parts, ignore_index=True) if nn_parts else pd.DataFrame()

# Hugonnet entries already consumed by the published join must not be re-used.
used_keys = set(matched["rgiid"].dropna())
nn["nn_already_used_by_published_join"] = nn["nn_rgiid"].isin(used_keys)
nn["area_ratio"] = nn["nn_area_km2"] / nn["db_area_km2"]

TOLS = [0.5, 1.0, 2.0, 5.0, 10.0]
print("\n    Nearest-neighbour recovery for the "
      f"{len(nn):,} unmatched glaciers (same RGI O1 region only):")
print(
    f"    {'region':<26s} {'unmatched':>9s} "
    + " ".join(f"{t:>7.1f}km" for t in TOLS)
    + f" {'medkm':>8s} {'ar0.5-2':>8s}"
)
spatial_rows = []
for region in pop_regions:
    s = nn[nn["glacier_region"] == region]
    if len(s) == 0:
        continue
    fresh = s[~s["nn_already_used_by_published_join"]]
    counts = {f"n_within_{t}km": int((fresh["nn_km"] <= t).sum()) for t in TOLS}
    counts_fin = {
        f"n_within_{t}km_finite_dmdtda": int(
            ((fresh["nn_km"] <= t) & fresh["nn_dmdtda"].notna()).sum()
        )
        for t in TOLS
    }
    spatial_rows.append(
        {
            "region": region,
            "n_unmatched": int(len(s)),
            "n_nn_already_used_by_published_join": int(s["nn_already_used_by_published_join"].sum()),
            "nn_distance_km": dist_summary(s["nn_km"].values),
            "nn_distance_km_unused_only": dist_summary(fresh["nn_km"].values),
            **counts,
            **counts_fin,
            "area_ratio_within_2km_median": (
                float(fresh.loc[fresh["nn_km"] <= 2.0, "area_ratio"].median())
                if (fresh["nn_km"] <= 2.0).any()
                else None
            ),
            "frac_area_ratio_in_0p5_2_within_2km": (
                float(
                    fresh.loc[fresh["nn_km"] <= 2.0, "area_ratio"].between(0.5, 2.0).mean()
                )
                if (fresh["nn_km"] <= 2.0).any()
                else None
            ),
            "n_within_2km_and_area_ratio_0p5_2": int(
                (
                    (fresh["nn_km"] <= 2.0)
                    & fresh["area_ratio"].between(0.5, 2.0)
                    & fresh["nn_dmdtda"].notna()
                ).sum()
            ),
        }
    )
    med = spatial_rows[-1]["nn_distance_km"]["median_km"]
    ar = spatial_rows[-1]["frac_area_ratio_in_0p5_2_within_2km"]
    print(
        f"    {region:<26s} {len(s):>9,d} "
        + " ".join(f"{counts[f'n_within_{t}km']:>9,d}" for t in TOLS)
        + f" {med:>8.2f}"
        + f" {(ar if ar is not None else float('nan')):>8.2f}"
    )
results["repair_b_spatial_nn"] = {
    "description": (
        "Nearest-neighbour join of each unmatched glacier's GLIMS-decoded centroid "
        "to Hugonnet centroids in the SAME RGI O1 region (haversine, BallTree). "
        "Hugonnet centroids come from rgi62_stats CenLat/CenLon for RGI-keyed rows "
        "and from the GLIMS id for the GLIMS-keyed rows (region 12). Counts exclude "
        "Hugonnet entries the published join already consumed."
    ),
    "tolerances_km": TOLS,
    "per_region": spatial_rows,
    "global_nn_distance_km": dist_summary(nn["nn_km"].values),
    "global_n_within": {
        f"{t}km": int(
            ((nn["nn_km"] <= t) & ~nn["nn_already_used_by_published_join"]).sum()
        )
        for t in TOLS
    },
    "global_n_within_finite_dmdtda": {
        f"{t}km": int(
            (
                (nn["nn_km"] <= t)
                & ~nn["nn_already_used_by_published_join"]
                & nn["nn_dmdtda"].notna()
            ).sum()
        )
        for t in TOLS
    },
}

# many-to-one collisions at the 2 km tolerance
cand2 = nn[(nn["nn_km"] <= 2.0) & ~nn["nn_already_used_by_published_join"]]
dupes = int(cand2["nn_rgiid"].duplicated().sum())
print(
    f"\n    At a 2 km tolerance {len(cand2):,} unmatched glaciers acquire a Hugonnet entry, "
    f"but {dupes:,} of those are duplicate assignments to the SAME Hugonnet glacier"
)
print("    (one-to-many; the repair is not one-to-one and must not be adopted blind).")
results["repair_b_spatial_nn"]["n_at_2km"] = int(len(cand2))
results["repair_b_spatial_nn"]["n_duplicate_targets_at_2km"] = dupes
results["repair_b_spatial_nn"]["n_unique_targets_at_2km"] = int(cand2["nn_rgiid"].nunique())
strict = cand2[cand2["area_ratio"].between(0.5, 2.0) & cand2["nn_dmdtda"].notna()]
strict = strict.drop_duplicates(subset="nn_rgiid", keep=False)  # drop every contested target
results["repair_b_spatial_nn"]["n_at_2km_area_ratio_0p5_2_unique_finite"] = int(len(strict))
results["repair_b_spatial_nn"]["global_area_ratio_within_2km"] = q(cand2["area_ratio"])
print(
    f"    Under a strict gate (<=2 km AND Hugonnet/GLIMS area ratio in [0.5, 2] AND a "
    f"unique, uncontested\n    target AND finite dmdtda) the spatial repair recovers "
    f"{len(strict):,} glaciers - median area ratio at 2 km is "
    f"{results['repair_b_spatial_nn']['global_area_ratio_within_2km']['median']:.3f}."
)

# The single published match whose two centroids disagree - a possible mis-link.
worst = int(np.argmax(true_match_km))
results["spatial_calibration_on_published_matches"]["worst_published_match"] = {
    "glac_id": str(pub["glac_id"].iloc[worst]),
    "glacier_region": str(pub["glacier_region"].iloc[worst]),
    "rgi_id": str(pub["rgi_id"].iloc[worst]),
    "separation_km": float(true_match_km[worst]),
}
print(
    f"    worst published match: {pub['glac_id'].iloc[worst]} ({pub['glacier_region'].iloc[worst]}) "
    f"-> {pub['rgi_id'].iloc[worst]}, centroids {true_match_km[worst]:.1f} km apart"
)

# --- 3c. what the repairs would do to the two dead regions ------------------
print("\n3c. EXPLORATORY: the two regions with effectively no mass data, repaired.")
print("    NOTE: the Caucasus spatial NN is NOT independent of repair 3a - both sides")
print("    of that comparison decode the same GLIMS id, so 3b trivially reproduces 3a.")
frac_lookup = pop_full.set_index("glac_id")
strict_all = cand2[
    cand2["area_ratio"].between(0.5, 2.0) & cand2["nn_dmdtda"].notna()
].drop_duplicates(subset="nn_rgiid", keep=False)
repaired_rho = {}
for region, source, frame in (
    ("Caucasus and Middle East", "repair_3a_exact_key", add.rename(columns={"dmdtda": "dm"})),
    (
        "Svalbard",
        "repair_3b_spatial_strict_2km",
        strict_all[strict_all["glacier_region"] == "Svalbard"].assign(
            dm=lambda d: d["nn_dmdtda"],
            frac_pct_yr=lambda d: d["glac_id"].map(frac_lookup["retreat_rate_km2_per_year"])
            / d["glac_id"].map(frac_lookup["db_area_km2"])
            * 100.0,
        ),
    ),
):
    sub = frame.dropna(subset=["frac_pct_yr", "dm"])
    if len(sub) > 2:
        rho, pv = spearmanr(sub["frac_pct_yr"], sub["dm"])
    else:
        rho, pv = np.nan, np.nan
    repaired_rho[region] = {
        "source": source,
        "n": int(len(sub)),
        "spearman_rho": float(rho) if np.isfinite(rho) else None,
        "p": float(pv) if np.isfinite(pv) else None,
        "median_dmdtda_m_we_yr": float(sub["dm"].median()) if len(sub) else None,
    }
    print(
        f"    {region:<26s} via {source:<28s} n={len(sub):>4,d}  "
        f"rho={rho:+.4f}  p={pv:.3g}  median dmdtda={sub['dm'].median():+.3f} m w.e./yr"
    )
results["repaired_dead_regions"] = repaired_rho
results["repair_b_spatial_nn"]["n_strict_by_region"] = {
    r["region"]: r["n_within_2km_and_area_ratio_0p5_2"] for r in spatial_rows
}

# --------------------------------------------------------------------------
# 4. region-set reconciliation
# --------------------------------------------------------------------------
print("\n" + "-" * 78)
print("4.  REGION-SET RECONCILIATION")
print("-" * 78)

set_abstract = set(pop_regions)
perm = json.loads(PERM_JSON.read_text())
set_perm = set(perm["observed_per_region_rho"].keys())
set_ge30 = set(per_region.loc[per_region["n_finite_dmdtda"] >= MIN_MATCHED_FOR_REGION, "region"])
resp = pd.read_csv(RESPONSE_CSV)
set_resp = set(resp["region"])

res_m = pd.read_csv(RESILIENCE_CSV, usecols=["glacier_region", "delta_ar1", "frac_loss"])
res_ok = res_m.dropna(subset=["delta_ar1", "frac_loss"])["glacier_region"].value_counts()
set_resil30 = set(res_ok[res_ok >= MIN_MATCHED_FOR_REGION].index)

recon_rows = []
for region in sorted(set_abstract | set_perm | set_ge30 | set_resp):
    n_fin = int(per_region.loc[per_region["region"] == region, "n_finite_dmdtda"].iloc[0]) if region in set_abstract else 0
    recon_rows.append(
        {
            "region": region,
            "in_analysis_population_15": region in set_abstract,
            "in_permutation_test_14": region in set_perm,
            "has_ge30_hugonnet_matched_13": region in set_ge30,
            "in_response_time_table_11": region in set_resp,
            "has_ge30_resilience_metrics": region in set_resil30,
            "n_population": int(pop["glacier_region"].value_counts().get(region, 0)),
            "n_finite_dmdtda": n_fin,
            "n_resilience_metrics_valid": int(res_ok.get(region, 0)),
        }
    )
recon = pd.DataFrame(recon_rows)
print(
    f"\n  set sizes: analysis population={len(set_abstract)}, permutation json={len(set_perm)}, "
    f">= {MIN_MATCHED_FOR_REGION} Hugonnet-matched={len(set_ge30)}, response-time table={len(set_resp)}, "
    f">= {MIN_MATCHED_FOR_REGION} resilience metrics={len(set_resil30)}"
)
h2 = (
    f"  {'region':<26s} {'pop15':>6s} {'perm14':>7s} {'hug>=30':>8s} {'resp11':>7s} "
    f"{'resil>=30':>10s} {'n_pop':>7s} {'n_dmdtda':>9s}"
)
print(h2)
print("  " + "-" * (len(h2) - 2))
for r in recon.to_dict("records"):
    y = lambda b: "  yes" if b else "   -"  # noqa: E731
    print(
        f"  {r['region']:<26s} {y(r['in_analysis_population_15']):>6s} "
        f"{y(r['in_permutation_test_14']):>7s} {y(r['has_ge30_hugonnet_matched_13']):>8s} "
        f"{y(r['in_response_time_table_11']):>7s} {y(r['has_ge30_resilience_metrics']):>10s} "
        f"{r['n_population']:>7,d} {r['n_finite_dmdtda']:>9,d}"
    )

results["region_set_reconciliation"] = {
    "sets": {
        "analysis_population": sorted(set_abstract),
        "permutation_test_regions_json": sorted(set_perm),
        "ge30_hugonnet_matched_finite_dmdtda": sorted(set_ge30),
        "response_time_per_region_csv": sorted(set_resp),
        "ge30_resilience_metrics": sorted(set_resil30),
    },
    "set_sizes": {
        "analysis_population": len(set_abstract),
        "permutation_test_regions_json": len(set_perm),
        "ge30_hugonnet_matched_finite_dmdtda": len(set_ge30),
        "response_time_per_region_csv": len(set_resp),
        "ge30_resilience_metrics": len(set_resil30),
    },
    "differences": {
        "in_population_not_in_permutation": sorted(set_abstract - set_perm),
        "in_population_not_ge30_matched": sorted(set_abstract - set_ge30),
        "in_population_not_in_response_time": sorted(set_abstract - set_resp),
        "in_response_time_but_no_hugonnet_mass_data": sorted(
            r for r in set_resp if r in set_abstract and int(per_region.loc[per_region["region"] == r, "n_finite_dmdtda"].iloc[0]) == 0
        ),
        "in_permutation_but_ge30_matched_false": sorted(set_perm - set_ge30),
    },
    "note": (
        "permutation_test_regions.json is computed on glacier_resilience_metrics.csv "
        "(delta_ar1 vs frac_loss), NOT on Hugonnet mass balance, so Caucasus and "
        "Svalbard legitimately appear there despite having 0 and 12 Hugonnet matches."
    ),
    "table": recon.to_dict("records"),
}
for k, v in results["region_set_reconciliation"]["differences"].items():
    print(f"\n  {k}: {v}")

# --------------------------------------------------------------------------
# write
# --------------------------------------------------------------------------
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(jsonable(results), indent=2))
print(f"\nwrote {OUT_PATH.relative_to(ROOT)}")
