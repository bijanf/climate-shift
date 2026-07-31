#!/usr/bin/env python3
"""ADVERSARIAL REPLICATION of Stage-A item A2.5 (per-region Hugonnet match rates).

Independent derivation. I do not import, read or reuse a2_5_match_rates.py.
Where a different route to the same quantity exists I take the different route:

  * Region labels for the NUMERATOR are taken from the population table by a
    glac_id join, not from hugonnet_matched.csv's own glacier_region column
    (and the two are then cross-checked for disagreement).
  * The Caucasus key-format story is re-derived from the RAW Hugonnet file and,
    independently, from glacier_data/hugonnet/12_GLIMSId_RGIId_dict.csv - the
    official region-12 GLIMS->RGI dictionary that ships in this repository and
    that A2.5 never opened.
  * The "one-line fix to _normalize_rgi_id" claim is tested by EXECUTING the
    production join function with (a) the shipped normaliser, (b) a normaliser
    patched to pass GLIMS ids through, and (c) a normaliser patched to
    translate Hugonnet's region-12 GLIMS keys into RGI ids via the shipped
    dictionary. The recovered Caucasus count is read off each run.
  * The provenance of the Caucasus response time tau_R = 32 yr is traced to its
    actual input file, to test whether "zero Hugonnet observations" bears on the
    admissibility argument at all.

Writes glacier_outputs/stage_a/verify_A2.5_match_rates_1.json. Read-only wrt
every input; touches no other agent's files.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_A2.5_match_rates_1.json"

POP = ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv"
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
INDEX = ROOT / "glacier_outputs" / "paper" / "canonical_glacier_index.csv"
HUG = ROOT / "glacier_data" / "hugonnet" / "hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv"
DICT12 = ROOT / "glacier_data" / "hugonnet" / "12_GLIMSId_RGIId_dict.csv"
RGI62 = ROOT / "glacier_data" / "hugonnet" / "rgi62_stats.csv"
DUS = ROOT / "glacier_outputs" / "paper" / "glacier_mass_balance_dussaillant2025.csv"
RESP = ROOT / "glacier_outputs" / "paper" / "response_time_per_region.csv"
PERM = ROOT / "glacier_outputs" / "paper" / "permutation_test_regions.json"
RESIL = ROOT / "glacier_outputs" / "paper" / "glacier_resilience_metrics.csv"

PERIOD = "2000-01-01_2020-01-01"
GLIMS_RE = re.compile(r"^G(\d{6})([EW])(\d{5})([NS])$")
R = {}


def sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


print("=" * 78)
print("VERIFY A2.5 - adversarial replication of the Hugonnet per-region match rates")
print("=" * 78)

R["provenance"] = {
    "script": "scripts/stage_a/verify_A2.5_match_rates_1.py",
    "git_sha": sha(),
    "lens": "adversarial replication - independent derivation, different route",
    "python": sys.version.split()[0],
    "pandas": pd.__version__,
    "numpy": np.__version__,
}

# ---------------------------------------------------------------- 0. load ---
pop = pd.read_csv(
    POP,
    usecols=["glac_id", "glacier_region", "region_id", "rgi_id", "db_area_km2",
             "rgi_area_km2", "retreat_rate_km2_per_year", "n_years_clean",
             "CenLat", "CenLon", "lat", "lon"],
    dtype={"glac_id": str, "glacier_region": str, "rgi_id": str}, low_memory=False)

mat = pd.read_csv(
    MATCHED,
    usecols=["glac_id", "glacier_region", "region_id", "rgi_id", "rgiid", "_rgi_key",
             "period", "dmdtda", "dmdt", "err_dmdtda", "perc_area_meas", "perc_area_res",
             "valid_obs", "area", "db_area_km2", "retreat_rate_km2_per_year", "reg"],
    dtype={"glac_id": str, "glacier_region": str, "rgi_id": str, "rgiid": str,
           "_rgi_key": str}, low_memory=False)

hug_all = pd.read_csv(
    HUG, usecols=["rgiid", "period", "reg", "area", "dmdtda", "err_dmdtda",
                  "perc_area_meas", "valid_obs"],
    dtype={"rgiid": str}, low_memory=False)
hug = hug_all[hug_all["period"] == PERIOD].copy()

print(f"\npop rows={len(pop):,} unique glac_id={pop.glac_id.nunique():,} "
      f"regions={pop.glacier_region.nunique()}")
print(f"matched rows={len(mat):,} unique glac_id={mat.glac_id.nunique():,} "
      f"unique rgiid={mat.rgiid.nunique():,} periods={sorted(mat.period.unique())}")
print(f"raw hugonnet: {len(hug_all):,} rows, {hug_all.period.nunique()} periods; "
      f"{PERIOD} -> {len(hug):,} rows, {hug.rgiid.nunique():,} unique keys")

# ------------------------------------------- 1. integrity of the two tables --
integrity = {
    "pop_rows": int(len(pop)),
    "pop_glac_id_unique": bool(pop.glac_id.is_unique),
    "pop_n_regions": int(pop.glacier_region.nunique()),
    "matched_rows": int(len(mat)),
    "matched_glac_id_unique": bool(mat.glac_id.is_unique),
    "matched_rgiid_unique": bool(mat.rgiid.is_unique),
    "matched_is_subset_of_pop": bool(mat.glac_id.isin(set(pop.glac_id)).all()),
    "matched_single_period": bool(mat.period.nunique() == 1),
    "hug_period_rows": int(len(hug)),
    "hug_rgiid_unique_within_period": bool(hug.rgiid.is_unique),
}
# does matched's own glacier_region agree with the population's?
chk = mat[["glac_id", "glacier_region", "region_id"]].merge(
    pop[["glac_id", "glacier_region", "region_id"]], on="glac_id", suffixes=("_m", "_p"))
integrity["n_region_label_disagreements_matched_vs_pop"] = int(
    (chk.glacier_region_m != chk.glacier_region_p).sum())
integrity["n_region_id_disagreements_matched_vs_pop"] = int(
    (chk.region_id_m != chk.region_id_p).sum())
# our region_id vs Hugonnet's own RGI O1 region for the SAME matched row
cross = mat[mat["reg"].astype("Int64") != mat["region_id"].astype("Int64")]
integrity["n_matched_rows_where_hugonnet_reg_differs_from_our_region_id"] = int(len(cross))
integrity["cross_region_matches"] = cross[
    ["glac_id", "glacier_region", "region_id", "rgi_id", "reg"]].to_dict("records")
print("\nINTEGRITY:", json.dumps({k: v for k, v in integrity.items()
                                 if k != "cross_region_matches"}, indent=1))
R["integrity"] = integrity

# ---------------------------------------------- 2. per-region match rates ----
# NUMERATOR region label comes from the POPULATION table via glac_id, not from
# the matched table's own column. Different route; identical answer only if the
# two label sets agree (checked above).
matched_ids = set(mat.glac_id)
fin_ids = set(mat.loc[mat.dmdtda.notna(), "glac_id"])
pop = pop.assign(
    is_matched=pop.glac_id.isin(matched_ids),
    has_finite_dmdtda=pop.glac_id.isin(fin_ids),
)

g = pop.groupby("glacier_region")
rate = pd.DataFrame({
    "n_population": g.size(),
    "n_matched_rows": g["is_matched"].sum(),
    "n_finite_dmdtda": g["has_finite_dmdtda"].sum(),
}).reset_index().rename(columns={"glacier_region": "region"})
rate["rate_rows_pct"] = 100.0 * rate.n_matched_rows / rate.n_population
rate["rate_finite_pct"] = 100.0 * rate.n_finite_dmdtda / rate.n_population
rate = rate.sort_values("rate_finite_pct")

print("\n" + "-" * 78)
print("2. PER-REGION MATCH RATES  (denominator = population, numerator = pop-labelled)")
print("-" * 78)
print(f"{'region':<26s} {'pop':>7s} {'rows':>7s} {'finite':>7s} {'rows%':>7s} {'fin%':>7s}")
for r in rate.to_dict("records"):
    print(f"{r['region']:<26s} {r['n_population']:>7,d} {r['n_matched_rows']:>7,d} "
          f"{r['n_finite_dmdtda']:>7,d} {r['rate_rows_pct']:>7.3f} {r['rate_finite_pct']:>7.3f}")
glob = {
    "n_population": int(len(pop)),
    "n_matched_rows": int(pop.is_matched.sum()),
    "n_finite_dmdtda": int(pop.has_finite_dmdtda.sum()),
    "rate_rows_pct": round(100.0 * pop.is_matched.mean(), 4),
    "rate_finite_pct": round(100.0 * pop.has_finite_dmdtda.mean(), 4),
}
print(f"\nGLOBAL {glob}")
R["per_region_match_rates"] = rate.to_dict("records")
R["global_match_rate"] = glob

ASSERTED = {"Caucasus and Middle East": 0.0, "Svalbard": 0.9, "Scandinavia": 93.1}
checks = []
for reg, claim in ASSERTED.items():
    row = rate[rate.region == reg].iloc[0]
    checks.append({
        "region": reg, "asserted_pct": claim,
        "my_rows_pct": round(float(row.rate_rows_pct), 3),
        "my_finite_pct": round(float(row.rate_finite_pct), 3),
        "numerator": int(row.n_matched_rows), "denominator": int(row.n_population),
        "agrees_to_0p1pp": bool(abs(row.rate_rows_pct - claim) <= 0.1),
    })
    print(f"  asserted {reg:<26s} {claim:>5.1f}% -> mine {row.rate_rows_pct:>6.3f}% "
          f"({int(row.n_matched_rows)}/{int(row.n_population)})")
R["asserted_value_checks"] = checks

# ---------------------------------- 3. variable identity: dmdtda vs dmdt -----
# The audit's own warning: dmdt is TOTAL, dmdtda is SPECIFIC. Verify from the
# data that dmdtda == dmdt / area (i.e. the names are what they say).
v = mat.dropna(subset=["dmdt", "dmdtda", "area"]).copy()
v["implied"] = v.dmdt / (v.area / 1e9)   # dmdt in Gt/yr, area in m^2 -> m w.e./yr
rel = ((v.implied - v.dmdtda).abs() / v.dmdtda.abs().clip(lower=1e-9))
var_check = {
    "n": int(len(v)),
    "median_rel_error_dmdt_over_area_vs_dmdtda": float(rel.median()),
    "p99_rel_error": float(rel.quantile(0.99)),
    "note": "dmdtda reproduced as dmdt/(area/1e9); confirms specific vs total naming",
    "corr_dmdt_vs_dmdtda_spearman": float(spearmanr(v.dmdt, v.dmdtda).statistic),
}
print(f"\n3. VARIABLE IDENTITY: dmdtda == dmdt/area to median rel err "
      f"{var_check['median_rel_error_dmdt_over_area_vs_dmdtda']:.2e} (n={var_check['n']:,})")
R["variable_identity_check"] = var_check

# ------------------------------- 4. the 25,513 -> 24,941 drop, re-derived ----
mat["frac_pct_yr"] = mat.retreat_rate_km2_per_year / mat.db_area_km2 * 100.0
drop = {
    "n_rows": int(len(mat)),
    "n_missing_dmdtda": int(mat.dmdtda.isna().sum()),
    "n_missing_frac_rate_db_area": int(mat.frac_pct_yr.isna().sum()),
    "n_missing_frac_rate_rgi_area": int(
        (mat.retreat_rate_km2_per_year / mat["area"].replace(0, np.nan) * 1e6 * 100).isna().sum()),
    "n_missing_raw_area_trend": int(mat.retreat_rate_km2_per_year.isna().sum()),
    "n_both_finite": int((mat.dmdtda.notna() & mat.frac_pct_yr.notna()).sum()),
    "missing_dmdtda_by_region": {k: int(v) for k, v in
                                 mat.loc[mat.dmdtda.isna(), "glacier_region"]
                                 .value_counts().to_dict().items()},
}
print(f"\n4. 25,513 -> 24,941: {drop['n_missing_dmdtda']} rows lack dmdtda, "
      f"{drop['n_missing_frac_rate_db_area']} lack a fractional area trend, "
      f"{drop['n_both_finite']:,} have both. by region {drop['missing_dmdtda_by_region']}")
R["drop_attribution"] = drop

# ------------------------------------- 5. Hugonnet key format, re-derived ----
hug["is_rgi_key"] = hug.rgiid.str.startswith("RGI")
hug["is_glims_key"] = hug.rgiid.str.match(GLIMS_RE).fillna(False)
keyfmt = (hug.groupby("reg")
          .agg(n=("rgiid", "size"), n_rgi=("is_rgi_key", "sum"), n_glims=("is_glims_key", "sum"))
          .reset_index())
keyfmt["n_other"] = keyfmt.n - keyfmt.n_rgi - keyfmt.n_glims
print("\n5. HUGONNET KEY FORMAT BY RGI O1 REGION (period rows)")
for r in keyfmt.to_dict("records"):
    if r["n_glims"] or r["n_other"]:
        print(f"   reg {int(r['reg']):>2d}: n={int(r['n']):>6,d} rgi={int(r['n_rgi']):>6,d} "
              f"glims={int(r['n_glims']):>6,d} other={int(r['n_other']):>4,d}")
print(f"   (all other regions are 100% RGI-keyed; total GLIMS-keyed rows = "
      f"{int(keyfmt.n_glims.sum()):,}, all in reg {int(keyfmt.loc[keyfmt.n_glims > 0, 'reg'].iloc[0])})")
R["hugonnet_key_format"] = keyfmt.to_dict("records")

# ---------- 6. DECISIVE TEST: does fixing _normalize_rgi_id recover 368? -----
print("\n" + "-" * 78)
print("6. EXECUTING THE PRODUCTION JOIN UNDER THREE NORMALISERS")
print("-" * 78)
sys.path.insert(0, str(ROOT))
from glacier_toolkit.validate import hugonnet_validation as hv  # noqa: E402

orig_norm = hv._normalize_rgi_id
d12 = pd.read_csv(DICT12, header=None, names=["GLIMSId", "RGIId"], dtype=str)
G2R = dict(zip(d12.GLIMSId, d12.RGIId))
print(f"   12_GLIMSId_RGIId_dict.csv: {len(d12):,} GLIMS->RGI pairs "
      f"(shipped in glacier_data/hugonnet/, referenced by NO python file)")

pop_join = pd.read_csv(POP, dtype={"glac_id": str}, low_memory=False)
hug_join = hug[["rgiid", "period", "reg", "area", "dmdtda"]].copy()


def passthrough(x):
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s.startswith("RGI60-"):
        return s
    if s.startswith("RGI"):
        return "RGI60-" + s.split("-", 1)[-1]
    return s            # <-- the "one-line fix": stop discarding GLIMS keys


def dict_translate(x):
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s.startswith("RGI60-"):
        return s
    if s.startswith("RGI"):
        return "RGI60-" + s.split("-", 1)[-1]
    return G2R.get(s)   # translate Hugonnet's region-12 GLIMS keys to RGI ids


variants = {}
for name, fn in (("shipped__normalize_rgi_id", orig_norm),
                 ("patched_passthrough_glims", passthrough),
                 ("patched_dict_translate_reg12", dict_translate)):
    hv._normalize_rgi_id = fn
    merged = hv.match_glaciers_by_rgi(pop_join, hug_join)
    if len(merged):
        merged = merged.drop_duplicates(subset=["glac_id", "period"])
        cauc = int((merged.glacier_region == "Caucasus and Middle East").sum())
    else:
        cauc = 0
    variants[name] = {"n_matched_total": int(len(merged)), "n_caucasus": cauc}
    print(f"   {name:<32s} total={len(merged):>7,d}  Caucasus={cauc:>5,d}")
hv._normalize_rgi_id = orig_norm

# what would the CORRECT key be? our glac_id is a GLIMS id; join it to Hugonnet
pop_c = pop[pop.glacier_region == "Caucasus and Middle East"]
hug_keys = set(hug.rgiid)
hug_fin = set(hug.loc[hug.dmdtda.notna(), "rgiid"])
glimskey = {
    "n_caucasus_population": int(len(pop_c)),
    "n_glac_id_present_in_hugonnet_rgiid": int(pop_c.glac_id.isin(hug_keys).sum()),
    "n_glac_id_present_with_finite_dmdtda": int(pop_c.glac_id.isin(hug_fin).sum()),
    "n_caucasus_with_rgi_link": int(pop_c.rgi_id.notna().sum()),
    "n_caucasus_rgi_link_in_hugonnet_rgi_keys": int(
        pop_c.rgi_id.dropna().isin(hug_keys).sum()),
    "n_caucasus_glac_id_in_dict12": int(pop_c.glac_id.isin(set(G2R)).sum()),
    "n_caucasus_rgi_link_in_dict12_values": int(
        pop_c.rgi_id.dropna().isin(set(G2R.values())).sum()),
}
print(f"\n   Caucasus population = {glimskey['n_caucasus_population']}; "
      f"glac_id found verbatim in Hugonnet rgiid = "
      f"{glimskey['n_glac_id_present_in_hugonnet_rgiid']} "
      f"({glimskey['n_glac_id_present_with_finite_dmdtda']} with finite dmdtda) "
      f"= {100*glimskey['n_glac_id_present_with_finite_dmdtda']/len(pop_c):.1f}%")
print(f"   Caucasus glaciers carrying ANY rgi_id = {glimskey['n_caucasus_with_rgi_link']}; "
      f"of those, present in Hugonnet's key set = "
      f"{glimskey['n_caucasus_rgi_link_in_hugonnet_rgi_keys']}")
R["normaliser_variants"] = {
    "runs": variants,
    "caucasus_key_diagnosis": glimskey,
    "interpretation": (
        "Our side of match_glaciers_by_rgi keys on the rgi_id column "
        "(_find_rgi_column returns 'rgi_id' first). Making _normalize_rgi_id pass "
        "GLIMS ids through changes ONLY the Hugonnet side, so the region-12 GLIMS "
        "keys still have nothing to join to. Recovering the Caucasus requires "
        "changing the join KEY on our side to glac_id, which is a different edit."
    ),
}

# ------------------------- 7. the exact-key repair, and what it does to rho --
hug_by_key = hug.drop_duplicates("rgiid").set_index("rgiid")
unmatched_pop = pop[~pop.is_matched].copy()
rep = unmatched_pop[unmatched_pop.glac_id.isin(hug_keys)].copy()
rep["dmdtda_rep"] = rep.glac_id.map(hug_by_key.dmdtda)
rep["hug_area_km2"] = rep.glac_id.map(hug_by_key["area"]) / 1e6
rep["frac_pct_yr"] = rep.retreat_rate_km2_per_year / rep.db_area_km2 * 100.0
print(f"\n7. EXACT GLIMS-KEY REPAIR: {len(rep):,} unmatched glaciers have their glac_id "
      f"verbatim in Hugonnet; {int(rep.dmdtda_rep.notna().sum()):,} carry a finite dmdtda")
byreg = rep.groupby("glacier_region").agg(
    n_recovered=("glac_id", "size"),
    n_finite=("dmdtda_rep", lambda s: int(s.notna().sum())),
    median_area_ratio=("hug_area_km2", "median")).reset_index()
byreg["median_area_ratio"] = [
    float((rep.loc[rep.glacier_region == r, "hug_area_km2"]
           / rep.loc[rep.glacier_region == r, "db_area_km2"]).median())
    for r in byreg.glacier_region]
print(byreg.to_string(index=False))

base = mat.dropna(subset=["frac_pct_yr", "dmdtda"])
rho_b = spearmanr(base.frac_pct_yr, base.dmdtda)
cauc_rep = rep[(rep.glacier_region == "Caucasus and Middle East")].dropna(
    subset=["frac_pct_yr", "dmdtda_rep"])
rho_c = spearmanr(cauc_rep.frac_pct_yr, cauc_rep.dmdtda_rep)
comb = pd.concat([base[["frac_pct_yr", "dmdtda"]],
                  cauc_rep[["frac_pct_yr", "dmdtda_rep"]].rename(
                      columns={"dmdtda_rep": "dmdtda"})], ignore_index=True)
rho_all = spearmanr(comb.frac_pct_yr, comb.dmdtda)
print(f"   published matched   rho={rho_b.statistic:+.4f} n={len(base):,}")
print(f"   Caucasus recovered  rho={rho_c.statistic:+.4f} p={rho_c.pvalue:.4g} n={len(cauc_rep):,}")
print(f"   published+Caucasus  rho={rho_all.statistic:+.4f} n={len(comb):,}")
R["exact_key_repair"] = {
    "n_recovered_any_region": int(len(rep)),
    "n_recovered_finite": int(rep.dmdtda_rep.notna().sum()),
    "per_region": byreg.to_dict("records"),
    "caucasus": {
        "n_finite_recovered": int(len(cauc_rep)),
        "pct_of_population": round(100.0 * len(cauc_rep) / len(pop_c), 3),
        "median_hug_over_db_area_ratio": float(
            (cauc_rep.hug_area_km2 / cauc_rep.db_area_km2).median()),
        "median_dmdtda": float(cauc_rep.dmdtda_rep.median()),
        "spearman_rho": float(rho_c.statistic), "p": float(rho_c.pvalue),
    },
    "headline": {
        "published": {"rho": float(rho_b.statistic), "n": int(len(base))},
        "published_plus_caucasus": {"rho": float(rho_all.statistic), "n": int(len(comb))},
    },
}

# ------------- 8. does the Caucasus tau_R = 32 yr depend on Hugonnet at all? -
dus = pd.read_csv(DUS, usecols=["glac_id", "rgi_id", "glacier_region", "year",
                                "smb_m_we_yr", "area_km2"],
                  dtype={"glac_id": str, "rgi_id": str}, low_memory=False)
dc = dus[dus.glacier_region == "Caucasus and Middle East"]
per_g = dc.groupby("rgi_id").agg(area_km2=("area_km2", "last"))
resp = pd.read_csv(RESP)
tau = {
    "response_time_input_file": "glacier_outputs/paper/glacier_mass_balance_dussaillant2025.csv",
    "response_time_script": "scripts/wp20_response_time_per_region.py",
    "uses_hugonnet": False,
    "caucasus_n_glaciers_in_response_table": int(
        resp.loc[resp.region == "Caucasus and Middle East", "n_glaciers"].iloc[0]),
    "caucasus_n_unique_rgi_id_in_dussaillant": int(dc.rgi_id.nunique()),
    "caucasus_n_unique_glac_id_in_dussaillant": int(dc.glac_id.nunique()),
    "caucasus_dussaillant_median_area_km2": float(per_g.area_km2.median()),
    "caucasus_dussaillant_frac_below_1km2": float((per_g.area_km2 < 1.0).mean()),
    "caucasus_dussaillant_glac_ids_in_analysis_population": int(
        dc.glac_id.drop_duplicates().isin(set(pop.glac_id)).sum()),
    "caucasus_tau_R_years": float(
        resp.loc[resp.region == "Caucasus and Middle East",
                 "tau_R_years_johannesson"].iloc[0]),
}
print(f"\n8. tau_R PROVENANCE: response_time_per_region.csv is built by "
      f"scripts/wp20_response_time_per_region.py from Dussaillant 2025, NOT Hugonnet.")
print(f"   Caucasus: n={tau['caucasus_n_glaciers_in_response_table']} glaciers, "
      f"median area {tau['caucasus_dussaillant_median_area_km2']:.3f} km^2, "
      f"{100*tau['caucasus_dussaillant_frac_below_1km2']:.0f}% below the 1 km^2 floor, "
      f"{tau['caucasus_dussaillant_glac_ids_in_analysis_population']} of them in the "
      f"48,285 population")
R["tau_R_provenance"] = tau

# --------------------------------- 9. region-set reconciliation, re-derived --
perm = json.loads(PERM.read_text())
set_pop = set(pop.glacier_region.unique())
set_perm = set(perm.get("observed_per_region_rho", {}))
set_ge30 = set(rate.loc[rate.n_finite_dmdtda >= 30, "region"])
set_resp = set(resp.region)
rm = pd.read_csv(RESIL, usecols=["glacier_region", "delta_ar1", "frac_loss"])
rc = rm.dropna(subset=["delta_ar1", "frac_loss"]).glacier_region.value_counts()
set_res30 = set(rc[rc >= 30].index)
sets = {
    "population_15": sorted(set_pop),
    "permutation_json": sorted(set_perm),
    "ge30_finite_dmdtda": sorted(set_ge30),
    "response_time_csv": sorted(set_resp),
    "ge30_resilience": sorted(set_res30),
}
diffs = {
    "population_minus_permutation": sorted(set_pop - set_perm),
    "population_minus_ge30_dmdtda": sorted(set_pop - set_ge30),
    "population_minus_response": sorted(set_pop - set_resp),
    "permutation_minus_ge30_dmdtda": sorted(set_perm - set_ge30),
}
nz = int(rc.get("New Zealand", 0))
print(f"\n9. REGION SETS: pop={len(set_pop)} perm={len(set_perm)} "
      f">=30 dmdtda={len(set_ge30)} response={len(set_resp)} >=30 resil={len(set_res30)}")
for k, v in diffs.items():
    print(f"   {k}: {v}")
print(f"   New Zealand valid (delta_ar1, frac_loss) pairs = {nz} (floor is 30)")
R["region_sets"] = {"sets": sets, "set_sizes": {k: len(v) for k, v in sets.items()},
                    "differences": diffs,
                    "new_zealand_valid_resilience_pairs": nz,
                    "permutation_n_regions_field": perm.get("n_regions"),
                    "permutation_n_glaciers_field": perm.get("n_glaciers")}

# ------------------------ 10. hostile-referee sensitivity on the denominator -
idx = pd.read_csv(INDEX, usecols=["glac_id", "glacier_region", "in_domain", "rgi_id",
                                  "n_rgi_candidates"],
                  dtype={"glac_id": str, "glacier_region": str, "rgi_id": str},
                  low_memory=False)
alt = {}
for label, den in (
        ("population_48285", pop.groupby("glacier_region").size()),
        ("canonical_index_all", idx.groupby("glacier_region").size()),
        ("canonical_index_in_domain", idx[idx.in_domain == True]  # noqa: E712
         .groupby("glacier_region").size())):
    num = pop[pop.is_matched].groupby("glacier_region").size()
    alt[label] = {r: (None if den.get(r, 0) == 0 else
                      round(100.0 * num.get(r, 0) / den.get(r), 3))
                  for r in ("Caucasus and Middle East", "Svalbard", "Scandinavia")}
    alt[label]["_denominators"] = {r: int(den.get(r, 0)) for r in
                                   ("Caucasus and Middle East", "Svalbard", "Scandinavia")}
print("\n10. DENOMINATOR SENSITIVITY (a hostile referee's alternative populations)")
for k, v in alt.items():
    print(f"   {k}: {v}")
R["denominator_sensitivity"] = alt

# Svalbard root cause, re-derived from rgi62 GLIMSId directly
rgi = pd.read_csv(RGI62, usecols=["RGIId", "GLIMSId", "O1Region"],
                  dtype={"RGIId": str, "GLIMSId": str}, low_memory=False)
glimsset = set(rgi.GLIMSId)
sval = pop[pop.glacier_region == "Svalbard"]
sv = {
    "n_population": int(len(sval)),
    "n_with_rgi_link": int(sval.rgi_id.notna().sum()),
    "n_glac_id_found_in_rgi62_GLIMSId": int(sval.glac_id.isin(glimsset).sum()),
    "n_glac_id_found_in_hugonnet_keys": int(sval.glac_id.isin(hug_keys).sum()),
    "n_hugonnet_reg07_entries": int((hug.reg == 7).sum()),
    "n_matched": int(sval.is_matched.sum()),
}
print(f"\n11. SVALBARD ROOT CAUSE: {sv}")
R["svalbard_root_cause"] = sv

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(jsonable(R), indent=2))
print(f"\nwrote {OUT.relative_to(ROOT)}")

# =========================================================================== #
# ADDENDUM - claims A2.5 made that its own caveats flag as unverified, plus
# the spatial-repair numbers, re-derived independently.
# =========================================================================== #
print("\n" + "=" * 78)
print("ADDENDUM")
print("=" * 78)

# 12. per-region rho on the PUBLISHED matched set: "positive in 12 of 13" -----
mm = mat.dropna(subset=["frac_pct_yr", "dmdtda"]).merge(
    pop[["glac_id"]], on="glac_id", how="inner")
mm = mat.dropna(subset=["frac_pct_yr", "dmdtda"])
prr = []
for reg_name, s in mm.groupby("glacier_region"):
    if len(s) < 30:
        continue
    sr = spearmanr(s.frac_pct_yr, s.dmdtda)
    prr.append({"region": reg_name, "n": int(len(s)),
                "spearman_rho": float(sr.statistic), "p": float(sr.pvalue)})
prr.sort(key=lambda d: d["spearman_rho"])
print("\n12. PER-REGION rho (published matched set, >=30 finite dmdtda):")
for d in prr:
    print(f"    {d['region']:<26s} n={d['n']:>6,d}  rho={d['spearman_rho']:+.4f}  p={d['p']:.3g}")
n_pos = sum(d["spearman_rho"] > 0 for d in prr)
print(f"    -> {n_pos} of {len(prr)} regions positive; range "
      f"{prr[0]['spearman_rho']:+.3f} to {prr[-1]['spearman_rho']:+.3f}; "
      f"most negative = {prr[0]['region']}")
R["per_region_rho_published"] = {
    "rows": prr, "n_regions": len(prr), "n_positive": n_pos,
    "min_rho_region": prr[0]["region"], "min_rho": prr[0]["spearman_rho"],
    "max_rho": prr[-1]["spearman_rho"],
}

# 13. spatial calibration on the published matches ---------------------------
def decode(ids: pd.Series) -> pd.DataFrame:
    m = ids.astype(str).str.extract(GLIMS_RE)
    lon = pd.to_numeric(m[0], errors="coerce") / 1000.0
    lat = pd.to_numeric(m[2], errors="coerce") / 1000.0
    lon = lon.where(m[1] != "W", -lon)
    lat = lat.where(m[3] != "S", -lat)
    return pd.DataFrame({"lat": lat.values, "lon": lon.values}, index=ids.index)


def hav_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    return 6371.0088 * 2 * np.arcsin(np.sqrt(
        np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))


rgi_c = pd.read_csv(RGI62, usecols=["RGIId", "GLIMSId", "CenLat", "CenLon", "Area", "O1Region"],
                    dtype={"RGIId": str, "GLIMSId": str}, low_memory=False)
rc = rgi_c.drop_duplicates("RGIId").set_index("RGIId")
ours = decode(pop.glac_id)
pop["dlat"], pop["dlon"] = ours.lat.values, ours.lon.values
val = pop.dropna(subset=["CenLat", "CenLon", "dlat", "dlon"])
dec_val = {
    "n": int(len(val)),
    "median_abs_dlat_deg": float((val.dlat - val.CenLat).abs().median()),
    "p99_abs_dlat_deg": float((val.dlat - val.CenLat).abs().quantile(0.99)),
    "n_pop_without_decodable_glims_centroid": int(pop.dlat.isna().sum()),
}
pub = pop[pop.is_matched & pop.rgi_id.notna()].copy()
pub["hlat"] = pub.rgi_id.map(rc.CenLat)
pub["hlon"] = pub.rgi_id.map(rc.CenLon)
pub = pub.dropna(subset=["hlat", "hlon", "dlat", "dlon"])
dpub = hav_km(pub.dlat.values, pub.dlon.values, pub.hlat.values, pub.hlon.values)
cal = {
    "n": int(len(dpub)),
    "median_km": float(np.median(dpub)),
    "p95_km": float(np.percentile(dpub, 95)),
    "p99_km": float(np.percentile(dpub, 99)),
    "max_km": float(dpub.max()),
    "n_gt_0p5km": int((dpub > 0.5).sum()),
    "n_gt_1km": int((dpub > 1.0).sum()),
    "n_gt_2km": int((dpub > 2.0).sum()),
    "worst": {
        "glac_id": str(pub.glac_id.iloc[int(np.argmax(dpub))]),
        "region": str(pub.glacier_region.iloc[int(np.argmax(dpub))]),
        "rgi_id": str(pub.rgi_id.iloc[int(np.argmax(dpub))]),
        "sep_km": float(dpub.max()),
    },
}
print(f"\n13. CALIBRATION on published matches: n={cal['n']:,} median {cal['median_km']:.4f} km, "
      f"p95 {cal['p95_km']:.4f} km, max {cal['max_km']:.1f} km; "
      f">0.5 km: {cal['n_gt_0p5km']}, >1 km: {cal['n_gt_1km']}, >2 km: {cal['n_gt_2km']}")
print(f"    worst: {cal['worst']}")
R["centroid_decode_validation"] = dec_val
R["spatial_calibration_published"] = cal

# 14. spatial NN repair, independently implemented ---------------------------
from sklearn.neighbors import BallTree  # noqa: E402

hug_sp = hug.copy()
hug_sp["lat"] = np.where(hug_sp.rgiid.str.startswith("RGI"),
                         hug_sp.rgiid.map(rc.CenLat), decode(hug_sp.rgiid).lat)
hug_sp["lon"] = np.where(hug_sp.rgiid.str.startswith("RGI"),
                         hug_sp.rgiid.map(rc.CenLon), decode(hug_sp.rgiid).lon)
n_nocen = int(hug_sp.lat.isna().sum())
hug_sp = hug_sp.dropna(subset=["lat", "lon"])
used = set(mat.rgiid)
unm = pop[~pop.is_matched].dropna(subset=["dlat", "dlon"]).copy()
parts = []
for rid, s in unm.groupby("region_id"):
    cand = hug_sp[hug_sp.reg == rid]
    if len(cand) == 0:
        continue
    t = BallTree(np.radians(cand[["lat", "lon"]].values), metric="haversine")
    d, i = t.query(np.radians(s[["dlat", "dlon"]].values), k=1)
    o = s[["glac_id", "glacier_region", "db_area_km2", "retreat_rate_km2_per_year"]].copy()
    o["nn_km"] = d[:, 0] * 6371.0088
    o["nn_key"] = cand.rgiid.values[i[:, 0]]
    o["nn_dmdtda"] = cand.dmdtda.values[i[:, 0]]
    o["nn_area_km2"] = cand["area"].values[i[:, 0]] / 1e6
    parts.append(o)
nn = pd.concat(parts, ignore_index=True)
nn["already_used"] = nn.nn_key.isin(used)
nn["ar"] = nn.nn_area_km2 / nn.db_area_km2
fresh = nn[~nn.already_used]
c2 = fresh[fresh.nn_km <= 2.0]
strict = c2[c2.ar.between(0.5, 2.0) & c2.nn_dmdtda.notna()].drop_duplicates("nn_key", keep=False)
sp = {
    "n_unmatched_with_centroid": int(len(nn)),
    "n_hugonnet_entries_without_centroid": n_nocen,
    "n_within_2km_unused": int(len(c2)),
    "n_duplicate_targets_at_2km": int(c2.nn_key.duplicated().sum()),
    "n_strict_gate": int(len(strict)),
    "median_area_ratio_at_2km": float(c2.ar.median()),
    "per_region_strict": {k: int(v) for k, v in strict.glacier_region.value_counts().items()},
    "per_region_median_ar_at_2km": {k: float(v) for k, v in
                                    c2.groupby("glacier_region").ar.median().items()},
}
print(f"\n14. SPATIAL NN REPAIR: {sp['n_within_2km_unused']:,} unmatched glaciers acquire an "
      f"unused Hugonnet entry within 2 km; {sp['n_duplicate_targets_at_2km']:,} are duplicate "
      f"targets; strict gate keeps {sp['n_strict_gate']:,}")
print(f"    median area ratio at 2 km = {sp['median_area_ratio_at_2km']:.3f}")
sv2 = nn[(nn.glacier_region == "Svalbard") & (~nn.already_used)]
sv_strict = strict[strict.glacier_region == "Svalbard"].copy()
sv_strict["frac_pct_yr"] = sv_strict.retreat_rate_km2_per_year / sv_strict.db_area_km2 * 100.0
sr = spearmanr(sv_strict.frac_pct_yr, sv_strict.nn_dmdtda)
sp["svalbard"] = {
    "n_unmatched": int(len(sv2)),
    "n_within_2km": int((sv2.nn_km <= 2.0).sum()),
    "median_nn_km": float(sv2.nn_km.median()),
    "frac_ar_in_0p5_2_within_2km": float(sv2.loc[sv2.nn_km <= 2.0, "ar"].between(0.5, 2.0).mean()),
    "n_strict": int(len(sv_strict)),
    "spearman_rho": float(sr.statistic), "p": float(sr.pvalue),
    "median_dmdtda": float(sv_strict.nn_dmdtda.median()),
}
print(f"    Svalbard: {sp['svalbard']}")
R["spatial_repair"] = sp

OUT.write_text(json.dumps(jsonable(R), indent=2))
print(f"\nrewrote {OUT.relative_to(ROOT)}")

# 15. is the recovered Caucasus pairing the SAME physical ice body? ----------
# A2.5 listed this as an unresolved caveat. Non-circular test: compare OUR
# GLIMS polygon centroid (the lat/lon columns, derived from geometry, not
# decoded from the id string) against rgi62_stats CenLat/CenLon for the RGI id
# that the SHIPPED region-12 dictionary assigns to our glac_id.
h12 = hug[hug.reg == 12].drop_duplicates("rgiid").set_index("rgiid")
cpop = pop[pop.glacier_region == "Caucasus and Middle East"].copy()
cpop["in_hug"] = cpop.glac_id.isin(set(h12.index))
cpop["dictR"] = cpop.glac_id.map(G2R)
cpop["rlat"] = cpop.dictR.map(rc.CenLat)
cpop["rlon"] = cpop.dictR.map(rc.CenLon)
cpop["rarea"] = cpop.dictR.map(rc.Area)
sub = cpop.dropna(subset=["rlat", "rlon"])
dd = hav_km(sub.lat.values, sub.lon.values, sub.rlat.values, sub.rlon.values)
both = cpop[cpop.dictR.notna() & cpop.rgi_id.notna()]
ident = {
    "n_caucasus_pop": int(len(cpop)),
    "n_glac_id_in_hugonnet_reg12": int(cpop.in_hug.sum()),
    "n_hugonnet_reg12_keys": int(len(h12)),
    "n_dict12_pairs": int(len(G2R)),
    "n_hugonnet_reg12_keys_covered_by_dict": int(pd.Series(list(h12.index)).isin(set(G2R)).sum()),
    "n_rgi62_polygons_in_O1_region_12": int((rgi_c.O1Region == 12).sum()),
    "n_our_caucasus_glac_ids_in_rgi62_GLIMSId": int(
        cpop.glac_id.isin(set(rgi_c.loc[rgi_c.O1Region == 12, "GLIMSId"])).sum()),
    "noncircular_centroid_check": {
        "n": int(len(sub)), "median_km": float(np.median(dd)),
        "p95_km": float(np.percentile(dd, 95)), "max_km": float(dd.max()),
        "definition": "our lat/lon (GLIMS geometry) vs rgi62 CenLat/CenLon of dict-mapped RGIId",
    },
    "n_with_both_dict_and_own_rgi_id": int(len(both)),
    "n_where_dict_and_own_rgi_id_agree": int((both.dictR == both.rgi_id).sum()),
    "hug_over_db_area_ratio_q25_med_q75": [
        float((cpop.loc[cpop.in_hug, "glac_id"].map(h12["area"]) / 1e6
               / cpop.loc[cpop.in_hug, "db_area_km2"]).quantile(qq)) for qq in (0.25, 0.5, 0.75)],
}
print(f"\n15. CAUCASUS IDENTITY CHECK: {ident['n_glac_id_in_hugonnet_reg12']}/"
      f"{ident['n_caucasus_pop']} glac_ids in Hugonnet reg 12 "
      f"({ident['n_hugonnet_reg12_keys']:,} keys, {ident['n_dict12_pairs']:,} in the shipped dict; "
      f"RGI 6.0 region 12 has only {ident['n_rgi62_polygons_in_O1_region_12']:,} polygons)")
print(f"    non-circular centroid check: n={ident['noncircular_centroid_check']['n']} "
      f"median {ident['noncircular_centroid_check']['median_km']:.3f} km, "
      f"p95 {ident['noncircular_centroid_check']['p95_km']:.2f} km, "
      f"max {ident['noncircular_centroid_check']['max_km']:.1f} km")
print(f"    of {ident['n_with_both_dict_and_own_rgi_id']} glaciers with BOTH a dict entry and "
      f"our own rgi_id, {ident['n_where_dict_and_own_rgi_id_agree']} agree")
R["caucasus_identity_check"] = ident

OUT.write_text(json.dumps(jsonable(R), indent=2))
print(f"\nrewrote {OUT.relative_to(ROOT)}")
