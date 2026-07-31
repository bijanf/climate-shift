#!/usr/bin/env python3
"""SI Sect. S6 — stratified re-analysis.

glacier_outputs/stage_a/t6_stratification.json already carries the terminus
recoding audit, the marine interaction, the surge stratum and the debris-proxy
check.  This script computes only what S6 needs and T6 does not archive:

  1. The SIZE strata of the old Supplementary Table S6 (1-2, 2-5, 5-20,
     >20 km^2), so the rebuilt table has a traceable source for every row.

  2. The terminus strata rebuilt on the GLIMS ``term_type`` field rather than
     on the RGI-derived ``terminus_type`` column, together with a census of how
     informative GLIMS ``term_type`` actually is.  The main text calls GLIMS
     "the obvious repair"; this quantifies what the repair would and would not
     deliver.

  3. The between-region property regression of the old S6 (per-region rho
     against regional tidewater fraction, median size, median elevation and
     elevation range), recomputed with the tidewater covariate built from GLIMS
     rather than from the placeholder-contaminated RGI column.

  4. Independent reproduction of the debris-proxy counts and of the surge
     stratum, as a cross-check on T6.

Definitions:
  fractional rate (%/yr)  retreat_rate_km2_per_year / db_area_km2 * 100
  GLIMS term_type codes   0 land, 1 marine, 2 lake, 9 unknown
  surge flag              GLIMS surge_type in (1 possible, 2 probable, 3 observed)

Read-only.  Writes glacier_outputs/stage_a/si_S06_strata.json.
"""

from __future__ import annotations

import glob
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "si_S06_strata.json"

COMBINED = PAPER / "global_results_combined.csv"
MATCHED = PAPER / "validation" / "hugonnet_matched.csv"

TERM_MAP = {0: "land", 1: "marine", 2: "lake", 9: "unknown"}
SURGE_CODES = (1, 2, 3)
HMA = ["Central Asia", "South Asia West", "South Asia East"]
SIZE_BINS = [(1.0, 2.0), (2.0, 5.0), (5.0, 20.0), (20.0, np.inf)]
N_BOOT = 2000
SEED = 20260731


def stratum(rate, mass, boot: bool = True) -> dict:
    a = np.asarray(rate, float)
    b = np.asarray(mass, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = int(a.size)
    if n < 30:
        return {"n": n, "pearson_r": None, "spearman_rho": None,
                "rho_ci95": None, "r_squared": None}
    rho = float(stats.spearmanr(a, b).statistic)
    r = float(np.corrcoef(a, b)[0, 1])
    ci = None
    if boot:
        rng = np.random.default_rng(SEED)
        bs = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = rng.integers(0, n, n)
            bs[i] = stats.spearmanr(a[idx], b[idx]).statistic
        ci = [round(float(np.percentile(bs, 2.5)), 4),
              round(float(np.percentile(bs, 97.5)), 4)]
    return {"n": n, "pearson_r": round(r, 4), "spearman_rho": round(rho, 4),
            "rho_ci95": ci, "r_squared": round(r * r, 4)}


def load_glims_meta() -> pd.DataFrame:
    """One row per glac_id: GLIMS surge_type (max code) and term_type (first
    non-9 value), exactly the resolution rule used by t6_stratification.py."""
    frames = []
    for path in sorted(glob.glob(str(PAPER / "global_areas_region_*.csv"))):
        parts = []
        for chunk in pd.read_csv(path, usecols=["glac_id", "surge_type", "term_type"],
                                 chunksize=2_000_000, low_memory=False):
            parts.append(chunk.drop_duplicates("glac_id"))
        frames.append(pd.concat(parts).drop_duplicates("glac_id"))
    raw = pd.concat(frames, ignore_index=True)
    surge = raw.groupby("glac_id")["surge_type"].max()

    def first_known(s: pd.Series):
        known = s[s != 9]
        return known.iloc[0] if len(known) else 9

    term = raw.groupby("glac_id")["term_type"].apply(first_known)
    return pd.concat([surge, term], axis=1).reset_index()


def main() -> None:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()

    pop = pd.read_csv(COMBINED, low_memory=False)
    mm = pd.read_csv(MATCHED, low_memory=False)
    mm = mm[np.isfinite(mm["dmdtda"])].copy()
    mm["frac_rate"] = mm["retreat_rate_km2_per_year"] / mm["db_area_km2"] * 100.0

    meta = load_glims_meta()
    pop = pop.merge(meta, on="glac_id", how="left")
    mm = mm.merge(meta, on="glac_id", how="left")
    pop["glims_term"] = pop["term_type"].map(TERM_MAP).fillna("absent")
    mm["glims_term"] = mm["term_type"].map(TERM_MAP).fillna("absent")

    out = {
        "task": "SI S6 — stratified re-analysis",
        "generated_by": "scripts/stage_a/si_S06_strata.py",
        "git_sha": sha,
        "inputs": [str(COMBINED.relative_to(ROOT)), str(MATCHED.relative_to(ROOT)),
                   "glacier_outputs/paper/global_areas_region_*.csv (GLIMS term_type, surge_type)"],
        "definitions": {
            "fractional_rate_pct_yr": "retreat_rate_km2_per_year / db_area_km2 * 100",
            "glims_term_type_codes": TERM_MAP,
            "surge_flag": "GLIMS surge_type in (1, 2, 3)",
            "size_bins_km2": [[lo, None if not np.isfinite(hi) else hi]
                              for lo, hi in SIZE_BINS],
            "size_bin_variable": "db_area_km2 (GLIMS reference area)",
            "n_boot": N_BOOT,
        },
        "population_n": int(pop.shape[0]),
        "matched_n": int(mm.shape[0]),
    }

    # ---- 1. size strata --------------------------------------------------
    out["all_matched"] = stratum(mm["frac_rate"], mm["dmdtda"])
    size_rows = []
    for lo, hi in SIZE_BINS:
        sub = mm[(mm["db_area_km2"] >= lo) & (mm["db_area_km2"] < hi)]
        row = {"bin_km2": f"{lo:g}-{'inf' if not np.isfinite(hi) else f'{hi:g}'}"}
        row.update(stratum(sub["frac_rate"], sub["dmdtda"]))
        size_rows.append(row)
    out["size_strata"] = size_rows
    out["size_strata_n_total"] = int(sum(r["n"] for r in size_rows))

    # ---- 2. terminus strata, RGI-derived vs GLIMS -------------------------
    rgi_rows = {}
    for cls in ["land", "marine", "lake"]:
        sub = mm[mm["terminus_type"] == cls]
        rgi_rows[cls] = stratum(sub["frac_rate"], sub["dmdtda"])
        rgi_rows[cls]["median_frac_rate_pct_yr"] = round(
            float(np.nanmedian(sub["frac_rate"])), 4) if len(sub) else None
        rgi_rows[cls]["median_dmdtda"] = round(
            float(np.nanmedian(sub["dmdtda"])), 4) if len(sub) else None
    out["terminus_strata_rgi_derived_column"] = rgi_rows

    glims_rows = {}
    for cls in ["land", "marine", "lake", "unknown"]:
        sub = mm[mm["glims_term"] == cls]
        glims_rows[cls] = stratum(sub["frac_rate"], sub["dmdtda"])
        glims_rows[cls]["median_frac_rate_pct_yr"] = round(
            float(np.nanmedian(sub["frac_rate"])), 4) if len(sub) else None
        glims_rows[cls]["median_dmdtda"] = round(
            float(np.nanmedian(sub["dmdtda"])), 4) if len(sub) else None
    out["terminus_strata_glims_term_type"] = glims_rows

    out["glims_term_type_census"] = {
        "population_value_counts": {k: int(v) for k, v in
                                    pop["glims_term"].value_counts().items()},
        "matched_value_counts": {k: int(v) for k, v in
                                 mm["glims_term"].value_counts().items()},
        "population_pct_unknown": round(
            100.0 * float((pop["glims_term"] == "unknown").mean()), 3),
        "n_glims_marine_population": int((pop["glims_term"] == "marine").sum()),
        "n_rgi_marine_population": int((pop["terminus_type"] == "marine").sum()),
        "crosstab_rgi_rows_vs_glims_cols": {
            str(k): {str(kk): int(vv) for kk, vv in v.items()}
            for k, v in pd.crosstab(pop["terminus_type"].fillna("nan"),
                                    pop["glims_term"]).to_dict("index").items()},
        "n_rgi_land_confirmed_but_glims_marine": int(
            ((pop["terminus_type_rgi"] == "land") & (pop["glims_term"] == "marine")).sum()),
        "n_rgi_marine_but_glims_land": int(
            ((pop["terminus_type_rgi"] == "marine") & (pop["glims_term"] == "land")).sum()),
        "svalbard_rgi_marine": int(((pop["glacier_region"] == "Svalbard")
                                    & (pop["terminus_type"] == "marine")).sum()),
        "svalbard_glims_marine": int(((pop["glacier_region"] == "Svalbard")
                                      & (pop["glims_term"] == "marine")).sum()),
        "svalbard_glims_unknown": int(((pop["glacier_region"] == "Svalbard")
                                       & (pop["glims_term"] == "unknown")).sum()),
        "svalbard_n": int((pop["glacier_region"] == "Svalbard").sum()),
    }

    # ---- 3. debris proxy, reproduced -------------------------------------
    excl = mm[(mm["slope_deg"] < 10) & (mm["elevation_median_m"] < 3000)]
    kept = mm.drop(excl.index)
    hma = mm[mm["glacier_region"].isin(HMA)]
    out["debris_proxy"] = {
        "rule_as_coded": "scripts/si_supporting_analyses.py:138-148 keeps a glacier "
                         "if slope_deg >= 10 OR elevation_median_m >= 3000; a glacier "
                         "is dropped only if BOTH are below threshold",
        "n_kept": int(kept.shape[0]),
        "n_excluded": int(excl.shape[0]),
        "kept": stratum(kept["frac_rate"], kept["dmdtda"]),
        "excluded_corner": stratum(excl["frac_rate"], excl["dmdtda"]),
        "excluded_by_region": {k: int(v) for k, v in
                               excl["glacier_region"].value_counts().items()},
        "n_hma_matched": int(hma.shape[0]),
        "n_hma_excluded": int(excl["glacier_region"].isin(HMA).sum()),
        "hma_min_elevation_median_m": float(np.nanmin(hma["elevation_median_m"])),
        "hma_median_elevation_median_m": float(np.nanmedian(hma["elevation_median_m"])),
        "n_hma_below_3000m": int((hma["elevation_median_m"] < 3000).sum()),
        "n_hma_slope_below_10deg": int((hma["slope_deg"] < 10).sum()),
        "drop_hma_entirely": stratum(mm.loc[~mm["glacier_region"].isin(HMA), "frac_rate"],
                                     mm.loc[~mm["glacier_region"].isin(HMA), "dmdtda"]),
        "hma_only": stratum(hma["frac_rate"], hma["dmdtda"]),
    }

    # ---- 4. surge stratum, reproduced ------------------------------------
    mm["is_surge"] = mm["surge_type"].isin(SURGE_CODES)
    pop["is_surge"] = pop["surge_type"].isin(SURGE_CODES)
    out["surge_stratum"] = {
        "n_flagged_population": int(pop["is_surge"].sum()),
        "pct_flagged_population": round(100.0 * float(pop["is_surge"].mean()), 4),
        "n_flagged_matched": int(mm["is_surge"].sum()),
        "pct_flagged_matched": round(100.0 * float(mm["is_surge"].mean()), 4),
        "by_region_population": {k: int(v) for k, v in
                                 pop.loc[pop["is_surge"], "glacier_region"]
                                 .value_counts().items()},
        "surge_only": stratum(mm.loc[mm["is_surge"], "frac_rate"],
                              mm.loc[mm["is_surge"], "dmdtda"]),
        "surge_excluded": stratum(mm.loc[~mm["is_surge"], "frac_rate"],
                                  mm.loc[~mm["is_surge"], "dmdtda"]),
        "median_frac_rate_surge": round(
            float(np.nanmedian(mm.loc[mm["is_surge"], "frac_rate"])), 4),
        "median_frac_rate_nonsurge": round(
            float(np.nanmedian(mm.loc[~mm["is_surge"], "frac_rate"])), 4),
        "median_dmdtda_surge": round(
            float(np.nanmedian(mm.loc[mm["is_surge"], "dmdtda"])), 4),
        "median_dmdtda_nonsurge": round(
            float(np.nanmedian(mm.loc[~mm["is_surge"], "dmdtda"])), 4),
    }

    # ---- 5. between-region property regression ---------------------------
    reg_rows = []
    for name, sub in mm.groupby("glacier_region"):
        if sub.shape[0] < 50:
            continue
        popsub = pop[pop["glacier_region"] == name]
        st = stratum(sub["frac_rate"], sub["dmdtda"], boot=False)
        reg_rows.append({
            "region": name,
            "n_matched": int(sub.shape[0]),
            "rho": st["spearman_rho"],
            "tidewater_frac_rgi_column": round(float(
                (popsub["terminus_type"].isin(["marine", "lake"])).mean()), 5),
            "tidewater_frac_glims": round(float(
                (popsub["glims_term"].isin(["marine", "lake"])).mean()), 5),
            "glims_unknown_frac": round(float(
                (popsub["glims_term"] == "unknown").mean()), 5),
            "median_db_area_km2": round(float(np.nanmedian(popsub["db_area_km2"])), 4),
            "median_elevation_m": round(float(np.nanmedian(popsub["elevation_median_m"])), 1),
            "median_elevation_range_m": round(float(np.nanmedian(
                popsub["elevation_max_m"] - popsub["elevation_min_m"])), 1),
        })
    props = pd.DataFrame(reg_rows)
    tests = {}
    for col in ["tidewater_frac_rgi_column", "tidewater_frac_glims",
                "glims_unknown_frac", "median_db_area_km2", "median_elevation_m",
                "median_elevation_range_m"]:
        v = props[col].to_numpy(float)
        r = props["rho"].to_numpy(float)
        m = np.isfinite(v) & np.isfinite(r)
        res = stats.spearmanr(v[m], r[m])
        tests[col] = {"n_regions": int(m.sum()),
                      "spearman_rho": round(float(res.statistic), 4),
                      "p": round(float(res.pvalue), 4)}
    out["between_region_properties"] = {
        "n_regions_ge50_matched": int(props.shape[0]),
        "per_region": reg_rows,
        "tests_vs_per_region_rho": tests,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
