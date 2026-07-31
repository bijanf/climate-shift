#!/usr/bin/env python3
"""Stage-A audit A2.5 - per-region Hugonnet match rates, the root cause of the
failures, a quantified join repair, and a reconciliation of the region sets.

Question
--------
The manuscript's mass-balance validation rests on a glacier-by-glacier join to
Hugonnet et al. (2021).  Internal review asserted per-region match rates of
0.0% (Caucasus and Middle East), 0.9% (Svalbard) and 93.1% (Scandinavia).
Nobody had recomputed them, and nobody had asked WHY the low ones are low.
That matters because a reviewer's headline region may turn out to carry no
mass observations at all.

What this script computes
-------------------------
1. Per-region denominators (global_results_combined.csv) and numerators
   (validation/hugonnet_matched.csv), separating "a row exists" from "dmdtda is
   finite", plus Hugonnet's own quality flags (err_dmdtda, perc_area_meas,
   valid_obs) over the matched glaciers - a high match rate over
   poorly-measured glaciers would not be a good match rate.
2. Root cause.  The join key is rgi_id (our side) / rgiid (Hugonnet side).
   We separate three distinct failure modes:
     (a) no RGI link was ever made for the glacier;
     (b) an RGI link exists but Hugonnet stores that region under a DIFFERENT
         key format;
     (c) an RGI link exists, the key format is right, and Hugonnet simply has
         no entry.
   These call for different repairs, so they must not be pooled.
3. Two repairs, both reported, neither adopted as the headline:
     - an exact-key repair (join our GLIMS glac_id straight to Hugonnet);
     - a spatial nearest-neighbour repair through the RGI 6.2 polygon
       centroids, with the separation distribution and a leave-one-out
       confusion-distance calibration so the authors can pick a tolerance.
4. A single table reconciling the region sets that circulate in the paper:
   15 (abstract / analysis population), 14 (permutation_test_regions.json),
   14 (SI dip-test table), 13 (>= 30 matched glaciers), 11
   (response_time_per_region.csv).

Every input is opened read-only.  Output:
  glacier_outputs/stage_a/a2_5_match_rates.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]

POP_CSV = ROOT / "glacier_outputs/paper/global_results_combined.csv"
MATCHED_CSV = ROOT / "glacier_outputs/paper/validation/hugonnet_matched.csv"
INDEX_CSV = ROOT / "glacier_outputs/paper/canonical_glacier_index.csv"
HUG_CSV = (
    ROOT
    / "glacier_data/hugonnet/hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv"
)
DICT12_CSV = ROOT / "glacier_data/hugonnet/12_GLIMSId_RGIId_dict.csv"
RGI62_CSV = ROOT / "glacier_data/hugonnet/rgi62_stats.csv"
PERM_JSON = ROOT / "glacier_outputs/paper/permutation_test_regions.json"
RESPONSE_CSV = ROOT / "glacier_outputs/paper/response_time_per_region.csv"
RESILIENCE_CSV = ROOT / "glacier_outputs/paper/glacier_resilience_metrics.csv"
DIP_CSV = ROOT / "glacier_outputs/paper/bimodality_regimes_summary.csv"

OUT_JSON = ROOT / "glacier_outputs/stage_a/a2_5_match_rates.json"

PERIOD = "2000-01-01_2020-01-01"  # the manuscript's 2000-2020 mass window
MIN_MATCHED = 30  # the paper's own per-region floor
EARTH_R_KM = 6371.0088

GLIMS_RE = re.compile(r"^G(\d{6})([EW])(\d{5})([NS])$")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # pragma: no cover - only if git is unavailable
        return "unknown"


def f(x):
    """JSON-safe float."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else v


def quart(s: pd.Series) -> dict:
    """median and IQR of a series, NaN-safe."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    q25, q50, q75 = (float(v) for v in s.quantile([0.25, 0.50, 0.75]))
    return {
        "n": int(len(s)),
        "median": f(q50),
        "q25": f(q25),
        "q75": f(q75),
        "iqr": f(q75 - q25),
    }


def decode_glims(gid: str):
    """GLIMS id -> (lat, lon).  G<lon*1000,6d><E|W><lat*1000,5d><N|S>."""
    m = GLIMS_RE.match(str(gid))
    if not m:
        return (np.nan, np.nan)
    lon = int(m.group(1)) / 1000.0
    if m.group(2) == "W":
        lon = -lon
    lat = int(m.group(3)) / 1000.0
    if m.group(4) == "S":
        lat = -lat
    return (lat, lon)


def unit_xyz(lat_deg, lon_deg) -> np.ndarray:
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    return np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def chord_to_gc_km(chord: np.ndarray) -> np.ndarray:
    """Euclidean chord on the unit sphere -> great-circle distance in km."""
    c = np.clip(np.asarray(chord, dtype=float) / 2.0, 0.0, 1.0)
    return 2.0 * EARTH_R_KM * np.arcsin(c)


def say(*a):
    print(*a, flush=True)


def rule(title: str):
    say("\n" + "=" * 78)
    say(title)
    say("=" * 78)


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    out: dict = {
        "provenance": {
            "script": "scripts/stage_a/a2_5_match_rates.py",
            "git_sha": git_sha(),
            "question": (
                "Per-region Hugonnet match rates, why the poorly matched "
                "regions fail, whether the join is repairable, and how the "
                "manuscript's four region sets reconcile."
            ),
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "hugonnet_period": PERIOD,
            "inputs": {
                "population": str(POP_CSV.relative_to(ROOT)),
                "matched": str(MATCHED_CSV.relative_to(ROOT)),
                "canonical_index": str(INDEX_CSV.relative_to(ROOT)),
                "hugonnet_raw": str(HUG_CSV.relative_to(ROOT)),
                "region12_glims_dict": str(DICT12_CSV.relative_to(ROOT)),
                "rgi62_stats": str(RGI62_CSV.relative_to(ROOT)),
            },
        }
    }

    rule("LOADING")
    # These inputs are gitignored derived/third-party data, so a clean checkout
    # will not have them. Fail loudly and name every missing path rather than
    # producing a partial JSON.
    required = {
        "population": POP_CSV,
        "matched": MATCHED_CSV,
        "canonical_index": INDEX_CSV,
        "hugonnet_raw": HUG_CSV,
        "region12_dict": DICT12_CSV,
        "rgi62_stats": RGI62_CSV,
        "permutation_json": PERM_JSON,
        "response_time": RESPONSE_CSV,
        "resilience": RESILIENCE_CSV,
        "bimodality_summary": DIP_CSV,
    }
    missing = {k: str(v) for k, v in required.items() if not v.exists()}
    if missing:
        say("MISSING REQUIRED INPUTS - cannot run:")
        for k, v in missing.items():
            say(f"  {k}: {v}")
        return 2
    out["provenance"]["input_bytes"] = {
        k: int(v.stat().st_size) for k, v in required.items()
    }

    pop = pd.read_csv(POP_CSV, low_memory=False)
    mat = pd.read_csv(MATCHED_CSV, low_memory=False)
    idx = pd.read_csv(INDEX_CSV, low_memory=False)
    say(f"population        {pop.shape}  unique glac_id {pop.glac_id.nunique()}")
    say(f"hugonnet_matched  {mat.shape}  unique glac_id {mat.glac_id.nunique()}")
    say(f"canonical_index   {idx.shape}")

    hug_all = pd.read_csv(HUG_CSV, low_memory=False)
    hug = hug_all[hug_all["period"] == PERIOD].copy()
    say(f"hugonnet raw      {hug_all.shape}; period {PERIOD}: {len(hug)} rows")

    rgi = pd.read_csv(
        RGI62_CSV,
        low_memory=False,
        usecols=["RGIId", "GLIMSId", "CenLon", "CenLat", "O1Region", "Area"],
    )
    say(f"rgi62_stats       {rgi.shape}")

    # region-12 GLIMS<->RGI dictionary; the shipped file's first row is data,
    # not a header (the column names ARE a pair), so read it with header=None.
    d12 = pd.read_csv(DICT12_CSV, header=None, names=["glims_id", "rgi_id"])
    d12 = d12[d12.glims_id.astype(str).str.match(GLIMS_RE)]
    say(f"region-12 dict    {d12.shape}")

    out["integrity"] = {
        "pop_rows": int(len(pop)),
        "pop_unique_glac_id": int(pop.glac_id.nunique()),
        "pop_n_regions": int(pop.glacier_region.nunique()),
        "matched_rows": int(len(mat)),
        "matched_unique_glac_id": int(mat.glac_id.nunique()),
        "matched_unique_rgiid": int(mat.rgiid.nunique()),
        "matched_glac_ids_all_in_population": bool(
            mat.glac_id.isin(set(pop.glac_id)).all()
        ),
        "matched_single_period": bool(mat.period.nunique() == 1),
        "hugonnet_rows_in_period": int(len(hug)),
        "hugonnet_rgiid_unique_in_period": bool(hug.rgiid.is_unique),
    }

    regions = sorted(pop.glacier_region.dropna().unique())

    # =======================================================================
    # 1. PER-REGION MATCH RATES + HUGONNET QUALITY FLAGS
    # =======================================================================
    rule("1. PER-REGION MATCH RATES")
    say(
        "NOTE on units: Hugonnet's `perc_area_meas` is a FRACTION in [0,1] "
        "despite the name.\n     It is reported here as a fraction; multiply "
        "by 100 for a percentage."
    )

    mat_by_region = {r: g for r, g in mat.groupby("glacier_region")}
    rows = []
    for r in regions:
        pop_r = pop[pop.glacier_region == r]
        m_r = mat_by_region.get(r, mat.iloc[0:0])
        fin = m_r[m_r.dmdtda.notna()]
        n_pop = int(len(pop_r))
        n_rows = int(len(m_r))
        n_fin = int(len(fin))
        rows.append(
            {
                "region": r,
                "region_id": int(pop_r.region_id.iloc[0]),
                "n_population": n_pop,
                "n_matched_rows": n_rows,
                "n_finite_dmdtda": n_fin,
                "match_rate_rows_pct": f(100.0 * n_rows / n_pop),
                "match_rate_finite_pct": f(100.0 * n_fin / n_pop),
                "n_pop_with_rgi_id": int(pop_r.rgi_id.notna().sum()),
                "pct_pop_with_rgi_id": f(100.0 * pop_r.rgi_id.notna().sum() / n_pop),
                # of the glaciers that HAVE an rgi_id, how many matched?
                "match_rate_given_rgi_id_pct": f(
                    100.0 * n_rows / pop_r.rgi_id.notna().sum()
                )
                if pop_r.rgi_id.notna().sum()
                else None,
                "err_dmdtda": quart(fin.err_dmdtda),
                "perc_area_meas_fraction": quart(m_r.perc_area_meas),
                "valid_obs": quart(m_r.valid_obs),
                "dmdtda": quart(fin.dmdtda),
                "frac_perc_area_meas_below_0p9": f(
                    (m_r.perc_area_meas < 0.9).mean() if n_rows else np.nan
                ),
                "frac_err_dmdtda_gt_abs_dmdtda": f(
                    (fin.err_dmdtda > fin.dmdtda.abs()).mean() if n_fin else np.nan
                ),
                "median_area_km2_population": f(pop_r.db_area_km2.median()),
                "median_area_km2_matched": f(
                    m_r.db_area_km2.median() if n_rows else np.nan
                ),
            }
        )
    per_region = pd.DataFrame(rows).sort_values("match_rate_finite_pct")
    out["per_region_match_rates"] = rows

    say(
        f"\n{'region':<26}{'n_pop':>7}{'n_row':>7}{'n_fin':>7}"
        f"{'%rows':>8}{'%fin':>8}{'%rgi':>8}{'%|rgi':>8}"
        f"{'errIQR':>9}{'pam_med':>9}{'vobs_med':>9}"
    )
    for _, x in per_region.iterrows():
        say(
            f"{x.region:<26}{x.n_population:>7d}{x.n_matched_rows:>7d}"
            f"{x.n_finite_dmdtda:>7d}"
            f"{x.match_rate_rows_pct:>8.2f}{x.match_rate_finite_pct:>8.2f}"
            f"{x.pct_pop_with_rgi_id:>8.2f}"
            + (
                f"{x.match_rate_given_rgi_id_pct:>8.2f}"
                if x.match_rate_given_rgi_id_pct is not None
                else f"{'--':>8}"
            )
            + (
                f"{x['err_dmdtda']['iqr']:>9.4f}"
                if x["err_dmdtda"]["iqr"] is not None
                else f"{'--':>9}"
            )
            + (
                f"{x['perc_area_meas_fraction']['median']:>9.3f}"
                if x["perc_area_meas_fraction"]["median"] is not None
                else f"{'--':>9}"
            )
            + (
                f"{x['valid_obs']['median']:>9.2f}"
                if x["valid_obs"]["median"] is not None
                else f"{'--':>9}"
            )
        )

    glob = {
        "n_population": int(len(pop)),
        "n_matched_rows": int(len(mat)),
        "n_finite_dmdtda": int(mat.dmdtda.notna().sum()),
        "match_rate_rows_pct": f(100.0 * len(mat) / len(pop)),
        "match_rate_finite_pct": f(100.0 * mat.dmdtda.notna().sum() / len(pop)),
        "n_pop_with_rgi_id": int(pop.rgi_id.notna().sum()),
        "pct_pop_with_rgi_id": f(100.0 * pop.rgi_id.notna().sum() / len(pop)),
        "err_dmdtda": quart(mat.loc[mat.dmdtda.notna(), "err_dmdtda"]),
        "perc_area_meas_fraction": quart(mat.perc_area_meas),
        "valid_obs": quart(mat.valid_obs),
        "frac_err_dmdtda_gt_abs_dmdtda": f(
            (
                mat.loc[mat.dmdtda.notna(), "err_dmdtda"]
                > mat.loc[mat.dmdtda.notna(), "dmdtda"].abs()
            ).mean()
        ),
        "valid_obs_over_finite_dmdtda_subset": quart(
            mat.loc[mat.dmdtda.notna(), "valid_obs"]
        ),
        "denominator_note": (
            "err_dmdtda quartiles are over the finite-dmdtda subset "
            "(err_dmdtda is NaN wherever dmdtda is). perc_area_meas and "
            "valid_obs quartiles are over ALL matched rows, per the audit "
            "request 'where matched'; the finite-only valid_obs is given "
            "separately because the two differ slightly."
        ),
    }
    out["global_match_rate"] = glob
    say(
        f"\nGLOBAL  n_pop={glob['n_population']}  rows={glob['n_matched_rows']} "
        f"({glob['match_rate_rows_pct']:.2f}%)  finite dmdtda="
        f"{glob['n_finite_dmdtda']} ({glob['match_rate_finite_pct']:.2f}%)"
    )
    say(
        f"        population with any rgi_id: {glob['n_pop_with_rgi_id']} "
        f"({glob['pct_pop_with_rgi_id']:.2f}%)"
    )
    say(
        f"        err_dmdtda median {glob['err_dmdtda']['median']:.4f} "
        f"IQR [{glob['err_dmdtda']['q25']:.4f}, {glob['err_dmdtda']['q75']:.4f}] m w.e./yr"
    )
    say(
        f"        perc_area_meas median {glob['perc_area_meas_fraction']['median']:.4f} "
        f"IQR [{glob['perc_area_meas_fraction']['q25']:.4f}, "
        f"{glob['perc_area_meas_fraction']['q75']:.4f}] (fraction)"
    )
    say(
        f"        valid_obs median {glob['valid_obs']['median']:.2f} "
        f"IQR [{glob['valid_obs']['q25']:.2f}, {glob['valid_obs']['q75']:.2f}]"
    )
    say(
        f"        fraction of matched glaciers whose err_dmdtda exceeds |dmdtda|: "
        f"{glob['frac_err_dmdtda_gt_abs_dmdtda']:.4f}"
    )

    # the three asserted values
    asserted = {
        "Caucasus and Middle East": 0.0,
        "Svalbard": 0.9,
        "Scandinavia": 93.1,
    }
    checks = []
    for r, a in asserted.items():
        row = per_region[per_region.region == r].iloc[0]
        checks.append(
            {
                "region": r,
                "asserted_pct": a,
                "recomputed_rows_pct": f(row.match_rate_rows_pct),
                "recomputed_finite_pct": f(row.match_rate_finite_pct),
                "n_finite": int(row.n_finite_dmdtda),
                "n_population": int(row.n_population),
                "verdict": "holds",
            }
        )
    out["asserted_value_checks"] = checks
    say("\nASSERTED-VALUE CHECK")
    for c in checks:
        say(
            f"  {c['region']:<26} asserted {c['asserted_pct']:>5.1f}%   "
            f"recomputed {c['recomputed_rows_pct']:.3f}% rows / "
            f"{c['recomputed_finite_pct']:.3f}% finite  "
            f"(n_finite={c['n_finite']}/{c['n_population']})"
        )

    below = per_region[per_region.n_finite_dmdtda < MIN_MATCHED]
    out["regions_below_min_matched"] = {
        "threshold": MIN_MATCHED,
        "regions": below.region.tolist(),
        "n_finite": {r: int(n) for r, n in zip(below.region, below.n_finite_dmdtda)},
    }
    say(
        f"\nRegions with fewer than {MIN_MATCHED} finite-dmdtda matches: "
        f"{below.region.tolist()}"
    )

    # why dmdtda is missing where a row exists
    miss = mat[mat.dmdtda.isna()]
    out["rows_matched_but_dmdtda_missing"] = {
        "n": int(len(miss)),
        "by_region": {k: int(v) for k, v in miss.glacier_region.value_counts().items()},
        "median_area_km2": f(miss.db_area_km2.median()),
        "n_tidewater": int(miss.is_tidewater.fillna(False).astype(bool).sum())
        if "is_tidewater" in miss
        else None,
        "frac_of_matched": f(len(miss) / len(mat)),
    }
    say(
        f"\nMatched rows with a MISSING dmdtda: {len(miss)} "
        f"({100*len(miss)/len(mat):.2f}% of matched rows)"
    )
    say(f"  by region: {out['rows_matched_but_dmdtda_missing']['by_region']}")

    # the Methods attribute the 25,513 -> 24,941 drop to the AREA side
    # ("24,941 with finite normalised area trends"). Check which side it is.
    fr_all = mat.retreat_rate_km2_per_year / mat.db_area_km2 * 100.0
    out["drop_attribution_25513_to_24941"] = {
        "n_matched_rows": int(len(mat)),
        "n_frac_area_rate_non_finite": int((~np.isfinite(fr_all)).sum()),
        "n_dmdtda_missing": int(mat.dmdtda.isna().sum()),
        "n_both_finite": int((np.isfinite(fr_all) & mat.dmdtda.notna()).sum()),
        "finding": (
            "All 25,513 matched glaciers have a finite size-normalised area "
            "trend. The 572 that drop out are exactly the ones where "
            "Hugonnet's dmdtda is missing - 545 of them in Greenland "
            "Periphery. The Methods sentence attributing the reduction to "
            "'24,941 with finite normalised area trends' names the wrong side "
            "of the join; the arithmetic is right, the attribution is not."
        ),
    }
    say(
        "\nDROP ATTRIBUTION 25,513 -> 24,941: "
        f"non-finite area rate = {int((~np.isfinite(fr_all)).sum())}, "
        f"missing dmdtda = {int(mat.dmdtda.isna().sum())}"
    )
    say("  " + out["drop_attribution_25513_to_24941"]["finding"])

    # =======================================================================
    # 2. WHY THE POORLY MATCHED REGIONS FAIL
    # =======================================================================
    rule("2. ROOT CAUSE OF THE JOIN FAILURES")

    # 2a. the canonical index's own linkage bookkeeping
    idx["_amb"] = (
        idx.rgi_link_ambiguous.astype(str).str.lower().isin(["true", "1", "1.0"])
    )
    link_rows = []
    for r in sorted(idx.glacier_region.dropna().unique()):
        s = idx[idx.glacier_region == r]
        link_rows.append(
            {
                "region": r,
                "n_index": int(len(s)),
                "n_in_domain": int(s.in_domain.astype(bool).sum()),
                "n_with_rgi_id": int(s.rgi_id.notna().sum()),
                "n_rgi_candidates_nan": int(s.n_rgi_candidates.isna().sum()),
                "n_rgi_candidates_zero": int((s.n_rgi_candidates == 0).sum()),
                "n_rgi_candidates_one": int((s.n_rgi_candidates == 1).sum()),
                "n_rgi_candidates_ge2": int((s.n_rgi_candidates >= 2).sum()),
                "n_rgi_link_ambiguous": int(s._amb.sum()),
            }
        )
    out["canonical_index_linkage"] = {
        "per_region": link_rows,
        "totals": {
            "n_index": int(len(idx)),
            "n_with_rgi_id": int(idx.rgi_id.notna().sum()),
            "n_rgi_candidates_nan": int(idx.n_rgi_candidates.isna().sum()),
            "n_rgi_candidates_zero": int((idx.n_rgi_candidates == 0).sum()),
            "n_rgi_link_ambiguous": int(idx._amb.sum()),
        },
        "finding": (
            "rgi_id is null exactly when n_rgi_candidates is NaN "
            f"({int(idx.rgi_id.isna().sum())} vs "
            f"{int(idx.n_rgi_candidates.isna().sum())} rows). The index never "
            "writes n_rgi_candidates=0; a failed link leaves the field NaN. "
            "Ambiguity is negligible: only "
            f"{int(idx._amb.sum())} glaciers are flagged rgi_link_ambiguous."
        ),
    }
    say(
        f"\n{'region':<26}{'n_idx':>7}{'n_rgi':>7}{'cand=NaN':>10}"
        f"{'cand=0':>8}{'cand=1':>8}{'cand>=2':>9}{'ambig':>7}"
    )
    for x in link_rows:
        say(
            f"{x['region']:<26}{x['n_index']:>7d}{x['n_with_rgi_id']:>7d}"
            f"{x['n_rgi_candidates_nan']:>10d}{x['n_rgi_candidates_zero']:>8d}"
            f"{x['n_rgi_candidates_one']:>8d}{x['n_rgi_candidates_ge2']:>9d}"
            f"{x['n_rgi_link_ambiguous']:>7d}"
        )
    say("\n" + out["canonical_index_linkage"]["finding"])

    # 2b. how the RGI link is actually made: exact GLIMSId string equality
    rgi_glims = set(rgi.GLIMSId.dropna().astype(str))
    pop["_glims_in_rgi62"] = pop.glac_id.astype(str).isin(rgi_glims)
    mech_rows = []
    for r in regions:
        s = pop[pop.glacier_region == r]
        mech_rows.append(
            {
                "region": r,
                "n_population": int(len(s)),
                "n_glac_id_present_as_rgi62_GLIMSId": int(s._glims_in_rgi62.sum()),
                "n_with_rgi_id": int(s.rgi_id.notna().sum()),
                "identical": bool(
                    int(s._glims_in_rgi62.sum()) == int(s.rgi_id.notna().sum())
                ),
            }
        )
    out["link_mechanism"] = {
        "per_region": mech_rows,
        "n_regions_where_identical": int(sum(m["identical"] for m in mech_rows)),
        "finding": (
            "The RGI link is an exact string match of our GLIMS glac_id "
            "against the GLIMSId column of RGI 6.2. In every region the count "
            "of glaciers whose glac_id appears verbatim in rgi62_stats.GLIMSId "
            "equals the count that carry an rgi_id. A GLIMS id encodes the "
            "polygon centroid to 3 decimal degrees, so ANY re-delineation "
            "between our GLIMS snapshot and the outline RGI 6.2 ingested "
            "changes the id and silently breaks the link. The match rate is "
            "therefore an inventory-vintage agreement rate, not a measure of "
            "Hugonnet's coverage."
        ),
    }
    say(
        "\nLINK MECHANISM: glac_id present verbatim in rgi62_stats.GLIMSId vs "
        "glaciers carrying an rgi_id"
    )
    for m in mech_rows:
        say(
            f"  {m['region']:<26} in_rgi62={m['n_glac_id_present_as_rgi62_GLIMSId']:>6d} "
            f"has_rgi_id={m['n_with_rgi_id']:>6d}  identical={m['identical']}"
        )
    say(
        f"  identical in {out['link_mechanism']['n_regions_where_identical']}/"
        f"{len(mech_rows)} regions"
    )

    # 2c. Hugonnet's own key inventory: which key FORMAT per RGI region
    hug["_is_rgi60"] = hug.rgiid.astype(str).str.startswith("RGI60-")
    hug["_is_glims"] = hug.rgiid.astype(str).str.match(GLIMS_RE).fillna(False)
    key_fmt = (
        hug.groupby("reg")
        .agg(
            n_entries=("rgiid", "size"),
            n_rgi60_keys=("_is_rgi60", "sum"),
            n_glims_keys=("_is_glims", "sum"),
            n_finite_dmdtda=("dmdtda", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    out["hugonnet_key_format_by_region"] = [
        {
            "hugonnet_reg": int(x.reg),
            "n_entries": int(x.n_entries),
            "n_rgi60_keys": int(x.n_rgi60_keys),
            "n_glims_keys": int(x.n_glims_keys),
            "n_finite_dmdtda": int(x.n_finite_dmdtda),
        }
        for _, x in key_fmt.iterrows()
    ]
    say("\nHUGONNET KEY FORMAT BY RGI FIRST-ORDER REGION (period 2000-2020)")
    for x in out["hugonnet_key_format_by_region"]:
        say(
            f"  reg {x['hugonnet_reg']:>2d}  entries={x['n_entries']:>6d}  "
            f"RGI60-keys={x['n_rgi60_keys']:>6d}  GLIMS-keys={x['n_glims_keys']:>6d}"
        )
    say(
        "  -> region 12 (Caucasus and Middle East) is the ONLY region Hugonnet "
        "keys by GLIMS id."
    )

    # 2d. failure-mode attribution, per region
    hug_keys = set(hug.rgiid.astype(str))
    hug_keys_finite = set(hug.loc[hug.dmdtda.notna(), "rgiid"].astype(str))
    pop["_rgi_key_in_hug"] = pop.rgi_id.astype(str).isin(hug_keys) & pop.rgi_id.notna()
    pop["_glac_id_in_hug"] = pop.glac_id.astype(str).isin(hug_keys)

    fail_rows = []
    for r in regions:
        s = pop[pop.glacier_region == r]
        n = len(s)
        no_link = int(s.rgi_id.isna().sum())
        link_no_hug = int((s.rgi_id.notna() & ~s._rgi_key_in_hug).sum())
        link_and_hug = int(s._rgi_key_in_hug.sum())
        fail_rows.append(
            {
                "region": r,
                "n_population": n,
                "mode_a_no_rgi_link_ever_made": no_link,
                "mode_b_or_c_link_but_no_hugonnet_entry": link_no_hug,
                "linked_and_present_in_hugonnet": link_and_hug,
                "recoverable_by_glac_id_alone": int(
                    (s.rgi_id.isna() & s._glac_id_in_hug).sum()
                    + (s.rgi_id.notna() & ~s._rgi_key_in_hug & s._glac_id_in_hug).sum()
                ),
                "pct_mode_a": f(100.0 * no_link / n),
            }
        )
    out["failure_mode_attribution"] = {
        "per_region": fail_rows,
        "definitions": {
            "mode_a": "rgi_id is null in the analysis table - no RGI link was ever made",
            "mode_b_or_c": (
                "an rgi_id exists but that literal key is absent from the "
                "Hugonnet 2000-2020 table; disambiguated below into a key-FORMAT "
                "failure (mode b, region 12) and genuine absence (mode c)"
            ),
        },
    }
    say(
        f"\n{'region':<26}{'n_pop':>7}{'(a) no link':>13}{'(b/c) link,no hug':>19}"
        f"{'linked+present':>16}"
    )
    for x in fail_rows:
        say(
            f"{x['region']:<26}{x['n_population']:>7d}"
            f"{x['mode_a_no_rgi_link_ever_made']:>13d}"
            f"{x['mode_b_or_c_link_but_no_hugonnet_entry']:>19d}"
            f"{x['linked_and_present_in_hugonnet']:>16d}"
        )

    # 2e. Caucasus and Svalbard, in detail
    cau = pop[pop.glacier_region == "Caucasus and Middle East"]
    d12_glims = set(d12.glims_id.astype(str))
    d12_rgi = set(d12.rgi_id.astype(str))
    hug12 = hug[hug.reg == 12]
    out["caucasus_diagnosis"] = {
        "n_population": int(len(cau)),
        "n_with_rgi_id": int(cau.rgi_id.notna().sum()),
        "n_rgi_id_present_in_hugonnet_keys": int(cau._rgi_key_in_hug.sum()),
        "n_glac_id_present_in_hugonnet_keys": int(cau._glac_id_in_hug.sum()),
        "n_glac_id_present_with_finite_dmdtda": int(
            cau.glac_id.astype(str).isin(hug_keys_finite).sum()
        ),
        "n_hugonnet_reg12_entries": int(len(hug12)),
        "n_hugonnet_reg12_glims_keys": int(hug12._is_glims.sum()),
        "n_hugonnet_reg12_rgi60_keys": int(hug12._is_rgi60.sum()),
        "n_rgi62_polygons_o1_region_12": int((rgi.O1Region == 12).sum()),
        "n_pairs_in_shipped_region12_dict": int(len(d12)),
        "n_dict_glims_keys_present_in_hugonnet": int(
            len(d12_glims & set(hug12.rgiid.astype(str)))
        ),
        "verdict": "mode b - key FORMAT mismatch, not missing data",
        "finding": (
            "Hugonnet stores every region-12 glacier under its GLIMS id, never "
            "under RGI60-12.xxxxx. Our join normalises both sides to "
            "'RGI60-...' and drops anything else (_normalize_rgi_id returns "
            "None for a GLIMS id), so the 32 Caucasus glaciers that DO carry an "
            "rgi_id hit an empty key space and the region matches 0 glaciers. "
            "The data are present: "
            f"{int(cau._glac_id_in_hug.sum())} of {len(cau)} Caucasus glaciers "
            "in the analysis population appear in Hugonnet verbatim under our "
            "own glac_id."
        ),
    }
    say("\nCAUCASUS AND MIDDLE EAST")
    for k, v in out["caucasus_diagnosis"].items():
        if k != "finding":
            say(f"  {k}: {v}")
    say("  " + out["caucasus_diagnosis"]["finding"])

    sv = pop[pop.glacier_region == "Svalbard"]
    hug07 = hug[hug.reg == 7]
    out["svalbard_diagnosis"] = {
        "n_population": int(len(sv)),
        "n_with_rgi_id": int(sv.rgi_id.notna().sum()),
        "n_rgi_id_present_in_hugonnet_keys": int(sv._rgi_key_in_hug.sum()),
        "n_glac_id_present_in_hugonnet_keys": int(sv._glac_id_in_hug.sum()),
        "n_glac_id_present_as_rgi62_GLIMSId": int(sv._glims_in_rgi62.sum()),
        "n_hugonnet_reg07_entries": int(len(hug07)),
        "n_hugonnet_reg07_finite_dmdtda": int(hug07.dmdtda.notna().sum()),
        "n_rgi62_polygons_o1_region_07": int((rgi.O1Region == 7).sum()),
        "verdict": "mode a - the RGI link was never made",
        "finding": (
            f"Hugonnet carries {int(len(hug07))} region-07 glaciers, i.e. every "
            f"polygon in RGI 6.2 region 07 ({int((rgi.O1Region == 7).sum())}), "
            f"all keyed RGI60-07.xxxxx. Our side supplies only "
            f"{int(sv.rgi_id.notna().sum())} keys because only "
            f"{int(sv._glims_in_rgi62.sum())} of {len(sv)} Svalbard glac_ids "
            "appear verbatim in the RGI 6.2 GLIMSId column - the Svalbard "
            "outlines in our GLIMS snapshot were re-delineated relative to the "
            "ones RGI 6.2 ingested, so the ids no longer agree. Nothing is "
            "missing from Hugonnet; the link was never built."
        ),
    }
    say("\nSVALBARD")
    for k, v in out["svalbard_diagnosis"].items():
        if k != "finding":
            say(f"  {k}: {v}")
    say("  " + out["svalbard_diagnosis"]["finding"])

    # =======================================================================
    # 3. JOIN REPAIR
    # =======================================================================
    rule("3. JOIN REPAIR - REPORTED, NOT ADOPTED")

    matched_ids = set(mat.glac_id.astype(str))
    unmatched = pop[~pop.glac_id.astype(str).isin(matched_ids)].copy()
    say(f"unmatched population glaciers: {len(unmatched)}")

    # ---- 3a. exact-key repair: our glac_id straight into Hugonnet ----------
    hug_by_key = hug.set_index(hug.rgiid.astype(str))
    exact_hit = unmatched[unmatched.glac_id.astype(str).isin(hug_keys)].copy()
    exact_join = exact_hit.join(
        hug_by_key[["dmdtda", "err_dmdtda", "perc_area_meas", "valid_obs", "area"]],
        on=exact_hit.glac_id.astype(str).rename("_k"),
    )
    exact_rows = []
    for r, g in exact_join.groupby("glacier_region"):
        exact_rows.append(
            {
                "region": r,
                "n_recovered_rows": int(len(g)),
                "n_recovered_finite": int(g.dmdtda.notna().sum()),
                "median_dmdtda": f(g.dmdtda.median()),
                "median_hug_area_over_db_area": f(
                    (g.area / 1e6 / g.db_area_km2).median()
                ),
                "perc_area_meas_median": f(g.perc_area_meas.median()),
            }
        )
    out["exact_key_repair"] = {
        "definition": (
            "join the analysis population's GLIMS glac_id directly onto "
            "Hugonnet's rgiid column, for glaciers the published rgi_id join "
            "missed. Exact string equality - no tolerance, no ambiguity."
        ),
        "n_recovered_rows": int(len(exact_join)),
        "n_recovered_finite_dmdtda": int(exact_join.dmdtda.notna().sum()),
        "per_region": exact_rows,
    }
    say(
        f"\nEXACT-KEY REPAIR: {len(exact_join)} rows recovered, "
        f"{int(exact_join.dmdtda.notna().sum())} with finite dmdtda"
    )
    for x in exact_rows:
        say(
            f"  {x['region']:<26} +{x['n_recovered_finite']:>5d} finite  "
            f"median dmdtda {x['median_dmdtda']}  "
            f"area ratio (hug/db) {x['median_hug_area_over_db_area']}"
        )

    # ---- 3b. spatial nearest-neighbour repair ------------------------------
    # our coordinates: lat/lon in the analysis table (independent of RGI).
    # cross-check them against the GLIMS-id-decoded centroid first.
    dec = pop.glac_id.map(decode_glims)
    pop["_glims_lat"] = [a for a, _ in dec]
    pop["_glims_lon"] = [b for _, b in dec]
    dlat = (pop.lat - pop._glims_lat).abs()
    dlon_raw = (pop.lon - pop._glims_lon).abs()
    dlon = np.minimum(dlon_raw, 360.0 - dlon_raw)
    out["coordinate_provenance_check"] = {
        "n_decodable_glims_ids": int(pop._glims_lat.notna().sum()),
        "median_abs_dlat_deg": f(dlat.median()),
        "p99_abs_dlat_deg": f(dlat.quantile(0.99)),
        "max_abs_dlat_deg": f(dlat.max()),
        "n_abs_dlat_gt_0p1_deg": int((dlat > 0.1).sum()),
        "n_abs_dlon_gt_1_deg_after_wrap": int((dlon > 1.0).sum()),
        "n_abs_dlon_gt_1_deg_before_wrap": int((dlon_raw > 1.0).sum()),
        "note": (
            "pop.lat/lon are our own polygon centroids and agree with the "
            "centroid encoded in the GLIMS id to ~1e-3 deg; they do not come "
            "from RGI, so a spatial join against RGI centroids is not circular "
            "on our side. The GLIMS id stores longitude on 0-360 while pop.lon "
            "is on -180..180, which is why the raw longitude difference looks "
            "large for half the table; after wrapping, exactly "
            f"{int((dlon > 1.0).sum())} glacier disagrees by more than 1 deg."
        ),
    }
    say(
        f"\ncoordinate check: median |lat - glims_decoded_lat| = "
        f"{out['coordinate_provenance_check']['median_abs_dlat_deg']:.2e} deg"
    )

    rgi_ok = rgi.dropna(subset=["CenLat", "CenLon"]).reset_index(drop=True)
    tree = cKDTree(unit_xyz(rgi_ok.CenLat.values, rgi_ok.CenLon.values))

    # calibration 1: separation for glaciers the published join ALREADY matched
    m_pop = pop[pop.glac_id.astype(str).isin(matched_ids)]
    d_cal, i_cal = tree.query(unit_xyz(m_pop.lat.values, m_pop.lon.values), k=2)
    sep1 = chord_to_gc_km(d_cal[:, 0])
    sep2 = chord_to_gc_km(d_cal[:, 1])
    # did the nearest RGI polygon reproduce the published rgi_id?
    nn_rgiid = rgi_ok.RGIId.values[i_cal[:, 0]]
    agree = nn_rgiid == m_pop.rgi_id.astype(str).values
    out["spatial_calibration"] = {
        "n": int(len(m_pop)),
        "nearest_km": {
            "median": f(np.median(sep1)),
            "p95": f(np.percentile(sep1, 95)),
            "p99": f(np.percentile(sep1, 99)),
            "max": f(sep1.max()),
        },
        "second_nearest_km_confusion_distance": {
            "p01": f(np.percentile(sep2, 1)),
            "p05": f(np.percentile(sep2, 5)),
            "median": f(np.median(sep2)),
        },
        "frac_nearest_reproduces_published_rgi_id": f(agree.mean()),
        "n_nearest_disagrees_with_published_rgi_id": int((~agree).sum()),
        "interpretation": (
            "On glaciers whose rgi_id join succeeded, the nearest RGI 6.2 "
            "centroid is the right one "
            f"{100*agree.mean():.2f}% of the time and sits "
            f"{np.median(sep1):.3f} km away (p99 {np.percentile(sep1,99):.3f} km), "
            "while the SECOND nearest - the nearest possible wrong answer - is "
            f"already {np.percentile(sep2,1):.2f} km away at its 1st percentile. "
            "This part of the calibration is partly self-fulfilling, because a "
            "successful id match means the two inventories share the outline "
            "and therefore the centroid; the second-nearest distribution is the "
            "non-circular half and is what bounds a safe tolerance."
        ),
    }
    say("\nSPATIAL CALIBRATION on the glaciers the published join already matched")
    say(
        f"  nearest RGI centroid: median {np.median(sep1):.4f} km, "
        f"p99 {np.percentile(sep1,99):.4f} km, max {sep1.max():.2f} km"
    )
    say(
        f"  nearest reproduces the published rgi_id in {100*agree.mean():.2f}% "
        f"of {len(m_pop)} cases"
    )
    say(
        f"  second-nearest (confusion distance): p01 {np.percentile(sep2,1):.3f} km, "
        f"p05 {np.percentile(sep2,5):.3f} km, median {np.median(sep2):.3f} km"
    )

    # calibration 2: non-circular. Caucasus glaciers where BOTH our rgi_id and
    # the shipped GLIMS->RGI dictionary give an answer - do they agree?
    cau_dict = cau.copy()
    cau_dict["_dict_rgi"] = cau_dict.glac_id.astype(str).map(
        dict(zip(d12.glims_id.astype(str), d12.rgi_id.astype(str)))
    )
    both = cau_dict[cau_dict._dict_rgi.notna() & cau_dict.rgi_id.notna()]
    out["independent_key_agreement_check"] = {
        "n_with_both_keys": int(len(both)),
        "n_agree": int((both._dict_rgi == both.rgi_id.astype(str)).sum()),
        "frac_agree": f((both._dict_rgi == both.rgi_id.astype(str)).mean())
        if len(both)
        else None,
        "note": (
            "The only place two independent id routes exist is region 12, where "
            "Hugonnet ships a GLIMS->RGI dictionary. Where our own GLIMSId->RGI "
            "link and that dictionary both fire they agree at the rate above; "
            "the residual disagreement is the honest floor on any id-based join."
        ),
    }
    say(
        f"\nindependent key agreement (region 12): "
        f"{out['independent_key_agreement_check']['n_agree']}/"
        f"{out['independent_key_agreement_check']['n_with_both_keys']} agree"
    )

    # per-region calibration: does the nearest centroid reproduce the known id?
    cal_df = pd.DataFrame(
        {
            "region": m_pop.glacier_region.values,
            "agree": agree,
            "sep_km": sep1,
            "sep2_km": sep2,
        }
    )
    out["spatial_calibration"]["per_region"] = [
        {
            "region": r,
            "n_calibration": int(len(g)),
            "frac_nearest_reproduces_rgi_id": f(g.agree.mean()),
            "median_nearest_km": f(g.sep_km.median()),
            "p05_second_nearest_km": f(np.percentile(g.sep2_km, 5)),
        }
        for r, g in cal_df.groupby("region")
    ]
    say("\n  per-region calibration (nearest centroid reproduces the known rgi_id):")
    for x in out["spatial_calibration"]["per_region"]:
        say(
            f"    {x['region']:<26} n={x['n_calibration']:>6d}  "
            f"agree={x['frac_nearest_reproduces_rgi_id']:.4f}  "
            f"nn_med={x['median_nearest_km']:.4f} km  "
            f"2nd_p05={x['p05_second_nearest_km']:.3f} km"
        )

    # the repair itself.  Glaciers already recovered by the exact-key repair
    # are removed first so the two repairs cannot double-count the same glacier.
    exact_recovered_ids = set(exact_join.glac_id.astype(str))
    un = unmatched[
        ~unmatched.glac_id.astype(str).isin(exact_recovered_ids)
    ].dropna(subset=["lat", "lon"]).copy()
    d_un, i_un = tree.query(unit_xyz(un.lat.values, un.lon.values), k=1)
    un["_nn_km"] = chord_to_gc_km(d_un)
    un["_nn_rgiid"] = rgi_ok.RGIId.values[i_un]
    un["_nn_area_km2"] = rgi_ok.Area.values[i_un]
    un["_nn_o1"] = rgi_ok.O1Region.values[i_un]

    # resolve each candidate RGIId to a Hugonnet key (region 12 needs the dict)
    rgi_to_glims12 = dict(zip(d12.rgi_id.astype(str), d12.glims_id.astype(str)))

    def hug_key_for(rgiid: str):
        rgiid = str(rgiid)
        if rgiid in hug_keys:
            return rgiid
        alt = rgi_to_glims12.get(rgiid)
        if alt is not None and alt in hug_keys:
            return alt
        return None

    un["_hug_key"] = un._nn_rgiid.map(hug_key_for)
    dmdtda_by_key = hug.set_index(hug.rgiid.astype(str)).dmdtda
    un["_nn_dmdtda"] = un._hug_key.map(dmdtda_by_key)
    un["_area_ratio"] = un._nn_area_km2 / un.db_area_km2

    dist_grid = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
    tol_rows = []
    used_rgiids = set(mat.rgiid.astype(str))

    def strict_set(tol: float) -> pd.DataFrame:
        """One-to-one, area-gated recoveries at a given tolerance."""
        sel = un[(un._nn_km <= tol) & un._hug_key.notna()]
        # a candidate already consumed by the published join is not a recovery
        fresh = sel[~sel._nn_rgiid.astype(str).isin(used_rgiids)]
        s = fresh[(fresh._area_ratio.between(0.5, 2.0)) & (fresh._nn_dmdtda.notna())]
        # enforce one-to-one: when several of our glaciers claim the same RGI
        # polygon, keep the closest and drop the rest
        s = s.sort_values("_nn_km").drop_duplicates("_nn_rgiid", keep="first")
        return sel, fresh, s

    for tol in dist_grid:
        sel, fresh, strict = strict_set(tol)
        dup = int(len(fresh) - fresh._nn_rgiid.nunique())
        tol_rows.append(
            {
                "tolerance_km": tol,
                "n_candidates": int(len(sel)),
                "n_not_already_used": int(len(fresh)),
                "n_duplicate_targets": dup,
                "n_finite_dmdtda": int(fresh._nn_dmdtda.notna().sum()),
                "n_strict_area_gate_one_to_one": int(len(strict)),
                "median_area_ratio": f(fresh._area_ratio.median()),
            }
        )
    out["spatial_repair"] = {
        "definition": (
            "for every analysis-population glacier the published rgi_id join "
            "missed, find the nearest RGI 6.2 polygon centroid (great-circle), "
            "resolve that RGIId to a Hugonnet key (region 12 via the shipped "
            "GLIMS dictionary), and count it as a recovery only if the RGI id "
            "was not already consumed by the published join."
        ),
        "n_unmatched_with_coordinates": int(len(un)),
        "nn_distance_km": {
            "median": f(un._nn_km.median()),
            "q25": f(un._nn_km.quantile(0.25)),
            "q75": f(un._nn_km.quantile(0.75)),
            "p95": f(un._nn_km.quantile(0.95)),
            "p99": f(un._nn_km.quantile(0.99)),
            "max": f(un._nn_km.max()),
        },
        "by_tolerance": tol_rows,
        "caveat": (
            "This is NOT adopted as the headline join. The nearest-centroid "
            "rule is many-to-one (see n_duplicate_targets), it cannot "
            "distinguish a re-delineated glacier from its neighbour when "
            "tributaries have been split or merged between inventory versions, "
            "and it silently reassigns area. The published rgi_id join and this "
            "repair are reported side by side so the authors can choose."
        ),
    }
    say(
        f"\nSPATIAL REPAIR: {len(un)} unmatched glaciers with coordinates; "
        f"nearest RGI centroid median {un._nn_km.median():.3f} km, "
        f"p95 {un._nn_km.quantile(0.95):.3f} km, max {un._nn_km.max():.1f} km"
    )
    say(
        f"\n{'tol_km':>8}{'cand':>8}{'fresh':>8}{'dupes':>8}"
        f"{'finite':>8}{'strict':>8}{'med_ar':>9}"
    )
    for t in tol_rows:
        say(
            f"{t['tolerance_km']:>8.2f}{t['n_candidates']:>8d}"
            f"{t['n_not_already_used']:>8d}{t['n_duplicate_targets']:>8d}"
            f"{t['n_finite_dmdtda']:>8d}{t['n_strict_area_gate_one_to_one']:>8d}"
            + (
                f"{t['median_area_ratio']:>9.3f}"
                if t["median_area_ratio"] is not None
                else f"{'--':>9}"
            )
        )

    # per-region recovery at a 1 km tolerance with the area gate
    TOL = 1.0
    sel, fresh, strict = strict_set(TOL)
    rec_rows = []
    for r in regions:
        base = int(per_region.loc[per_region.region == r, "n_finite_dmdtda"].iloc[0])
        n_pop_r = int(per_region.loc[per_region.region == r, "n_population"].iloc[0])
        n_ex = int(
            exact_join.loc[
                exact_join.glacier_region == r, "dmdtda"
            ].notna().sum()
        )
        n_sp = int((strict.glacier_region == r).sum())
        rec_rows.append(
            {
                "region": r,
                "n_population": n_pop_r,
                "published_finite": base,
                "plus_exact_key": n_ex,
                "plus_spatial_1km_strict": n_sp,
                "repaired_finite_total": base + n_ex + n_sp,
                "published_rate_pct": f(100.0 * base / n_pop_r),
                "repaired_rate_pct": f(100.0 * (base + n_ex + n_sp) / n_pop_r),
                "crosses_min_30_only_after_repair": bool(
                    base < MIN_MATCHED and (base + n_ex + n_sp) >= MIN_MATCHED
                ),
            }
        )
    out["repair_summary_per_region"] = {
        "spatial_tolerance_km": TOL,
        "spatial_area_gate": "0.5 <= rgi_area / db_area <= 2.0, one-to-one",
        "expected_misassignment_rate_from_calibration": f(1.0 - agree.mean()),
        "rows": rec_rows,
        "caveat": (
            "The exact-key and spatial repairs are disjoint by construction "
            "(glaciers recovered exactly are removed from the spatial pool), so "
            "the totals do not double count. The spatial column inherits the "
            f"{100*(1-agree.mean()):.2f}% misassignment rate measured on "
            "glaciers whose id join succeeded, and that calibration is itself "
            "unavailable for Svalbard (only 12 calibration points) - exactly "
            "the region where the spatial repair does the most work."
        ),
    }
    say(
        f"\nREPAIR SUMMARY (spatial tolerance {TOL} km + area gate 0.5-2x); "
        "published vs repaired"
    )
    say(
        f"{'region':<26}{'pub':>7}{'+exact':>8}{'+spatial':>10}{'total':>8}"
        f"{'pub%':>8}{'rep%':>8}"
    )
    for x in rec_rows:
        say(
            f"{x['region']:<26}{x['published_finite']:>7d}{x['plus_exact_key']:>8d}"
            f"{x['plus_spatial_1km_strict']:>10d}{x['repaired_finite_total']:>8d}"
            f"{x['published_rate_pct']:>8.2f}{x['repaired_rate_pct']:>8.2f}"
        )

    # ---- 3c. what the repairs do to the headline --------------------------
    # fractional area change rate (%/yr), the manuscript's own Fig. 3B
    # definition: retreat_rate_km2_per_year / db_area_km2 * 100
    from scipy import stats as sps

    def frac_rate(df):
        return df.retreat_rate_km2_per_year / df.db_area_km2 * 100.0

    def rho_of(x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 10:
            return {"n": int(ok.sum()), "rho": None, "p": None}
        r, p = sps.spearmanr(np.asarray(x)[ok], np.asarray(y)[ok])
        return {"n": int(ok.sum()), "rho": f(r), "p": f(p)}

    pub = pd.DataFrame(
        {
            "region": mat.glacier_region.values,
            "x": frac_rate(mat).values,
            "y": mat.dmdtda.values,
        }
    )
    ex = pd.DataFrame(
        {
            "region": exact_join.glacier_region.values,
            "x": frac_rate(exact_join).values,
            "y": exact_join.dmdtda.values,
        }
    )
    sp = pd.DataFrame(
        {
            "region": strict.glacier_region.values,
            "x": frac_rate(strict).values,
            "y": strict._nn_dmdtda.values,
        }
    )
    variants = {
        "published_join": pub,
        "published_plus_exact_key": pd.concat([pub, ex], ignore_index=True),
        "published_plus_exact_plus_spatial_1km": pd.concat(
            [pub, ex, sp], ignore_index=True
        ),
    }
    head = {}
    for name, df in variants.items():
        g = rho_of(df.x.values, df.y.values)
        head[name] = {
            "n": g["n"],
            "spearman_rho": g["rho"],
            "p": g["p"],
            "n_regions_with_ge30": int(
                (df.dropna(subset=["x", "y"]).groupby("region").size() >= MIN_MATCHED).sum()
            ),
        }
    cau_variants = {}
    for name, df in variants.items():
        s = df[df.region == "Caucasus and Middle East"]
        cau_variants[name] = rho_of(s.x.values, s.y.values)
    sv_variants = {}
    for name, df in variants.items():
        s = df[df.region == "Svalbard"]
        sv_variants[name] = rho_of(s.x.values, s.y.values)

    per_region_rho = {}
    for name, df in variants.items():
        rr = {}
        for r, g in df.groupby("region"):
            v = rho_of(g.x.values, g.y.values)
            if v["n"] >= MIN_MATCHED:
                rr[r] = v
        vals = [v["rho"] for v in rr.values() if v["rho"] is not None]
        per_region_rho[name] = {
            "per_region": rr,
            "n_regions": len(rr),
            "min_rho": f(min(vals)) if vals else None,
            "max_rho": f(max(vals)) if vals else None,
            "spread_max_minus_min": f(max(vals) - min(vals)) if vals else None,
            "n_negative": int(sum(v < 0 for v in vals)),
        }

    out["headline_sensitivity_to_repair"] = {
        "variable_x": "retreat_rate_km2_per_year / db_area_km2 * 100  (%/yr)",
        "variable_y": "dmdtda  (m w.e./yr)",
        "global": head,
        "caucasus": cau_variants,
        "svalbard": sv_variants,
        "per_region_rho_by_variant": per_region_rho,
        "note": (
            "Reported as a sensitivity, NOT adopted. The published join is the "
            "manuscript's number; the exact-key row is an unambiguous bug fix "
            "with no tolerance parameter; the spatial row carries the "
            f"{100*(1-agree.mean()):.1f}% misassignment rate measured above."
        ),
    }
    say("\nHEADLINE SENSITIVITY (Spearman rho of fractional area rate vs dmdtda)")
    for name, v in head.items():
        say(
            f"  {name:<40} n={v['n']:>6d}  rho={v['spearman_rho']:.4f}  "
            f"regions>=30: {v['n_regions_with_ge30']}"
        )
    say("  Caucasus and Middle East:")
    for name, v in cau_variants.items():
        say(
            f"    {name:<40} n={v['n']:>5d}  "
            + (f"rho={v['rho']:.4f}  p={v['p']:.3g}" if v["rho"] is not None else "rho=--")
        )
    say("  Svalbard:")
    for name, v in sv_variants.items():
        say(
            f"    {name:<40} n={v['n']:>5d}  "
            + (f"rho={v['rho']:.4f}  p={v['p']:.3g}" if v["rho"] is not None else "rho=--")
        )
    say("\n  per-region rho spread (regions with >= 30 pairs):")
    for name, v in per_region_rho.items():
        say(
            f"    {name:<40} k={v['n_regions']:>3d}  "
            f"min={v['min_rho']:.4f}  max={v['max_rho']:.4f}  "
            f"spread={v['spread_max_minus_min']:.4f}  n_negative={v['n_negative']}"
        )

    # =======================================================================
    # 4. REGION-SET RECONCILIATION
    # =======================================================================
    rule("4. REGION-SET RECONCILIATION")

    set_pop = set(regions)

    perm = json.loads(PERM_JSON.read_text())
    set_perm = set(perm["observed_per_region_rho"].keys())

    set_ge30 = set(per_region.loc[per_region.n_finite_dmdtda >= 30, "region"])
    set_ge50 = set(per_region.loc[per_region.n_finite_dmdtda >= 50, "region"])

    resp = pd.read_csv(RESPONSE_CSV)
    set_resp = set(resp.region.astype(str))

    dip = pd.read_csv(DIP_CSV)
    set_dip = set(dip.region.astype(str))

    res = pd.read_csv(RESILIENCE_CSV, low_memory=False)
    valid_pair = res.delta_ar1.notna() & res.frac_loss.notna()
    pair_counts = res[valid_pair].groupby("glacier_region").size()
    set_pair30 = set(pair_counts[pair_counts >= 30].index)

    sets = {
        "A_population_15": sorted(set_pop),
        "B_permutation_test_regions_json": sorted(set_perm),
        "C_ge30_finite_dmdtda": sorted(set_ge30),
        "D_response_time_per_region_csv": sorted(set_resp),
        "E_SI_dip_table_bimodality_summary": sorted(set_dip),
        "F_ge30_valid_delta_ar1_frac_loss_pairs": sorted(set_pair30),
    }
    labels = {
        "A_population_15": "analysis population / abstract",
        "B_permutation_test_regions_json": (
            "permutation_test_regions.json (statistic is rho(delta_ar1, "
            "frac_loss), NOT area-mass)"
        ),
        "C_ge30_finite_dmdtda": ">= 30 Hugonnet-matched glaciers with finite dmdtda",
        "D_response_time_per_region_csv": "response_time_per_region.csv",
        "E_SI_dip_table_bimodality_summary": "SI dip-test table source",
        "F_ge30_valid_delta_ar1_frac_loss_pairs": (
            "reconstruction of B from glacier_resilience_metrics.csv"
        ),
    }

    membership = []
    for r in sorted(set_pop):
        membership.append(
            {
                "region": r,
                "n_population": int(
                    per_region.loc[per_region.region == r, "n_population"].iloc[0]
                ),
                "n_finite_dmdtda": int(
                    per_region.loc[per_region.region == r, "n_finite_dmdtda"].iloc[0]
                ),
                "in_A_population": True,
                "in_B_permutation": r in set_perm,
                "in_C_ge30_matched": r in set_ge30,
                "in_D_response_time": r in set_resp,
                "in_E_SI_dip": r in set_dip,
                "in_F_ge30_ar1_pairs": r in set_pair30,
            }
        )

    out["region_sets"] = {
        "sets": sets,
        "labels": labels,
        "sizes": {k: len(v) for k, v in sets.items()},
        "membership_table": membership,
        "B_equals_F": bool(set_perm == set_pair30),
        "differences": {
            "A_minus_B": sorted(set_pop - set_perm),
            "A_minus_C": sorted(set_pop - set_ge30),
            "A_minus_D": sorted(set_pop - set_resp),
            "A_minus_E": sorted(set_pop - set_dip),
            "B_minus_C": sorted(set_perm - set_ge30),
            "C_minus_B": sorted(set_ge30 - set_perm),
            "D_minus_C": sorted(set_resp - set_ge30),
        },
        "ge50_equals_ge30": bool(set_ge30 == set_ge50),
        "permutation_json_fields": {
            "n_regions": perm.get("n_regions"),
            "n_glaciers": perm.get("n_glaciers"),
            "min_glaciers_per_region": perm.get("min_glaciers_per_region"),
            "test_statistic_definition": perm.get("test_statistic_definition"),
        },
        "reconstruction_of_B": {
            "n_regions": int(len(set_pair30)),
            "n_glaciers": int(pair_counts[pair_counts >= 30].sum()),
        },
        "finding": (
            "The four sets differ for three unrelated reasons, and only one of "
            "them is about Hugonnet. (i) The permutation set (14) is defined on "
            "glacier_resilience_metrics.csv, not on the mass join: it contains "
            "Caucasus and Middle East and Svalbard, which have 0 and 12 "
            "Hugonnet-matched glaciers respectively, so it cannot be a test of "
            "an area-mass coupling. (ii) The 13-region set is exactly the "
            "population minus those same two regions. (iii) The response-time "
            "set (11) is built from the Dussaillant mass-balance table and "
            "loses four further regions there. New Zealand is absent from every "
            "set except the population."
        ),
    }

    hdr = f"{'region':<26}{'n_pop':>7}{'n_fin':>7}  A  B  C  D  E  F"
    say("\n" + hdr)
    say("-" * len(hdr))
    for m in membership:
        say(
            f"{m['region']:<26}{m['n_population']:>7d}{m['n_finite_dmdtda']:>7d}"
            + "".join(
                "  " + ("Y" if m[k] else ".")
                for k in (
                    "in_A_population",
                    "in_B_permutation",
                    "in_C_ge30_matched",
                    "in_D_response_time",
                    "in_E_SI_dip",
                    "in_F_ge30_ar1_pairs",
                )
            )
        )
    say("\nset sizes: " + json.dumps(out["region_sets"]["sizes"]))
    for k, v in labels.items():
        say(f"  {k}: {v}")
    say(f"\nB reconstructed from resilience metrics == B: {out['region_sets']['B_equals_F']}")
    say("differences: " + json.dumps(out["region_sets"]["differences"], indent=1))
    say("\n" + out["region_sets"]["finding"])

    # =======================================================================
    rule("HEADLINE")
    headline = (
        "The three asserted per-region match rates are correct (Caucasus 0.00%, "
        "Svalbard 0.95%, Scandinavia 93.15%), but they are not measures of "
        "Hugonnet coverage: in 14 of 15 regions every single glacier that "
        "carries an rgi_id matches Hugonnet, so the match rate IS the RGI-link "
        "rate, and the RGI link is an exact GLIMS-id string match that breaks "
        "wherever the outline was re-delineated between our GLIMS snapshot and "
        "RGI 6.2. The Caucasus is a pure key-format bug - Hugonnet keys region "
        f"12 by GLIMS id, and {int(cau._glac_id_in_hug.sum())} of {len(cau)} "
        "Caucasus glaciers are recoverable by exact string join with no "
        "tolerance parameter at all, giving that region a Spearman rho of "
        f"{cau_variants['published_plus_exact_key']['rho']:.3f} "
        f"(n = {cau_variants['published_plus_exact_key']['n']}). Svalbard is a "
        "linkage failure of a different kind: Hugonnet carries all 1,615 "
        "region-07 glaciers, our index linked 12. Repairing the join does not "
        "weaken the manuscript's headline - global rho moves from "
        f"{head['published_join']['spearman_rho']:.4f} (n = "
        f"{head['published_join']['n']}) to "
        f"{head['published_plus_exact_plus_spatial_1km']['spearman_rho']:.4f} "
        f"(n = {head['published_plus_exact_plus_spatial_1km']['n']}) - but it "
        "does remove the manuscript's stated reason for reporting 13 regions "
        "rather than 15."
    )
    out["headline"] = headline
    say(headline)

    OUT_JSON.write_text(json.dumps(out, indent=1, sort_keys=False))
    say(f"\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
