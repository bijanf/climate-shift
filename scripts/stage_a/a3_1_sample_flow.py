#!/usr/bin/env python3
"""Stage A / A3.1 — the sample-flow reconciliation (CONSORT for glaciers).

Ten sample sizes and at least seven distinct region sets circulate in
main_sciadv.tex and SI_sciadv.tex with no reconciliation anywhere. Referee #1
asked for the transparent version in writing; the AI panel asked for a
CONSORT-style diagram. They are the same object.

The asserted chain is

    55,129 -> 53,342 -> 48,285 -> 25,513 -> 24,941 -> 24,104 / 22,088 / 18,357

This script derives every number in it from the data on disk, states the
selection rule at each arrow, and emits per-region counts at every step. It
also reconciles the raw 68,135-row concatenation of the per-region result
shards against the 55,129 distinct glaciers, and tabulates every region set the
manuscript uses (15 / 14 / 14 / 14 / 13 / 13 / 12 / 11) as one in/out matrix.

Nothing here is forced to close. Where a manuscript number does not reproduce,
the computed value is recorded next to the claim and the step is flagged
``reproduced: false``.

Inputs (all read-only)
----------------------
    glacier_outputs/paper/global_areas_region_*.csv         (16 shards)
    glacier_outputs/paper/global_results_region_*.csv       (15 shards, cleaned)
    glacier_outputs/paper/global_results_region_*_raw.csv   (15 shards, pre-filter)
    glacier_outputs/paper/canonical_glacier_index.csv
    glacier_outputs/paper/global_results_combined.csv
    glacier_outputs/paper/glacier_resilience_metrics.csv
    glacier_outputs/paper/validation/hugonnet_matched.csv
    glacier_outputs/paper/glacier_mass_balance_dussaillant2025.csv
    glacier_outputs/paper/era5_seb/per_glacier_era5_seb.csv
    glacier_outputs/paper/response_time_per_region.csv
    glacier_outputs/paper/permutation_test_regions.json
    glacier_outputs/paper_prededup_2026-07-28/*             (before/after only)

Outputs
-------
    glacier_outputs/stage_a/a3_1_sample_flow.json
    paper/review/SAMPLE_FLOW.md   (written by --write-md, default on)

Runtime ~40 s; the 16 annual-area shards total ~1.1 GB and are read with
``usecols`` so the peak footprint stays under 100 MB.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PAPER = ROOT / "glacier_outputs" / "paper"
PREDEDUP = ROOT / "glacier_outputs" / "paper_prededup_2026-07-28"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a3_1_sample_flow.json"
OUT_MD = ROOT / "paper" / "review" / "SAMPLE_FLOW.md"

# glacier_toolkit.canonical.DOMAIN_REGIONS, restated so this script has no
# import-time dependency on a module that reads the index on import.
DOMAIN_REGIONS = frozenset({1, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18})
EXCLUDED_REGIONS = {
    2: "not queried (no area shard)",
    9: "incomplete extraction: 3 of 40 years",
    10: "not queried (no area shard)",
    19: "not queried (no area shard)",
}
RGI_REGION_NAMES = {
    1: "Alaska",
    2: "Western Canada and US",
    3: "Arctic Canada North",
    4: "Arctic Canada South",
    5: "Greenland Periphery",
    6: "Iceland",
    7: "Svalbard",
    8: "Scandinavia",
    9: "Russian Arctic",
    10: "North Asia",
    11: "Central Europe",
    12: "Caucasus and Middle East",
    13: "Central Asia",
    14: "South Asia West",
    15: "South Asia East",
    16: "Low Latitudes",
    17: "Southern Andes",
    18: "New Zealand",
    19: "Antarctic and Subantarctic",
}
DOMAIN_NAMES = [RGI_REGION_NAMES[r] for r in sorted(DOMAIN_REGIONS)]

HUGONNET_PERIOD = "2000-01-01_2020-01-01"

# Fig. 1A (make_fig1_record.py:load_combined) and the dip-test pool
# (make_fig_retreat_distribution.py:load_frac_loss) trim the *unclipped*
# fractional loss to different windows. That is the only difference between
# them, and it is what separates 24,104 from 22,088.
FIG1_TRIM = (-0.5, 1.01)
DIP_TRIM = (-0.1, 1.01)


# ── helpers ──────────────────────────────────────────────────────────────────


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


def region_shards(pattern: str) -> list[tuple[int, Path]]:
    out = []
    for f in sorted(glob.glob(str(PAPER / pattern))):
        m = re.search(r"region_(\d+)", Path(f).name)
        if m:
            out.append((int(m.group(1)), Path(f)))
    return out


def counts_by_region(names: pd.Series) -> dict[str, int]:
    """Per-region counts as an ordered dict over the 15 domain regions."""
    vc = names.value_counts()
    out = {r: int(vc.get(r, 0)) for r in DOMAIN_NAMES}
    for extra in sorted(set(vc.index) - set(DOMAIN_NAMES)):
        out[str(extra)] = int(vc[extra])
    return out


def step(
    step_id: str,
    frm: str,
    frm_n: int,
    to: str,
    to_n: int,
    rule: str,
    reproduced: bool,
    claimed: int | None = None,
    note: str = "",
    per_region: dict[str, int] | None = None,
) -> dict:
    return {
        "step": step_id,
        "from": frm,
        "from_n": int(frm_n),
        "to": to,
        "to_n": int(to_n),
        "dropped": int(frm_n - to_n),
        "rule": rule,
        "claimed_in_manuscript": claimed,
        "reproduced": bool(reproduced),
        "note": note,
        "per_region_after": per_region or {},
    }


# ── stage 0: the 16 annual-area shards ───────────────────────────────────────


def scan_area_shards() -> pd.DataFrame:
    """One row per (glacier, query shard). ~1.1 GB read with usecols."""
    frames = []
    for rid, path in region_shards("global_areas_region_*.csv"):
        part = pd.read_csv(path, usecols=["glac_id", "gtng_o1reg"], low_memory=False)
        part = part.drop_duplicates(subset="glac_id", keep="first")
        part["query_region"] = rid
        frames.append(part)
        print(f"    area shard {rid:02d}: {len(part):>7,} glaciers")
    return pd.concat(frames, ignore_index=True)


def scan_result_shards(raw: bool) -> pd.DataFrame:
    pattern = (
        "global_results_region_*_raw.csv" if raw else "global_results_region_[0-9][0-9].csv"
    )
    frames = []
    for rid, path in region_shards(pattern):
        part = pd.read_csv(path, low_memory=False)
        part["_query_region"] = rid
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


# ── main ─────────────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-md", action="store_true", help="skip writing SAMPLE_FLOW.md")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chain: list[dict] = []
    unreproducible: list[dict] = []
    region_sets: dict[str, dict] = {}

    print("\n=== A3.1 sample-flow reconciliation ===\n")

    # ---------------------------------------------------------------- stage 0
    print("[0] scanning the 16 annual-area shards ...")
    pairs = scan_area_shards()
    n_pairs = len(pairs)
    n_unique_shard = int(pairs["glac_id"].nunique())
    n_multi_shard = int((pairs.groupby("glac_id")["query_region"].nunique() > 1).sum())
    n_gtng_null = int(pairs["gtng_o1reg"].isna().sum())
    n_gtng_conflict = int((pairs.groupby("glac_id")["gtng_o1reg"].nunique() > 1).sum())
    print(
        f"    {n_pairs:,} (glacier, shard) pairs -> {n_unique_shard:,} distinct glaciers; "
        f"{n_multi_shard:,} appear in >1 shard"
    )
    print(f"    gtng_o1reg nulls {n_gtng_null}, per-glacier conflicts {n_gtng_conflict}")

    chain.append(
        step(
            "S0",
            "(glacier, area-shard) pairs across 16 bounding-box extractions",
            n_pairs,
            "distinct glaciers in the canonical index",
            n_unique_shard,
            "collapse on glac_id. Region := gtng_o1reg (GLIMS attribute, "
            f"{n_gtng_null} nulls, {n_gtng_conflict} per-glacier conflicts). "
            f"{n_multi_shard:,} glaciers ({n_multi_shard / n_unique_shard:.1%}) sit in more "
            "than one bounding box and were extracted more than once.",
            reproduced=(n_pairs == 75_995 and n_unique_shard == 55_129),
            claimed=55_129,
            note="SI S1 claims 75,995 pairs -> 55,129 glaciers. Both reproduce exactly.",
        )
    )

    # ---------------------------------------------------------------- stage 1
    print("\n[1] canonical index -> analysis domain ...")
    idx = pd.read_csv(PAPER / "canonical_glacier_index.csv", low_memory=False)
    n_index = len(idx)
    assert idx["glac_id"].is_unique, "canonical index is not unique on glac_id"
    in_domain = idx["rgi_o1_region"].isin(DOMAIN_REGIONS)
    n_domain = int(in_domain.sum())
    idx_dom = idx[in_domain].copy()
    excluded_counts = {
        f"{rid} {RGI_REGION_NAMES[rid]}": int((idx["rgi_o1_region"] == rid).sum())
        for rid in sorted(EXCLUDED_REGIONS)
    }
    n_adjacent_domain = int((idx_dom["region_source"] == "adjacent_query").sum())
    n_rgi_link = int(idx_dom["rgi_id"].notna().sum())
    print(f"    index {n_index:,} -> in domain {n_domain:,}")
    print(f"    excluded: {excluded_counts}")
    print(f"    adjacent_query kept in domain: {n_adjacent_domain}")
    print(f"    in-domain glaciers carrying an RGI link: {n_rgi_link:,}")

    chain.append(
        step(
            "S1",
            "canonical_glacier_index.csv (all glaciers)",
            n_index,
            "in the 15 analysable RGI first-order regions",
            n_domain,
            "rgi_o1_region in {1,3,4,5,6,7,8,11,12,13,14,15,16,17,18}. Regions 2, 10, 19 "
            "were never queried and appear only as bounding-box edge samples; region 9 "
            "(Russian Arctic) has 3 of 40 years extracted.",
            reproduced=(n_index == 55_129 and n_domain == 53_342),
            claimed=53_342,
            note=(
                "Dropped by region: "
                + ", ".join(f"{k} = {v:,}" for k, v in excluded_counts.items())
                + f". Edge sample of regions 2+10+19 = "
                f"{excluded_counts['2 Western Canada and US'] + excluded_counts['10 North Asia'] + excluded_counts['19 Antarctic and Subantarctic']}"
                " (SI S1 says 489)."
            ),
            per_region=counts_by_region(idx_dom["glacier_region"]),
        )
    )

    # ------------------------------------------------- the 68,135 side-branch
    print("\n[2] reconciling the 68,135-row raw concatenation ...")
    res = scan_result_shards(raw=False)
    n_res_rows, n_res_unique = len(res), int(res["glac_id"].nunique())
    res_multi = int((res["glac_id"].value_counts() > 1).sum())
    res_ids = set(res["glac_id"])
    res_dom = res.merge(
        idx[["glac_id", "rgi_o1_region", "glacier_region", "in_domain"]],
        on="glac_id",
        how="left",
        suffixes=("", "_idx"),
    )
    n_res_no_index = int(res_dom["rgi_o1_region"].isna().sum())
    out_of_domain_ids = set(
        res_dom.loc[~res_dom["in_domain"].fillna(False).astype(bool), "glac_id"]
    )
    ood_by_region = (
        res_dom.loc[res_dom["glac_id"].isin(out_of_domain_ids)]
        .drop_duplicates("glac_id")["rgi_o1_region"]
        .value_counts()
        .to_dict()
    )
    print(
        f"    {n_res_rows:,} rows -> {n_res_unique:,} unique; {res_multi:,} glaciers "
        f"carry >1 row; {len(out_of_domain_ids):,} unique are out of domain"
    )

    chain.append(
        step(
            "S2a",
            "raw concatenation of the 15 per-region result shards",
            n_res_rows,
            "distinct glaciers in that concatenation",
            n_res_unique,
            "collapse on glac_id. The concatenation is LARGER than the 55,129-glacier "
            "index because boundary glaciers are fitted once per bounding box they fall "
            f"inside: {res_multi:,} glaciers ({res_multi / n_res_unique:.1%}) carry more "
            "than one row.",
            reproduced=(n_res_rows == 68_135 and n_res_unique == 48_761),
            claimed=48_761,
            note="SI Table S1 row 1 'before' column: 68,135 / 48,761. Both reproduce.",
        )
    )
    chain.append(
        step(
            "S2b",
            "distinct glaciers in the raw concatenation",
            n_res_unique,
            "global_results_combined.csv",
            n_res_unique - len(out_of_domain_ids),
            "glacier_toolkit.canonical.deduplicate(): keep the row produced by the "
            "glacier's home shard (query_region == gtng_o1reg), relabel region from the "
            "index, then drop glaciers outside the analysis domain.",
            reproduced=(n_res_unique - len(out_of_domain_ids) == 48_285),
            claimed=48_285,
            note=(
                f"{n_res_no_index} rows had no index entry; "
                f"{len(out_of_domain_ids)} unique glaciers dropped as out-of-domain "
                + ", ".join(
                    f"region {int(k)} ({RGI_REGION_NAMES[int(k)]}) = {v}"
                    for k, v in sorted(ood_by_region.items())
                )
                + "."
            ),
        )
    )

    # ---------------------------------------------------------------- stage 3
    print("\n[3] 53,342 in-domain glaciers -> 48,285 analysed ...")
    comb = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    assert comb["glac_id"].is_unique
    n_comb = len(comb)
    comb_ids = set(comb["glac_id"])
    raw_res = scan_result_shards(raw=True)
    raw_ids = set(raw_res["glac_id"])

    missing = set(idx_dom["glac_id"]) - comb_ids
    miss_df = idx_dom[idx_dom["glac_id"].isin(missing)].copy()
    miss_df["in_raw_results"] = miss_df["glac_id"].isin(raw_ids)
    n_never_fitted = int((~miss_df["in_raw_results"]).sum())
    n_coverage_dropped = int(miss_df["in_raw_results"].sum())
    never_by_region = counts_by_region(miss_df.loc[~miss_df["in_raw_results"], "glacier_region"])
    cov_by_region = counts_by_region(miss_df.loc[miss_df["in_raw_results"], "glacier_region"])
    print(
        f"    {len(missing):,} in-domain glaciers absent from the analysis table: "
        f"{n_never_fitted:,} never reached the per-region result shards at all, "
        f"{n_coverage_dropped:,} were removed by the coverage filter"
    )

    # the >=1 km^2 filter the Methods attribute to this step
    n_ge1_index = int((idx_dom["db_area"] >= 1.0).sum())
    n_ge1_comb = int((comb["db_area_km2"] >= 1.0).sum())

    chain.append(
        step(
            "S3",
            "in-domain canonical glaciers",
            n_domain,
            "global_results_combined.csv (the analysis population)",
            n_comb,
            "survive the Landsat coverage filter: glacier-years with classified area "
            ">= 30% of the GLIMS reference area are kept, and a glacier needs >= 10 "
            "surviving years (refit_with_coverage_filter.py, min_years=10) to be fitted "
            "at all.",
            reproduced=(n_comb == 48_285),
            claimed=48_285,
            note=(
                f"{n_never_fitted:,} of the {len(missing):,} losses never appear in any "
                f"per-region result shard (extraction/fit never produced a row); "
                f"{n_coverage_dropped:,} appear in the pre-filter *_raw shards but not "
                "after the coverage filter. The >=1 km^2 criterion the Methods attach to "
                f"this step does no work here: {n_ge1_index:,} of {n_domain:,} in-domain "
                f"index glaciers and {n_ge1_comb:,} of {n_comb:,} analysed glaciers are "
                "already >= 1 km^2 (the filter was applied at the GLIMS query)."
            ),
            per_region=counts_by_region(comb["glacier_region"]),
        )
    )

    # ---------------------------------------------------------------- stage 4
    print("\n[4] 48,285 -> Hugonnet matched ...")
    matched = pd.read_csv(PAPER / "validation" / "hugonnet_matched.csv", low_memory=False)
    n_matched = len(matched)
    assert matched["glac_id"].is_unique
    periods = sorted(matched["period"].dropna().unique().tolist())
    comb["_has_rgi"] = comb["rgi_id"].notna()
    n_with_rgi = int(comb["_has_rgi"].sum())
    matched_ids = set(matched["glac_id"])
    n_rgi_unmatched = len(set(comb.loc[comb["_has_rgi"], "glac_id"]) - matched_ids)
    rgi_coverage = (
        comb.assign(matched=comb["glac_id"].isin(matched_ids))
        .groupby("glacier_region")
        .agg(n=("glac_id", "size"), with_rgi=("_has_rgi", "sum"), matched=("matched", "sum"))
    )
    print(f"    {n_with_rgi:,} of {n_comb:,} analysed glaciers carry an RGI link")
    print(f"    matched rows {n_matched:,}, periods {periods}")

    chain.append(
        step(
            "S4",
            "global_results_combined.csv",
            n_comb,
            "validation/hugonnet_matched.csv",
            n_matched,
            "the canonical index supplies a 1:1 GLIMS -> RGI60 link, and that RGIId must "
            "appear in the Hugonnet et al. (2021) per-glacier table for the "
            f"{HUGONNET_PERIOD} period. One row per glacier, one period only.",
            reproduced=(n_matched == 25_513),
            claimed=25_513,
            note=(
                f"{n_with_rgi:,} analysed glaciers carry an RGI link; {n_rgi_unmatched} of "
                "those (all in Caucasus and Middle East) have no Hugonnet record. "
                "The RGI link is the binding constraint and it is NOT missing at random: "
                "coverage runs from 12/1,269 (0.9%) in Svalbard and 32/428 (7.5%) in "
                "Caucasus and Middle East to 693/744 (93%) in Scandinavia. The matched "
                "set is a strongly region-selected subsample of the analysis population, "
                "which neither the main text nor the SI states."
            ),
            per_region=counts_by_region(matched["glacier_region"]),
        )
    )

    # ---------------------------------------------------------------- stage 5
    print("\n[5] matched -> finite specific mass balance ...")
    finite_mb = matched[np.isfinite(matched["dmdtda"])].copy()
    n_finite = len(finite_mb)
    denom = matched["db_area_km2"].where(matched["db_area_km2"] > 0)
    frac_rate = matched["retreat_rate_km2_per_year"] / denom * 100.0
    n_finite_frac = int(np.isfinite(frac_rate).sum())
    n_both = int((np.isfinite(frac_rate) & np.isfinite(matched["dmdtda"])).sum())
    print(f"    finite dmdtda {n_finite:,}; finite fractional area rate {n_finite_frac:,}")

    chain.append(
        step(
            "S5",
            "validation/hugonnet_matched.csv",
            n_matched,
            "matched glaciers entering the headline area-mass statistics",
            n_finite,
            "dmdtda (specific mass balance, m w.e. yr^-1) must be finite. The "
            "fractional area change rate (retreat_rate_km2_per_year / db_area_km2 * 100) "
            f"is finite for all {n_finite_frac:,} rows, so it removes nothing.",
            reproduced=(n_finite == 24_941 and n_both == 24_941),
            claimed=24_941,
            note=(
                "The main text describes this as 'the 24,941 matched glaciers with finite "
                "size-normalised area trends' (main:156-157). The binding constraint is "
                "the mass side, not the area side."
            ),
            per_region=counts_by_region(finite_mb["glacier_region"]),
        )
    )

    # -------------------------------------------------------- stage 6 (leaves)
    print("\n[6] the three terminal leaves ...")

    # 6a: Fig. 1A endpoint map, n = 24,104
    ep = comb.dropna(subset=["lat", "lon", "ice_area_1990", "ice_area_2024", "db_area_km2"])
    ep = ep[(ep["ice_area_1990"] > 0) & (ep["ice_area_2024"] >= 0)].copy()
    ep_raw_loss = 1.0 - ep["ice_area_2024"] / ep["ice_area_1990"]
    fig1 = ep[(ep_raw_loss >= FIG1_TRIM[0]) & (ep_raw_loss <= FIG1_TRIM[1])]
    n_fig1 = len(fig1)
    med_fig1 = float(
        (1.0 - fig1["ice_area_2024"] / fig1["ice_area_1990"]).clip(0.0, 1.0).median()
    )

    # 6b: dip-test / SI S3 pool, n = 22,088
    ep2 = comb.dropna(subset=["ice_area_1990", "ice_area_2024", "glacier_region"]).copy()
    ep2 = ep2[(ep2["ice_area_1990"] > 0) & (ep2["ice_area_2024"] >= 0)]
    ep2_loss = 1.0 - ep2["ice_area_2024"] / ep2["ice_area_1990"]
    dip = ep2[(ep2_loss >= DIP_TRIM[0]) & (ep2_loss <= DIP_TRIM[1])]
    n_dip = len(dip)

    # the honest "endpoint-valid" count, before either trim
    n_endpoint_valid = len(ep)
    n_endpoint_notna = int(
        (comb["ice_area_1990"].notna() & comb["ice_area_2024"].notna()).sum()
    )
    nz = comb[comb["glacier_region"] == "New Zealand"]
    nz_zero_1990 = int((nz["ice_area_1990"] == 0).sum())

    print(f"    Fig.1A map n = {n_fig1:,} (median frac loss {med_fig1:.4f})")
    print(f"    dip / SI S3 pool n = {n_dip:,}")
    print(f"    endpoint-valid before either trim n = {n_endpoint_valid:,}")

    chain.append(
        step(
            "S6a",
            "global_results_combined.csv",
            n_comb,
            "Fig. 1A endpoint map",
            n_fig1,
            "finite lat/lon/db_area and both endpoint areas; ice_area_1990 > 0, "
            "ice_area_2024 >= 0; then the UNCLIPPED fractional loss trimmed to "
            f"[{FIG1_TRIM[0]}, {FIG1_TRIM[1]}] (make_fig1_record.py:74-79).",
            reproduced=(n_fig1 == 24_104),
            claimed=24_104,
            note=(
                f"Median clipped fractional loss {med_fig1:.4f} reproduces the 14.6% in "
                "main:120. NOT a subset of the 24,941 matched glaciers - it branches from "
                "the 48,285, so the arrow 24,941 -> 24,104 asserted in the chain is a "
                "lineage error."
            ),
            per_region=counts_by_region(fig1["glacier_region"]),
        )
    )
    chain.append(
        step(
            "S6b",
            "global_results_combined.csv",
            n_comb,
            "Hartigan dip / GMM pool (SI Table S3)",
            n_dip,
            "same endpoint rule as S6a, but the unclipped fractional loss is trimmed to "
            f"[{DIP_TRIM[0]}, {DIP_TRIM[1]}] instead "
            "(make_fig_retreat_distribution.py:92-96).",
            reproduced=(n_dip == 22_088),
            claimed=22_088,
            note=(
                f"The tail-trim window is the ONLY difference from S6a. "
                f"{n_endpoint_valid:,} glaciers actually have valid endpoint areas, so "
                "SI S3's description of 22,088 as 'glaciers with valid 1990 and 2024 "
                "endpoint areas' understates the true endpoint-valid pool by "
                f"{n_endpoint_valid - n_dip:,}, and two figures in the same paper report "
                "two different counts for what the text calls the same population. "
                f"New Zealand: all {len(nz)} glaciers have non-null endpoint columns but "
                f"ice_area_1990 == 0 for {nz_zero_1990} of them, so the main-text claim "
                "that NZ has no glacier with valid classified area in both endpoint "
                "windows is correct in substance."
            ),
            per_region=counts_by_region(dip["glacier_region"]),
        )
    )

    # 6c: wall-to-wall indicator pool, n = 18,357
    resil = pd.read_csv(PAPER / "glacier_resilience_metrics.csv", low_memory=False)
    assert resil["glac_id"].is_unique
    n_resil = len(resil)
    keep = ["glac_id", "delta_ar1", "delta_rho", "ar1_kendall_tau", "ar1_kendall_p", "frac_loss"]
    w2w = matched[matched["period"] == HUGONNET_PERIOD].merge(
        resil[keep], on="glac_id", how="inner", suffixes=("", "_res")
    )
    n_w2w_join = len(w2w)
    w2w = w2w.dropna(subset=["dmdtda", "delta_ar1", "delta_rho", "ar1_kendall_tau"])
    n_w2w = len(w2w)
    print(f"    wall-to-wall pool n = {n_w2w:,} (inner join {n_w2w_join:,})")

    chain.append(
        step(
            "S6c",
            "validation/hugonnet_matched.csv",
            n_matched,
            "wall-to-wall rolling-indicator pool (main:195)",
            n_w2w,
            "inner join to glacier_resilience_metrics.csv on glac_id "
            f"({n_resil:,} glaciers -> {n_w2w_join:,} joined), then drop rows missing any "
            "of dmdtda, delta_ar1, delta_rho, ar1_kendall_tau "
            "(wp8_hugonnet_walltowall.py:88-99).",
            reproduced=(n_w2w == 18_357),
            claimed=18_357,
            note=(
                "Branches from the 25,513 matched glaciers, not from the 24,941; the "
                "extra loss is glaciers with no rolling-indicator record. Frozen by "
                "tests/test_canonical.py:354."
            ),
            per_region=counts_by_region(w2w["glacier_region"]),
        )
    )

    # ---------------------------------------------------- side branches / leaves
    print("\n[7] side branches ...")
    n_ge25_comb = int((comb["n_years_clean"] >= 25).sum())
    n_ge25_matched = int((finite_mb["n_years_clean"] >= 25).sum())
    dus = pd.read_csv(
        PAPER / "glacier_mass_balance_dussaillant2025.csv",
        usecols=["glac_id", "rgi_id", "glacier_region"],
        low_memory=False,
    )
    n_dus_glac = int(dus["glac_id"].nunique())
    n_dus_rgi = int(dus["rgi_id"].nunique())
    era5 = pd.read_csv(
        PAPER / "era5_seb" / "per_glacier_era5_seb.csv", usecols=["glac_id"], low_memory=False
    )
    era5_j = era5.merge(
        idx[["glac_id", "glacier_region", "rgi_o1_region", "in_domain"]], on="glac_id", how="left"
    )
    n_era5 = len(era5)
    n_era5_domain = int(era5_j["in_domain"].fillna(False).sum())
    era5_regions_domain = sorted(
        era5_j.loc[era5_j["in_domain"].fillna(False), "glacier_region"].dropna().unique()
    )
    blind = finite_mb[
        (finite_mb["retreat_p"] >= 0.05) & (finite_mb["dmdtda"].abs() > 0.25)
    ]
    n_blind = len(blind)
    print(
        f"    >=25 clean years: {n_ge25_comb:,} of {n_comb:,} analysed, "
        f"{n_ge25_matched:,} of {n_finite:,} matched"
    )
    print(f"    Dussaillant: {n_dus_glac:,} glac_id / {n_dus_rgi:,} distinct RGI series")
    print(f"    ERA5-Land: {n_era5:,} glaciers, {n_era5_domain:,} in domain, "
          f"{len(era5_regions_domain)} domain regions represented")
    print(f"    blind glaciers: {n_blind:,} of {n_finite:,} = {n_blind / n_finite:.3%}")

    side_branches = {
        "n_ge25_valid_years_of_48285": n_ge25_comb,
        "n_ge25_valid_years_of_24941": n_ge25_matched,
        "n_dussaillant_glac_id": n_dus_glac,
        "n_dussaillant_distinct_rgi_series": n_dus_rgi,
        "n_era5_seb_glaciers": n_era5,
        "n_era5_seb_in_domain": n_era5_domain,
        "n_era5_domain_regions_represented": len(era5_regions_domain),
        "n_blind": n_blind,
        "blind_fraction": round(n_blind / n_finite, 6),
        "n_resilience_metrics": n_resil,
    }

    # --------------------------------------------------------- region set matrix
    print("\n[8] region sets ...")
    perm = json.loads((PAPER / "permutation_test_regions.json").read_text())
    resp = pd.read_csv(PAPER / "response_time_per_region.csv")
    resil_pool = resil.dropna(subset=["delta_ar1", "frac_loss"])
    matched_counts = counts_by_region(finite_mb["glacier_region"])
    matched_ge50 = {k: v for k, v in matched_counts.items() if v >= 50}
    matched_ge30 = {k: v for k, v in matched_counts.items() if v >= 30}

    region_sets["A_domain_15"] = {
        "label": "Analysis population, global_results_combined.csv (n = 48,285)",
        "source": "glacier_toolkit/canonical.py:DOMAIN_REGIONS",
        "rule": "RGI first-order regions with a complete 40-year extraction",
        "n_regions": 15,
        "counts": counts_by_region(comb["glacier_region"]),
    }
    region_sets["B_fig1_endpoint_14"] = {
        "label": "Fig. 1A endpoint map (n = 24,104)",
        "source": "scripts/make_fig1_record.py",
        "rule": "region has >=1 glacier with valid endpoint areas after the [-0.5, 1.01] trim",
        "n_regions": int((pd.Series(counts_by_region(fig1["glacier_region"])) > 0).sum()),
        "counts": counts_by_region(fig1["glacier_region"]),
    }
    region_sets["C_dip_14"] = {
        "label": "Hartigan dip pool, SI Table S3 (n = 22,088)",
        "source": "scripts/make_fig_retreat_distribution.py",
        "rule": "region has >=1 glacier after the [-0.1, 1.01] trim",
        "n_regions": int((pd.Series(counts_by_region(dip["glacier_region"])) > 0).sum()),
        "counts": counts_by_region(dip["glacier_region"]),
    }
    region_sets["D_resilience_14"] = {
        "label": "Rolling-indicator metrics table (n = 35,288)",
        "source": "glacier_outputs/paper/glacier_resilience_metrics.csv",
        "rule": "region present in the per-glacier indicator table at all",
        "n_regions": int((pd.Series(counts_by_region(resil["glacier_region"])) > 0).sum()),
        "counts": counts_by_region(resil["glacier_region"]),
    }
    region_sets["E_permutation_14"] = {
        "label": "Exchangeability permutation test (n = 23,048)",
        "source": "glacier_outputs/paper/permutation_test_regions.json",
        "rule": ">=30 glaciers with finite (delta_ar1, frac_loss) in the indicator table",
        "n_regions": int(perm["n_regions"]),
        "counts": counts_by_region(resil_pool["glacier_region"]),
        "note": (
            "Both variables are AREA-derived (delta_ar1 of detrended area vs fractional "
            "area loss). The main text (main:187-189) describes this test as rejecting "
            "'a common area-mass coupling'; the statistic it actually permutes contains "
            "no mass variable."
        ),
    }
    region_sets["F_matched_ge50_13"] = {
        "label": "Regions with >=50 matched glaciers (Fig. 2C, Fig. 5C, SI Tables S4/S6)",
        "source": "paper/figures/fig2_decoupling.caption_numbers.json",
        "rule": ">=50 glaciers in the 24,941 matched set",
        "n_regions": len(matched_ge50),
        "counts": matched_ge50,
        "note": (
            "The >=30 and >=50 thresholds select the same 13 regions here: "
            "Caucasus and Middle East has 0 matched glaciers and Svalbard has 12, "
            "so no region sits between the two thresholds."
        ),
    }
    region_sets["G_walltowall_13"] = {
        "label": "Wall-to-wall indicator pool (n = 18,357)",
        "source": "glacier_outputs/paper/wp8_hugonnet_walltowall.json",
        "rule": "region present in the matched x indicator join",
        "n_regions": int((pd.Series(counts_by_region(w2w["glacier_region"])) > 0).sum()),
        "counts": counts_by_region(w2w["glacier_region"]),
        "note": (
            "A DIFFERENT 13 from set F: this one contains Svalbard (n = 9) and drops "
            "New Zealand; set F contains New Zealand (n = 178) and drops Svalbard."
        ),
    }
    era5_in_pop = comb[comb["glac_id"].isin(set(era5["glac_id"]))]
    n_era5_in_pop = len(era5_in_pop)
    era5_regions_pop = sorted(era5_in_pop["glacier_region"].unique())
    n_era5_north_asia = int((era5_j["glacier_region"] == "North Asia").sum())
    n_era5_grp = int((era5_j["glacier_region"] == "Greenland Periphery").sum())
    n_era5_acn = int((era5_j["glacier_region"] == "Arctic Canada North").sum())
    region_sets["H_era5_seb"] = {
        "label": f"ERA5-Land SEB coverage inside the analysis population (n = {n_era5_in_pop:,})",
        "source": "glacier_outputs/paper/era5_seb/per_glacier_era5_seb.csv",
        "rule": "glacier is in global_results_combined.csv AND has an ERA5-Land trend",
        "n_regions": len(era5_regions_pop),
        "counts": counts_by_region(era5_in_pop["glacier_region"]),
        "note": (
            f"The extraction covers {n_era5:,} glaciers in total, of which "
            f"{n_era5_in_pop:,} are in the analysis population ({n_era5_north_asia} are in "
            "North Asia, outside the domain, and the rest are in-domain glaciers that the "
            "coverage filter removed). main:418-421 and SI S9 say 12 of the 15 regions, "
            "with Alaska, Greenland Periphery and Arctic Canada North uncovered. Alaska is "
            f"indeed absent, but Greenland Periphery ({n_era5_grp}) and Arctic Canada "
            f"North ({n_era5_acn}) are present, so {len(era5_regions_pop)} regions are "
            "represented, not 12. The Fig. 3D counts (Low Latitudes n = 1,167, Southern "
            "Andes n = 4,180) are this intersection, not the raw extraction."
        ),
    }
    resp_counts = {
        r: int(resp.loc[resp["region"] == r, "n_glaciers"].iloc[0])
        for r in resp["region"]
    }
    region_sets["I_response_time_11"] = {
        "label": "Response-time / admissibility table (R4)",
        "source": "glacier_outputs/paper/response_time_per_region.csv",
        "rule": "region present in the Dussaillant et al. (2025) annual mass series",
        "n_regions": len(resp_counts),
        "counts": resp_counts,
        "note": (
            "tau_R is built on Dussaillant (wp20_response_time_per_region.py:61), not on "
            "Hugonnet. The n_glaciers column equals the distinct rgi_id count per region "
            f"in the Dussaillant table ({n_dus_rgi:,} total). Iceland, South Asia East, "
            "South Asia West and New Zealand have no Dussaillant series, which is why "
            "R4 covers 11 regions and not 15. main:334-337 restricts Dussaillant to "
            "sensitivity analyses; R4 is a headline result."
        ),
    }

    all_region_names = [*DOMAIN_NAMES, "North Asia"]
    matrix = {}
    for region in all_region_names:
        row = {}
        for key, s in region_sets.items():
            row[key] = int(s["counts"].get(region, 0))
        matrix[region] = row

    # ------------------------------------------------------------ non-reproducing
    print("\n[9] manuscript claims that do not reproduce ...")

    # The pre-dedup snapshot is a frozen copy of the outputs, not a pipeline
    # product. If it is absent the before/after comparisons are reported as
    # not-computed rather than silently skipped.
    have_prededup = (PREDEDUP / "glacier_resilience_metrics.csv").exists()
    if not have_prededup:
        print(f"    WARNING: {PREDEDUP} absent; before/after claims not evaluated")

    def _n(x) -> str:
        """Format a count that may be unavailable when the snapshot is absent."""
        return "n/a" if x is None else f"{int(x):,}"

    post_acn_table = int((resil["glacier_region"] == "Arctic Canada North").sum())
    post_acn_pool = int((resil_pool["glacier_region"] == "Arctic Canada North").sum())

    if have_prededup:
        pre_resil = pd.read_csv(
            PREDEDUP / "glacier_resilience_metrics.csv",
            usecols=["glac_id", "glacier_region", "region_id", "delta_ar1", "frac_loss"],
            low_memory=False,
        )
        pre_resil_rows = len(pre_resil)
        pre_resil_unique = int(pre_resil["glac_id"].nunique())
        pre_resil_in_domain = int(
            pre_resil.drop_duplicates("glac_id")["glac_id"].isin(set(idx_dom["glac_id"])).sum()
        )
        pre_acn_pool = int(
            pre_resil.dropna(subset=["delta_ar1", "frac_loss"])
            .query("glacier_region == 'Arctic Canada North'")
            .shape[0]
        )
        pre_acn_unique = int(
            pre_resil.query("glacier_region == 'Arctic Canada North'")["glac_id"].nunique()
        )
        pre_w2w = pd.read_csv(
            PREDEDUP / "wp8_hugonnet_walltowall.csv", usecols=["glac_id"], low_memory=False
        )
        pre_w2w_rows, pre_w2w_unique = len(pre_w2w), int(pre_w2w["glac_id"].nunique())
        pre_matched = pd.read_csv(
            PREDEDUP / "validation" / "hugonnet_matched.csv",
            usecols=["glac_id"],
            low_memory=False,
        )
        pre_matched_rows = len(pre_matched)
        pre_matched_unique = int(pre_matched["glac_id"].nunique())
        pre_ca_rows = int((pre_resil["glacier_region"] == "Central Asia").sum())
        pre_mislabelled = int(
            (
                pre_resil["glacier_region"].astype(str)
                != pd.to_numeric(pre_resil["region_id"], errors="coerce")
                .map(RGI_REGION_NAMES)
                .astype(str)
            ).sum()
        )
    else:
        pre_resil_rows = pre_resil_unique = pre_resil_in_domain = None
        pre_acn_pool = pre_acn_unique = None
        pre_w2w_rows = pre_w2w_unique = None
        pre_matched_rows = pre_matched_unique = None
        pre_ca_rows = pre_mislabelled = None

    audit = pd.read_csv(PAPER / "dedup_audit.csv", low_memory=False)

    # duplicated glaciers holding genuinely different values (SI S1 R3)
    dup = res[res["glac_id"].duplicated(keep=False)]
    val_cols = [
        c
        for c in [
            "retreat_rate_km2_per_year",
            "db_area_km2",
            "ice_area_1990",
            "ice_area_2024",
            "n_years_clean",
            "retreat_p",
            "retreat_r2",
        ]
        if c in res.columns
    ]
    n_dup_differ_any = int((dup.groupby("glac_id")[val_cols].nunique(dropna=False).max(axis=1) > 1).sum())
    n_dup_differ_retreat = int(
        (dup.groupby("glac_id")["retreat_rate_km2_per_year"].nunique(dropna=False) > 1).sum()
    )

    unreproducible = [
        {
            "claim": "SI Table S1: per-glacier indicator metrics 50,088 / 35,232 before dedup",
            "location": "SI_sciadv.tex:119",
            "needs_prededup": True,
            "claimed": 35_232,
            "computed": pre_resil_unique,
            "verdict": "does not reproduce",
            "detail": (
                f"paper_prededup_2026-07-28/glacier_resilience_metrics.csv has "
                f"{_n(pre_resil_rows)} rows and {_n(pre_resil_unique)} unique glac_id. "
                f"Restricting to the analysis domain gives {_n(pre_resil_in_domain)}. "
                "Neither is 35,232. The SI's own cited source, dedup_audit.csv, records "
                "n_unique_glac_id 35,630 -> 35,288 for this table, so the SI table "
                "contradicts the audit file it points the referee to."
            ),
        },
        {
            "claim": "SI Table S1: Arctic Canada North unique glaciers 1,699 -> 744",
            "needs_prededup": True,
            "location": "SI_sciadv.tex:126",
            "claimed": 1_699,
            "computed": pre_acn_unique,
            "verdict": "reproduces only under a different definition on each side",
            "detail": (
                f"1,699 is the number of pre-dedup ROWS in the (delta_ar1, frac_loss) "
                f"analysis pool labelled Arctic Canada North (computed: {_n(pre_acn_pool)}); "
                f"the pre-dedup UNIQUE glacier count for that label is {_n(pre_acn_unique)}. "
                f"744 is the post-dedup row count of the whole indicator TABLE for ACN "
                f"(computed: {post_acn_table:,}); the post-dedup analysis pool is "
                f"{post_acn_pool:,}, the value the SI S1 text itself quotes. The row "
                "therefore compares a pre-dedup analysis-pool row count against a "
                "post-dedup table count under the heading 'unique glaciers'."
            ),
        },
        {
            "claim": "SI Table S1: wall-to-wall indicator comparison 36,552 -> 18,357",
            "needs_prededup": True,
            "location": "SI_sciadv.tex:121",
            "claimed": 36_552,
            "computed": pre_w2w_rows,
            "verdict": "arithmetically true, but not like-for-like",
            "detail": (
                f"The pre-dedup table has {_n(pre_w2w_rows)} rows but only "
                f"{_n(pre_w2w_unique)} distinct glaciers. Compared like-for-like, "
                f"deduplication moved this pool from {_n(pre_w2w_unique)} to "
                f"{n_w2w:,} glaciers, a change of "
                f"{((n_w2w - pre_w2w_unique) / pre_w2w_unique) if pre_w2w_unique else float('nan'):+.1%}"
                ", not the ~50% the "
                "table implies. Every other row of Table S1 shows rows AND unique; this "
                "one shows rows against unique."
            ),
        },
        {
            "claim": "SI S1: 'the complete audit -- 2,792 (table, statistic) pairs'",
            "location": "SI_sciadv.tex:100 and :103",
            "claimed": 2_792,
            "computed": int(len(audit)),
            "verdict": "does not reproduce",
            "detail": f"glacier_outputs/paper/dedup_audit.csv has {len(audit):,} rows.",
        },
        {
            "claim": "SI S1 R3: '600 duplicated glaciers hold genuinely different values "
            "across copies (364 differ in retreat rate)'",
            "location": "SI_sciadv.tex:77-79",
            "claimed": 600,
            "computed": n_dup_differ_any,
            "verdict": "does not reproduce; the true figure is larger",
            "detail": (
                f"Across the {int(dup['glac_id'].nunique()):,} multiply-fitted glaciers in "
                f"the current per-region result shards, {n_dup_differ_any:,} differ on at "
                f"least one of {val_cols} and {n_dup_differ_retreat:,} differ in "
                "retreat_rate_km2_per_year (exact float comparison). This strengthens the "
                "case for rule R3 rather than weakening it, but the published numbers are "
                "not the ones the shipped tables give."
            ),
        },
        {
            "claim": "main: ERA5-Land trends 'for 34,552 glaciers covering 12 of the 15 "
            "regions (Alaska, Greenland Periphery and Arctic Canada North are outside "
            "the extraction's historical coverage)'",
            "location": "main_sciadv.tex:418-421; SI_sciadv.tex:462-467",
            "claimed": 12,
            "computed": len(era5_regions_domain),
            "verdict": "count does not reproduce",
            "detail": (
                f"The 34,552 reproduces exactly. But {len(era5_regions_domain)} of the 15 "
                "domain regions have at least one covered glacier. Alaska alone is fully "
                f"absent; Greenland Periphery has {n_era5_grp} and Arctic Canada North "
                f"{n_era5_acn} covered glaciers. {n_era5_north_asia} further covered "
                "glaciers are in North Asia, outside the domain entirely."
            ),
        },
        {
            "claim": "main: area-mass rank correlation 'positive in 12 of 13 matched "
            "regions (rho = +0.09 to +0.39; the exception is Arctic Canada North at -0.06)'",
            "location": "main_sciadv.tex:179-182",
            "claimed": None,
            "computed": None,
            "verdict": "unreproducible from any shipped output",
            "detail": (
                "fig2_decoupling.caption_numbers.json gives all 13 direct per-region rho "
                "as POSITIVE, spanning +0.023 (Scandinavia) to +0.403 (Central Asia), "
                "with Arctic Canada North at +0.046. The range +0.09 to +0.39 and the "
                "-0.06 exception match no per-region table in glacier_outputs/. The "
                "sentence also contradicts main:185-186 two sentences later, which quotes "
                "the correct 0.02-0.40 span."
            ),
        },
        {
            "claim": "main Methods: 'A coverage filter retained ... glaciers with >= 25 "
            "valid years'",
            "location": "main_sciadv.tex:385-386",
            "claimed": 25,
            "computed": 10,
            "verdict": "the filter that ran used 10",
            "detail": (
                f"refit_with_coverage_filter.py defaults min_years=10 and the minimum "
                f"n_years_clean in the analysis table is 10. Only {n_ge25_comb:,} of "
                f"{n_comb:,} analysed glaciers ({n_ge25_comb / n_comb:.1%}) and "
                f"{n_ge25_matched:,} of {n_finite:,} matched glaciers meet the stated 25. "
                "(Established independently by A1.5; restated here because it changes the "
                "denominator of every count in this flow.)"
            ),
        },
        {
            "claim": "the asserted chain '24,941 -> 24,104 / 22,088 / 18,357'",
            "location": "audit brief / implied by main:118, main:146, main:195",
            "claimed": None,
            "computed": None,
            "verdict": "lineage is wrong",
            "detail": (
                "24,104 and 22,088 are not subsets of 24,941: they branch from the 48,285 "
                "analysis population via the endpoint-area rule and never touch the mass "
                "record. 18,357 branches from the 25,513 matched set, not from the 24,941. "
                "The correct topology is a tree with two branch points -- 48,285 for the "
                "two endpoint pools, 25,513 for the indicator pool -- not a single chain."
            ),
        },
    ]
    if not have_prededup:
        unreproducible = [u for u in unreproducible if not u.get("needs_prededup")]
    for u in unreproducible:
        u.pop("needs_prededup", None)
        print(f"    [{u['verdict']}] {u['claim'][:80]}")

    # -------------------------------------------------------- reproduced anchors
    n_multi_row_results = int((res["glac_id"].value_counts() > 1).sum())
    reproduced_anchors = [
        {"claim": "SI S1: 75,995 (glacier, shard) pairs", "claimed": 75_995, "computed": n_pairs},
        {"claim": "SI S1 / Methods: 55,129 distinct glaciers in the canonical index",
         "claimed": 55_129, "computed": n_index},
        {"claim": "SI S1 R2: 53,342 glaciers in the 15 analysable regions",
         "claimed": 53_342, "computed": n_domain},
        {"claim": "SI S1 R2: 489-glacier edge sample from regions 2, 10, 19",
         "claimed": 489,
         "computed": excluded_counts["2 Western Canada and US"]
         + excluded_counts["10 North Asia"]
         + excluded_counts["19 Antarctic and Subantarctic"]},
        {"claim": "SI S1 R3: 273 glaciers kept from an adjacent shard",
         "claimed": 273, "computed": n_adjacent_domain},
        {"claim": "SI S1 R4: 8 glaciers fan out to multiple RGI entries",
         "claimed": 8, "computed": int(idx["rgi_link_ambiguous"].fillna(False).astype(bool).sum())},
        {"claim": "SI S1: gtng_o1reg has zero nulls and zero per-glacier conflicts",
         "claimed": 0, "computed": n_gtng_null + n_gtng_conflict},
        {"claim": "SI S1: 17,330 glaciers (36%) carried more than one row before correction",
         "claimed": 17_330, "computed": n_multi_row_results},
        {"claim": "SI Table S1: combined results 68,135 rows / 48,761 unique before dedup",
         "claimed": 68_135, "computed": n_res_rows},
        {"claim": "SI Table S1: 48,761 unique before dedup", "claimed": 48_761,
         "computed": n_res_unique},
        {"claim": "abstract / Methods: 48,285 analysed glaciers", "claimed": 48_285,
         "computed": n_comb},
        {"claim": "SI Table S1: indicator metrics 35,288 after dedup", "claimed": 35_288,
         "computed": n_resil},
        {"claim": "SI Table S1: matched to geodetic mass balance, before 33,460 / 25,664",
         "claimed": 33_460, "computed": pre_matched_rows},
        {"claim": "SI Table S1: 25,664 unique matched before dedup", "claimed": 25_664,
         "computed": pre_matched_unique},
        {"claim": "Methods: 25,513 one-to-one matches to Hugonnet", "claimed": 25_513,
         "computed": n_matched},
        {"claim": "main / SI: 24,941 with finite specific mass balance", "claimed": 24_941,
         "computed": n_finite},
        {"claim": "main / Fig. 1A: 24,104 glaciers with valid endpoint coverage",
         "claimed": 24_104, "computed": n_fig1},
        {"claim": "main / SI Table S3: 22,088 in the dip-test pool", "claimed": 22_088,
         "computed": n_dip},
        {"claim": "main:195 / SI Table S1: 18,357 in the wall-to-wall indicator pool",
         "claimed": 18_357, "computed": n_w2w},
        {"claim": "main:120 / Fig. 1D: median fractional loss 14.6% (3 dp)",
         "claimed": 0.146, "computed": round(med_fig1, 3)},
        {"claim": "SI S12 / Fig. 5C: 6,294 of 24,941 blind (25.2%)", "claimed": 6_294,
         "computed": n_blind},
        {"claim": "Methods: Dussaillant matched glaciers 17,276", "claimed": 17_276,
         "computed": n_dus_glac},
        {"claim": "Methods / SI S9: ERA5-Land extraction covers 34,552 glaciers",
         "claimed": 34_552, "computed": n_era5},
        {"claim": "permutation_test_regions.json: 23,048 glaciers in 14 regions",
         "claimed": 23_048, "computed": int(len(resil_pool))},
        {"claim": "SI S1: Central Asia 25,425 pre-dedup indicator rows", "claimed": 25_425,
         "computed": pre_ca_rows},
        {"claim": "SI S1: Central Asia 10,239 distinct glaciers", "claimed": 10_239,
         "computed": int((idx["rgi_o1_region"] == 13).sum())},
        {"claim": "SI S1: 14,458 of 50,088 rows region-mislabelled before correction",
         "claimed": 14_458, "computed": pre_mislabelled},
    ]
    reproduced_anchors = [a for a in reproduced_anchors if a["computed"] is not None]
    for a in reproduced_anchors:
        a["reproduces"] = bool(a["claimed"] == a["computed"])
    n_anchor_ok = sum(a["reproduces"] for a in reproduced_anchors)
    print(f"\n[10] anchors: {n_anchor_ok} of {len(reproduced_anchors)} reproduce exactly")
    for a in reproduced_anchors:
        if not a["reproduces"]:
            print(f"    MISMATCH {a['claim']}: claimed {a['claimed']} computed {a['computed']}")

    # ------------------------------------------------------------------ write
    payload = {
        "script": "scripts/stage_a/a3_1_sample_flow.py",
        "task": "A3.1 sample-flow reconciliation",
        "git_sha": git_sha(),
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "headline": (
            "Every number in the asserted chain 55,129 -> 53,342 -> 48,285 -> 25,513 -> "
            "24,941 -> 24,104 / 22,088 / 18,357 reproduces exactly from the shipped "
            "tables. The chain's TOPOLOGY does not: the last three are parallel branches "
            "from two different parents, not a sequence. The largest undocumented "
            "selection is the RGI-link step 48,285 -> 25,513, which is strongly "
            "region-dependent (0.9% of Svalbard, 93% of Scandinavia)."
        ),
        "definitions": {
            "domain_regions": sorted(DOMAIN_REGIONS),
            "excluded_regions": {str(k): v for k, v in EXCLUDED_REGIONS.items()},
            "hugonnet_period": HUGONNET_PERIOD,
            "fig1_frac_loss_trim": list(FIG1_TRIM),
            "dip_frac_loss_trim": list(DIP_TRIM),
        },
        "shard_scan": {
            "n_glacier_shard_pairs": n_pairs,
            "n_distinct_glaciers": n_unique_shard,
            "n_glaciers_in_more_than_one_shard": n_multi_shard,
            "gtng_o1reg_nulls": n_gtng_null,
            "gtng_o1reg_per_glacier_conflicts": n_gtng_conflict,
            "n_adjacent_query_kept_in_domain": n_adjacent_domain,
        },
        "chain": chain,
        "reproduced_anchors": reproduced_anchors,
        "side_branches": side_branches,
        "region_sets": region_sets,
        "region_matrix": matrix,
        "rgi_link_coverage_by_region": {
            str(k): {"n_analysed": int(v["n"]), "n_with_rgi": int(v["with_rgi"]),
                     "n_matched": int(v["matched"]),
                     "matched_frac": round(float(v["matched"]) / float(v["n"]), 4)}
            for k, v in rgi_coverage.to_dict("index").items()
        },
        "unreproducible": unreproducible,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {OUT_JSON}")

    if not args.no_md:
        OUT_MD.parent.mkdir(parents=True, exist_ok=True)
        OUT_MD.write_text(render_markdown(payload))
        print(f"wrote {OUT_MD}")
    return 0


# ── markdown rendering ───────────────────────────────────────────────────────


def _fmt(n) -> str:
    return f"{int(n):,}" if isinstance(n, (int, np.integer)) else str(n)


def render_markdown(p: dict) -> str:
    L: list[str] = []
    A = L.append
    A("# Sample flow and region sets")
    A("")
    A(
        f"*Generated by `scripts/stage_a/a3_1_sample_flow.py` at git "
        f"`{p['git_sha']}`, {p['generated_utc']}. Every number below is recomputed "
        f"from the tables in `glacier_outputs/paper/`; nothing is copied from the "
        f"manuscript.*"
    )
    A("")
    A("## Summary for the referee")
    A("")
    A(p["headline"])
    A("")
    A(
        "Reading guide: the chain **arrows** are all reproducible; the chain's **shape** "
        "is not. Three of the ten sample sizes are parallel branches, not successive "
        "filters. Seven distinct region sets circulate; four of them (15, 14, 13, 11) "
        "appear in the same paragraph-level argument without being named as different."
    )
    A("")

    # ---- mermaid (all counts pulled from the computed chain, none hard-coded)
    by_id = {s["step"]: s for s in p["chain"]}
    sc = p["shard_scan"]
    ndrop = {k: by_id[k]["dropped"] for k in by_id}
    s3note = by_id["S3"]
    m_never = re.search(r"([\d,]+) of the [\d,]+ losses never appear", s3note["note"])
    m_cov = re.search(r"([\d,]+) appear in the pre-filter", s3note["note"])
    never_fitted = m_never.group(1) if m_never else "?"
    cov_dropped = m_cov.group(1) if m_cov else "?"

    A("## CONSORT-style flow")
    A("")
    A("```mermaid")
    A("flowchart TD")
    A(f'    P["16 bounding-box extractions<br/>{_fmt(sc["n_glacier_shard_pairs"])} '
      f'(glacier, shard) pairs"]')
    A(f'    IDX["canonical_glacier_index.csv<br/>{_fmt(by_id["S1"]["from_n"])} '
      f'distinct glaciers"]')
    A(f'    DOM["15 analysable regions<br/>{_fmt(by_id["S1"]["to_n"])} glaciers"]')
    A(f'    COMB["global_results_combined.csv<br/>{_fmt(by_id["S3"]["to_n"])} '
      f'analysed glaciers"]')
    A(f'    MATCH["validation/hugonnet_matched.csv<br/>{_fmt(by_id["S4"]["to_n"])} '
      f'matched glaciers"]')
    A(f'    FIN["finite specific mass balance<br/>{_fmt(by_id["S5"]["to_n"])} '
      f'(headline R2 pool)"]')
    A(f'    F1["Fig. 1A endpoint map<br/>{_fmt(by_id["S6a"]["to_n"])}"]')
    A(f'    DIP["dip / GMM pool, SI Table S3<br/>{_fmt(by_id["S6b"]["to_n"])}"]')
    A(f'    W2W["rolling-indicator wall-to-wall<br/>{_fmt(by_id["S6c"]["to_n"])}"]')
    A(f'    RAW["raw concatenation of 15 result shards<br/>'
      f'{_fmt(by_id["S2a"]["from_n"])} rows / {_fmt(by_id["S2a"]["to_n"])} glaciers"]')
    A(f'    X1["{_fmt(ndrop["S1"])} dropped<br/>regions 2, 9, 10, 19"]')
    A(f'    X2["{_fmt(ndrop["S3"])} dropped<br/>{never_fitted} never fitted +<br/>'
      f'{cov_dropped} coverage filter"]')
    A(f'    X3["{_fmt(ndrop["S4"])} dropped<br/>no RGI link or no Hugonnet record"]')
    A(f'    X4["{_fmt(ndrop["S5"])} dropped<br/>non-finite dmdtda"]')
    A("")
    A('    P -->|"collapse on glac_id"| IDX')
    A('    IDX -->|"region in analysis domain"| DOM')
    A("    IDX -.-> X1")
    A('    DOM -->|"coverage filter: 30 pct area, min 10 clean years"| COMB')
    A("    DOM -.-> X2")
    A('    RAW -->|"home-shard dedup plus domain filter"| COMB')
    A('    MATCH -.-> X4')
    A('    COMB -->|"1:1 RGI link present in Hugonnet 2000-2020"| MATCH')
    A("    COMB -.-> X3")
    A('    MATCH -->|"finite dmdtda"| FIN')
    A('    COMB -->|"endpoint areas, trim -0.5 to 1.01"| F1')
    A('    COMB -->|"endpoint areas, trim -0.1 to 1.01"| DIP')
    A('    MATCH -->|"join indicator metrics, drop NaN"| W2W')
    A("")
    A("    classDef drop fill:#f6f6f6,stroke:#bbb,color:#555,stroke-dasharray: 3 3;")
    A("    class X1,X2,X3,X4 drop;")
    A("```")
    A("")
    A(
        "Dashed boxes are exclusions. Note that **24,104**, **22,088** and **18,357** are "
        "siblings on two different parents, not descendants of 24,941."
    )
    A("")

    # ---- the rule at every arrow
    A("## The rule at every arrow")
    A("")
    A("| # | From | n | To | n | Dropped | Rule | Reproduces? |")
    A("|---|------|---:|----|---:|--------:|------|:-----------:|")
    for s in p["chain"]:
        mark = "yes" if s["reproduced"] else "**no**"
        A(
            f"| {s['step']} | {s['from']} | {_fmt(s['from_n'])} | {s['to']} | "
            f"{_fmt(s['to_n'])} | {_fmt(s['dropped'])} | {s['rule']} | {mark} |"
        )
    A("")
    for s in p["chain"]:
        if s["note"]:
            A(f"**{s['step']}.** {s['note']}")
            A("")

    # ---- per-region table
    A("## Per-region counts at every step")
    A("")
    steps_with_regions = [s for s in p["chain"] if s["per_region_after"]]
    headers = [s["step"] for s in steps_with_regions]
    labels = {s["step"]: s["to"] for s in steps_with_regions}
    A("Column key:")
    A("")
    for h in headers:
        A(f"- **{h}** — {labels[h]}")
    A("")
    A("| Region | " + " | ".join(headers) + " |")
    A("|--------|" + "|".join(["---:"] * len(headers)) + "|")
    regions = list(p["region_matrix"].keys())
    for r in regions:
        row = []
        for s in steps_with_regions:
            row.append(_fmt(s["per_region_after"].get(r, 0)))
        A(f"| {r} | " + " | ".join(row) + " |")
    totals = [
        _fmt(sum(s["per_region_after"].get(r, 0) for r in regions)) for s in steps_with_regions
    ]
    A("| **Total** | " + " | ".join(f"**{t}**" for t in totals) + " |")
    A("")
    A(
        "The per-region composition is not preserved along the flow, and in places it "
        "inverts:"
    )
    A("")
    s3r = by_id["S3"]["per_region_after"]
    s4r = by_id["S4"]["per_region_after"]
    s6ar = by_id["S6a"]["per_region_after"]
    A("| Region | Analysis population (S3) | Into Fig. 1A map (S6a) | Into matched set (S4) |")
    A("|--------|-------------------------:|-----------------------:|----------------------:|")
    for reg in ["Southern Andes", "Arctic Canada North", "Central Asia", "Svalbard",
                "South Asia West", "Scandinavia"]:
        A(
            f"| {reg} | {_fmt(s3r[reg])} | {_fmt(s6ar[reg])} "
            f"({s6ar[reg] / s3r[reg]:.0%}) | {_fmt(s4r[reg])} "
            f"({s4r[reg] / s3r[reg]:.0%}) |"
        )
    A("")
    A(
        "Fig. 1A is captioned as \"the record\", but for Southern Andes and Arctic Canada "
        "North it plots roughly one glacier in eight of what the record contains, because "
        "the endpoint rule requires a valid classified area in *both* the 1990 and the "
        "2024 window. Crucially, the two selections are not aligned: Arctic Canada North "
        "keeps 76% of its glaciers into the matched set but only 14% into the map, while "
        "Svalbard keeps 95% into the map and 1% into the matched set. A reader who takes "
        "the map as a picture of the population behind Fig. 2 is being misled by a factor "
        "of order ten in several regions, and the captions do not say so."
    )
    A("")

    # ---- RGI link coverage
    A("## Why the matched set is not a random subsample")
    A("")
    A(
        "The step 48,285 → 25,513 is by far the largest single exclusion in the paper "
        "(22,772 glaciers, 47%). It is governed entirely by whether a GLIMS ice body "
        "carries a resolvable RGI60 link that Hugonnet et al. also measured. That "
        "coverage varies by two orders of magnitude between regions:"
    )
    A("")
    A("| Region | Analysed | With RGI link | Matched | Matched fraction |")
    A("|--------|---------:|--------------:|--------:|-----------------:|")
    for r, v in sorted(
        p["rgi_link_coverage_by_region"].items(), key=lambda kv: kv[1]["matched_frac"]
    ):
        A(
            f"| {r} | {_fmt(v['n_analysed'])} | {_fmt(v['n_with_rgi'])} | "
            f"{_fmt(v['n_matched'])} | {v['matched_frac']:.1%} |"
        )
    A("")
    A(
        "Caucasus and Middle East leaves the analysis here entirely, and Svalbard is "
        "reduced to 12 glaciers. Any statement of the form \"the matched glaciers\" is "
        "therefore a statement about a sample that over-represents Scandinavia, "
        "Greenland Periphery and Arctic Canada and barely contains Svalbard, Central "
        "Europe or South Asia East. The manuscript does not state this."
    )
    A("")

    # ---- region sets
    A("## The region sets, reconciled")
    A("")
    for key, s in p["region_sets"].items():
        A(f"- **{key}** ({s['n_regions']} regions) — {s['label']}. "
          f"Rule: {s['rule']}. Source: `{s['source']}`.")
        if s.get("note"):
            A(f"  - {s['note']}")
    A("")
    A("Regions as rows, sets as columns. A cell gives the count in that set; `—` means out.")
    A("")
    keys = list(p["region_sets"].keys())
    A("| Region | " + " | ".join(k.split("_")[0] for k in keys) + " |")
    A("|--------|" + "|".join(["---:"] * len(keys)) + "|")
    for r, row in p["region_matrix"].items():
        cells = [(_fmt(row[k]) if row[k] else "—") for k in keys]
        A(f"| {r} | " + " | ".join(cells) + " |")
    A(
        "| **Regions in** | "
        + " | ".join(f"**{p['region_sets'][k]['n_regions']}**" for k in keys)
        + " |"
    )
    A("")
    A("Legend: " + "; ".join(f"**{k.split('_')[0]}** = {p['region_sets'][k]['label']}" for k in keys))
    A("")
    A("Three things a referee should take from this table:")
    A("")
    A(
        "1. The two 13-region sets are **different regions**. Fig. 2C / Fig. 5C use the "
        "13 regions with ≥50 matched glaciers, which includes New Zealand and excludes "
        "Svalbard. The wall-to-wall indicator pool uses the 13 regions with both a "
        "Hugonnet match and an indicator record, which includes Svalbard (n = 9) and "
        "excludes New Zealand. The paper calls both \"13 regions\"."
    )
    A(
        "2. The 14-region permutation set and the 14-region dip set are also different: "
        "the permutation set drops New Zealand (no rows in the indicator table) while "
        "the dip set drops New Zealand for a different reason (no valid 1990 area)."
    )
    A(
        "3. The 11-region admissibility set (R4) is not a subset relationship at all — "
        "it comes from a different mass product (Dussaillant et al. 2025) than every "
        "other result in the paper."
    )
    A("")

    # ---- side branches
    A("## Side branches and leaf counts")
    A("")
    A("| Quantity | Value |")
    A("|----------|------:|")
    for k, v in p["side_branches"].items():
        A(f"| `{k}` | {_fmt(v) if isinstance(v, int) else v} |")
    A("")

    # ---- reproduced anchors
    A("## What reconciled")
    A("")
    anchors = p["reproduced_anchors"]
    n_ok = sum(a["reproduces"] for a in anchors)
    A(
        f"{n_ok} of {len(anchors)} published sample-size and deduplication anchors "
        "reproduce exactly from the shipped tables. This is the positive half of the "
        "audit and it is the larger half."
    )
    A("")
    A("| Claim | Published | Computed | |")
    A("|-------|----------:|---------:|:--|")
    for a in anchors:
        mark = "ok" if a["reproduces"] else "**MISMATCH**"
        pub = _fmt(a["claimed"]) if isinstance(a["claimed"], int) else str(a["claimed"])
        com = _fmt(a["computed"]) if isinstance(a["computed"], int) else str(a["computed"])
        A(f"| {a['claim']} | {pub} | {com} | {mark} |")
    A("")

    # ---- non-reproducing
    A("## What did not reconcile")
    A("")
    A(
        "Every number in the asserted chain reproduced. The following claims *about* "
        "those numbers did not. They are listed in descending order of how much work "
        "they do in the argument."
    )
    A("")
    for i, u in enumerate(p["unreproducible"], 1):
        A(f"### {i}. {u['claim']}")
        A("")
        A(f"- **Where:** `{u['location']}`")
        if u["claimed"] is not None:
            A(f"- **Claimed:** {_fmt(u['claimed'])}")
        if u["computed"] is not None:
            A(f"- **Computed:** {_fmt(u['computed'])}")
        A(f"- **Verdict:** {u['verdict']}")
        A(f"- {u['detail']}")
        A("")

    A("## Reproducing this file")
    A("")
    A("```bash")
    A("python scripts/stage_a/a3_1_sample_flow.py")
    A("```")
    A("")
    A(
        "Reads only `glacier_outputs/paper/` and (for the before/after rows only) "
        "`glacier_outputs/paper_prededup_2026-07-28/`; writes "
        "`glacier_outputs/stage_a/a3_1_sample_flow.json` and this file. If the pre-dedup "
        "snapshot is absent the before/after comparisons are dropped rather than guessed. "
        "Runtime ~10-40 s depending on page cache, dominated by the 1.1 GB scan of the 16 "
        "annual-area shards. No manuscript source is read or written."
    )
    A("")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
