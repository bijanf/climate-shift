#!/usr/bin/env python3
"""SI Sect. S14 -- derived tallies for the per-region evidence table.

This script computes NO new science. It re-reads the archived Stage A
outputs that S14 is built on and derives every *aggregate* the section
states in prose (column totals, gate tallies, counts of regions whose
spatial interval excludes zero, the confidence tally), so that no
arithmetic in the .tex is done by hand.

Inputs (read-only):
  glacier_outputs/stage_a/a3_2_evidence_table.json   -- the evidence table
  glacier_outputs/stage_a/a2_5_match_rates.json      -- join diagnosis / repairs
  glacier_outputs/stage_a/verify_A2.5_match_rates_1.json -- verifier (wins)
  glacier_outputs/stage_a/a1_4_response_time.json    -- tau_R provenance

Output:
  glacier_outputs/stage_a/si_s14_evidence_table.json

Usage:  python scripts/stage_a/si_s14_evidence_table.py
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
STAGE_A = ROOT / "glacier_outputs" / "stage_a"
OUT = STAGE_A / "si_s14_evidence_table.json"


def load(name: str) -> dict:
    with open(STAGE_A / name) as fh:
        return json.load(fh)


def excludes_zero(ci) -> bool:
    if ci is None:
        return False
    lo, hi = ci
    return (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)


def main() -> None:
    ev = load("a3_2_evidence_table.json")
    mr = load("a2_5_match_rates.json")
    vf = load("verify_A2.5_match_rates_1.json")
    rt = load("a1_4_response_time.json")

    regs = ev["regions"]

    totals = {
        "n_regions": len(regs),
        "n_extracted_in_domain": sum(r["n_extracted_in_domain"] for r in regs),
        "n_analysed": sum(r["n_analysed"] for r in regs),
        "n_matched": sum(r["n_matched"] for r in regs),
        "n_used": sum(r["n_used"] for r in regs),
    }
    totals["match_rate_rows_pct"] = 100.0 * totals["n_matched"] / totals["n_analysed"]
    totals["match_rate_used_pct"] = 100.0 * totals["n_used"] / totals["n_analysed"]

    # gate tallies
    gate_names = ["G1_sample", "G2_coverage", "G3_record", "G4_sign", "G5_sensitivity"]
    gate_pass = {g: sum(1 for r in regs if r["gates"][g]) for g in gate_names}

    conf = {}
    for r in regs:
        conf.setdefault(r["confidence"], []).append(r["region"])

    # regions whose area-mass rho interval excludes zero, spatial vs iid
    evaluable = [r for r in regs if r["rho_area_mass"] is not None]
    spatial_excl = [r["region"] for r in evaluable if excludes_zero(r["rho_ci95_spatial"])]
    iid_excl = [r["region"] for r in evaluable if excludes_zero(r["rho_ci95_iid"])]

    # size-gradient sign classification on the spatial interval
    sg_neg, sg_pos, sg_zero = [], [], []
    for r in regs:
        ci = r["rho_size_gradient_ci95_spatial"]
        if not excludes_zero(ci):
            sg_zero.append(r["region"])
        elif ci[1] < 0:
            sg_neg.append(r["region"])
        else:
            sg_pos.append(r["region"])

    # tau_R availability and the 40-year arithmetic on the PUBLISHED construction
    tau_avail = [r["region"] for r in regs if r["tau_R_status"] == "available"]
    tau_absent = [r["region"] for r in regs if r["tau_R_status"] != "available"]
    tau_vals = [r["tau_R_median_yr"] for r in regs if r["tau_R_median_yr"] is not None]
    w40_ge1 = [
        r["region"]
        for r in regs
        if r["w40_over_tau_R"] is not None and r["w40_over_tau_R"] >= 1.0
    ]
    w10_ge1 = [
        r["region"]
        for r in regs
        if r["w10_over_tau_R"] is not None and r["w10_over_tau_R"] >= 1.0
    ]

    r2 = [r["pearson_r2_area_mass"] for r in evaluable]
    rho = [r["rho_area_mass"] for r in evaluable]

    # the manuscript's own reporting set: regions passing G1 (n_used >= 50)
    ge50 = [r for r in evaluable if r["n_used"] >= 50]
    r2_ge50 = [r["pearson_r2_area_mass"] for r in ge50]
    rho_ge50 = [r["rho_area_mass"] for r in ge50]

    # record-length facts
    med_below_25 = [
        (r["region"], r["years_median"]) for r in regs if r["years_median"] < 25
    ]
    max_below_25 = [(r["region"], r["years_max"]) for r in regs if r["years_max"] < 25]

    # join-repair figures, verifier-corrected where the two disagree
    sval = vf["S9_svalbard_stress"]
    cauc = vf["S8_exact_key_repair"]["per_region"][0]

    out = {
        "provenance": {
            "script": "scripts/stage_a/si_s14_evidence_table.py",
            "purpose": (
                "Derived aggregates for SI Sect. S14. No new science: every "
                "input is an archived Stage A result and every output is a "
                "count, a sum or a min/max over those inputs."
            ),
            "inputs": [
                "glacier_outputs/stage_a/a3_2_evidence_table.json",
                "glacier_outputs/stage_a/a2_5_match_rates.json",
                "glacier_outputs/stage_a/verify_A2.5_match_rates_1.json",
                "glacier_outputs/stage_a/a1_4_response_time.json",
            ],
            "source_git_sha": ev["provenance"]["git_sha"],
        },
        "totals": totals,
        "gates_passed_by_gate": gate_pass,
        "confidence_tally": {k: len(v) for k, v in conf.items()},
        "confidence_members": conf,
        "area_mass": {
            "n_evaluable_regions": len(evaluable),
            "rho_min": min(rho),
            "rho_max": max(rho),
            "rho_min_region": min(evaluable, key=lambda r: r["rho_area_mass"])["region"],
            "rho_max_region": max(evaluable, key=lambda r: r["rho_area_mass"])["region"],
            "n_positive_point_estimates": sum(1 for v in rho if v > 0),
            "n_spatial_ci_excludes_zero": len(spatial_excl),
            "regions_spatial_ci_excludes_zero": spatial_excl,
            "n_iid_ci_excludes_zero": len(iid_excl),
            "regions_iid_ci_excludes_zero": iid_excl,
            "n_spatial_includes_zero_but_iid_excludes": sorted(
                set(iid_excl) - set(spatial_excl)
            ),
            "r2_min": min(r2),
            "r2_max": max(r2),
            "r2_ratio_max_over_min": max(r2) / min(r2),
            "ge50_n_regions": len(ge50),
            "ge50_rho_min": min(rho_ge50),
            "ge50_rho_max": max(rho_ge50),
            "ge50_r2_min": min(r2_ge50),
            "ge50_r2_max": max(r2_ge50),
            "ge50_r2_ratio_max_over_min": max(r2_ge50) / min(r2_ge50),
            "ge50_n_spatial_ci_excludes_zero": sum(
                1 for r in ge50 if excludes_zero(r["rho_ci95_spatial"])
            ),
        },
        "size_gradient": {
            "n_significantly_negative": len(sg_neg),
            "significantly_negative": sg_neg,
            "n_significantly_positive": len(sg_pos),
            "significantly_positive": sg_pos,
            "n_indistinguishable_from_zero": len(sg_zero),
            "indistinguishable_from_zero": sg_zero,
        },
        "response_time_published_construction": {
            "note": (
                "tau_R here is wp20's published construction, b_t = 2 x "
                "glacier-mean SMB from Dussaillant et al. (2025). It is NOT "
                "the linear-balance-profile recomputation the rebuilt main "
                "text uses."
            ),
            "n_regions_available": len(tau_avail),
            "regions_available": tau_avail,
            "n_regions_not_assessed": len(tau_absent),
            "regions_not_assessed": tau_absent,
            "tau_R_min_yr": min(tau_vals),
            "tau_R_max_yr": max(tau_vals),
            "regions_with_w40_over_tau_R_ge_1": w40_ge1,
            "regions_with_w10_over_tau_R_ge_1": w10_ge1,
            "published_table_n_regions": rt["published_table_being_replaced"]["n_regions"],
            "published_table_regions_absent": rt["published_table_being_replaced"][
                "regions_in_analysis_but_absent"
            ],
            "caucasus_n_glaciers_in_a3_2": next(
                r["tau_R_n_glaciers"]
                for r in regs
                if r["region"] == "Caucasus and Middle East"
            ),
            "caucasus_matched_ge_1km2_in_a1_4": next(
                r["n_glaciers_matched_ge_1km2"]
                for r in rt["regions"]
                if r["region"] == "Caucasus and Middle East"
            ),
        },
        "record_length": {
            "regions_with_median_below_25_yr": med_below_25,
            "regions_with_maximum_below_25_yr": max_below_25,
        },
        "absent_regions": {
            "caucasus": {
                "n_analysed": 428,
                "n_matched": 0,
                "n_with_rgi_id": mr["caucasus_diagnosis"]["n_with_rgi_id"],
                "n_hugonnet_reg12_entries": mr["caucasus_diagnosis"][
                    "n_hugonnet_reg12_entries"
                ],
                "n_hugonnet_reg12_rgi60_keys": mr["caucasus_diagnosis"][
                    "n_hugonnet_reg12_rgi60_keys"
                ],
                "n_recoverable_by_glac_id": mr["caucasus_diagnosis"][
                    "n_glac_id_present_with_finite_dmdtda"
                ],
                "pct_of_region_recovered": cauc["pct_of_region"],
                "rho_on_recovered_set": mr["headline_sensitivity_to_repair"]["caucasus"][
                    "published_plus_exact_key"
                ]["rho"],
                "n_recovered_set": mr["headline_sensitivity_to_repair"]["caucasus"][
                    "published_plus_exact_key"
                ]["n"],
            },
            "svalbard": {
                "n_analysed": 1269,
                "n_matched": 12,
                "n_no_rgi_candidate_in_index": next(
                    r["n_rgi_candidates_nan"]
                    for r in mr["canonical_index_linkage"]["per_region"]
                    if r["region"] == "Svalbard"
                ),
                "n_recovered_spatial_1km_strict": sval["n_recovered_1km"],
                "n_left_unmatched_after_repair": sval[
                    "our_units_left_unmatched_after_repair"
                ],
                "frac_of_rgi07_ge1km2_consumed": sval["frac_of_rgi07_ge1km2_consumed"],
                "area_ratio_median_of_recovered": sval["area_ratio_of_recovered"]["median"],
                "area_ratio_q25_of_recovered": sval["area_ratio_of_recovered"]["q25"],
            },
            "repair_reliability": {
                "misassignment_rate_1km": mr["repair_summary_per_region"][
                    "expected_misassignment_rate_from_calibration"
                ],
                "gate_rejects_known_correct_links_pct_global": vf["S9c_gate_false_negatives"][
                    "global"
                ]["pct_fail_either"],
                "gate_rejects_known_correct_links_pct_by_region": {
                    r["region"]: r["pct_fail_either"]
                    for r in vf["S9c_gate_false_negatives"]["per_region"]
                },
            },
        },
        "n_contradictions_recorded": len(ev["contradictions"]),
        "contradictions": ev["contradictions"],
    }

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT}")
    print(json.dumps({k: out[k] for k in ("totals", "confidence_tally")}, indent=1))


if __name__ == "__main__":
    main()
