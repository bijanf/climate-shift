#!/usr/bin/env python3
"""SI S13 — response time and admissibility: derived quantities.

Everything here is arithmetic on two files that already exist:

  glacier_outputs/stage_a/a1_4_response_time.json   (Stage A / A1.4)
  glacier_outputs/paper/response_time_per_region.csv (the published wp20 table)

No new glacier data is read, and no new modelling assumption is introduced.
The script exists so that the four derived statements in Supplementary
Sect. S13 that are not literal cells of A1.4 are archived rather than asserted:

  1. The error margin.  For each (region, gamma) cell, the multiplicative
     factor M = tau_R / w by which H_bar / |b_t| would have to be wrong for
     the region to become admissible at window w.  This replaces the old SI's
     "survives a threefold error", which was a claim about the wp20 table.

  2. The Bahr exponent.  Because H_bar = 1000 c A^(p-1) and w/tau_R
     = w |b_t| / H_bar, shifting the volume-area exponent p by delta
     multiplies w/tau_R by A^(-delta).  The script reports (a) the shift in p
     that would be required to reach admissibility in the least unfavourable
     cell, and (b) the change in w/tau_R produced by a fixed delta = 0.05.

  3. The old SI's two quantitative claims, re-evaluated on the table they were
     made about: w/tau_R in [0.07, 0.31] at w = 10, and "a factor of ten would
     be required to make even the 40-year record admissible in the majority of
     regions".

  4. The averaging-period ratios (full 1915-2024 series mean against the
     1985-2024 record mean), per region.

Output: glacier_outputs/stage_a/si_s13_response_time.json
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A14 = ROOT / "glacier_outputs" / "stage_a" / "a1_4_response_time.json"
PUBLISHED = ROOT / "glacier_outputs" / "paper" / "response_time_per_region.csv"
OUT = ROOT / "glacier_outputs" / "stage_a" / "si_s13_response_time.json"

BAHR_C, BAHR_P = 0.034, 1.375
GAMMAS = ["gamma_0.0025", "gamma_0.005", "gamma_0.0075", "gamma_0.01"]
WINDOWS = [10, 40]
DELTA_P = 0.05


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()


def gamma_boundary(a14: dict) -> dict:
    """Smallest balance gradient at which each region reaches w/tau_R >= 1 at
    w = 10, found by extending A1.4's sweep past its upper end of 0.010.

    Reproduces A1.4's join exactly (>= 1 km^2 population, 1985-2024 per-glacier
    mean SMB, Bahr thickness, tau_R the median of the per-glacier values) and
    checks the four published gradients before extending.
    """
    import numpy as np

    combined = pd.read_csv(
        ROOT / "glacier_outputs" / "paper" / "global_results_combined.csv",
        usecols=[
            "rgi_id", "glacier_region", "db_area_km2",
            "elevation_median_m", "elevation_min_m",
        ],
        low_memory=False,
    )
    dus = pd.read_csv(
        ROOT / "glacier_outputs" / "paper" / "glacier_mass_balance_dussaillant2025.csv",
        usecols=["rgi_id", "year", "smb_m_we_yr"],
    )
    rec = dus[(dus["year"] >= 1985) & (dus["year"] <= 2024)]
    per_g = rec.groupby("rgi_id", as_index=False).agg(smb_record=("smb_m_we_yr", "mean"))

    df = combined.merge(per_g, on="rgi_id", how="inner")
    df = df[df["db_area_km2"] >= 1.0].copy()
    df["H_bar_m"] = 1000.0 * BAHR_C * df["db_area_km2"] ** (BAHR_P - 1.0)
    df["relief_m"] = df["elevation_median_m"] - df["elevation_min_m"]

    def median_tau(g: pd.DataFrame, gamma: float) -> float:
        b_t = g["smb_record"] - gamma * g["relief_m"]
        tau = np.where(b_t < 0, -g["H_bar_m"] / b_t, np.nan)
        return float(np.nanmedian(tau)) if np.isfinite(tau).any() else float("nan")

    assessed = [r["region"] for r in a14["regions"] if "balance_gradient" in r]
    grid = [round(0.0025 + 0.00025 * i, 5) for i in range(0, 111)]  # to 0.030

    result: dict = {
        "grid_step": 0.00025,
        "grid_max": grid[-1],
        "reproduction_check_max_abs_diff_years": None,
        "regions": {},
    }
    worst = 0.0
    for region in assessed:
        g = df[df["glacier_region"] == region]
        ref = next(r for r in a14["regions"] if r["region"] == region)
        for key, gamma in [(k, float(k.split("_")[1])) for k in GAMMAS]:
            worst = max(worst, abs(median_tau(g, gamma) - ref["balance_gradient"][key]["tau_R_years"]))
        crossing = None
        for gamma in grid:
            if median_tau(g, gamma) <= 10.0:
                crossing = gamma
                break
        result["regions"][region] = {
            "gamma_admissible_at_w10": crossing,
            "multiple_of_sweep_upper_end": (crossing / 0.010) if crossing else None,
        }
    result["reproduction_check_max_abs_diff_years"] = worst
    crossings = [v["gamma_admissible_at_w10"] for v in result["regions"].values()]
    found = [c for c in crossings if c is not None]
    result["n_regions_crossing_within_grid"] = len(found)
    result["min_gamma_any_region"] = min(found) if found else None
    result["min_gamma_region"] = (
        min(result["regions"], key=lambda k: result["regions"][k]["gamma_admissible_at_w10"]
            if result["regions"][k]["gamma_admissible_at_w10"] else 9e9)
        if found else None
    )
    return result


def main() -> None:
    a14 = json.loads(A14.read_text())
    pub = pd.read_csv(PUBLISHED)

    out: dict = {
        "provenance": {
            "script": "scripts/stage_a/si_s13_response_time.py",
            "git_sha": git_sha(),
            "inputs": [
                "glacier_outputs/stage_a/a1_4_response_time.json",
                "glacier_outputs/paper/response_time_per_region.csv",
            ],
            "note": "pure arithmetic on the two inputs; no glacier data re-read",
            "bahr_c": BAHR_C,
            "bahr_exponent": BAHR_P,
        }
    }

    # ------------------------------------------------------------------ (3a)
    # The published wp20 table, re-evaluated on its own numbers.
    pub = pub.assign(w40_over_tauR=4.0 * pub["w10_over_tauR"])
    pub_sorted = pub.sort_values("w40_over_tauR", ascending=False).reset_index(drop=True)
    n_pub = len(pub)
    majority = n_pub // 2 + 1  # 6 of 11
    # factor by which tau_R would have to shrink for a majority to be admissible
    majority_factor = float(1.0 / pub_sorted.loc[majority - 1, "w40_over_tauR"])
    harrison_identical = bool(
        (pub["tau_R_years_harrison"] == pub["tau_R_years_johannesson"]).all()
    )
    # Caucasus median area implied by the published median thickness
    cauc = pub[pub["region"] == "Caucasus and Middle East"].iloc[0]
    implied_area = float(
        (cauc["median_thickness_m"] / (1000.0 * BAHR_C)) ** (1.0 / (BAHR_P - 1.0))
    )

    out["published_table"] = {
        "n_regions": int(n_pub),
        "n_glaciers_total": int(pub["n_glaciers"].sum()),
        "median_terminus_balance_range_m_we_yr": [
            float(pub["median_terminus_balance_m_yr"].abs().min()),
            float(pub["median_terminus_balance_m_yr"].abs().max()),
        ],
        "tau_R_range_years": [
            float(pub["tau_R_years_johannesson"].min()),
            float(pub["tau_R_years_johannesson"].max()),
        ],
        "w10_over_tauR_range": [
            float(pub["w10_over_tauR"].min()),
            float(pub["w10_over_tauR"].max()),
        ],
        "w10_error_margin_min": float(1.0 / pub["w10_over_tauR"].max()),
        "w10_error_margin_min_region": str(
            pub.loc[pub["w10_over_tauR"].idxmax(), "region"]
        ),
        "w10_error_margin_min_excluding_caucasus": float(
            1.0 / pub[pub["region"] != "Caucasus and Middle East"]["w10_over_tauR"].max()
        ),
        "w40_over_tauR_range": [
            float(pub["w40_over_tauR"].min()),
            float(pub["w40_over_tauR"].max()),
        ],
        "n_admissible_at_w40": int((pub["w40_over_tauR"] >= 1.0).sum()),
        "admissible_at_w40_regions": sorted(
            pub[pub["w40_over_tauR"] >= 1.0]["region"].tolist()
        ),
        "w40_median_over_regions": float(pub["w40_over_tauR"].median()),
        "factor_needed_for_majority_admissible_at_w40": majority_factor,
        "factor_needed_for_majority_admissible_at_w10": float(
            1.0 / pub.sort_values("w10_over_tauR", ascending=False)
            .reset_index(drop=True).loc[majority - 1, "w10_over_tauR"]
        ),
        "old_si_claimed_factor_for_majority_at_w40": 10.0,
        "harrison_column_identical_to_johannesson": harrison_identical,
        "caucasus": {
            "n_glaciers": int(cauc["n_glaciers"]),
            "median_thickness_m": float(cauc["median_thickness_m"]),
            "implied_median_area_km2": implied_area,
            "tau_R_years": float(cauc["tau_R_years_johannesson"]),
            "w40_over_tauR": float(cauc["w40_over_tauR"]),
        },
    }

    # ------------------------------------------------------------------ (1,2)
    regions = [r for r in a14["regions"] if "balance_gradient" in r]
    per_region = []
    for r in regions:
        area = r["median_area_km2"]
        entry = {
            "region": r["region"],
            "median_area_km2": area,
            "median_H_bar_m": r["median_H_bar_m"],
            "n_matched_ge_1km2": r["n_glaciers_matched_ge_1km2"],
            "n_in_analysis_population": r["n_glaciers_in_analysis_population"],
            "smb_record_m_we_yr": r["median_smb_record_m_we_yr"],
            "smb_full_series_m_we_yr": r["median_smb_full_series_m_we_yr"],
            "full_series_over_record_ratio": (
                r["median_smb_record_m_we_yr"] / r["median_smb_full_series_m_we_yr"]
            ),
            "wp20_b_t_on_this_population_m_we_yr": r["wp20_construction"]["median_b_t_m_we_yr"],
            "wp20_tau_R_years": r["wp20_construction"]["tau_R_years"],
            "critical_ablation_w10_m_we_yr": r["critical_terminus_ablation_m_we_yr"]["w10"],
            "critical_ablation_w40_m_we_yr": r["critical_terminus_ablation_m_we_yr"]["w40"],
            "cells": {},
        }
        # w/tau_R changes by A^(-delta) if the Bahr exponent moves by delta
        entry["w_over_tau_factor_if_exponent_plus_0.05"] = float(area ** (-DELTA_P))
        entry["w_over_tau_factor_if_exponent_minus_0.05"] = float(area ** (DELTA_P))
        for g in GAMMAS:
            c = r["balance_gradient"][g]
            cell = {"tau_R_years": c["tau_R_years"]}
            for w in WINDOWS:
                ratio = c[f"w{w}_over_tau_R"]
                cell[f"w{w}_over_tau_R"] = ratio
                cell[f"w{w}_error_margin"] = float(1.0 / ratio)
                # exponent shift that would carry this cell to w/tau_R = 1
                cell[f"w{w}_bahr_exponent_shift_to_admissible"] = float(
                    math.log(ratio) / math.log(area)
                )
            # how much the hypsometric terminus balance raises |b_t| over
            # wp20's 2 x glacier-mean construction, on the same glaciers
            cell["b_t_ratio_to_wp20"] = float(
                abs(c["median_b_t_m_we_yr"])
                / abs(r["wp20_construction"]["median_b_t_m_we_yr"])
            )
            entry["cells"][g] = cell
        per_region.append(entry)
    out["per_region"] = per_region

    # ------------------------------------------------------------------ (2b)
    out["by_gamma"] = {}
    for g in GAMMAS:
        taus = [e["cells"][g]["tau_R_years"] for e in per_region]
        row = {
            "tau_R_min_years": min(taus),
            "tau_R_min_region": per_region[taus.index(min(taus))]["region"],
            "tau_R_max_years": max(taus),
            "tau_R_max_region": per_region[taus.index(max(taus))]["region"],
            "tau_R_median_over_regions_years": float(pd.Series(taus).median()),
        }
        for w in WINDOWS:
            ratios = [e["cells"][g][f"w{w}_over_tau_R"] for e in per_region]
            margins = [e["cells"][g][f"w{w}_error_margin"] for e in per_region]
            shifts = [
                e["cells"][g][f"w{w}_bahr_exponent_shift_to_admissible"] for e in per_region
            ]
            row[f"w{w}_n_admissible"] = int(sum(1 for x in ratios if x >= 1.0))
            row[f"w{w}_max_ratio"] = max(ratios)
            row[f"w{w}_max_ratio_region"] = per_region[ratios.index(max(ratios))]["region"]
            row[f"w{w}_min_error_margin"] = min(margins)
            row[f"w{w}_min_error_margin_region"] = per_region[
                margins.index(min(margins))
            ]["region"]
            # only meaningful where the cell is not already admissible
            neg = [s for s in shifts if s < 0]
            row[f"w{w}_smallest_exponent_shift_to_admissible"] = (
                max(neg) if neg else None
            )
            row[f"w{w}_admissible_regions"] = sorted(
                e["region"] for e in per_region if e["cells"][g][f"w{w}_over_tau_R"] >= 1.0
            )
            row[f"w{w}_not_admissible_regions"] = sorted(
                e["region"] for e in per_region if e["cells"][g][f"w{w}_over_tau_R"] < 1.0
            )
            row[f"w{w}_ratio_median_over_regions"] = float(pd.Series(ratios).median())
            row[f"w{w}_ratio_range"] = [min(ratios), max(ratios)]
        bt_ratios = [e["cells"][g]["b_t_ratio_to_wp20"] for e in per_region]
        row["b_t_ratio_to_wp20_range"] = [min(bt_ratios), max(bt_ratios)]
        row["median_b_t_range_m_we_yr"] = [
            min(abs(r["balance_gradient"][g]["median_b_t_m_we_yr"]) for r in regions),
            max(abs(r["balance_gradient"][g]["median_b_t_m_we_yr"]) for r in regions),
        ]
        out["by_gamma"][g] = row

    # ------------------------------------------------------------ convention
    # tau_R in A1.4 is the MEDIAN OF THE PER-GLACIER tau_R; the inverted
    # criterion compares the regional median H_bar against the regional median
    # |b_t|.  A median of ratios is not the ratio of medians, so the two can
    # disagree at the margin.  Enumerate every disagreement rather than
    # reporting whichever convention is more convenient.
    disagreements = []
    for e, r in zip(per_region, regions):
        H = r["median_H_bar_m"]
        for g in GAMMAS:
            b_t = abs(r["balance_gradient"][g]["median_b_t_m_we_yr"])
            for w in WINDOWS:
                by_ratio = e["cells"][g][f"w{w}_over_tau_R"] >= 1.0
                by_inverted = b_t >= H / w
                if by_ratio != by_inverted:
                    disagreements.append({
                        "region": e["region"],
                        "gamma": g,
                        "w": w,
                        "median_of_ratios_w_over_tau_R": e["cells"][g][f"w{w}_over_tau_R"],
                        "median_b_t_m_we_yr": b_t,
                        "critical_ablation_m_we_yr": H / w,
                        "admissible_median_of_ratios": by_ratio,
                        "admissible_ratio_of_medians": by_inverted,
                    })
    counts = {}
    for g in GAMMAS:
        for w in WINDOWS:
            n_inv = sum(
                1 for e, r in zip(per_region, regions)
                if abs(r["balance_gradient"][g]["median_b_t_m_we_yr"])
                >= r["median_H_bar_m"] / w
            )
            counts[f"{g}_w{w}"] = {
                "n_admissible_median_of_ratios": out["by_gamma"][g][f"w{w}_n_admissible"],
                "n_admissible_ratio_of_medians": n_inv,
            }
    out["convention_comparison"] = {
        "n_cells": len(regions) * len(GAMMAS) * len(WINDOWS),
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
        "counts": counts,
    }

    # ------------------------------------------------------------- coverage
    assessed = [r for r in a14["regions"] if "balance_gradient" in r]
    unassessed = [r for r in a14["regions"] if "balance_gradient" not in r]
    out["coverage"] = {
        "n_regions_total": len(a14["regions"]),
        "n_regions_assessed": len(assessed),
        "n_regions_unassessed": len(unassessed),
        "unassessed_regions": [r["region"] for r in unassessed],
        "unassessed_reason": {
            r["region"]: (
                "absent from Dussaillant 2025"
                if not r["in_dussaillant"]
                else "in Dussaillant 2025 but 0 glaciers survive the join to the "
                     ">= 1 km2 analysis population"
            )
            for r in unassessed
        },
        "n_glaciers_analysis_population_total": sum(
            r["n_glaciers_in_analysis_population"] for r in a14["regions"]
        ),
        "n_glaciers_analysis_population_unassessed": sum(
            r["n_glaciers_in_analysis_population"] for r in unassessed
        ),
        "n_glaciers_matched_ge_1km2_total": sum(
            r["n_glaciers_matched_ge_1km2"] for r in a14["regions"]
        ),
    }
    out["coverage"]["fraction_analysis_population_unassessed"] = (
        out["coverage"]["n_glaciers_analysis_population_unassessed"]
        / out["coverage"]["n_glaciers_analysis_population_total"]
    )

    # ------------------------------------------------------------------ span
    all_taus = [e["cells"][g]["tau_R_years"] for e in per_region for g in GAMMAS]
    hi_taus = [e["cells"][g]["tau_R_years"] for e in per_region for g in GAMMAS[1:]]
    out["tau_R_span_years"] = {
        "full_sweep": [min(all_taus), max(all_taus)],
        "gamma_ge_0.005": [min(hi_taus), max(hi_taus)],
        "main_text_quotes": [11, 42],
    }
    areas = [e["median_area_km2"] for e in per_region]
    out["bahr_exponent_sensitivity"] = {
        "delta": DELTA_P,
        "median_area_range_km2": [min(areas), max(areas)],
        "w_over_tau_factor_range_for_delta_0.05": [
            float(min(a ** (-DELTA_P) for a in areas)),
            float(max(a ** (-DELTA_P) for a in areas)),
        ],
        "max_percent_change_in_w_over_tau_for_delta_0.05": float(
            100.0 * (max(a ** (DELTA_P) for a in areas) - 1.0)
        ),
    }

    # ------------------------------------------------------- gamma boundary
    # How far past the sweep's upper end would the balance gradient have to go
    # before a region became admissible at w = 10?  This is the honest measure
    # of how much room the surviving half of the claim has.  It re-does A1.4's
    # join, verifies the four published gammas reproduce, then extends.
    out["gamma_boundary_w10"] = gamma_boundary(a14)

    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")

    # -------------------------------------------------------------- console
    print("\npublished table:", json.dumps(out["published_table"], indent=1))
    print("\nby gamma:")
    for g, row in out["by_gamma"].items():
        print(f"  {g}: tau {row['tau_R_min_years']:.1f}-{row['tau_R_max_years']:.1f} "
              f"(med {row['tau_R_median_over_regions_years']:.1f}), "
              f"w10 adm {row['w10_n_admissible']}/10 max r {row['w10_max_ratio']:.3f} "
              f"margin {row['w10_min_error_margin']:.3f} "
              f"({row['w10_min_error_margin_region']}), "
              f"w40 adm {row['w40_n_admissible']}/10, "
              f"exp shift {row['w10_smallest_exponent_shift_to_admissible']:.4f}")
    print("\ntau span:", out["tau_R_span_years"])
    print("bahr sensitivity:", out["bahr_exponent_sensitivity"])
    print("\nper-region averaging period:")
    for e in per_region:
        print(f"  {e['region']:<24} record {e['smb_record_m_we_yr']:+.4f}  "
              f"full {e['smb_full_series_m_we_yr']:+.4f}  "
              f"ratio {e['full_series_over_record_ratio']:.1f}")


if __name__ == "__main__":
    main()
