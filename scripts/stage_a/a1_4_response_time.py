#!/usr/bin/env python3
"""Stage A / A1.4 — response time and admissibility, recomputed.

main_sciadv.tex:236 heads a section "No region passes a response-time
admissibility test at 40 years"; :59-60 says the abstract's criterion is one
"that no region satisfies at present record length"; :248 and :552-553 repeat
it. The supporting table, glacier_outputs/paper/response_time_per_region.csv,
is produced by scripts/wp20_response_time_per_region.py. Four things about it
have to be settled before any of those sentences can stand.

1.  It covers **11 regions, not 15.** The Dussaillant 2025 table it reads has
    no Iceland, South Asia East, South Asia West or New Zealand. Those four
    regions were never tested for the property the heading denies to all of
    them.

2.  Its shortest response time -- Caucasus and Middle East, 32.42 yr, the value
    the abstract quotes as the lower bound and the only region the text says
    "approaches" admissibility -- rests on **49 glaciers with a median area of
    0.161 km^2, of which 9 are at or above the 1 km^2 the paper analyses.**
    40 / 32.42 = 1.23, so on the manuscript's own numbers the Caucasus does not
    approach the admissible regime. It is inside it.

3.  Its per-glacier mean balance is averaged over **1915-2024**, not the
    1985-2024 record the paper analyses, which pulls the mean toward the much
    less negative early century and lengthens every response time.

4.  Most consequentially, it substitutes the **glacier-wide mass imbalance**
    for the **terminus ablation rate**. Johannesson's tau_R = H_bar / |b_t|
    takes b_t to be the ablation rate at the terminus in the reference state.
    wp20 sets b_t = 2 x (glacier-mean SMB), giving regional values of 0.24 to
    0.72 m w.e. yr^-1. Terminus ablation on a glacier that reaches its
    equilibrium line is larger than that by roughly an order of magnitude, and
    the substitution inflates tau_R by the same factor.

This script recomputes tau_R on the >= 1 km^2 population over 1985-2024, and
handles (4) without having to assert a terminus ablation rate. Two devices:

  * **Balance-gradient terminus estimate.** For a linear balance profile
    (Roe & Baker 2014), b_t = b_bar - gamma * (z_median - z_min), using the
    elevation columns already in global_results_combined.csv and sweeping the
    balance gradient gamma over its literature range rather than fixing it.

  * **Critical ablation rate.** Inverting the criterion, a region is admissible
    at window w when |b_t| >= H_bar / w. That threshold is a property of the
    region's geometry alone. It converts the disputed input into a number a
    reader can compare against any ablation measurement they trust, and it is
    the form in which the claim should be stated if it is stated at all.

Output: glacier_outputs/stage_a/a1_4_response_time.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glacier_toolkit.canonical import assert_unique  # noqa: E402

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a1_4_response_time.json"

DUS = PAPER / "glacier_mass_balance_dussaillant2025.csv"
COMBINED = PAPER / "global_results_combined.csv"
PUBLISHED = PAPER / "response_time_per_region.csv"

# Bahr (1997) V-A scaling, exactly as wp20 uses it.
BAHR_C, BAHR_GAMMA = 0.034, 1.375

RECORD_START, RECORD_END = 1985, 2024
WINDOWS = [10, 40]
#: Mass-balance gradients, m w.e. per metre of elevation per year. The span
#: brackets continental (dry, low gradient) through maritime (wet, high).
GAMMAS = [0.0025, 0.005, 0.0075, 0.010]


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()


def bahr_thickness_m(area_km2: np.ndarray) -> np.ndarray:
    return 1000.0 * BAHR_C * area_km2 ** (BAHR_GAMMA - 1.0)


def median_or_nan(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.median()) if len(s) else float("nan")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    combined = pd.read_csv(COMBINED, low_memory=False)
    assert_unique(combined, context="a1_4 combined")
    all_regions = sorted(combined["glacier_region"].dropna().unique())
    print(f"[a1.4] analysis population: {len(combined):,} glaciers, "
          f"{len(all_regions)} regions")

    dus = pd.read_csv(
        DUS, usecols=["rgi_id", "glacier_region", "year", "smb_m_we_yr", "area_km2"]
    )
    dus_regions = sorted(dus["glacier_region"].dropna().unique())
    missing = [r for r in all_regions if r not in dus_regions]
    print(f"[a1.4] Dussaillant 2025 covers {len(dus_regions)} regions; "
          f"absent from it: {missing}")

    # Per-glacier mean SMB over the record the paper analyses, not 1915-2024.
    in_record = dus[(dus["year"] >= RECORD_START) & (dus["year"] <= RECORD_END)]
    per_g_record = in_record.groupby("rgi_id", as_index=False).agg(
        smb_record=("smb_m_we_yr", "mean"), n_years_smb=("year", "count")
    )
    per_g_full = dus.groupby("rgi_id", as_index=False).agg(smb_full=("smb_m_we_yr", "mean"))
    print(f"[a1.4] SMB over {RECORD_START}-{RECORD_END}: {len(per_g_record):,} glaciers "
          f"(over 1915-2024: {len(per_g_full):,})")

    df = combined.merge(per_g_record, on="rgi_id", how="inner").merge(
        per_g_full, on="rgi_id", how="left"
    )
    df = df[df["db_area_km2"] >= 1.0].copy()
    print(f"[a1.4] joined to the >= 1 km^2 population: {len(df):,} glaciers, "
          f"{df['glacier_region'].nunique()} regions")

    df["H_bar_m"] = bahr_thickness_m(df["db_area_km2"].to_numpy())
    df["relief_below_median_m"] = df["elevation_median_m"] - df["elevation_min_m"]

    # wp20's construction, restricted to this population and record period.
    df["b_t_wp20"] = 2.0 * df["smb_record"]

    rows = []
    for region in all_regions:
        g = df[df["glacier_region"] == region]
        row: dict = {
            "region": region,
            "in_dussaillant": region in dus_regions,
            "n_glaciers_matched_ge_1km2": int(len(g)),
            "n_glaciers_in_analysis_population": int(
                (combined["glacier_region"] == region).sum()
            ),
        }
        if len(g) < 10:
            row["note"] = "fewer than 10 matched glaciers -- no response time computed"
            rows.append(row)
            continue

        H = median_or_nan(g["H_bar_m"])
        row["median_H_bar_m"] = H
        row["median_area_km2"] = median_or_nan(g["db_area_km2"])
        row["median_relief_below_median_elev_m"] = median_or_nan(g["relief_below_median_m"])
        row["median_smb_record_m_we_yr"] = median_or_nan(g["smb_record"])
        row["median_smb_full_series_m_we_yr"] = median_or_nan(g["smb_full"])

        # (a) wp20's own construction on this population and period.
        bt = g["b_t_wp20"]
        tau = np.where(bt < 0, -g["H_bar_m"] / bt, np.nan)
        row["wp20_construction"] = {
            "median_b_t_m_we_yr": median_or_nan(bt),
            "tau_R_years": float(np.nanmedian(tau)) if np.isfinite(tau).any() else None,
        }

        # (b) balance-gradient terminus estimate, swept over gamma.
        row["balance_gradient"] = {}
        for gamma in GAMMAS:
            b_t = g["smb_record"] - gamma * g["relief_below_median_m"]
            tau_g = np.where(b_t < 0, -g["H_bar_m"] / b_t, np.nan)
            med_tau = float(np.nanmedian(tau_g)) if np.isfinite(tau_g).any() else None
            row["balance_gradient"][f"gamma_{gamma}"] = {
                "median_b_t_m_we_yr": median_or_nan(b_t),
                "tau_R_years": med_tau,
                **{
                    f"w{w}_over_tau_R": (w / med_tau if med_tau else None) for w in WINDOWS
                },
                **{
                    f"admissible_at_w{w}": (bool(w / med_tau >= 1.0) if med_tau else None)
                    for w in WINDOWS
                },
            }

        # (c) the criterion inverted: ablation rate required for admissibility.
        row["critical_terminus_ablation_m_we_yr"] = {
            f"w{w}": (H / w if np.isfinite(H) else None) for w in WINDOWS
        }
        rows.append(row)

    # ---------------------------------------------------------------- report
    pub = pd.read_csv(PUBLISHED)
    print(f"\n[a1.4] published table covers {len(pub)} regions: "
          f"{sorted(pub['region'])}\n")

    print("  region                       n>=1km2   H_bar   tau_R      tau_R by balance gradient")
    print("                                            (m)  (wp20)   " + "  ".join(
        f"g={g:<6g}" for g in GAMMAS))
    for r in rows:
        if "median_H_bar_m" not in r:
            print(f"  {r['region']:<28s} {r['n_glaciers_matched_ge_1km2']:>7d}"
                  f"   -- {r.get('note', '')}")
            continue
        taus = "  ".join(
            f"{r['balance_gradient'][f'gamma_{g}']['tau_R_years']:7.1f}" for g in GAMMAS
        )
        print(f"  {r['region']:<28s} {r['n_glaciers_matched_ge_1km2']:>7d} "
              f"{r['median_H_bar_m']:7.1f} {r['wp20_construction']['tau_R_years']:7.1f}  {taus}")

    print("\n  Admissibility (w / tau_R >= 1):")
    for w in WINDOWS:
        for gamma in GAMMAS:
            ok = [
                r["region"] for r in rows
                if "balance_gradient" in r
                and r["balance_gradient"][f"gamma_{gamma}"][f"admissible_at_w{w}"]
            ]
            tested = [r["region"] for r in rows if "balance_gradient" in r]
            print(f"    w = {w:2d} yr, gamma = {gamma:<6g} -> {len(ok):2d} of {len(tested)} "
                  f"regions admissible" + (f": {ok}" if 0 < len(ok) <= 6 else ""))

    print("\n  Terminus ablation rate a region would need to be admissible "
          "(m w.e. yr^-1):")
    for r in rows:
        crit = r.get("critical_terminus_ablation_m_we_yr")
        if not crit:
            continue
        print(f"    {r['region']:<28s} w=40: {crit['w40']:5.2f}    w=10: {crit['w10']:5.2f}")

    summary = {
        "provenance": {
            "script": "scripts/stage_a/a1_4_response_time.py",
            "git_sha": git_sha(),
            "inputs": [str(COMBINED.relative_to(ROOT)), str(DUS.relative_to(ROOT))],
            "record_period": [RECORD_START, RECORD_END],
            "population": "db_area_km2 >= 1",
            "bahr_c": BAHR_C,
            "bahr_gamma": BAHR_GAMMA,
            "balance_gradients_m_we_per_m_per_yr": GAMMAS,
            "windows_years": WINDOWS,
        },
        "published_table_being_replaced": {
            "path": str(PUBLISHED.relative_to(ROOT)),
            "script": "scripts/wp20_response_time_per_region.py",
            "n_regions": int(len(pub)),
            "regions": sorted(pub["region"].tolist()),
            "regions_in_analysis_but_absent": [
                r for r in all_regions if r not in set(pub["region"])
            ],
            "caucasus_tau_R_years": float(
                pub.loc[pub["region"] == "Caucasus and Middle East",
                        "tau_R_years_johannesson"].iloc[0]
            ),
            "caucasus_record_over_tau_R": float(
                40.0 / pub.loc[pub["region"] == "Caucasus and Middle East",
                               "tau_R_years_johannesson"].iloc[0]
            ),
            "harrison_column_is_a_copy_of_johannesson": bool(
                (pub["tau_R_years_harrison"] == pub["tau_R_years_johannesson"]).all()
            ),
        },
        "regions": rows,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
