#!/usr/bin/env python3
"""SI Sect. S12 (resolving power) -- the few numbers the section needs that
are not already archived under glacier_outputs/stage_a/.

Everything load-bearing in S12 comes from

    glacier_outputs/stage_a/t1_blind_fraction.json          (compute agent)
    glacier_outputs/stage_a/verify_T1_blind_fraction.json   (verifier; wins)
    glacier_outputs/stage_a/t4_asserted_not_computed.json   (threshold sweep)
    glacier_outputs/stage_a/verify_T4_asserted_not_computed.json (wins)

This script adds only the derived quantities those files do not carry:

  1. Wilson 95% intervals on the CONSERVATIVE (full 95% CI inside the margin)
     equivalence counts.  t1_blind_fraction.json carries Wilson intervals for
     the standard-TOST column only.
  2. Wilson 95% intervals on the equivalence restatements of the headline,
     271/24,941 and 196/24,941, and on the compute agent's superseded
     584/24,941, so the section can quote the old number with an interval.
  3. Central Europe's equivalence counts at all four margins (the archived
     files carry the 0.25 %/yr margin only).
  4. The two-sided t critical value at the Central Europe median record.
  5. Whether Central Europe really is the highest region in EVERY
     record-length stratum once regions below the n >= 25 reporting cut used
     by T1's within-stratum table are included.

Method for the trend standard error is T1's, unchanged: se = |rate| / |t_obs|
with t_obs recovered from the reported two-sided p-value and df = n_years_clean
- 2.  The verifier established that this inversion is exact (max relative
error 9e-13 against an OLS refit from the raw annual series for 9,684
glaciers in 7 regions).

Read-only.  Writes glacier_outputs/stage_a/si_S12_resolving_power.json.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
MATCHED = ROOT / "glacier_outputs/paper/validation/hugonnet_matched.csv"
OUT = ROOT / "glacier_outputs/stage_a/si_S12_resolving_power.json"

ALPHA = 0.05
MB_THRESHOLD = 0.25
MARGINS = [0.10, 0.25, 0.50, 1.00]
STRATA = [(10, 20), (21, 25), (26, 30), (31, 35), (36, 38), (39, 41)]
MIN_STRATUM_N = 10


def git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def wilson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = stats.norm.isf(alpha / 2)
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(ctr - half), float(ctr + half)]


def load() -> pd.DataFrame:
    df = pd.read_csv(MATCHED, low_memory=False)
    d = df.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()
    d["blind"] = (d["retreat_p"] >= ALPHA) & (d["dmdtda"].abs() > MB_THRESHOLD)
    d["material"] = d["dmdtda"].abs() > MB_THRESHOLD
    d["rate_frac"] = d["retreat_rate_km2_per_year"] / d["db_area_km2"] * 100.0
    d["df"] = d["n_years_clean"] - 2
    d = d[d["df"] >= 1].copy()
    t_obs = stats.t.isf(d["retreat_p"].clip(1e-300, 1 - 1e-12) / 2.0, d["df"])
    d["se_frac"] = d["rate_frac"].abs() / t_obs
    return d


def main() -> int:
    d = load()
    n = len(d)
    b = d[d["blind"]].copy()
    nb = len(b)
    out: dict = {
        "task": "SI S12 resolving power -- derived quantities not archived elsewhere",
        "git_sha": git_sha(),
        "n_matched": int(n),
        "n_unresolved": int(nb),
        "provenance": (
            "all primary numbers in SI S12 come from t1_blind_fraction.json and "
            "verify_T1_blind_fraction.json; where they differ the verifier wins"
        ),
    }

    # -- 1/2. margin sweep, both columns, both with Wilson intervals ------
    sweep = {}
    tc90 = stats.t.isf(0.05, b["df"])
    tc95 = stats.t.isf(0.025, b["df"])
    for m in MARGINS:
        k90 = int(((b["rate_frac"].abs() + tc90 * b["se_frac"]) < m).sum())
        k95 = int(((b["rate_frac"].abs() + tc95 * b["se_frac"]) < m).sum())
        sweep[f"{m:.2f}"] = {
            "n_unresolved": nb,
            "n_tost90": k90,
            "frac_tost90": k90 / nb,
            "wilson95_tost90": wilson(k90, nb),
            "n_conservative95": k95,
            "frac_conservative95": k95 / nb,
            "wilson95_conservative95": wilson(k95, nb),
        }
        print(f"[1] margin {m:.2f} %/yr: TOST {k90:,}/{nb:,} = {k90/nb:.4f}  "
              f"conservative {k95:,}/{nb:,} = {k95/nb:.4f}")
    out["margin_sweep"] = sweep

    # -- restatements of the headline over the whole matched population ---
    tc90_all = stats.t.isf(0.05, d["df"])
    tc95_all = stats.t.isf(0.025, d["df"])
    stable90 = (d["rate_frac"].abs() + tc90_all * d["se_frac"]) < MB_THRESHOLD
    stable95 = (d["rate_frac"].abs() + tc95_all * d["se_frac"]) < MB_THRESHOLD
    k_unres_stable90 = int((d["blind"] & stable90).sum())
    k_unres_stable95 = int((d["blind"] & stable95).sum())
    k_material_stable90 = int((d["material"] & stable90).sum())
    out["headline_restatements"] = {
        "unresolved_and_equivalent_tost90": {
            "k": k_unres_stable90, "n": int(n), "frac": k_unres_stable90 / n,
            "wilson95": wilson(k_unres_stable90, n)},
        "unresolved_and_equivalent_conservative95": {
            "k": k_unres_stable95, "n": int(n), "frac": k_unres_stable95 / n,
            "wilson95": wilson(k_unres_stable95, n)},
        "compute_agent_superseded_material_and_equivalent": {
            "k": k_material_stable90, "n": int(n), "frac": k_material_stable90 / n,
            "wilson95": wilson(k_material_stable90, n),
            "n_of_these_with_a_significant_area_trend":
                int((d["material"] & stable90 & ~d["undetected"]).sum())
                if "undetected" in d else
                int((d["material"] & stable90 & (d["retreat_p"] < ALPHA)).sum()),
            "note": ("584/24,941 = 2.34% was T1's replacement headline; it "
                     "counts glaciers whose area trend IS significant but "
                     "small, which are not unresolved"),
        },
    }
    print(f"[2] restated headline: {k_unres_stable90:,}/{n:,} = "
          f"{k_unres_stable90/n:.4f} (TOST), {k_unres_stable95:,}/{n:,} = "
          f"{k_unres_stable95/n:.4f} (conservative); superseded "
          f"{k_material_stable90:,}/{n:,} = {k_material_stable90/n:.4f}")

    # -- 3. Central Europe at every margin --------------------------------
    ce = b[b["glacier_region"] == "Central Europe"].copy()
    tc90c = stats.t.isf(0.05, ce["df"])
    tc95c = stats.t.isf(0.025, ce["df"])
    ce_out = {"n_unresolved": int(len(ce))}
    for m in MARGINS:
        ce_out[f"{m:.2f}"] = {
            "n_tost90": int(((ce["rate_frac"].abs() + tc90c * ce["se_frac"]) < m).sum()),
            "n_conservative95": int(((ce["rate_frac"].abs() + tc95c * ce["se_frac"]) < m).sum()),
        }
    out["central_europe_margin_sweep"] = ce_out
    print(f"[3] Central Europe: {ce_out}")

    # -- 4. t critical value at the Central Europe median record ----------
    ce_all = d[d["glacier_region"] == "Central Europe"]
    med_ny = float(ce_all["n_years_clean"].median())
    out["central_europe_tcrit"] = {
        "median_n_years_clean": med_ny,
        "df": med_ny - 2,
        "t_crit_two_sided_0.05": float(stats.t.isf(0.025, med_ny - 2)),
        "median_abs_rate_pct_per_yr": float(ce_all["rate_frac"].abs().median()),
        "median_se_pct_per_yr": float(ce_all["se_frac"].median()),
        "ratio_of_medians": float(ce_all["rate_frac"].abs().median()
                                  / ce_all["se_frac"].median()),
    }
    print(f"[4] Central Europe t_crit at df={med_ny-2:.0f}: "
          f"{stats.t.isf(0.025, med_ny-2):.3f}")

    # -- 5. is Central Europe highest in every record-length stratum? -----
    strat = {}
    for lo, hi in STRATA:
        s = d[(d["n_years_clean"] >= lo) & (d["n_years_clean"] <= hi)]
        g = s.groupby("glacier_region")["blind"].agg(["size", "mean"])
        g = g[g["size"] >= MIN_STRATUM_N].sort_values("mean", ascending=False)
        rows = [{"region": r, "n": int(v["size"]), "blind_frac": float(v["mean"])}
                for r, v in g.iterrows()]
        strat[f"{lo}-{hi}"] = {
            "n_regions_at_n_ge_10": len(rows),
            "top": rows[0] if rows else None,
            "central_europe": next(
                (r for r in rows if r["region"] == "Central Europe"), None),
            "ranking": rows,
        }
        print(f"[5] {lo}-{hi}: top = {rows[0] if rows else None}")
    out["record_length_strata_all_regions_n_ge_10"] = strat
    out["central_europe_highest_in_every_stratum_at_n_ge_10"] = all(
        v["top"] is not None and v["top"]["region"] == "Central Europe"
        for v in strat.values()
    )

    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
