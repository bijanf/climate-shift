#!/usr/bin/env python3
"""Blocking pre-check: is the area-mass decoupling a unit artefact?

The published headline compares an area *trend* in km2/yr against a *specific*
mass balance in m w.e./yr (``validation/hugonnet_validation_stats.json``:
Pearson r = 0.028, Spearman rho = 0.421, OLS R2 = 0.00077, n = 32,821).

Area trend scales with glacier size; specific mass balance is size-normalised
by construction. Some of that near-zero R2 is therefore guaranteed by the unit
mismatch rather than by any physical decoupling, and it is the first thing a
referee will say.

This script re-runs the comparison size-normalised on both sides -- fractional
area change in %/yr against m w.e./yr -- on the deduplicated matched set, and
reports both forms side by side plus normaliser and quality-filter robustness.

Decision rule
-------------
The manuscript's headline survives if, size-normalised and deduplicated, the
rank correlation stays strong while the linear shared variance stays small.
If instead R2 rises materially, the headline changes shape and the outline
must be revised before any text is written.

Usage
-----
    python scripts/precheck_size_normalisation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glacier_toolkit.canonical import deduplicate
from glacier_toolkit.config import PAPER_OUT_DIR

MATCHED = PAPER_OUT_DIR / "validation" / "hugonnet_matched.csv"
MB_COL = "dmdtda"
RNG = np.random.default_rng(42)


def describe(x: pd.Series, y: pd.Series, label: str, n_boot: int = 2000) -> dict[str, float]:
    """Pearson, Spearman, OLS R2 and a bootstrap CI on Pearson r."""
    mask = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    xv = x[mask].to_numpy(float)
    yv = y[mask].to_numpy(float)
    if len(xv) < 50:
        return {"n": len(xv)}

    pr, pp = stats.pearsonr(xv, yv)
    sr, sp = stats.spearmanr(xv, yv)
    fit = stats.linregress(xv, yv)

    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, len(xv), len(xv))
        boot[i] = stats.pearsonr(xv[idx], yv[idx])[0]
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print(
        f"  {label:<44} n={len(xv):>6,}  "
        f"r={pr:+.4f} [{lo:+.4f},{hi:+.4f}]  rho={sr:+.4f}  R2={fit.rvalue**2:.5f}"
    )
    return {
        "n": len(xv),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
        "r_squared": float(fit.rvalue**2),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def main() -> None:
    raw = pd.read_csv(MATCHED, low_memory=False)
    print(f"\nLoaded {MATCHED.name}: {len(raw):,} rows, {raw.glac_id.nunique():,} unique glaciers\n")

    print("=" * 100)
    print("1. REPRODUCE THE PUBLISHED FORM (pre-dedup, km2/yr vs m w.e./yr)")
    print("=" * 100)
    describe(raw["retreat_rate_km2_per_year"], raw[MB_COL], "published: area trend km2/yr")

    print()
    print("=" * 100)
    print("2. DEDUPLICATED (rules R1-R3), same units")
    print("=" * 100)
    ded = deduplicate(raw, extra_keys=("period",), context="hugonnet_matched")
    print(f"  -> {len(ded):,} rows, {ded.glac_id.nunique():,} unique glaciers\n")
    describe(ded["retreat_rate_km2_per_year"], ded[MB_COL], "dedup: area trend km2/yr")

    print()
    print("=" * 100)
    print("3. SIZE-NORMALISED ON BOTH SIDES  <-- THE DECISION")
    print("=" * 100)
    results: dict[str, dict[str, float]] = {}
    for norm_col, tag in [
        ("db_area_km2", "GLIMS db_area"),
        ("rgi_area_km2", "RGI area"),
        ("ice_area_1990", "our NDSI area 1990"),
    ]:
        denom = ded[norm_col].where(ded[norm_col] > 0)
        frac = ded["retreat_rate_km2_per_year"] / denom * 100.0
        results[norm_col] = describe(frac, ded[MB_COL], f"fractional %/yr  ({tag})")

    print()
    print("=" * 100)
    print("4. ROBUSTNESS: Hugonnet quality filter and size strata")
    print("=" * 100)
    frac = ded["retreat_rate_km2_per_year"] / ded["db_area_km2"].where(ded["db_area_km2"] > 0) * 100
    ded = ded.assign(frac_area_pct_yr=frac)

    good = ded[ded["perc_area_meas"] >= 0.7]
    describe(good["frac_area_pct_yr"], good[MB_COL], "fractional, perc_area_meas >= 0.70")

    strong = ded[ded["retreat_p"] < 0.05]
    describe(strong["frac_area_pct_yr"], strong[MB_COL], "fractional, significant area trend only")

    for lo, hi in [(1, 2), (2, 5), (5, 20), (20, 1e6)]:
        sub = ded[(ded["db_area_km2"] >= lo) & (ded["db_area_km2"] < hi)]
        describe(sub["frac_area_pct_yr"], sub[MB_COL], f"fractional, area {lo}-{hi:g} km2")

    print()
    print("=" * 100)
    print("5. PER-REGION (fractional %/yr vs m w.e./yr, deduplicated)")
    print("=" * 100)
    rows = []
    for name, sub in ded.groupby("glacier_region"):
        m = sub["frac_area_pct_yr"].notna() & sub[MB_COL].notna()
        if int(m.sum()) < 50:
            continue
        x = sub.loc[m, "frac_area_pct_yr"].to_numpy(float)
        y = sub.loc[m, MB_COL].to_numpy(float)
        pr = stats.pearsonr(x, y)
        sr = stats.spearmanr(x, y)
        rows.append(
            {
                "region": name,
                "n": int(m.sum()),
                "pearson_r": pr[0],
                "pearson_p": pr[1],
                "spearman_rho": sr[0],
                "spearman_p": sr[1],
                "r_squared": pr[0] ** 2,
            }
        )
    per_region = pd.DataFrame(rows).sort_values("spearman_rho", ascending=False)
    print(per_region.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    out = PAPER_OUT_DIR / "precheck_size_normalisation_per_region.csv"
    per_region.to_csv(out, index=False)
    print(f"\n  Wrote {out}")

    print()
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)
    best = results["db_area_km2"]
    print(
        f"  Size-normalised, deduplicated: n={best['n']:,}  "
        f"rho={best['spearman_rho']:+.4f}  R2={best['r_squared']:.5f}"
    )
    strong_rank = abs(best["spearman_rho"]) > 0.25
    weak_linear = best["r_squared"] < 0.10
    if strong_rank and weak_linear:
        print("  -> HEADLINE SURVIVES: strong rank agreement, negligible linear shared variance.")
    elif not strong_rank:
        print("  -> STOP: rank correlation did not survive normalisation. Headline changes shape.")
    else:
        print("  -> STOP: linear shared variance is material. 'Rank not magnitude' is too strong.")


if __name__ == "__main__":
    main()
