"""Dual-metric CSD region table.

Combines the existing per-glacier area-CSD pipeline (``glacier_resilience_
metrics.csv``) — reduced to a regional-level Spearman ρ(ΔAR1, fractional
area loss), which is the H1 statistic the manuscript already uses — with
the new regional-mean mass-CSD pipeline (area-weighted regional mean SMB
from Dussaillant 2025) to produce one row per RGI region containing:

  - n_glaciers_area              — sample size in the area pipeline
  - area_rho_regional            — Spearman ρ(ΔAR1, frac_loss), regional
                                   H1 statistic
  - area_p_regional              — its p-value
  - area_pos_frac                — per-glacier Kendall-τ positive at p<0.05
  - mass_tau_regional            — Kendall-τ on rolling AR1 of the area-
                                   weighted regional mean SMB
  - mass_p_regional              — its p-value
  - mass_regime_shift_year       — Pettitt change-point year on the
                                   regional mean SMB
  - classification               — joint regime label:
        * "classical_both"       — area-H1 ρ>0 sig, mass-τ>0 sig
        * "mass_loss_masked"     — area-H1 ρ≤0 or ns, mass-τ>0 sig
                                   (the load-bearing new finding)
        * "area_only"            — area-H1 ρ>0 sig, mass-τ null
                                   (calving / size-heterogeneity)
        * "discordant_falling"   — mass-τ < 0 significantly
        * "refugia"              — both null

Writes ``glacier_outputs/paper/regional_dual_metric_csd.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from glacier_toolkit.analyze import resilience_mass as rm
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift")
RESILIENCE_CSV = ROOT / "glacier_outputs/paper/glacier_resilience_metrics.csv"
MASTER_CSV = ROOT / "glacier_outputs/paper/glacier_zfold_master.csv"
OUT_CSV = ROOT / "glacier_outputs/paper/regional_dual_metric_csd.csv"

# Empirical-null FP rates @ phi=0.5, n=49 — from the AR(1) calibration in
# tests/test_resilience_mass.py and the prior area calibration.
AREA_FP_FLOOR = 0.225  # from manuscript Methods
MASS_FP_FLOOR = 0.242  # from tests/test_resilience_mass.py at phi=0.5
ALPHA = 0.05


def classify(area_rho: float, area_p: float, mass_tau: float, mass_p: float) -> str:
    """Joint classification on the two regional-level statistics.

    Area-H1 is the manuscript's existing regional Spearman ρ(ΔAR1, frac_loss);
    mass-H1 is the new regional-mean Kendall-τ on rolling AR1 of SMB.
    """
    if np.isnan(mass_tau) or np.isnan(mass_p):
        return "no_mass_data"
    area_pos = (area_rho > 0) and np.isfinite(area_p) and (area_p < ALPHA)
    mass_pos = (mass_tau > 0) and (mass_p < ALPHA)
    mass_neg = (mass_tau < 0) and (mass_p < ALPHA)
    if area_pos and mass_pos:
        return "classical_both"
    if not area_pos and mass_pos:
        return "mass_loss_masked"
    if mass_neg:
        return "discordant_falling"
    if area_pos and not mass_pos:
        return "area_only"
    return "refugia"


def build_dual_metric_table() -> pd.DataFrame:
    # 1.  Area-CSD: per-glacier table → region-aggregated stats
    res = pd.read_csv(RESILIENCE_CSV)
    assert_unique(res, context="wp8_dual metrics")
    area_pos = (res["ar1_kendall_tau"] > 0) & (res["ar1_kendall_p"] < ALPHA)
    res = res.assign(area_pos=area_pos)

    region_rows: list[dict] = []
    for region, g in res.groupby("glacier_region"):
        g = g.dropna(subset=["delta_ar1", "frac_loss"])
        if len(g) < 30:
            continue
        rho, p = stats.spearmanr(g["delta_ar1"], g["frac_loss"])
        region_rows.append(
            {
                "glacier_region": region,
                "n_glaciers_area": int(g["glac_id"].nunique()),
                "area_rho_regional": float(rho),
                "area_p_regional": float(p),
                "area_pos_frac": float(area_pos[res["glacier_region"] == region].mean()),
            }
        )
    area_agg = pd.DataFrame(region_rows)
    area_agg["area_pos_frac_floor"] = AREA_FP_FLOOR

    # 2.  Mass-CSD: regional mean SMB
    mass_df = rm.load_mass_balance()
    mass_csd = rm.regional_mass_csd(mass_df)
    mass_csd = mass_csd.rename(
        columns={
            "kendall_tau_ar1": "mass_tau_regional",
            "kendall_p_ar1": "mass_p_regional",
            "regime_shift_year": "mass_regime_shift_year",
            "n_glaciers": "n_glaciers_mass",
        }
    )[
        [
            "glacier_region",
            "mass_tau_regional",
            "mass_p_regional",
            "mass_regime_shift_year",
            "delta_ar1",
            "n_glaciers_mass",
            "total_area_km2",
        ]
    ]
    mass_csd = mass_csd.rename(columns={"delta_ar1": "mass_delta_ar1"})

    # 3.  Join
    joined = area_agg.merge(mass_csd, on="glacier_region", how="outer")
    joined["mass_fp_floor"] = MASS_FP_FLOOR

    # 4.  Classify
    joined["classification"] = joined.apply(
        lambda r: classify(
            r.get("area_rho_regional", np.nan),
            r.get("area_p_regional", np.nan),
            r.get("mass_tau_regional", np.nan),
            r.get("mass_p_regional", np.nan),
        ),
        axis=1,
    )

    # 5.  Sort by mass-tau descending so the headline row is the strongest
    joined = joined.sort_values("mass_tau_regional", ascending=False).reset_index(drop=True)
    return joined


def main() -> None:
    out = build_dual_metric_table()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("=== Dual-metric CSD region table ===")
    print(
        out[
            [
                "glacier_region",
                "n_glaciers_area",
                "area_rho_regional",
                "area_p_regional",
                "mass_tau_regional",
                "mass_p_regional",
                "mass_regime_shift_year",
                "classification",
            ]
        ].to_string(index=False)
    )
    print()
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
