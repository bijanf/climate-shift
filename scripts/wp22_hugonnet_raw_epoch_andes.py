"""WP22 — Tropical-Andes Hugonnet 2021 raw 5/10-yr epoch acceleration test.

Climate-scientist round-5 critique C2: Dussaillant 2025 temporally
disaggregates Hugonnet 2021 decadal geodetic anchors via WGMS reference
glaciers, so rolling-AR1 on the resulting series is partly interpolation
autocorrelation.

This script runs a fully independent cross-check that does NOT use
Dussaillant temporal disaggregation: it compares the raw per-glacier
geodetic mass-balance rate (``dmdtda`` from Hugonnet 2021) between the
two non-overlapping 10-yr epochs 2000--2010 and 2010--2020.  If the
Tropical-Andes ensemble shows a paired-glacier shift in mass-loss rate
between the two epochs, *some* dynamical change is taking place on
decadal timescales independently of the Dussaillant pipeline.  This is
a weak test (only two epochs per glacier), but it is a fully independent
baseline.

Outputs
-------
glacier_outputs/paper/hugonnet_raw_epoch_andes.csv         (per glacier)
glacier_outputs/paper/hugonnet_raw_epoch_andes_summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path("/home/bijanf/Documents/climate_shift")
HUG = REPO_ROOT / "glacier_data/hugonnet/hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv"
OUT_CSV = REPO_ROOT / "glacier_outputs/paper/hugonnet_raw_epoch_andes.csv"
OUT_JSON = REPO_ROOT / "glacier_outputs/paper/hugonnet_raw_epoch_andes_summary.json"

RGI_REGION = 16  # Low Latitudes / Tropical Andes
COVERAGE_MIN = 0.70  # perc_area_meas is on 0-1 scale in Hugonnet 2021
EPOCH1 = "2000-01-01_2010-01-01"
EPOCH2 = "2010-01-01_2020-01-01"


def main() -> None:
    print("=" * 78)
    print(f"WP22 -- Hugonnet 2021 raw {EPOCH1} vs {EPOCH2}  (RGI region {RGI_REGION})")
    print("=" * 78)

    df = pd.read_csv(
        HUG,
        usecols=[
            "rgiid",
            "period",
            "area",
            "dhdt",
            "dmdtda",
            "err_dmdtda",
            "perc_area_meas",
            "valid_obs",
            "reg",
        ],
    )
    print(
        f"Loaded {len(df):,} Hugonnet rows; {(df['reg'] == RGI_REGION).sum():,} for region {RGI_REGION}"
    )
    trp = df[df["reg"] == RGI_REGION].copy()
    e1 = trp[trp["period"] == EPOCH1].rename(
        columns={
            "dmdtda": "dmdtda_e1",
            "err_dmdtda": "err_e1",
            "perc_area_meas": "cov_e1",
            "area": "area_e1",
            "valid_obs": "nobs_e1",
        }
    )
    e2 = trp[trp["period"] == EPOCH2].rename(
        columns={
            "dmdtda": "dmdtda_e2",
            "err_dmdtda": "err_e2",
            "perc_area_meas": "cov_e2",
            "area": "area_e2",
            "valid_obs": "nobs_e2",
        }
    )
    merged = pd.merge(
        e1[["rgiid", "dmdtda_e1", "err_e1", "cov_e1", "area_e1", "nobs_e1"]],
        e2[["rgiid", "dmdtda_e2", "err_e2", "cov_e2", "area_e2", "nobs_e2"]],
        on="rgiid",
    )
    merged["delta_dmdtda"] = merged["dmdtda_e2"] - merged["dmdtda_e1"]
    # negative delta = mass-loss-rate accelerated (more negative dmdtda) in 2010-2020
    print(f"  Glaciers with both epochs: {len(merged):,}")

    # Coverage-filtered analysis
    cov_mask = (
        merged["cov_e1"].notna()
        & merged["cov_e2"].notna()
        & (merged["cov_e1"] >= COVERAGE_MIN)
        & (merged["cov_e2"] >= COVERAGE_MIN)
        & merged["dmdtda_e1"].notna()
        & merged["dmdtda_e2"].notna()
    )
    cov = merged[cov_mask].copy()
    print(f"  Glaciers passing coverage filter ({COVERAGE_MIN}%): {len(cov):,}")

    # Area-weighted regional means per epoch
    def aw_mean(s_val: pd.Series, s_w: pd.Series) -> float:
        m = s_val.notna() & s_w.notna()
        if not m.any():
            return float("nan")
        return float(np.average(s_val[m], weights=s_w[m]))

    w_aw_e1 = aw_mean(cov["dmdtda_e1"], cov["area_e1"])
    w_aw_e2 = aw_mean(cov["dmdtda_e2"], cov["area_e2"])
    median_e1 = float(cov["dmdtda_e1"].median())
    median_e2 = float(cov["dmdtda_e2"].median())
    mean_e1 = float(cov["dmdtda_e1"].mean())
    mean_e2 = float(cov["dmdtda_e2"].mean())
    print(f"  Area-weighted dmdtda 2000-2010 = {w_aw_e1:+.4f} kg m^-2 yr^-1")
    print(f"  Area-weighted dmdtda 2010-2020 = {w_aw_e2:+.4f} kg m^-2 yr^-1")
    print(f"  Median dmdtda 2000-2010        = {median_e1:+.4f}")
    print(f"  Median dmdtda 2010-2020        = {median_e2:+.4f}")
    print(f"  Mean   dmdtda 2000-2010        = {mean_e1:+.4f}")
    print(f"  Mean   dmdtda 2010-2020        = {mean_e2:+.4f}")

    # Paired Wilcoxon signed-rank: H0: delta == 0
    w_stat, w_p_two = stats.wilcoxon(
        cov["dmdtda_e2"].to_numpy(),
        cov["dmdtda_e1"].to_numpy(),
        zero_method="wilcox",
        alternative="two-sided",
    )
    # One-sided alternative: H1: 2010-2020 more negative than 2000-2010 (acceleration)
    w_stat_lt, w_p_accel = stats.wilcoxon(
        cov["dmdtda_e2"].to_numpy(),
        cov["dmdtda_e1"].to_numpy(),
        zero_method="wilcox",
        alternative="less",
    )
    # One-sided alternative: H1: 2010-2020 less negative (deceleration)
    _, w_p_decel = stats.wilcoxon(
        cov["dmdtda_e2"].to_numpy(),
        cov["dmdtda_e1"].to_numpy(),
        zero_method="wilcox",
        alternative="greater",
    )

    print(f"  Paired Wilcoxon two-sided p (H0: delta == 0):           {w_p_two:.4g}")
    print(f"  Paired Wilcoxon one-sided p (accel: dmdtda_e2 < e1):    {w_p_accel:.4g}")
    print(f"  Paired Wilcoxon one-sided p (decel: dmdtda_e2 > e1):    {w_p_decel:.4g}")

    # Also do a paired t-test (parametric) for comparison
    t_stat, t_p_two = stats.ttest_rel(
        cov["dmdtda_e2"].to_numpy(),
        cov["dmdtda_e1"].to_numpy(),
        nan_policy="omit",
    )

    # Per-glacier write-out
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV.relative_to(REPO_ROOT)}  ({len(cov):,} rows)")

    summary = {
        "rgi_region": RGI_REGION,
        "region_label": "Low Latitudes (Tropical Andes)",
        "epoch1": EPOCH1,
        "epoch2": EPOCH2,
        "coverage_filter_frac": COVERAGE_MIN,
        "n_glaciers_with_both_epochs": len(merged),
        "n_glaciers_after_coverage_filter": len(cov),
        "area_weighted_dmdtda_e1": w_aw_e1,
        "area_weighted_dmdtda_e2": w_aw_e2,
        "median_dmdtda_e1": median_e1,
        "median_dmdtda_e2": median_e2,
        "mean_dmdtda_e1": mean_e1,
        "mean_dmdtda_e2": mean_e2,
        "wilcoxon_two_sided_p": float(w_p_two),
        "wilcoxon_one_sided_accel_p": float(w_p_accel),
        "wilcoxon_one_sided_decel_p": float(w_p_decel),
        "ttest_two_sided_p": float(t_p_two),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
