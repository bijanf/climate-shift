"""WP8 — wall-to-wall Hugonnet 2021 cross-validation of resilience metrics.

Replaces the earlier n = 17 named-glacier validation
(`wp8_hugonnet_validation.py`).  Hugonnet et al. (2021, *Nature*)
published wall-to-wall geodetic mass-balance rates for nearly every
RGI v6 glacier on Earth; the table is on disk at

    glacier_data/hugonnet/hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv

The pre-computed join between our GLIMS-keyed resilience metrics and
the Hugonnet RGI-keyed product lives at

    glacier_outputs/paper/validation/hugonnet_matched.csv

That file already carries `glac_id` ↔ `rgiid` and the full Hugonnet
columns; we simply join it to `glacier_resilience_metrics.csv` on
`glac_id` to attach the resilience signature (delta_ar1, delta_rho,
ar1_kendall_tau) per glacier.

Outputs
-------
    glacier_outputs/paper/wp8_hugonnet_walltowall.csv
    glacier_outputs/paper/wp8_hugonnet_walltowall.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
MATCH = ROOT / "validation" / "hugonnet_matched.csv"
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "wp8_hugonnet_walltowall.csv"
OUT_JSON = ROOT / "wp8_hugonnet_walltowall.json"

PERIOD_20YR = "2000-01-01_2020-01-01"

CLASSICAL_REGIONS = {
    "Greenland Periphery",
    "Arctic Canada South",
    "Arctic Canada North",
    "Southern Andes",
    "Central Europe",
    "Alaska",
    "Svalbard",
}


def boot_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 8:
        return np.nan, np.nan
    rhos = np.empty(n_boot)
    idx_all = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        idx = idx_all[i]
        r, _ = stats.spearmanr(x[idx], y[idx])
        rhos[i] = r
    return float(np.quantile(rhos, 0.025)), float(np.quantile(rhos, 0.975))


def main() -> None:
    # Load wall-to-wall matched join (33 461 rows of {glac_id, rgiid, period, …})
    match = pd.read_csv(MATCH)
    assert_unique(match, keys=("glac_id", "period"), context="wp8_walltowall matched")
    print(f"Hugonnet matched rows (all periods): {len(match):,}")
    print(f"Distinct periods: {sorted(match.period.dropna().unique())}")

    # Keep only the canonical 20-year (2000-2020) trend per glacier
    match20 = match[match["period"] == PERIOD_20YR].copy()
    print(f"  → 2000-2020 period subset: {len(match20):,}")

    # Load resilience metrics and join on glac_id
    res = pd.read_csv(RES)
    assert_unique(res, context="wp8_walltowall metrics")
    print(f"Resilience metrics rows: {len(res):,}")

    keep = ["glac_id", "delta_ar1", "delta_rho", "ar1_kendall_tau", "ar1_kendall_p", "frac_loss"]
    df = match20.merge(res[keep], on="glac_id", how="inner", suffixes=("", "_res"))
    print(f"After inner-join on glac_id: {len(df):,}")

    # Drop rows missing either side of any planned correlation
    df = df.dropna(subset=["dmdtda", "delta_ar1", "delta_rho", "ar1_kendall_tau"])
    df["is_classical"] = df["glacier_region"].isin(CLASSICAL_REGIONS)
    print(f"After dropping NaNs in (dmdtda, delta_ar1, delta_rho, ar1_kendall_tau): {len(df):,}")

    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")

    # ── Global Spearman correlations ──────────────────────────────
    summary: dict = {"n_global": len(df), "period": PERIOD_20YR}
    for metric in ["delta_ar1", "delta_rho", "ar1_kendall_tau"]:
        rho, p = stats.spearmanr(df[metric], df["dmdtda"])
        ci_lo, ci_hi = boot_spearman_ci(df[metric].values, df["dmdtda"].values)
        summary[f"rho_{metric}"] = float(rho)
        summary[f"p_{metric}"] = float(p)
        summary[f"ci_lo_{metric}"] = float(ci_lo)
        summary[f"ci_hi_{metric}"] = float(ci_hi)
        print(
            f"  Spearman(dmdtda, {metric:<18s}) = "
            f"{rho:+.4f}  [{ci_lo:+.3f}, {ci_hi:+.3f}]  p = {p:.3e}"
        )

    # ── Per-region Spearman on the headline metric ────────────────
    summary["per_region"] = {}
    for region, sub in df.groupby("glacier_region"):
        if len(sub) < 50:
            continue
        rho, p = stats.spearmanr(sub["delta_ar1"], sub["dmdtda"])
        ci_lo, ci_hi = boot_spearman_ci(sub["delta_ar1"].values, sub["dmdtda"].values)
        summary["per_region"][region] = {
            "n": len(sub),
            "rho_delta_ar1": float(rho),
            "p_delta_ar1": float(p),
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
            "is_classical": bool(region in CLASSICAL_REGIONS),
        }
    print("\nPer-region Spearman(dmdtda, delta_ar1):")
    for region, s in sorted(summary["per_region"].items(), key=lambda kv: kv[1]["rho_delta_ar1"]):
        flag = "C" if s["is_classical"] else "B"
        print(
            f"  [{flag}] {region:<28s}  n = {s['n']:>5d}  "
            f"ρ = {s['rho_delta_ar1']:+.3f}  "
            f"p = {s['p_delta_ar1']:.2e}"
        )

    # ── Stratified pools: classical vs buffered ───────────────────
    summary["classical_pool"] = {}
    summary["buffered_pool"] = {}
    for pool_name, mask in [
        ("classical_pool", df["is_classical"]),
        ("buffered_pool", ~df["is_classical"]),
    ]:
        sub = df[mask]
        if len(sub) < 50:
            continue
        for metric in ["delta_ar1", "ar1_kendall_tau"]:
            rho, p = stats.spearmanr(sub[metric], sub["dmdtda"])
            ci_lo, ci_hi = boot_spearman_ci(sub[metric].values, sub["dmdtda"].values)
            summary[pool_name]["n"] = len(sub)
            summary[pool_name][f"rho_{metric}"] = float(rho)
            summary[pool_name][f"p_{metric}"] = float(p)
            summary[pool_name][f"ci_lo_{metric}"] = float(ci_lo)
            summary[pool_name][f"ci_hi_{metric}"] = float(ci_hi)

    print(f"\nClassical pool  (n = {summary['classical_pool']['n']:,}):")
    print(
        f"  Spearman(dmdtda, delta_ar1)       = "
        f"{summary['classical_pool']['rho_delta_ar1']:+.4f}  "
        f"p = {summary['classical_pool']['p_delta_ar1']:.2e}"
    )
    print(
        f"  Spearman(dmdtda, ar1_kendall_tau) = "
        f"{summary['classical_pool']['rho_ar1_kendall_tau']:+.4f}  "
        f"p = {summary['classical_pool']['p_ar1_kendall_tau']:.2e}"
    )
    print(f"Buffered pool   (n = {summary['buffered_pool']['n']:,}):")
    print(
        f"  Spearman(dmdtda, delta_ar1)       = "
        f"{summary['buffered_pool']['rho_delta_ar1']:+.4f}  "
        f"p = {summary['buffered_pool']['p_delta_ar1']:.2e}"
    )
    print(
        f"  Spearman(dmdtda, ar1_kendall_tau) = "
        f"{summary['buffered_pool']['rho_ar1_kendall_tau']:+.4f}  "
        f"p = {summary['buffered_pool']['p_ar1_kendall_tau']:.2e}"
    )

    # ── Diagnostic: ρ vs absolute mass loss dmdt (Gt/yr) ──────────
    # If `dmdtda` (per-area rate) is confounded by glacier-size effects,
    # then `dmdt` (absolute mass loss in Gt/yr) is the cleaner proxy
    # for "this glacier is in advanced retreat".
    dfdmdt = df.dropna(subset=["dmdt"])
    summary["diagnostic_dmdt"] = {}
    for metric in ["delta_ar1", "ar1_kendall_tau"]:
        rho, p = stats.spearmanr(dfdmdt[metric], dfdmdt["dmdt"])
        summary["diagnostic_dmdt"][f"rho_{metric}"] = float(rho)
        summary["diagnostic_dmdt"][f"p_{metric}"] = float(p)
    print(f"\nDiagnostic — ρ vs absolute mass loss dmdt (n = {len(dfdmdt):,}):")
    print(
        f"  Spearman(dmdt, delta_ar1)       = "
        f"{summary['diagnostic_dmdt']['rho_delta_ar1']:+.4f}  "
        f"p = {summary['diagnostic_dmdt']['p_delta_ar1']:.2e}"
    )
    print(
        f"  Spearman(dmdt, ar1_kendall_tau) = "
        f"{summary['diagnostic_dmdt']['rho_ar1_kendall_tau']:+.4f}  "
        f"p = {summary['diagnostic_dmdt']['p_ar1_kendall_tau']:.2e}"
    )

    # Headline alias used by acceptance gate in plan
    summary["rho_global"] = summary["rho_delta_ar1"]
    summary["p_global"] = summary["p_delta_ar1"]
    summary["rho_classical_delta_ar1"] = summary["classical_pool"]["rho_delta_ar1"]
    summary["p_classical_delta_ar1"] = summary["classical_pool"]["p_delta_ar1"]
    summary["n_classical"] = summary["classical_pool"]["n"]

    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
