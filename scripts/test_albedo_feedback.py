"""Run the four proper ice-albedo feedback tests on ERA5 forecast_albedo
and surface_net_solar_radiation_sum.

Inputs (assumed present after `extract_era5_albedo.py` finishes):
  - glacier_outputs/paper/global_results_combined.csv   (retreat + CRU dT)
  - glacier_outputs/paper/era5_seb/per_glacier_with_precip_and_seb.csv
                                                        (existing ERA5 SEB)
  - glacier_outputs/paper/era5_seb/per_glacier_era5_albedo.csv   (new)

Tests:
  T1:  rho(retreat_rate, d_albedo)        — retreat -> less albedo (negative expected)
  T2:  rho(retreat_rate, d_SWnet)         — retreat -> more SW absorbed (positive expected)
  T3:  rho(dT, d_albedo)                  — warming -> less albedo (negative expected)
  T4:  across regions, rho[ rho(dT,ret),  -mean(d_albedo) ]
                                          — strong SAF regions show stronger coupling

Sanity:
  S1:  rho(d_albedo, d_SWnet)             — less albedo -> more absorbed (negative expected)
  S2:  rho(dT, d_SWnet)                   — warming -> more SW absorbed (positive expected, SAF prediction)

Outputs:
  glacier_outputs/paper/feedback_test_results.json
  glacier_outputs/paper/feedback_per_region.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan"), float("nan"), int(m.sum())
    r, p = stats.spearmanr(x[m], y[m])
    return float(r), float(p), int(m.sum())


def main():
    # ── Load and join ────────────────────────────────────────────────
    base = pd.read_csv(ROOT / "era5_seb" / "per_glacier_with_precip_and_seb.csv")
    albedo = pd.read_csv(ROOT / "era5_seb" / "per_glacier_era5_albedo.csv")

    df = base.merge(albedo, on="glac_id", how="inner")
    print(f"Joined: base {len(base):,} × albedo {len(albedo):,} → {len(df):,} rows")

    a_col = "era5_forecast_albedo_trend_per_decade"
    sw_col = "era5_surface_net_solar_radiation_sum_trend_per_decade"
    dt_col = "warming_rate_c_per_decade"
    dt_era5_col = "era5_temperature_2m_trend_per_decade"
    ret_col = "retreat_rate_km2_per_year"

    needed = [ret_col, dt_col, a_col, sw_col, "region_id"]
    df = df.dropna(subset=needed)
    print(f"After dropna on key columns: {len(df):,}")

    out = {"global": {}, "regions": []}

    # ── Global tests ─────────────────────────────────────────────────
    print(f"\n=== Global tests (n = {len(df):,}) ===")
    for label, x_col, y_col, expected in [
        ("T1: rho(retreat, d_albedo)", ret_col, a_col, "negative"),
        ("T2: rho(retreat, d_SWnet)", ret_col, sw_col, "positive"),
        ("T3: rho(dT_CRU, d_albedo)", dt_col, a_col, "negative"),
        ("T3': rho(dT_ERA5, d_albedo)", dt_era5_col, a_col, "negative"),
        ("S1: rho(d_albedo, d_SWnet)", a_col, sw_col, "negative"),
        ("S2: rho(dT_CRU, d_SWnet)", dt_col, sw_col, "positive"),
        ("    rho(dT_CRU, retreat) [headline]", dt_col, ret_col, "negative"),
    ]:
        r, p, n = spearman(df[x_col], df[y_col])
        ok = (expected == "negative" and r < 0) or (expected == "positive" and r > 0)
        verdict = "✓" if ok and p < 0.01 else ("?" if ok else "✗")
        print(f"  [{verdict}] {label:42s}  rho={r:+.3f}  p={p:.2e}  n={n:,}  (expected {expected})")
        out["global"][label] = {
            "rho": r,
            "p": p,
            "n": n,
            "expected": expected,
            "ok": bool(ok and p < 0.01),
        }

    # ── Per-region ───────────────────────────────────────────────────
    print("\n=== Per-region SAF and coupling ===")
    print(
        f"{'rid':>4}  {'name':30s}  {'n':>6}  {'cpl(dT,ret)':>12}  {'rho(ret,da)':>12}  {'rho(dT,da)':>11}  {'mean(da)':>10}"
    )
    region_rows = []
    for rid, g in df.groupby("region_id"):
        if len(g) < 30:
            continue
        name = g["glacier_region"].iloc[0] if "glacier_region" in g.columns else str(rid)
        rho_t_ret, _, _ = spearman(g[dt_col], g[ret_col])
        rho_ret_a, _, _ = spearman(g[ret_col], g[a_col])
        rho_t_a, _, _ = spearman(g[dt_col], g[a_col])
        mean_da = float(g[a_col].mean())
        region_rows.append(
            {
                "region_id": int(rid),
                "name": name,
                "n": len(g),
                "rho_dT_retreat": rho_t_ret,
                "rho_retreat_dalbedo": rho_ret_a,
                "rho_dT_dalbedo": rho_t_a,
                "mean_dalbedo": mean_da,
            }
        )
        print(
            f"{rid:>4}  {name[:30]:30s}  {len(g):>6,}  {rho_t_ret:>+12.3f}  {rho_ret_a:>+12.3f}  {rho_t_a:>+11.3f}  {mean_da:>+10.4f}"
        )

    out["regions"] = region_rows

    # ── T4: across regions ───────────────────────────────────────────
    if len(region_rows) >= 4:
        couplings = np.array([r["rho_dT_retreat"] for r in region_rows])
        # SAF strength proxy: regions with stronger albedo decline (more negative mean_da)
        # should show stronger coupling. So we expect rho(coupling, -mean_da) > 0,
        # equivalently rho(coupling, mean_da) < 0.
        saf_strength = -np.array([r["mean_dalbedo"] for r in region_rows])
        r4, p4 = stats.spearmanr(couplings, saf_strength)
        print(
            f"\nT4: across regions, rho[ rho(dT,ret),  -mean(d_albedo) ] = {r4:+.3f}  p={p4:.3f}  (n_regions={len(region_rows)})"
        )
        out["global"]["T4: cross-region SAF predicts coupling"] = {
            "rho": float(r4),
            "p": float(p4),
            "n": len(region_rows),
            "expected": "positive",
            "ok": bool(r4 > 0 and p4 < 0.10),  # relaxed threshold for n<10
        }

    # ── Save ─────────────────────────────────────────────────────────
    json_out = ROOT / "feedback_test_results.json"
    with open(json_out, "w") as f:
        json.dump(out, f, indent=2)
    csv_out = ROOT / "feedback_per_region.csv"
    pd.DataFrame(region_rows).to_csv(csv_out, index=False)
    print(f"\nWrote: {json_out}")
    print(f"Wrote: {csv_out}")

    # ── Verdict ──────────────────────────────────────────────────────
    n_pass = sum(1 for v in out["global"].values() if v.get("ok"))
    n_total = len(out["global"])
    print(f"\nVerdict: {n_pass}/{n_total} tests pass at the expected sign with p<0.01")
    if n_pass >= 5:
        print("  → BOLD framing supported: reframe paper around feedback signature")
    elif n_pass >= 3:
        print("  → MEDIUM framing supported: add supplementary feedback figure")
    else:
        print("  → MILD only: keep Discussion paragraph, do not add new figure")


if __name__ == "__main__":
    main()
