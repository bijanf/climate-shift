"""WP25 — Per-region measured mass loss 1976-2024 from Dussaillant 2025.

Anchors the R9 alarming-finding framing. For each of the eleven RGI
regions with available mass-balance data, extracts:

    cum_smb_m_we           — cumulative area-weighted regional-mean SMB
                              (m w.e.) 1976-2024.  Negative means net
                              mass loss.
    trend_slope_m_we_yr2   — least-squares trend slope on annual area-
                              weighted regional-mean SMB (m w.e./yr per
                              year), and bootstrap 95% CI (1000 reps,
                              seed 42).
    total_mass_loss_gt     — total mass loss in Gt, computed as
                              (cum_smb_m_we * mean_total_area_km2 * 1e6
                              [m2/km2] * 0.917 [Mg/m^3 ice equivalent])
                              / 1e9 [Mg/Gt].  Sign convention: positive
                              number = mass lost.

No new data acquisition. Uses the cached Dussaillant 2025 CSV via
`glacier_toolkit.analyze.resilience_mass.regional_mean_smb`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(ROOT))

from glacier_toolkit.analyze import resilience_mass as rm

OUT_CSV = ROOT / "glacier_outputs/paper/wp25_per_region_mass_loss.csv"
OUT_JSON = ROOT / "glacier_outputs/paper/wp25_per_region_mass_loss.json"

YEAR_MIN = 1976
YEAR_MAX = 2024
N_BOOT = 1000
SEED = 42
ICE_DENSITY_MG_PER_M3 = 0.917  # m w.e. -> ice equivalent (917 kg/m^3)


def linreg_slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return float("nan")
    a, b = np.polyfit(x[mask], y[mask], 1)
    return float(a)


def bootstrap_slope_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 5:
        return float("nan"), float("nan")
    slopes = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        slopes[i] = linreg_slope(x[idx], y[idx])
    finite = slopes[np.isfinite(slopes)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))


def main() -> int:
    print("=" * 78)
    print("WP25  Per-region measured mass loss 1976-2024 (Dussaillant 2025)")
    print("=" * 78)

    mass = rm.load_mass_balance()
    reg = rm.regional_mean_smb(mass, year_min=YEAR_MIN, year_max=YEAR_MAX)

    rows = []
    for region, g in reg.groupby("glacier_region"):
        g = g.sort_values("year")
        years = g["year"].to_numpy(dtype=float)
        smb = g["smb_m_we_yr"].to_numpy(dtype=float)
        area_km2 = float(g["total_area_km2"].mean())
        if not np.isfinite(smb).any():
            continue
        cum = float(np.nansum(smb))
        slope = linreg_slope(years, smb)
        slope_lo, slope_hi = bootstrap_slope_ci(years, smb)
        # m w.e. -> Gt:
        #   cum_m_we is metres-water-equivalent integrated over years.
        #   mass_lost_Mg = cum_m_we * mean_area_m^2 * density_water = cum * area * 1.0 (water reference)
        #   in Gt: divide by 1e9 (Mg).  area_m2 = area_km2 * 1e6.
        # Convention: positive Gt = mass lost (so flip sign of cum).
        total_gt = -cum * area_km2 * 1.0e6 / 1.0e9  # using water density (1.0 Mg/m3)
        rows.append(
            {
                "glacier_region": region,
                "n_years": int(np.isfinite(smb).sum()),
                "mean_area_km2": area_km2,
                "cum_smb_m_we": cum,
                "trend_slope_m_we_yr2": slope,
                "trend_slope_lo": slope_lo,
                "trend_slope_hi": slope_hi,
                "total_mass_loss_gt": total_gt,
            }
        )

    df = pd.DataFrame(rows).sort_values("cum_smb_m_we").reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w") as f:
        json.dump(
            {
                "metadata": {
                    "script": "scripts/wp25_per_region_mass_loss.py",
                    "year_min": YEAR_MIN,
                    "year_max": YEAR_MAX,
                    "n_boot": N_BOOT,
                    "seed": SEED,
                    "ice_density_for_gt_conversion": ICE_DENSITY_MG_PER_M3,
                    "sign_convention": "cum_smb_m_we negative = net mass loss; total_mass_loss_gt positive = mass lost",
                },
                "regions": df.to_dict(orient="records"),
            },
            f,
            indent=2,
            default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else v,
        )

    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        200,
        "display.float_format",
        lambda v: f"{v:+.4g}",
    ):
        print(df.to_string(index=False))

    print()
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
