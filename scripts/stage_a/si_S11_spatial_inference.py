#!/usr/bin/env python3
"""SI Sect. S11 — audit of the two spatial-inference tests the SI reports.

Two things are checked here, both of them bookkeeping rather than new science.

(1) The exchangeability statistic.  ``scripts/stage_a/a1_3_exchangeability.py``
    archives the per-region area--mass rho and their spread; this script
    re-derives the spread from that archive and confirms which regions set its
    endpoints, so the number quoted in S11 is traceable without rerunning
    10,000 permutations.

(2) The population the neighbour-concordance test is computed on.  The old SI
    section describes it as ``glaciers with a statistically significant area
    trend ... within 25 km``.  The shipped code
    (``scripts/wp26_neighbor_concordance.py``) selects on
    ``ar1_kendall_p < 0.05`` -- the trend in the ROLLING LAG-1
    AUTOCORRELATION of area, not the area trend -- with k = 5 neighbours
    within R = 30 km.  This script reproduces the selection counts from
    ``glacier_outputs/paper/glacier_resilience_metrics.csv`` so the corrected
    description in S11 can be checked, and states the flagged fraction against
    the surrogate false-positive floor at the production window.

Output: glacier_outputs/stage_a/si_S11_spatial_inference.json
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
PAPER = ROOT / "glacier_outputs" / "paper"
STAGE_A = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = STAGE_A / "si_S11_spatial_inference.json"

RES_CSV = PAPER / "glacier_resilience_metrics.csv"
WP26_JSON = PAPER / "wp26_neighbor_concordance.json"
FLOOR_CSV = PAPER / "empirical_floor_diagnostic.csv"

ALPHA = 0.05


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> None:
    STAGE_A.mkdir(parents=True, exist_ok=True)

    # ---- (1) exchangeability statistic, from the archived per-region rho ----
    a13 = json.loads((STAGE_A / "a1_3_exchangeability.json").read_text())
    rhos = a13["observed_per_region_rho"]
    lo_region = min(rhos, key=rhos.get)
    hi_region = max(rhos, key=rhos.get)
    exchange = {
        "n_regions": len(rhos),
        "min_region": lo_region,
        "min_rho": rhos[lo_region],
        "max_region": hi_region,
        "max_rho": rhos[hi_region],
        "spread_recomputed": rhos[hi_region] - rhos[lo_region],
        "spread_archived": a13["observed_spread"],
        "n_glaciers": a13["provenance"]["n_glaciers"],
        "regions_dropped_below_min": a13["provenance"]["regions_dropped_below_min"],
        "published_wp14_statistic": a13["published_test_being_replaced"]["statistic"],
        "published_wp14_spread": a13["published_test_being_replaced"]["observed_spread"],
        "published_wp14_contains_mass_balance": a13["published_test_being_replaced"][
            "contains_mass_balance_data"
        ],
        "published_wp14_n_regions": a13["published_test_being_replaced"]["n_regions"],
    }
    wp14_rho = a13["published_test_being_replaced"]["per_region_rho"]
    exchange["published_wp14_min_region"] = min(wp14_rho, key=wp14_rho.get)
    exchange["published_wp14_min_rho"] = wp14_rho[exchange["published_wp14_min_region"]]
    exchange["published_wp14_max_region"] = max(wp14_rho, key=wp14_rho.get)
    exchange["published_wp14_max_rho"] = wp14_rho[exchange["published_wp14_max_region"]]

    # ---- (2) the neighbour-concordance selection ----
    df = pd.read_csv(RES_CSV)
    n_rows, n_unique = len(df), int(df["glac_id"].nunique())
    sub = df.dropna(subset=["ar1_kendall_tau", "ar1_kendall_p", "lat", "lon"]).copy()
    sign = np.sign(sub["ar1_kendall_tau"]).astype(int)
    sig = (sub["ar1_kendall_p"] < ALPHA) & (sign != 0)

    wp26 = json.loads(WP26_JSON.read_text())
    floor = pd.read_csv(FLOOR_CSV)
    w10 = floor[floor["window"] == 10] if "window" in floor.columns else floor
    floor_w10_median = float(w10["fp_rate"].median()) if "fp_rate" in w10.columns else float("nan")

    n_sig = int(sig.sum())
    n_pop = int(len(sub))
    selection = {
        "resilience_table_rows": n_rows,
        "resilience_table_unique_glaciers": n_unique,
        "with_finite_ar1_trend_and_position": n_pop,
        "n_significant_at_alpha_0.05": n_sig,
        "flagged_fraction": n_sig / n_pop,
        "n_positive_tau": int(((sign == 1) & sig).sum()),
        "n_negative_tau": int(((sign == -1) & sig).sum()),
        "share_positive_among_flagged": float(((sign == 1) & sig).sum() / n_sig),
        "n_regions_present": int(sub["glacier_region"].nunique()),
        "selection_variable": "ar1_kendall_p (rolling lag-1 autocorrelation trend), NOT the area trend",
        "k_neighbours": wp26["metadata"]["k_neighbors"],
        "radius_km": wp26["metadata"]["radius_km"],
        "surrogate_fp_floor_median_w10": floor_w10_median,
        "floor_share_of_flagged_set": (
            floor_w10_median / (n_sig / n_pop) if np.isfinite(floor_w10_median) else None
        ),
        "note": (
            "floor_share_of_flagged_set is the flagged fraction that the "
            "pure-noise floor alone would produce, divided by the observed "
            "flagged fraction. It assumes the floor applies to every glacier, "
            "which is an upper bound on the noise share only if the real-signal "
            "glaciers are detected at a rate above the floor."
        ),
    }

    # ---- (3) the floor is ONE-sided; the concordance selection is two-sided ----
    # resilience_mass.empirical_null_fp_rate counts surrogates with tau > 0 AND
    # p < alpha. wp26 flags a glacier on p < alpha regardless of sign. The
    # comparable noise expectation is therefore the two-sided rate, which we
    # measure here rather than assume by symmetry.
    import numpy as _np  # noqa: E402
    from glacier_toolkit.analyze import resilience_mass as rm  # noqa: E402
    from glacier_toolkit.analyze.resilience import csd_kendall_tau, rolling_ar1  # noqa: E402

    def two_sided_floor(noise: str, phi: float, detrend_kind: str, window: int,
                        n_years: int = 40, n_surr: int = 1000, seed: int = 7) -> dict:
        rng = _np.random.default_rng(seed)
        pos = neg = 0
        for _ in range(n_surr):
            if noise == "iid_gaussian":
                x = rng.standard_normal(n_years)
            elif noise == "ar1":
                x = rm.ar1_surrogate(n_years, phi, rng)
            else:
                raise ValueError(noise)
            resid = rm._detrend_extended(x, detrend_kind)
            _, ar1_vals = rolling_ar1(resid, window=window)
            tau, p = csd_kendall_tau(ar1_vals)
            if _np.isfinite(tau) and _np.isfinite(p) and p < ALPHA:
                if tau > 0:
                    pos += 1
                elif tau < 0:
                    neg += 1
        return {
            "noise": noise, "phi": phi, "detrend": detrend_kind, "window": window,
            "n_years": n_years, "n_surrogates": n_surr,
            "fp_rate_positive_tau": pos / n_surr,
            "fp_rate_negative_tau": neg / n_surr,
            "fp_rate_two_sided": (pos + neg) / n_surr,
        }

    floor_two_sided = [
        two_sided_floor("iid_gaussian", float("nan"), "linear", 10),
        two_sided_floor("iid_gaussian", float("nan"), "poly2", 10),
        two_sided_floor("ar1", 0.5, "poly2", 10),
    ]
    selection["two_sided_noise_floor"] = floor_two_sided
    selection["two_sided_floor_median"] = float(
        np.median([c["fp_rate_two_sided"] for c in floor_two_sided])
    )
    selection["observed_flagged_over_two_sided_floor"] = (
        (n_sig / n_pop) / selection["two_sided_floor_median"]
    )

    concordance = {
        "n_significant_total": wp26["n_significant_total"],
        "n_with_significant_neighbour": wp26["n_with_significant_neighbour"],
        "global_mean_fraction_opposite_sign": wp26["global_mean_fraction_opposite_sign"],
        "global_median_fraction_opposite_sign": wp26["global_median_fraction_opposite_sign"],
        "null_mean": wp26["spatial_shuffle_null_mean"],
        "null_q05": wp26["spatial_shuffle_null_q05"],
        "null_q95": wp26["spatial_shuffle_null_q95"],
        "p_empirical": wp26["empirical_p_lower_one_sided"],
        "n_shuffles": wp26["metadata"]["n_shuffle"],
        "per_region_min": wp26["per_region"][0],
        "per_region_max": wp26["per_region"][-1],
        "n_regions": len(wp26["per_region"]),
    }

    prededup = PAPER.parent / "paper_prededup_2026-07-28" / "wp26_neighbor_concordance.json"
    if prededup.exists():
        pre = json.loads(prededup.read_text())
        concordance["prededup"] = {
            "n_significant_total": pre["n_significant_total"],
            "n_with_significant_neighbour": pre["n_with_significant_neighbour"],
            "global_mean_fraction_opposite_sign": pre["global_mean_fraction_opposite_sign"],
        }

    payload = {
        "provenance": {
            "script": "scripts/stage_a/si_S11_spatial_inference.py",
            "git_sha": git_sha(),
            "inputs": [
                "glacier_outputs/stage_a/a1_3_exchangeability.json",
                "glacier_outputs/paper/glacier_resilience_metrics.csv",
                "glacier_outputs/paper/wp26_neighbor_concordance.json",
                "glacier_outputs/paper/empirical_floor_diagnostic.csv",
            ],
        },
        "exchangeability_statistic": exchange,
        "neighbour_concordance_selection": selection,
        "neighbour_concordance_result": concordance,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
