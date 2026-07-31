#!/usr/bin/env python3
"""
WP1.4 — R2 Recommendation 4b
Permutation test for the null hypothesis "regions are exchangeable" on the
H1 regional Spearman rho(delta_ar1, frac_loss).

Test statistic: spread = max(regional rho) - min(regional rho)

Procedure:
  - Use only regions with >= 30 glaciers (consistent with the existing
    classification used elsewhere in the paper).
  - Observed: per-region Spearman rho of (delta_ar1, frac_loss); take
    max - min.
  - Null: shuffle the 'glacier_region' label across all glaciers 10,000
    times (preserving the joint distribution of (delta_ar1, frac_loss)),
    recompute the spread under each shuffle.
  - Empirical p = (1 + #{null spreads >= observed}) / (1 + n_permutations),
    the add-one estimator of Davison & Hinkley (1997) — never exactly 0.

Outputs (absolute paths):
  - glacier_outputs/paper/permutation_test_regions.json
  - glacier_outputs/paper/permutation_null_distribution.csv
  - paper/figures/fig_permutation_null.pdf

Seed: 42. Honest reporting only — no fudged numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")  # vector backend per Springer Nature guidelines

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

# ---------------------------------------------------------------------------
# Springer Nature figure rc params (Helvetica/Arial, 6-7 pt, vector, type 42)
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.format": "pdf",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---------------------------------------------------------------------------
# Paths (absolute)
# ---------------------------------------------------------------------------
ROOT = Path("/home/bijanf/Documents/climate_shift")
IN_CSV = ROOT / "glacier_outputs/paper/glacier_resilience_metrics.csv"
OUT_JSON = ROOT / "glacier_outputs/paper/permutation_test_regions.json"
OUT_NULL_CSV = ROOT / "glacier_outputs/paper/permutation_null_distribution.csv"
OUT_FIG = ROOT / "paper/figures/fig_permutation_null.pdf"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_GLACIERS_PER_REGION = 30
N_PERMUTATIONS = 10_000
SEED = 42

# 88 mm = 3.464 in (Nature 1-column width)
FIG_WIDTH_IN = 88.0 / 25.4
FIG_HEIGHT_IN = 2.2  # compact aspect


def regional_rho_spread(
    region_codes: np.ndarray,
    delta_ar1: np.ndarray,
    frac_loss: np.ndarray,
    unique_codes: np.ndarray,
    counts: np.ndarray,
) -> tuple[float, dict[int, float]]:
    """
    Compute per-region Spearman rho(delta_ar1, frac_loss) and return
    (max - min, dict of per-region rho indexed by integer code).

    'unique_codes' and 'counts' refer to the ORIGINAL region label
    distribution: for each integer code k we slice rows where
    region_codes == k. Under permutation, the sizes match the original
    counts because we only shuffle labels.
    """
    rhos: dict[int, float] = {}
    for code in unique_codes:
        mask = region_codes == code
        x = delta_ar1[mask]
        y = frac_loss[mask]
        # Need at least 3 finite pairs for spearmanr to give a meaningful value.
        if x.size < 3:
            continue
        # Handle the (degenerate) constant-vector edge case: spearmanr returns
        # NaN if one input is constant. Skip such regions.
        if np.all(x == x[0]) or np.all(y == y[0]):
            continue
        rho, _ = spearmanr(x, y)
        if not np.isnan(rho):
            rhos[int(code)] = float(rho)
    if not rhos:
        return float("nan"), rhos
    values = np.array(list(rhos.values()))
    spread = float(values.max() - values.min())
    return spread, rhos


def main() -> None:
    print(f"[wp14] Loading {IN_CSV}")
    df = pd.read_csv(IN_CSV, usecols=["glac_id", "glacier_region", "delta_ar1", "frac_loss"])
    assert_unique(df, context="wp14 metrics")
    n_total = len(df)

    # Drop rows where delta_ar1 or frac_loss is NaN.
    df = df.dropna(subset=["delta_ar1", "frac_loss"]).copy()
    n_after_nan = len(df)
    print(f"[wp14] Rows: {n_total} -> {n_after_nan} after dropping NaN in delta_ar1/frac_loss")

    # Keep only regions with >= 30 glaciers.
    region_counts = df["glacier_region"].value_counts()
    kept_regions = region_counts[region_counts >= MIN_GLACIERS_PER_REGION].index
    df = df[df["glacier_region"].isin(kept_regions)].copy()
    print(
        f"[wp14] Kept {len(kept_regions)} regions with >= {MIN_GLACIERS_PER_REGION} glaciers "
        f"({len(df)} glaciers total)"
    )

    # Encode regions as integers for fast permutation.
    region_categories = pd.Categorical(df["glacier_region"])
    region_codes_obs = region_categories.codes.astype(np.int32)
    region_names = list(region_categories.categories)
    unique_codes, counts = np.unique(region_codes_obs, return_counts=True)

    delta_ar1 = df["delta_ar1"].to_numpy(dtype=np.float64)
    frac_loss = df["frac_loss"].to_numpy(dtype=np.float64)

    # ---------- OBSERVED ----------
    observed_spread, observed_rho_by_code = regional_rho_spread(
        region_codes_obs, delta_ar1, frac_loss, unique_codes, counts
    )
    observed_rho_by_region: dict[str, float] = {
        region_names[code]: rho for code, rho in observed_rho_by_code.items()
    }
    print(f"[wp14] OBSERVED test statistic (max rho - min rho) = {observed_spread:.6f}")
    print("[wp14] Per-region observed Spearman rho:")
    for region, rho in sorted(observed_rho_by_region.items(), key=lambda kv: kv[1]):
        print(f"    {region:<30s} rho = {rho:+.4f}")

    # ---------- PERMUTATION ----------
    rng = np.random.default_rng(SEED)
    null_spreads = np.empty(N_PERMUTATIONS, dtype=np.float64)

    # Work on a mutable copy of region_codes that we will shuffle in-place.
    perm_codes = region_codes_obs.copy()

    print(f"[wp14] Running {N_PERMUTATIONS} permutations (seed = {SEED})")
    for i in range(N_PERMUTATIONS):
        rng.shuffle(perm_codes)  # in-place permutation of labels
        spread, _ = regional_rho_spread(perm_codes, delta_ar1, frac_loss, unique_codes, counts)
        null_spreads[i] = spread
        if (i + 1) % 1000 == 0:
            print(f"    permutation {i + 1}/{N_PERMUTATIONS}")

    # ---------- p-value ----------
    finite = np.isfinite(null_spreads)
    n_finite = int(finite.sum())
    # Add-one estimator (Davison & Hinkley 1997): an empirical p-value is
    # never exactly 0 — with no exceedances the honest bound is 1/(n+1).
    n_exceed = int((null_spreads[finite] >= observed_spread).sum())
    p_empirical = float((1 + n_exceed) / (1 + n_finite))

    pct = {
        "p01": float(np.percentile(null_spreads[finite], 1)),
        "p05": float(np.percentile(null_spreads[finite], 5)),
        "p50": float(np.percentile(null_spreads[finite], 50)),
        "p95": float(np.percentile(null_spreads[finite], 95)),
        "p99": float(np.percentile(null_spreads[finite], 99)),
    }

    print(f"[wp14] Empirical p-value = {p_empirical:.6f}")
    print(f"[wp14] 95th percentile of null = {pct['p95']:.6f}")
    print(f"[wp14] 99th percentile of null = {pct['p99']:.6f}")

    # ---------- WRITE OUTPUTS ----------
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "observed_test_statistic": observed_spread,
        "observed_per_region_rho": observed_rho_by_region,
        "p_empirical": p_empirical,
        "n_permutations": N_PERMUTATIONS,
        "n_permutations_finite": n_finite,
        "percentiles_of_null": {
            "1%": pct["p01"],
            "5%": pct["p05"],
            "50%": pct["p50"],
            "95%": pct["p95"],
            "99%": pct["p99"],
        },
        "min_glaciers_per_region": MIN_GLACIERS_PER_REGION,
        "n_regions": len(unique_codes),
        "n_glaciers": len(df),
        "seed": SEED,
        "test_statistic_definition": "max(regional Spearman rho) - min(regional Spearman rho)",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[wp14] Wrote {OUT_JSON}")

    pd.DataFrame({"null_spread": null_spreads}).to_csv(OUT_NULL_CSV, index=False)
    print(f"[wp14] Wrote {OUT_NULL_CSV}")

    # ---------- FIGURE ----------
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN))
    ax.hist(
        null_spreads[finite],
        bins=50,
        color="#bdbdbd",
        edgecolor="#525252",
        linewidth=0.3,
    )
    ax.axvline(observed_spread, color="#d7301f", linewidth=1.2)
    ax.set_xlabel(
        r"max$_r\,\rho_r$ $-$ min$_r\,\rho_r$  "
        f"(observed = {observed_spread:.3f}, p = {p_empirical:.4f})"
    )
    ax.set_ylabel("Count (of 10,000 permutations)")

    # Panel letter (a) only — no other in-figure text.
    ax.text(
        -0.18,
        1.02,
        "a",
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(direction="out", length=2.5, width=0.5)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.5)

    fig.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"[wp14] Wrote {OUT_FIG}")

    # ---------- SUMMARY TO STDOUT ----------
    print("=" * 70)
    print("PERMUTATION TEST — REGIONAL EXCHANGEABILITY (H1)")
    print("=" * 70)
    print(f"Observed test statistic (max rho - min rho): {observed_spread:.6f}")
    print(f"Empirical p-value ({N_PERMUTATIONS} perms):    {p_empirical:.6f}")
    print(f"95th percentile of null distribution:         {pct['p95']:.6f}")
    print(f"99th percentile of null distribution:         {pct['p99']:.6f}")
    print("=" * 70)

    if p_empirical > 0.05:
        print("!" * 70)
        print("WARNING: empirical p > 0.05 — H0 of region exchangeability is NOT")
        print("rejected. This is UNEXPECTED for the H1 hypothesis tested in the")
        print("paper. Reporting honestly; no number has been adjusted.")
        print("!" * 70)
    else:
        print("Result: H0 of region exchangeability is REJECTED at alpha = 0.05.")
        if p_empirical < 0.001:
            print("       (p < 0.001 — strong evidence against exchangeability.)")


if __name__ == "__main__":
    main()
