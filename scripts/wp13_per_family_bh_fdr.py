#!/usr/bin/env python3
"""
R2 Recommendation 6 — per-family Benjamini-Hochberg FDR correction.

For each hypothesis family (H1: regional CSD via rho; H2: climate decoupling
via per-glacier Delta-rho; H3: bimodality via BIC likelihood-ratio test),
apply BH-FDR SEPARATELY across the 12 RGI regions (those with >=30 glaciers).

H1 p_raw values come directly from regional_objective_classification.csv and
are passed through BH-FDR; the result is regression-checked against the
pre-existing p_bh column in that file.

H2 p_raw is computed per region as the one-sided (alternative='less')
Wilcoxon signed-rank p-value on the per-glacier delta_rho vector
(NaN-dropped) against null=0.

H3 p_raw is computed per region from the dBIC = BIC(1-comp) - BIC(2-comp)
column using the chi-square likelihood-ratio approximation with df=2.
When the 2-component mixture is favored (dBIC < 0 in the file's
convention: file's dBIC is reported as BIC_1 - BIC_2 i.e. negative when
2-comp wins), the LR statistic is -dBIC; otherwise p_h3 = 1.

Outputs:
  glacier_outputs/paper/regional_h1h2h3_pvals_unadjusted.csv
  glacier_outputs/paper/regional_h1h2h3_pvals_bh.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, wilcoxon
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs" / "paper"

H1_PATH = PAPER / "regional_objective_classification.csv"
H2_PATH = PAPER / "glacier_resilience_metrics.csv"
H3_PATH = PAPER / "bimodality_regimes_summary.csv"

OUT_RAW = PAPER / "regional_h1h2h3_pvals_unadjusted.csv"
OUT_BH = PAPER / "regional_h1h2h3_pvals_bh.csv"

ALPHA = 0.05
MIN_GLACIERS = 30


def _bh(pvals: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Return (reject, p_bh) using statsmodels' fdr_bh."""
    reject, p_bh, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
    return reject, p_bh


# ---------------------------------------------------------------------------
# H1: read existing per-region rho p-values
# ---------------------------------------------------------------------------
h1 = pd.read_csv(H1_PATH)
assert_unique(h1, keys=("glacier_region",), context="wp13 H1")
h1 = h1[h1["n_glaciers"] >= MIN_GLACIERS].copy()
h1 = h1[["glacier_region", "n_glaciers", "p_raw", "p_bh"]].rename(
    columns={"p_raw": "h1_p_raw", "p_bh": "h1_p_bh_existing"}
)
regions = h1["glacier_region"].tolist()
print(f"[H1] {len(regions)} regions with n>={MIN_GLACIERS}")

h1_reject_new, h1_p_bh_new = _bh(h1["h1_p_raw"].to_numpy())
h1["h1_p_bh"] = h1_p_bh_new
h1["h1_reject"] = h1_reject_new

# Regression check
max_diff = float(np.max(np.abs(h1["h1_p_bh"].to_numpy() - h1["h1_p_bh_existing"].to_numpy())))
print(f"[H1] max |p_bh_new - p_bh_existing| = {max_diff:.3e}")
mismatch_idx = np.where(
    np.abs(h1["h1_p_bh"].to_numpy() - h1["h1_p_bh_existing"].to_numpy()) > 1e-9
)[0]
if len(mismatch_idx) > 0:
    for i in mismatch_idx:
        print(
            f"  MISMATCH region={h1['glacier_region'].iloc[i]} "
            f"new={h1['h1_p_bh'].iloc[i]:.6e} existing={h1['h1_p_bh_existing'].iloc[i]:.6e}"
        )
assert max_diff < 1e-9, (
    f"H1 BH p-values diverge from regional_objective_classification.csv "
    f"(max abs diff = {max_diff:.3e})"
)
print("[H1] OK: BH p-values match existing classification within 1e-9.")


# ---------------------------------------------------------------------------
# H2: per-region one-sided Wilcoxon signed-rank on delta_rho < 0
# ---------------------------------------------------------------------------
gm = pd.read_csv(H2_PATH, usecols=["glac_id", "glacier_region", "delta_rho"])
assert_unique(gm, context="wp13 H2 metrics")
h2_rows = []
for region in regions:
    drho = gm.loc[gm["glacier_region"] == region, "delta_rho"].dropna().to_numpy()
    n_used = int(drho.size)
    if n_used < MIN_GLACIERS:
        # Defensive: H1 already filtered, but if for some reason H2 has too
        # few non-NaN values we still record what we can.
        p = np.nan
    else:
        # One-sample signed-rank vs 0, alternative 'less' tests H1: median < 0.
        res = wilcoxon(drho, alternative="less", zero_method="wilcox")
        p = float(res.pvalue)
    h2_rows.append({"glacier_region": region, "n_delta_rho": n_used, "h2_p_raw": p})

h2 = pd.DataFrame(h2_rows)
print(f"[H2] computed Wilcoxon p_raw for {len(h2)} regions")
h2_pvals = h2["h2_p_raw"].to_numpy()
if np.any(np.isnan(h2_pvals)):
    raise RuntimeError("NaN p-values in H2; cannot apply BH-FDR.")
h2_reject, h2_p_bh = _bh(h2_pvals)
h2["h2_p_bh"] = h2_p_bh
h2["h2_reject"] = h2_reject


# ---------------------------------------------------------------------------
# H3: per-region chi-square LRT on BIC difference, df=2
# ---------------------------------------------------------------------------
bim = pd.read_csv(H3_PATH)
assert_unique(bim, keys=("glacier_region",), context="wp13 H3")
# File reports dBIC = BIC(1-comp) - BIC(2-comp); negative => 2-comp favored.
# LR statistic for the alternative hypothesis (bimodal) is -dBIC when dBIC<0.
# Mixture-of-Gaussians 2-comp adds 3 parameters over 1-comp (one extra mean,
# one extra variance, one mixing weight), but the prompt prescribes df=2;
# we follow that prescription verbatim.
bim_map = bim.set_index("region")
h3_rows = []
for region in regions:
    if region not in bim_map.index:
        h3_rows.append({"glacier_region": region, "h3_dBIC": np.nan, "h3_p_raw": np.nan})
        continue
    dBIC = float(bim_map.loc[region, "dBIC"])
    if dBIC < 0:
        lr_stat = -dBIC
        p = float(1.0 - chi2.cdf(lr_stat, df=2))
    else:
        p = 1.0
    h3_rows.append({"glacier_region": region, "h3_dBIC": dBIC, "h3_p_raw": p})

h3 = pd.DataFrame(h3_rows)
print(f"[H3] computed LRT p_raw for {len(h3)} regions")
h3_pvals = h3["h3_p_raw"].to_numpy()
if np.any(np.isnan(h3_pvals)):
    raise RuntimeError("NaN p-values in H3; cannot apply BH-FDR.")
h3_reject, h3_p_bh = _bh(h3_pvals)
h3["h3_p_bh"] = h3_p_bh
h3["h3_reject"] = h3_reject


# ---------------------------------------------------------------------------
# Assemble outputs
# ---------------------------------------------------------------------------
raw = (
    h1[["glacier_region", "h1_p_raw"]]
    .merge(h2[["glacier_region", "h2_p_raw"]], on="glacier_region")
    .merge(h3[["glacier_region", "h3_p_raw"]], on="glacier_region")
)
raw.to_csv(OUT_RAW, index=False)

bh = (
    h1[["glacier_region", "n_glaciers", "h1_p_raw", "h1_p_bh", "h1_reject"]]
    .merge(
        h2[["glacier_region", "n_delta_rho", "h2_p_raw", "h2_p_bh", "h2_reject"]],
        on="glacier_region",
    )
    .merge(
        h3[["glacier_region", "h3_dBIC", "h3_p_raw", "h3_p_bh", "h3_reject"]], on="glacier_region"
    )
)
bh.to_csv(OUT_BH, index=False)

# ---------------------------------------------------------------------------
# Print final table
# ---------------------------------------------------------------------------
print()
print("=" * 110)
print("PER-FAMILY BH-FDR (alpha=0.05)  ---  R2 Recommendation 6")
print("=" * 110)
fmt = "{:<26s} {:>8s} {:>11s} {:>11s} {:>5s} | {:>11s} {:>11s} {:>5s} | {:>11s} {:>11s} {:>5s}"
print(
    fmt.format(
        "region",
        "n",
        "H1_p_raw",
        "H1_p_bh",
        "H1_R",
        "H2_p_raw",
        "H2_p_bh",
        "H2_R",
        "H3_p_raw",
        "H3_p_bh",
        "H3_R",
    )
)
print("-" * 110)
for _, r in bh.iterrows():
    print(
        fmt.format(
            r["glacier_region"][:26],
            f"{int(r['n_glaciers'])}",
            f"{r['h1_p_raw']:.2e}",
            f"{r['h1_p_bh']:.2e}",
            "Y" if r["h1_reject"] else "n",
            f"{r['h2_p_raw']:.2e}",
            f"{r['h2_p_bh']:.2e}",
            "Y" if r["h2_reject"] else "n",
            f"{r['h3_p_raw']:.2e}",
            f"{r['h3_p_bh']:.2e}",
            "Y" if r["h3_reject"] else "n",
        )
    )
print("=" * 110)
print()
print(f"H1 surviving BH (q<{ALPHA}): {bh.loc[bh['h1_reject'], 'glacier_region'].tolist()}")
print(f"H2 surviving BH (q<{ALPHA}): {bh.loc[bh['h2_reject'], 'glacier_region'].tolist()}")
print(f"H3 surviving BH (q<{ALPHA}): {bh.loc[bh['h3_reject'], 'glacier_region'].tolist()}")
print()
print(f"Wrote: {OUT_RAW}")
print(f"Wrote: {OUT_BH}")
