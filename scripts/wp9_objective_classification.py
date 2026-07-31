"""
WP9 — Objective, pre-registered regional CSD classification.

This script addresses reviewer Points B (HARKing) and C (arbitrary classical/
buffered dichotomy) for the Nature submission revision. The classification
rule below is pre-specified as if pre-registered, before any results are
inspected. The rule is the same for every region; no region-specific
parameters are tuned.

PRE-REGISTERED OBJECTIVE CLASSIFICATION RULE
--------------------------------------------
For each RGI-O1 region with >= 30 glaciers having complete (delta_ar1,
frac_loss) records:

  1. Compute Spearman rho between delta_ar1 and frac_loss; record the raw
     two-sided p-value.
  2. Apply Benjamini-Hochberg FDR control at q = 0.05 across the vector of
     raw p-values from all tested regions to obtain p_bh.
  3. Compute a 95% bootstrap CI for rho by case-bootstrapping glaciers within
     each region (n_boot = 2000, seed = 42). Because rho is a rank statistic
     on a glacier-level sample, the sampling unit is the glacier, not a time
     index; a block bootstrap on time would be the wrong scheme.
  4. Classify the region as
        CSD-POSITIVE   iff   p_bh < 0.05
                        AND  bootstrap CI lower bound > 0
                        AND  rho >= +0.15  (effect-size floor)
        CSD-NEGATIVE   iff   p_bh < 0.05
                        AND  bootstrap CI upper bound < 0
                        AND  rho <= -0.15
        NULL           otherwise.

The effect-size floor (|rho| >= 0.15) is justified by the "small effect"
threshold convention in psychometrics adapted to ecological rank
correlations; sensitivity to 0.10 and 0.20 is reported. Bootstrap reps are
also varied (500, 2000, 5000) to confirm stability.

Outputs
-------
- glacier_outputs/paper/regional_objective_classification.csv
- glacier_outputs/paper/regional_objective_classification_summary.json
- paper/figures/fig_objective_classification.pdf

This script is deterministic given the fixed seed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ROOT = Path("/home/bijanf/Documents/climate_shift")
METRICS_CSV = ROOT / "glacier_outputs" / "paper" / "glacier_resilience_metrics.csv"
HEURISTIC_CSV = ROOT / "glacier_outputs" / "paper" / "regional_dual_metric_csd.csv"
OUT_CSV = ROOT / "glacier_outputs" / "paper" / "regional_objective_classification.csv"
OUT_JSON = ROOT / "glacier_outputs" / "paper" / "regional_objective_classification_summary.json"
OUT_FIG = ROOT / "paper" / "figures" / "fig_objective_classification.pdf"

# -----------------------------------------------------------------------------
# Parameters (pre-specified)
# -----------------------------------------------------------------------------
MIN_GLACIERS = 30
BH_Q = 0.05
EFFECT_FLOOR_PRIMARY = 0.15
EFFECT_FLOORS_SENSITIVITY = [0.10, 0.15, 0.20]
N_BOOT_PRIMARY = 2000
N_BOOT_SENSITIVITY = [500, 2000, 5000]
SEED = 42

WONG_BLUE = "#0072B2"
WONG_ORANGE = "#E69F00"
WONG_GREY = "#999999"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def collapse_heuristic(label: str) -> str:
    """Collapse the existing 5-bucket heuristic into classical / buffered.

    The current heuristic in regional_dual_metric_csd.csv uses five labels.
    For the confusion matrix we collapse to the same dichotomy used in the
    manuscript figure:
      classical: classical_both, area_only            (rising AR1 with loss)
      buffered : mass_loss_masked, discordant_falling, refugia
    """
    if label in ("classical_both", "area_only"):
        return "classical"
    if label in ("mass_loss_masked", "discordant_falling", "refugia"):
        return "buffered"
    return "no_data"


def bootstrap_rho_ci(
    x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Case-bootstrap CI for Spearman rho by resampling rows (glaciers)."""
    n = len(x)
    rhos = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb = x[idx]
        yb = y[idx]
        # spearmanr is undefined if all values are tied; protect anyway.
        if np.all(xb == xb[0]) or np.all(yb == yb[0]):
            rhos[b] = np.nan
        else:
            r, _ = spearmanr(xb, yb)
            rhos[b] = r
    rhos = rhos[~np.isnan(rhos)]
    if len(rhos) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5)))


def classify(rho: float, p_bh: float, ci_lo: float, ci_hi: float, floor: float) -> str:
    """Apply the pre-registered rule."""
    if not np.isfinite(p_bh) or not np.isfinite(rho):
        return "NULL"
    if p_bh < 0.05 and ci_lo > 0 and rho >= floor:
        return "CSD-POSITIVE"
    if p_bh < 0.05 and ci_hi < 0 and rho <= -floor:
        return "CSD-NEGATIVE"
    return "NULL"


# -----------------------------------------------------------------------------
# Load
# -----------------------------------------------------------------------------
print("=" * 78)
print("WP9 objective classification")
print("=" * 78)

metrics = pd.read_csv(METRICS_CSV)
assert_unique(metrics, context="wp9 metrics")
heuristic = pd.read_csv(HEURISTIC_CSV)

# Build glacier-level analytic frame: drop rows missing either variable.
df = metrics.dropna(subset=["delta_ar1", "frac_loss"]).copy()
counts = df.groupby("glacier_region").size().sort_values(ascending=False)
print("\nGlaciers per region with complete (delta_ar1, frac_loss):")
for reg, n in counts.items():
    print(f"  {reg:30s}  n = {n}")

regions = [r for r, n in counts.items() if n >= MIN_GLACIERS]
print(f"\nRegions with n >= {MIN_GLACIERS}: {len(regions)}")

# -----------------------------------------------------------------------------
# Per-region Spearman and bootstrap CI (primary settings)
# -----------------------------------------------------------------------------
rng_primary = np.random.default_rng(SEED)
rows: list[dict] = []
print("\nStep 1+3: Spearman rho and 95% bootstrap CI (n_boot = 2000)")
print(f"{'region':30s} {'n':>6s} {'rho':>8s} {'p_raw':>12s} {'ci_lo':>8s} {'ci_hi':>8s}")
for reg in regions:
    sub = df[df["glacier_region"] == reg]
    x = sub["delta_ar1"].to_numpy()
    y = sub["frac_loss"].to_numpy()
    rho, p_raw = spearmanr(x, y)
    ci_lo, ci_hi = bootstrap_rho_ci(x, y, N_BOOT_PRIMARY, rng_primary)
    rows.append(
        {
            "glacier_region": reg,
            "n_glaciers": len(sub),
            "rho": float(rho),
            "p_raw": float(p_raw),
            "ci_lo": float(ci_lo),
            "ci_hi": float(ci_hi),
        }
    )
    print(f"{reg:30s} {len(sub):6d} {rho:8.4f} {p_raw:12.3e} {ci_lo:8.4f} {ci_hi:8.4f}")

res = pd.DataFrame(rows)

# -----------------------------------------------------------------------------
# Step 2: Benjamini-Hochberg FDR across the vector of region p-values
# -----------------------------------------------------------------------------
reject, p_bh, _, _ = multipletests(res["p_raw"].values, alpha=BH_Q, method="fdr_bh")
res["p_bh"] = p_bh
res["bh_reject"] = reject

# Effective BH cutoff on the raw scale = largest p_raw whose p_bh < 0.05.
mask_sig = res["p_bh"] < 0.05
if mask_sig.any():
    bh_cutoff_raw = float(res.loc[mask_sig, "p_raw"].max())
else:
    bh_cutoff_raw = float("nan")
print(f"\nBH-corrected significance: largest raw p with p_bh < 0.05 = {bh_cutoff_raw:.3e}")
print("\nBH-adjusted p-values:")
for _, r in res.iterrows():
    print(f"  {r['glacier_region']:30s} p_raw={r['p_raw']:.3e}  p_bh={r['p_bh']:.3e}")

# -----------------------------------------------------------------------------
# Step 4: Apply objective rule with primary effect-size floor.
# -----------------------------------------------------------------------------
res["classification_objective"] = [
    classify(r.rho, r.p_bh, r.ci_lo, r.ci_hi, EFFECT_FLOOR_PRIMARY) for r in res.itertuples()
]

# -----------------------------------------------------------------------------
# Step 5: Confusion matrix vs current heuristic
# -----------------------------------------------------------------------------
heur_map = heuristic.set_index("glacier_region")["classification"].to_dict()
res["heuristic_raw"] = res["glacier_region"].map(heur_map)
res["classification_heuristic"] = res["heuristic_raw"].map(collapse_heuristic)


def agreement(obj: str, heur: str) -> bool:
    if obj == "CSD-POSITIVE" and heur == "classical":
        return True
    if obj == "CSD-NEGATIVE" and heur == "buffered":
        return True
    if obj == "NULL":
        # NULL is a "no-call" — count it as disagreement only if heuristic
        # made a strong call. We mark NULL as disagreement for transparency.
        return False
    return False


res["agree"] = [
    agreement(o, h)
    for o, h in zip(res["classification_objective"], res["classification_heuristic"])
]

print("\nStep 5: Objective vs collapsed heuristic")
print(f"{'region':30s} {'objective':15s} {'heuristic':12s} {'agree':>6s}")
for _, r in res.iterrows():
    print(
        f"  {r['glacier_region']:28s} {r['classification_objective']:15s} "
        f"{r['classification_heuristic']:12s} {r['agree']!s:>6s}"
    )

n_pos = int((res["classification_objective"] == "CSD-POSITIVE").sum())
n_neg = int((res["classification_objective"] == "CSD-NEGATIVE").sum())
n_null = int((res["classification_objective"] == "NULL").sum())
n_agree = int(res["agree"].sum())
n_disagree = len(res) - n_agree

disagreements = []
for _, r in res[~res["agree"]].iterrows():
    reasons = []
    if r["classification_objective"] == "NULL":
        if r["p_bh"] >= 0.05:
            reasons.append(f"p_bh={r['p_bh']:.3f} >= 0.05")
        if abs(r["rho"]) < EFFECT_FLOOR_PRIMARY:
            reasons.append(f"|rho|={abs(r['rho']):.3f} < {EFFECT_FLOOR_PRIMARY}")
        if r["rho"] > 0 and r["ci_lo"] <= 0:
            reasons.append(f"ci_lo={r['ci_lo']:.3f} <= 0")
        if r["rho"] < 0 and r["ci_hi"] >= 0:
            reasons.append(f"ci_hi={r['ci_hi']:.3f} >= 0")
    disagreements.append(
        {
            "glacier_region": r["glacier_region"],
            "objective": r["classification_objective"],
            "heuristic": r["classification_heuristic"],
            "rho": float(r["rho"]),
            "p_bh": float(r["p_bh"]),
            "ci_lo": float(r["ci_lo"]),
            "ci_hi": float(r["ci_hi"]),
            "reason": "; ".join(reasons) if reasons else "objective stricter than heuristic",
        }
    )

# -----------------------------------------------------------------------------
# Step 6: Sensitivity to effect-size floor and bootstrap reps.
# -----------------------------------------------------------------------------
sens_floor: dict[str, dict[str, str]] = {}
for floor in EFFECT_FLOORS_SENSITIVITY:
    col = {}
    for _, r in res.iterrows():
        col[r["glacier_region"]] = classify(r["rho"], r["p_bh"], r["ci_lo"], r["ci_hi"], floor)
    sens_floor[f"floor_{floor:.2f}"] = col

print("\nStep 6a: Sensitivity to effect-size floor")
header = ["region"] + [f"|rho|>={f:.2f}" for f in EFFECT_FLOORS_SENSITIVITY]
print(f"{header[0]:30s} " + " ".join(f"{h:>16s}" for h in header[1:]))
for reg in res["glacier_region"]:
    labels = [sens_floor[f"floor_{f:.2f}"][reg] for f in EFFECT_FLOORS_SENSITIVITY]
    print(f"{reg:30s} " + " ".join(f"{lab:>16s}" for lab in labels))

# Bootstrap-reps sensitivity: re-run rho CI at 500 and 5000 and classify.
sens_boot: dict[str, dict[str, str]] = {}
for nb in N_BOOT_SENSITIVITY:
    rng = np.random.default_rng(SEED)
    col = {}
    for reg in regions:
        sub = df[df["glacier_region"] == reg]
        x = sub["delta_ar1"].to_numpy()
        y = sub["frac_loss"].to_numpy()
        rho = float(res.loc[res["glacier_region"] == reg, "rho"].iloc[0])
        p_bh_r = float(res.loc[res["glacier_region"] == reg, "p_bh"].iloc[0])
        lo, hi = bootstrap_rho_ci(x, y, nb, rng)
        col[reg] = classify(rho, p_bh_r, lo, hi, EFFECT_FLOOR_PRIMARY)
    sens_boot[f"n_boot_{nb}"] = col

print("\nStep 6b: Sensitivity to bootstrap reps (floor = 0.15)")
header = ["region"] + [f"n_boot={n}" for n in N_BOOT_SENSITIVITY]
print(f"{header[0]:30s} " + " ".join(f"{h:>16s}" for h in header[1:]))
for reg in res["glacier_region"]:
    labels = [sens_boot[f"n_boot_{n}"][reg] for n in N_BOOT_SENSITIVITY]
    print(f"{reg:30s} " + " ".join(f"{lab:>16s}" for lab in labels))

# Stability score: fraction of region-by-setting cells unchanged vs primary.
primary = dict(zip(res["glacier_region"], res["classification_objective"]))
stab_floor = {}
for fkey, col in sens_floor.items():
    same = sum(1 for reg in primary if col[reg] == primary[reg])
    stab_floor[fkey] = same / len(primary)
stab_boot = {}
for bkey, col in sens_boot.items():
    same = sum(1 for reg in primary if col[reg] == primary[reg])
    stab_boot[bkey] = same / len(primary)

print("\nStability (fraction of regions with unchanged label):")
for k, v in {**stab_floor, **stab_boot}.items():
    print(f"  {k}: {v:.2%}")

# -----------------------------------------------------------------------------
# Step 7: Write outputs
# -----------------------------------------------------------------------------
out_df = res[
    [
        "glacier_region",
        "n_glaciers",
        "rho",
        "p_raw",
        "p_bh",
        "ci_lo",
        "ci_hi",
        "classification_objective",
        "classification_heuristic",
        "agree",
    ]
].copy()
out_df.to_csv(OUT_CSV, index=False)
print(f"\nWrote {OUT_CSV}")

summary = {
    "bh_q": BH_Q,
    "effect_size_floor_primary": EFFECT_FLOOR_PRIMARY,
    "n_boot_primary": N_BOOT_PRIMARY,
    "seed": SEED,
    "min_glaciers_per_region": MIN_GLACIERS,
    "n_regions_tested": len(res),
    "n_positive_objective": n_pos,
    "n_negative_objective": n_neg,
    "n_null_objective": n_null,
    "n_agree": n_agree,
    "n_disagree": n_disagree,
    "bh_cutoff_largest_raw_p_significant": bh_cutoff_raw,
    "list_of_disagreements": disagreements,
    "sensitivity_to_effect_size_floor": {
        k: {reg: lab for reg, lab in v.items()} for k, v in sens_floor.items()
    },
    "sensitivity_to_bootstrap_reps": {
        k: {reg: lab for reg, lab in v.items()} for k, v in sens_boot.items()
    },
    "stability_floor": stab_floor,
    "stability_bootstrap": stab_boot,
}
OUT_JSON.write_text(json.dumps(summary, indent=2))
print(f"Wrote {OUT_JSON}")

# -----------------------------------------------------------------------------
# Step 8: Figure (Springer Nature recipe, single column, vector PDF).
# -----------------------------------------------------------------------------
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
        "savefig.dpi": 300,
        "savefig.format": "pdf",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

plot_df = out_df.sort_values("rho").reset_index(drop=True)
colors = []
for lab in plot_df["classification_objective"]:
    if lab == "CSD-POSITIVE":
        colors.append(WONG_BLUE)
    elif lab == "CSD-NEGATIVE":
        colors.append(WONG_ORANGE)
    else:
        colors.append(WONG_GREY)

fig_w_in = 88 / 25.4  # 88 mm to inches
fig_h_in = 0.30 * len(plot_df) + 0.9
fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in))

y_pos = np.arange(len(plot_df))
err_lo = plot_df["rho"].values - plot_df["ci_lo"].values
err_hi = plot_df["ci_hi"].values - plot_df["rho"].values
ax.errorbar(
    plot_df["rho"].values,
    y_pos,
    xerr=[err_lo, err_hi],
    fmt="none",
    ecolor="0.4",
    elinewidth=0.6,
    capsize=2,
    capthick=0.6,
    zorder=1,
)
ax.scatter(
    plot_df["rho"].values,
    y_pos,
    s=18,
    c=colors,
    edgecolor="black",
    linewidths=0.4,
    zorder=2,
)

# BH significance markers: asterisks just inside the right margin per row.
for i, p_bh_val in enumerate(plot_df["p_bh"].values):
    if p_bh_val < 0.001:
        mark = "***"
    elif p_bh_val < 0.01:
        mark = "**"
    elif p_bh_val < 0.05:
        mark = "*"
    else:
        mark = ""
    if mark:
        ax.text(
            plot_df["ci_hi"].values[i] + 0.02,
            i,
            mark,
            va="center",
            ha="left",
            fontsize=6,
        )

ax.axvline(0.0, color="black", linewidth=0.5, linestyle="-")
ax.axvline(EFFECT_FLOOR_PRIMARY, color="0.5", linewidth=0.5, linestyle="--")
ax.axvline(-EFFECT_FLOOR_PRIMARY, color="0.5", linewidth=0.5, linestyle="--")

ax.set_yticks(y_pos)
ax.set_yticklabels(plot_df["glacier_region"].values)
ax.set_xlabel(r"Spearman $\rho$ ($\Delta$AR1, fractional area loss)")
ax.set_xlim(-0.6, 0.6)
ax.set_ylim(-0.7, len(plot_df) - 0.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="both", length=2.5, width=0.5)
for s in ("left", "bottom"):
    ax.spines[s].set_linewidth(0.5)

fig.text(0.02, 0.97, "a", fontweight="bold", fontsize=8)
fig.tight_layout()
fig.savefig(OUT_FIG, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {OUT_FIG}")

# Final summary lines to stdout for the caller.
print("\n" + "=" * 78)
print("SUMMARY")
print("=" * 78)
print(f"Regions tested        : {len(res)}")
print(
    f"CSD-POSITIVE (objective): {n_pos}  -> "
    + ", ".join(res.loc[res["classification_objective"] == "CSD-POSITIVE", "glacier_region"])
)
print(
    f"CSD-NEGATIVE (objective): {n_neg}  -> "
    + ", ".join(res.loc[res["classification_objective"] == "CSD-NEGATIVE", "glacier_region"])
)
print(
    f"NULL         (objective): {n_null} -> "
    + ", ".join(res.loc[res["classification_objective"] == "NULL", "glacier_region"])
)
print(f"Agreements with collapsed heuristic: {n_agree}/{len(res)}")
print(f"BH cutoff (largest raw p with p_bh<0.05): {bh_cutoff_raw:.3e}")
