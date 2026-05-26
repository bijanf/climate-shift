"""Quick exploratory plot to confirm the regional-heterogeneity finding.

Three panels:
  (a) Per-region forest of Spearman(ΔAR1, frac_loss) with 95 % CI
  (b) Per-region forest of Spearman(Δρ, frac_loss)
  (c) Joint 2-D density of (ΔAR1, Δρ) across all glaciers, with the
      "CSD + decoupling" quadrant (top-right of ΔAR1>0, Δρ<0) highlighted

This is *not* a paper figure — it is a quick diagnostic before committing
to the full pivot.

Output: glacier_outputs/paper/exploratory_resilience.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")


def bootstrap_spearman_ci(x, y, n_boot=500, ci=0.95, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        rs[i] = stats.spearmanr(x[idx], y[idx]).correlation
    lo = float(np.percentile(rs, (1 - ci) / 2 * 100))
    hi = float(np.percentile(rs, (1 + ci) / 2 * 100))
    return lo, hi


def main():
    df = pd.read_csv(ROOT / "glacier_resilience_metrics.csv")
    df = df[df.frac_loss.between(-0.1, 1.0) & df.delta_ar1.notna() & df.delta_rho.notna()]
    print(f"{len(df):,} glaciers in analysis subset")

    regions = df.groupby("glacier_region").size().sort_values(ascending=False).index.tolist()
    regions = [r for r in regions if (df.glacier_region == r).sum() >= 50]

    # Per-region Spearmans
    rows = []
    for r in regions:
        g = df[df.glacier_region == r]
        rho_ar1, p_ar1 = stats.spearmanr(g.delta_ar1, g.frac_loss)
        rho_rho, p_rho = stats.spearmanr(g.delta_rho, g.frac_loss)
        lo_ar1, hi_ar1 = bootstrap_spearman_ci(g.delta_ar1.values, g.frac_loss.values, seed=42)
        lo_rho, hi_rho = bootstrap_spearman_ci(g.delta_rho.values, g.frac_loss.values, seed=43)
        rows.append(
            dict(
                region=r,
                n=len(g),
                rho_ar1=rho_ar1,
                lo_ar1=lo_ar1,
                hi_ar1=hi_ar1,
                p_ar1=p_ar1,
                rho_rho=rho_rho,
                lo_rho=lo_rho,
                hi_rho=hi_rho,
                p_rho=p_rho,
            )
        )
    forest = pd.DataFrame(rows).sort_values("rho_ar1", ascending=True).reset_index(drop=True)

    # ── Plot
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), dpi=130)

    # Panel a: ΔAR1 forest
    ax = axes[0]
    y = np.arange(len(forest))
    err = np.array([forest.rho_ar1 - forest.lo_ar1, forest.hi_ar1 - forest.rho_ar1])
    colors = ["#0F4C5C" if v > 0 else "#E76F51" for v in forest.rho_ar1]
    ax.errorbar(
        forest.rho_ar1,
        y,
        xerr=err,
        fmt="o",
        color="#222",
        ecolor="#bbb",
        elinewidth=1,
        markerfacecolor="white",
        zorder=3,
    )
    for yi, c in zip(y, colors):
        ax.scatter(forest.rho_ar1.iloc[yi], yi, color=c, s=70, zorder=4)
    ax.axvline(0, color="#888", lw=0.5)
    ax.axvline(0.20, color="#0F4C5C", ls=":", lw=0.5, label="H1 threshold")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r}  (n={n:,})" for r, n in zip(forest.region, forest.n)], fontsize=8)
    ax.set_xlabel("Spearman(ΔAR1, fractional loss)")
    ax.set_title("(a) H1 — critical slowing down by region", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)

    # Panel b: Δρ forest
    ax = axes[1]
    err = np.array([forest.rho_rho - forest.lo_rho, forest.hi_rho - forest.rho_rho])
    colors = ["#E76F51" if v < 0 else "#0F4C5C" for v in forest.rho_rho]
    ax.errorbar(
        forest.rho_rho,
        y,
        xerr=err,
        fmt="o",
        color="#222",
        ecolor="#bbb",
        elinewidth=1,
        markerfacecolor="white",
        zorder=3,
    )
    for yi, c in zip(y, colors):
        ax.scatter(forest.rho_rho.iloc[yi], yi, color=c, s=70, zorder=4)
    ax.axvline(0, color="#888", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Spearman(Δρ, fractional loss)")
    ax.set_title("(b) H2 — climate decoupling by region", fontsize=10)

    # Panel c: joint scatter of (ΔAR1, Δρ) with high-loss glaciers
    ax = axes[2]
    sub = df.dropna(subset=["delta_ar1", "delta_rho"])
    hi = sub[sub.frac_loss > 0.5]
    lo = sub[sub.frac_loss <= 0.5]
    ax.hexbin(
        lo.delta_ar1,
        lo.delta_rho,
        gridsize=40,
        cmap="Greys",
        extent=(-1, 1, -1, 1),
        mincnt=1,
        alpha=0.6,
    )
    ax.scatter(
        hi.delta_ar1,
        hi.delta_rho,
        s=4,
        c="#9D0208",
        alpha=0.4,
        label=f"loss > 50 %  (n={len(hi):,})",
    )
    ax.axhline(0, color="#888", lw=0.5)
    ax.axvline(0, color="#888", lw=0.5)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("ΔAR1  (CSD)")
    ax.set_ylabel("Δρ  (decoupling)")
    ax.set_title("(c) joint resilience-loss signature", fontsize=10)
    ax.text(0.55, -0.55, "CSD + decoupling\nquadrant", fontsize=8, color="#666", ha="center")
    ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    out = ROOT / "exploratory_resilience.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")

    # Numeric summary print
    print("\nForest plot (sorted by ρ_AR1):")
    for _, r in forest.iterrows():
        print(
            f"  {r.region:<26s}  n={int(r.n):>5d}  "
            f"ρ(ΔAR1)={r.rho_ar1:+.3f} [{r.lo_ar1:+.3f},{r.hi_ar1:+.3f}]   "
            f"ρ(Δρ)={r.rho_rho:+.3f} [{r.lo_rho:+.3f},{r.hi_rho:+.3f}]"
        )


if __name__ == "__main__":
    main()
