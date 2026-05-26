"""Publication-quality regional forest plot.

Two-panel figure:
  Left:  our NDSI-derived ρ(ΔT, retreat_rate) per region, coverage-filtered
         full sample, with bootstrap 95% CIs.
  Right: Hugonnet-derived ρ(ΔT, dmdtda) per region, matched sub-sample,
         with bootstrap 95% CIs.

Marker colour encodes sign agreement with the ``classical'' expectation
(warming → more retreat → more negative slope → negative ρ). Regions where
both datasets show a sign-flipped (positive) ρ are highlighted.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")

REGIONS = [
    (6, "Iceland"),
    (7, "Svalbard"),
    (8, "Scandinavia"),
    (11, "Central Europe"),
    (12, "Caucasus and Middle East"),
    (15, "South Asia East"),
    (16, "Low Latitudes"),
    (17, "Southern Andes"),
    (18, "New Zealand"),
]

BOOTSTRAP_N = 2000
RNG = np.random.default_rng(42)


def boot_spearman(x, y, n_boot=BOOTSTRAP_N):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10:
        return float("nan"), float("nan"), float("nan"), len(x)
    rho, _ = stats.spearmanr(x, y)
    idx = np.arange(len(x))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        b = RNG.choice(idx, size=len(idx), replace=True)
        r, _ = stats.spearmanr(x[b], y[b])
        boots[i] = r
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return rho, lo, hi, len(x)


def per_region_ours():
    rows = []
    for rid, rname in REGIONS:
        p = ROOT / f"global_results_region_{rid:02d}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        rho, lo, hi, n = boot_spearman(
            df["warming_rate_c_per_decade"], df["retreat_rate_km2_per_year"]
        )
        rows.append(
            {"region": rname, "rho": rho, "lo": lo, "hi": hi, "n": n, "source": "ours"}
        )
    return pd.DataFrame(rows)


def per_region_hugonnet():
    matched = pd.read_csv(ROOT / "validation" / "hugonnet_matched.csv")
    rows = []
    for rid, rname in REGIONS:
        sub = matched[matched["region_id"] == rid]
        rho, lo, hi, n = boot_spearman(
            sub["warming_rate_c_per_decade"], sub["dmdtda"]
        )
        rows.append(
            {"region": rname, "rho": rho, "lo": lo, "hi": hi, "n": n, "source": "hugonnet"}
        )
    return pd.DataFrame(rows)


def main():
    ours = per_region_ours()
    hugo = per_region_hugonnet()

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333",
            "axes.labelcolor": "#111",
            "xtick.color": "#333",
            "ytick.color": "#333",
        }
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5.2), sharey=True, gridspec_kw={"wspace": 0.08}
    )

    # Y-axis: regions in fixed order
    y_order = [r for _, r in REGIONS]
    y_pos = np.arange(len(y_order))

    def sign_color(rho):
        # classical: warming → retreat → ρ negative. Green if classical,
        # red if sign-flipped (positive), grey if close to zero.
        if np.isnan(rho):
            return "#bbbbbb"
        if rho <= -0.05:
            return "#1f7a3f"   # green — classical
        if rho >= 0.05:
            return "#b03a2e"   # red — sign-flipped
        return "#7a7a7a"       # grey — null

    for ax, df, title, xlabel in [
        (
            axes[0],
            ours,
            "Our NDSI area trend",
            r"$\rho(\Delta T,\ \mathrm{retreat\ rate})$",
        ),
        (
            axes[1],
            hugo,
            "Hugonnet 2021 geodetic mass balance",
            r"$\rho(\Delta T,\ \mathrm{dmdtda})$",
        ),
    ]:
        ax.axvline(0.0, color="#888", lw=0.8, ls="--", zorder=1)

        for i, region in enumerate(y_order):
            row = df[df["region"] == region]
            if row.empty:
                continue
            r = row.iloc[0]
            rho, lo, hi, n = r["rho"], r["lo"], r["hi"], int(r["n"])
            color = sign_color(rho)
            ax.errorbar(
                rho,
                i,
                xerr=[[rho - lo], [hi - rho]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=2.0,
                capsize=4,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=1.2,
                zorder=3,
            )
            ax.text(
                hi + 0.012,
                i,
                f"n={n:,}",
                va="center",
                ha="left",
                fontsize=8,
                color="#555",
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_order)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10, loc="left", pad=8)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25, zorder=0)

    # Unified x-axis limits (pad for labels)
    all_lo = min(ours["lo"].min(), hugo["lo"].min())
    all_hi = max(ours["hi"].max(), hugo["hi"].max())
    span = all_hi - all_lo
    for ax in axes:
        ax.set_xlim(all_lo - 0.02 * span, all_hi + 0.18 * span)

    # Legend — sign interpretation
    from matplotlib.lines import Line2D

    legend_elems = [
        Line2D(
            [0],
            [0],
            marker="o",
            lw=0,
            color="#1f7a3f",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=r"classical ($\rho \leq -0.05$)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            lw=0,
            color="#7a7a7a",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=r"null ($-0.05 < \rho < 0.05$)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            lw=0,
            color="#b03a2e",
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=r"sign-flipped ($\rho \geq 0.05$)",
        ),
    ]
    axes[0].legend(
        handles=legend_elems,
        loc="lower left",
        bbox_to_anchor=(0, -0.22),
        frameon=False,
        ncol=3,
        fontsize=9,
    )

    fig.suptitle(
        "Regional per-glacier climate coupling — cross-validated",
        y=0.995,
        fontsize=12,
        fontweight="bold",
    )

    out_pdf = ROOT / "fig11_regional_forest.pdf"
    out_png = ROOT / "fig11_regional_forest.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=220)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")

    print("\nOurs:")
    print(ours.to_string(index=False, float_format="%+.3f"))
    print("\nHugonnet:")
    print(hugo.to_string(index=False, float_format="%+.3f"))


if __name__ == "__main__":
    main()
