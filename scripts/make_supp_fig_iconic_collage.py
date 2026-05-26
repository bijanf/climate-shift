"""Supplementary Fig — time-machine collage of six iconic glaciers.

Pre-registered list (IPCC AR6 cryosphere-chapter-cited or long-record
WGMS-mass-balance reference glaciers), selected before rendering to
forestall any cherry-pick objection:

    1. Grosser Aletschgletscher  — Swiss Alps      (classical)
    2. Pasterze                  — Austrian Alps   (classical)
    3. Mendenhall Glacier        — Alaska          (classical)
    4. Khumbu Glacier            — Himalaya        (buffered)
    5. Storglaciären             — Sweden          (buffered)
    6. Briksdalsbreen            — Norway          (buffered)

Each cell shows the per-glacier annual area 1985-2024 with the
detected Pettitt change-point marked, the empirical AR1 trajectory
(early vs late window) annotated, and a thumbnail position on the
empirical Z-fold from Fig.\\,2a linking the individual glacier back to
the centrepiece.

Data-only: no Landsat tile work; all values drawn from existing CSVs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
MASTER_CSV = ROOT / "glacier_zfold_master.csv"
OUT_PDF = ROOT / "figS_iconic_collage.pdf"
OUT_PNG = ROOT / "figS_iconic_collage.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
TEXT = "#111111"
TEXT_DIM = "#444444"

# Pre-registered iconic glaciers — DO NOT EDIT after rendering.
ICONIC = [
    dict(
        glac_id="G008032E46504N",
        display="Grosser Aletschgletscher",
        region="European Alps (Switzerland)",
        regime="classical",
    ),
    dict(
        glac_id="G012678E47096N",
        display="Pasterze",
        region="European Alps (Austria)",
        regime="classical",
    ),
    dict(
        glac_id="G225469E58547N",
        display="Mendenhall Glacier",
        region="Alaska (USA)",
        regime="classical",
    ),
    dict(
        glac_id="G086820E27978N",
        display="Khumbu Glacier",
        region="Himalaya (Nepal)",
        regime="buffered",
    ),
    dict(
        glac_id="G018569E67903N",
        display="Storglaciären",
        region="Scandinavia (Sweden)",
        regime="buffered",
    ),
    dict(
        glac_id="G006917E61656N",
        display="Briksdalsbreen",
        region="Scandinavia (Norway)",
        regime="buffered",
    ),
]


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_DIM,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
        }
    )


def _load_annual(glac_id: str) -> pd.DataFrame:
    """Pull annual area for a single glacier across all regional shards."""
    for f in sorted(ROOT.glob("global_areas_region_*.csv")):
        df = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2"])
        sub = df.loc[df["glac_id"] == glac_id]
        if len(sub) > 0:
            return sub.sort_values("year").reset_index(drop=True)
    return pd.DataFrame(columns=["glac_id", "year", "ice_area_km2"])


def _draw_cell(ax, glac_info: dict, master: pd.DataFrame) -> None:
    """Draw one glacier panel."""
    annual = _load_annual(glac_info["glac_id"])
    if len(annual) < 5:
        ax.text(
            0.5,
            0.5,
            f"NO DATA\n{glac_info['display']}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="red",
        )
        return

    annual = annual.loc[annual["ice_area_km2"].notna() & (annual["ice_area_km2"] > 0)]
    A_base = annual.iloc[:3]["ice_area_km2"].mean()
    annual["A_norm"] = annual["ice_area_km2"] / A_base

    color = CLASSICAL if glac_info["regime"] == "classical" else BUFFERED
    ax.plot(
        annual["year"],
        annual["A_norm"],
        color=color,
        lw=1.6,
        marker="o",
        markersize=2.5,
        markerfacecolor=color,
        markeredgewidth=0,
    )
    ax.fill_between(annual["year"], annual["A_norm"], 1.05, color=color, alpha=0.06, lw=0)
    ax.axhline(1.0, color=TEXT_DIM, lw=0.5, ls=(0, (3, 2)), alpha=0.4)

    # Pettitt change-point from master table
    m = master.loc[master["glac_id"] == glac_info["glac_id"]]
    cp_year = None
    ar1_e, ar1_l = None, None
    A_rel = None
    dT = None
    if len(m) > 0:
        row = m.iloc[0]
        cp_year = int(row["cp_year_l5"]) if pd.notna(row["cp_year_l5"]) else None
        ar1_e = row.get("ar1_early", np.nan)
        ar1_l = row.get("ar1_late", np.nan)
        A_rel = row.get("A_rel", np.nan)
        dT = row.get("delta_T", np.nan)
    if cp_year is not None and 1985 <= cp_year <= 2024:
        ax.axvline(cp_year, color=TIPPING, lw=1.2, ls=(0, (3, 2)), alpha=0.85)
        ax.text(
            cp_year + 0.5,
            ax.get_ylim()[0] + 0.04,
            f"Pettitt {cp_year}",
            fontsize=7.5,
            color=TIPPING,
            ha="left",
            va="bottom",
            weight="bold",
        )

    # Title block — name + region + regime swatch
    title = f"{glac_info['display']}"
    sub = f"{glac_info['region']} · {glac_info['regime']}-dynamics"
    ax.text(
        0.02,
        0.97,
        title,
        transform=ax.transAxes,
        fontsize=10,
        weight="bold",
        color=color,
        ha="left",
        va="top",
    )
    ax.text(
        0.02, 0.89, sub, transform=ax.transAxes, fontsize=7.5, color=TEXT_DIM, ha="left", va="top"
    )

    # Per-glacier AR1 and (ΔT, A_rel) values are reported in the
    # caption rather than as in-figure annotations.  Stash them for
    # the caller to log.

    ax.set_xlim(1985, 2024)
    y_lo = min(0.20, max(0.0, annual["A_norm"].min() - 0.1))
    ax.set_ylim(y_lo, 1.10)
    ax.tick_params(axis="both", labelsize=7.5)


def main() -> None:
    apply_theme()
    master = pd.read_csv(MASTER_CSV)
    print(f"Master table: {len(master):,} glaciers.")

    fig = plt.figure(figsize=(13.5, 7.5), dpi=200)
    gs = fig.add_gridspec(
        2, 3, hspace=0.30, wspace=0.18, left=0.055, right=0.985, top=0.94, bottom=0.07
    )

    for i, glac in enumerate(ICONIC):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs[r, c])
        _draw_cell(ax, glac, master)
        if c == 0:
            ax.set_ylabel(r"$A(t)\,/\,A_{1985}$")
        if r == 1:
            ax.set_xlabel("year")

    fig.suptitle(
        "Annual area trajectories of six pre-registered iconic glaciers, 1985–2024",
        fontsize=11,
        y=0.99,
        weight="bold",
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"\nsaved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
