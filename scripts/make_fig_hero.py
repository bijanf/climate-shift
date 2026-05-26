"""Hero figure for the Nature Communications manuscript.

Three-panel composite designed to replace the bare scatter plot
(``fig6_cross_region_combined.pdf``) as Figure 1:

  A. Robinson-projection world map of 15,367 glaciers, colored by ERA5-Land
     surface-albedo trend over 1985-2024.  Glaciers physically darken on
     the page where albedo has dropped — the Pistone 2014 visual trick.
  B. Closed surface-energy feedback diagram with empirical Spearman ρ
     coefficients on each arrow.  ΔT → Δα → ΔSW_net → ΔT closes; the
     ΔSW_net → retreat link is shown broken (wrong sign empirically).
  C. Per-region small-multiple of the three radiative coupling magnitudes
     for the nine regions with both ERA5 SEB and albedo data.

Run:  python3 scripts/make_fig_hero.py

Output:
  glacier_outputs/paper/fig_hero.pdf  (vector, for LaTeX)
  glacier_outputs/paper/fig_hero.png  (300 dpi, for review)
"""
from __future__ import annotations

import json
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")

# ─── Nature-style light palette ──────────────────────────────────────────
BG = "#FFFFFF"          # white background
PANEL_BG = "#FFFFFF"
LAND = "#EEEEEE"        # neutral pale gray land
OCEAN = "#FFFFFF"       # white ocean for clean print
COASTLINE = "#9CA3AF"   # muted gray coastline
GRID_DARK = "#D1D5DB"   # light gray grid/border
TEXT = "#111827"        # near-black
TEXT_MUTED = "#374151"
TEXT_DIM = "#6B7280"

# Sequential ramp for Panel A retreat-rate display on a light background.
# Pale cyan (slow loss) → gold → orange → red.
RETREAT_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "glacier_retreat",
    [
        "#A6D8F0",  # pale ice cyan
        "#FFE08A",  # warm cream
        "#F4A261",  # amber
        "#E76F51",  # warm red
        "#9D0208",  # deep crimson
    ],
    N=256,
)

# Diverging map for Panel C heatmap. Blue = expected SAF sign, red = wrong sign.
COUPLING_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "coupling",
    [
        "#1B7A8C",  # strong negative
        "#7DBDC8",  # mild negative
        "#F8F9FA",  # near-zero (matches white bg)
        "#F4A261",  # mild positive
        "#9D0208",  # strong positive (alarm — wrong sign for SAF)
    ],
    N=256,
)

# Region label positions for Panel A.  Positioned away from glacier dots so
# they read as legends rather than hiding the data.
# Format: (region_id, label, lat, lon, anchor)  anchor ∈ {"left","right","center"}
REGION_LABELS = [
    ( 1, "Alaska",         57, -158, "right"),
    ( 6, "Iceland",        72, -25,  "right"),
    ( 7, "Svalbard",       82,  10,  "left"),
    ( 8, "Scandinavia",    71,  30,  "left"),
    (11, "European Alps",  41,  -2,  "right"),
    (12, "Caucasus",       38,  55,  "left"),
    (13, "Pamir / Tien Shan", 50, 75, "center"),
    (14, "Karakoram",      28,  64,  "right"),
    (15, "Himalaya",       21,  92,  "left"),
    (16, "Tropical Andes", -2,  -97, "right"),
    (17, "Patagonia",     -55,  -90, "right"),
    (18, "New Zealand",   -50,  175, "left"),
]


def apply_paper_dark_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "savefig.edgecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_MUTED,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "patch.linewidth": 0,
        }
    )


# ─── Data loading ────────────────────────────────────────────────────────
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (panel_a_df, panel_c_df, global_rho_dict)."""
    base = pd.read_csv(ROOT / "global_results_combined.csv")

    # Panel A: every glacier with retreat rate + lat/lon
    cols_base = [
        "glac_id",
        "lat",
        "lon",
        "db_area_km2",
        "region_id",
        "glacier_region",
        "retreat_rate_km2_per_year",
        "ice_area_1990",
        "ice_area_2024",
    ]
    panel_a = base[cols_base].dropna(subset=["lat", "lon", "retreat_rate_km2_per_year"]).copy()
    # Cumulative 1990 → 2024 fractional area loss (matches Fig 2 units).
    # If ice_area_2024 is missing, fall back to the linear-trend integral
    # (slope × 34 years / baseline) so every glacier with a valid trend
    # still gets a color.
    base_area = panel_a["ice_area_1990"].clip(lower=0.01)
    direct_loss = 1.0 - panel_a["ice_area_2024"] / base_area
    fallback_loss = (-panel_a["retreat_rate_km2_per_year"] * 34) / base_area
    panel_a["cumulative_frac_loss"] = direct_loss.where(
        panel_a["ice_area_2024"].notna(), fallback_loss
    ).clip(lower=-0.10, upper=1.20)
    # Keep legacy column name for downstream code that still references it
    panel_a["retreat_frac_per_year"] = panel_a["cumulative_frac_loss"]

    # Panel C: per-region pre-computed feedback signatures
    panel_c = pd.read_csv(ROOT / "feedback_per_region.csv")

    # Panel B: global ρ from feedback_test_results.json
    with open(ROOT / "feedback_test_results.json") as f:
        feedback = json.load(f)
    g = feedback["global"]
    rho = {
        "T_alpha":   g["T3': rho(dT_ERA5, d_albedo)"]["rho"],
        "alpha_SW":  g["S1: rho(d_albedo, d_SWnet)"]["rho"],
        "T_SW":      g["S2: rho(dT_CRU, d_SWnet)"]["rho"],
        "SW_retreat":g["T2: rho(retreat, d_SWnet)"]["rho"],
    }
    return panel_a, panel_c, rho


# Zoom-inset definitions: (label, lon_range, lat_range)
# Insets are placed in a dedicated GridSpec row below the world map so
# they don't obscure global data and each inset gets its own real estate.
ZOOM_INSETS = [
    ("Alaska",              (-162, -130), ( 56,  68)),
    ("Greenland Periphery", ( -56,  -10), ( 59,  84)),
    ("Iceland & Svalbard",  ( -27,   34), ( 62,  82)),
    ("High Mountain Asia",  (  64,  100), ( 26,  44)),
    ("Patagonia",           ( -78,  -65), (-56, -38)),
]


def _draw_glaciers(ax_, sub_df, norm, cmap, size_scale=3.0, size_clip=(6, 30)):
    if sub_df.empty:
        return
    area = sub_df["db_area_km2"].fillna(0.5).clip(lower=0.1).values
    sizes = np.clip(np.sqrt(area) * size_scale, size_clip[0], size_clip[1])
    ax_.scatter(
        sub_df["lon"].values,
        sub_df["lat"].values,
        c=sub_df["retreat_frac_per_year"].values,
        cmap=cmap,
        norm=norm,
        s=sizes,
        alpha=0.92,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=5,
        rasterized=True,
    )


def _add_zoom_inset(fig, gs_slot, df, label, lon_range, lat_range, norm, cmap):
    inset = fig.add_subplot(gs_slot, projection=ccrs.PlateCarree())
    inset.set_extent([*lon_range, *lat_range], crs=ccrs.PlateCarree())
    inset.set_facecolor(BG)
    # Rasterize cartopy features below zorder 3 so each inset becomes one
    # small image rather than thousands of polygon path objects (keeps the
    # PDF size ~400 KB instead of ~17 MB).
    inset.set_rasterization_zorder(3)
    inset.add_feature(cfeature.OCEAN, facecolor=OCEAN, edgecolor="none", zorder=0)
    inset.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)
    inset.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        linewidth=0.4,
        edgecolor=COASTLINE,
        zorder=2,
    )
    for spine in inset.spines.values():
        spine.set_edgecolor(TEXT_MUTED)
        spine.set_linewidth(0.6)

    sub = df[
        (df["lon"] >= lon_range[0])
        & (df["lon"] <= lon_range[1])
        & (df["lat"] >= lat_range[0])
        & (df["lat"] <= lat_range[1])
    ]
    _draw_glaciers(inset, sub, norm, cmap, size_scale=2.6, size_clip=(5, 26))

    # Region label centred above each inset panel
    inset.set_title(
        f"{label}\nn = {len(sub):,}",
        fontsize=7.2,
        fontweight="bold",
        color=TEXT,
        pad=2,
    )


# ─── Panel A: Robinson world map + zoom insets ──────────────────────────
def panel_a_world_map(fig, gs_slot, df: pd.DataFrame):
    ax = fig.add_subplot(gs_slot, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor=OCEAN, edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        linewidth=0.4,
        edgecolor=COASTLINE,
        zorder=2,
    )
    ax.spines["geo"].set_edgecolor(GRID_DARK)
    ax.spines["geo"].set_linewidth(0.5)

    # Sort fastest-loss first so the most alarming points sit on top
    df = df.sort_values("retreat_frac_per_year", ascending=True).reset_index(drop=True)

    # Color: cumulative 1990 → 2024 fractional area loss (matches the
    # cumulative deltas shown in Fig 2). Linear norm 0 → 50%; arrow on the
    # colorbar handles glaciers with > 50% cumulative loss.
    color_vals = df["retreat_frac_per_year"].values
    norm = mcolors.Normalize(vmin=0.0, vmax=0.50, clip=False)

    # Bigger markers on the world view so the dots register at world scale
    area = df["db_area_km2"].fillna(0.5).clip(lower=0.1).values
    sizes = np.clip(np.sqrt(area) * 2.4, 6.0, 28.0)

    sc = ax.scatter(
        df["lon"].values,
        df["lat"].values,
        c=color_vals,
        cmap=RETREAT_CMAP,
        norm=norm,
        s=sizes,
        alpha=0.85,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=5,
        rasterized=True,
    )

    # Panel label only (Nature style: bold "a" in upper-left, no title)
    ax.text(
        -0.02,
        1.02,
        "a",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="bottom",
    )

    # Horizontal colorbar — full-width, evenly spaced, with extend arrow
    cb = fig.colorbar(
        sc,
        ax=ax,
        orientation="horizontal",
        shrink=0.78,
        pad=0.035,
        aspect=48,
        fraction=0.045,
        extend="max",
    )
    cb.outline.set_edgecolor(GRID_DARK)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7.5, colors=TEXT_MUTED, length=2)
    ticks = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t*100:.0f}%" for t in ticks])
    cb.set_label(
        "Cumulative 1990–2024 area loss (% of 1990 area; arrow indicates > 50%)",
        fontsize=8,
        color=TEXT_MUTED,
        labelpad=4,
    )

    return ax


# ─── Panel B: feedback-loop schematic ────────────────────────────────────
def panel_b_feedback_loop(fig, gs_slot, rho: dict):
    ax = fig.add_subplot(gs_slot)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(BG)

    # No panel background fill — keep figure consistent with white canvas

    # Node positions (top, right, bottom, left). Circles enlarged so the
    # labels (ΔT_atm, ΔSW_net) fit comfortably inside even when Panel B is
    # the narrower half of the bottom row.
    R = 0.135
    nodes = {
        "T":       (0.50, 0.82, r"$\Delta T_{\mathrm{atm}}$", "#E76F51"),
        "alpha":   (0.82, 0.50, r"$\Delta \alpha$",           "#1B7A8C"),
        "SW":      (0.50, 0.18, r"$\Delta SW_{\mathrm{net}}$","#F4A261"),
        "retreat": (0.18, 0.50, "Retreat",                    "#9D0208"),
    }
    for key, (x, y, label, c) in nodes.items():
        # Soft outer ring + colored fill
        ax.add_patch(Circle((x, y), R + 0.008, color=c, alpha=0.18, zorder=9))
        ax.add_patch(Circle((x, y), R, color=c, alpha=0.94, zorder=10,
                            ec=c, lw=0.5))
        ax.text(
            x,
            y,
            label,
            fontsize=8.5,
            fontweight="bold",
            color="#FFFFFF",
            ha="center",
            va="center",
            zorder=12,
        )

    def add_arrow(p1, p2, rho_val, broken=False, color="#374151", curve=0.0, label_side=1):
        x1, y1, _, _ = nodes[p1]
        x2, y2, _, _ = nodes[p2]
        dx, dy = x2 - x1, y2 - y1
        L = np.hypot(dx, dy)
        ux, uy = dx / L, dy / L

        # Pull endpoints to the rim of each circle
        x1o, y1o = x1 + ux * R, y1 + uy * R
        x2o, y2o = x2 - ux * R, y2 - uy * R

        lw = 1.0 + 9.0 * abs(rho_val)

        if broken:
            # Two halves with a fault gap; main color red, dashed
            mx, my = (x1o + x2o) / 2, (y1o + y2o) / 2
            gap = 0.05
            for (a, b), (c_, d) in [
                ((x1o, y1o), (mx - ux * gap, my - uy * gap)),
                ((mx + ux * gap, my + uy * gap), (x2o, y2o)),
            ]:
                arr = FancyArrowPatch(
                    (a, b),
                    (c_, d),
                    arrowstyle="-|>" if (c_, d) == (x2o, y2o) else "-",
                    mutation_scale=14,
                    color=color,
                    linewidth=lw,
                    linestyle=(0, (4, 2.5)),
                    zorder=6,
                    alpha=0.95,
                    capstyle="round",
                )
                ax.add_patch(arr)
            # Fault zigzag in red
            nx, ny = -uy, ux
            ax.plot(
                [mx + nx * 0.012, mx - nx * 0.012],
                [my + ny * 0.012, my - ny * 0.012],
                color="#9D0208",
                lw=1.8,
                zorder=7,
                solid_capstyle="round",
            )
        else:
            arr = FancyArrowPatch(
                (x1o, y1o),
                (x2o, y2o),
                arrowstyle="-|>",
                mutation_scale=15,
                color=color,
                linewidth=lw,
                connectionstyle=f"arc3,rad={curve}",
                zorder=6,
                alpha=0.95,
                capstyle="round",
            )
            ax.add_patch(arr)

        # Label, perpendicular to the arrow line, pushed further out
        mx, my = (x1o + x2o) / 2, (y1o + y2o) / 2
        nx, ny = -uy * label_side, ux * label_side
        lab_x, lab_y = mx + nx * 0.13, my + ny * 0.13
        ax.text(
            lab_x,
            lab_y,
            f"ρ = {rho_val:+.2f}",
            fontsize=8,
            color=TEXT,
            ha="center",
            va="center",
            zorder=15,
            bbox=dict(
                boxstyle="round,pad=0.20",
                facecolor=BG,
                edgecolor=GRID_DARK,
                alpha=0.95,
                lw=0.4,
            ),
        )

    # Four arrows: three intact (loop closes), one broken (chain breaks).
    # label_side flipped to -1 only for SW→T so the label sits to the right of
    # the central vertical line and avoids the "retreat" node.
    add_arrow("T", "alpha",    rho["T_alpha"],    broken=False, color="#374151", label_side=+1)
    add_arrow("alpha", "SW",   rho["alpha_SW"],   broken=False, color="#374151", label_side=+1)
    add_arrow("SW", "T",       rho["T_SW"],       broken=False, color="#374151", label_side=-1)
    add_arrow("SW", "retreat", rho["SW_retreat"], broken=True,  color="#9D0208", label_side=+1)

    # No badges — the closed solid cycle and the dashed/red broken arrow
    # convey "loop closes" and "chain breaks" without prose.

    # Panel label only
    ax.text(
        -0.02,
        1.02,
        "b",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="bottom",
    )


# ─── Panel C: per-region heatmap of feedback couplings ──────────────────
def panel_c_signatures(fig, gs_slot, regions: pd.DataFrame):
    ax = fig.add_subplot(gs_slot)
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Three coupling metrics (rows) × N regions (columns).
    metrics = [
        ("rho_dT_dalbedo",      r"ΔT → Δα"),
        ("rho_retreat_dalbedo", r"retreat → Δα"),
        ("rho_dT_retreat",      r"ΔT → retreat"),
    ]
    expected_sign = {
        "rho_dT_dalbedo":      -1,   # warming should reduce albedo
        "rho_retreat_dalbedo": -1,   # retreat should reduce albedo
        "rho_dT_retreat":      -1,   # warming should drive retreat (more area loss)
    }

    regions = regions.sort_values("n", ascending=False).reset_index(drop=True)
    n_regions = len(regions)
    n_metrics = len(metrics)

    matrix = np.array(
        [[row[col] for _, row in regions.iterrows()] for col, _ in metrics]
    )

    norm = mcolors.Normalize(vmin=-0.6, vmax=0.6)
    im = ax.imshow(
        matrix,
        cmap=COUPLING_CMAP.reversed(),
        norm=norm,
        aspect="auto",
        zorder=2,
    )

    # Cell text: ρ value (smaller for tighter grid; drop the "0" before
    # the decimal point so "+0.12" → "+.12" and fits a 12-column row)
    def _fmt(val):
        if np.isnan(val):
            return "—"
        sign = "+" if val >= 0 else "−"
        return f"{sign}.{int(round(abs(val) * 100)):02d}"

    for i in range(n_metrics):
        for j in range(n_regions):
            val = matrix[i, j]
            txt_color = "#FFFFFF" if abs(val) >= 0.30 else TEXT
            ax.text(
                j,
                i,
                _fmt(val),
                ha="center",
                va="center",
                fontsize=5.6,
                color=txt_color,
                zorder=3,
            )
            # Wrong-sign indicator: subtle red border around the cell
            if np.sign(val) != expected_sign[metrics[i][0]] and abs(val) >= 0.05:
                ax.add_patch(
                    mpatches.Rectangle(
                        (j - 0.48, i - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#9D0208",
                        linewidth=1.2,
                        zorder=4,
                    )
                )

    # Compact region names so the x-tick labels do not overlap each other
    name_map = {
        "Alaska":                 "Alaska",
        "Arctic Canada North":    "Arc Canada N",
        "Arctic Canada South":    "Arc Canada S",
        "Greenland Periphery":    "Greenland",
        "Iceland":                "Iceland",
        "Svalbard":               "Svalbard",
        "Scandinavia":            "Scandinavia",
        "European Alps":          "Alps",
        "Central Europe":         "Alps",
        "Caucasus and Middle East": "Caucasus",
        "Caucasus":               "Caucasus",
        "Pamir / Tien Shan":      "Pamir",
        "Central Asia":           "Pamir",
        "Karakoram":              "Karakoram",
        "South Asia West":        "Karakoram",
        "Himalaya":               "Himalaya",
        "South Asia East":        "Himalaya",
        "Tropical Andes":         "Tropical Andes",
        "Low Latitudes":          "Tropical Andes",
        "Patagonia":              "Patagonia",
        "Southern Andes":         "Patagonia",
        "New Zealand":            "New Zealand",
    }

    def _short(name):
        return name_map.get(name, name)

    ax.set_xticks(np.arange(n_regions))
    ax.set_xticklabels(
        [f"{_short(r['name'])}\n(n={r['n']:,})" for _, r in regions.iterrows()],
        fontsize=6.2,
        color=TEXT,
        rotation=65,
        ha="right",
        rotation_mode="anchor",
    )
    ax.tick_params(axis="x", which="both", bottom=False, top=False, pad=1)
    # Move x labels to bottom
    ax.xaxis.set_ticks_position("bottom")

    # Y-tick: metric names
    ax.set_yticks(np.arange(n_metrics))
    ax.set_yticklabels([m[1] for m in metrics], fontsize=8, color=TEXT)
    ax.tick_params(axis="y", which="both", left=False, pad=4)

    # Compact colorbar to the right
    cax = ax.inset_axes([1.04, 0.05, 0.035, 0.90])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_edgecolor(GRID_DARK)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=6.5, colors=TEXT_MUTED, length=1.5, pad=1)
    cb.set_ticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    cb.set_label("Spearman ρ", fontsize=7, color=TEXT_MUTED, labelpad=4)

    # Panel label only
    ax.text(
        -0.20,
        1.04,
        "c",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="bottom",
        clip_on=False,
    )


# ─── Main ────────────────────────────────────────────────────────────────
def main():
    apply_paper_dark_theme()
    panel_a_df, panel_c_df, rho = load_data()
    print(f"Panel A: {len(panel_a_df):,} glaciers")
    print(f"Panel C: {len(panel_c_df)} regions")
    print(f"Panel B ρ: {rho}")

    fig = plt.figure(figsize=(8.4, 9.2), dpi=150)
    # 2-row layout: world map (top), feedback loop + heatmap (bottom).
    # Generous wspace keeps the feedback diagram and the heatmap from
    # crashing into each other now that the heatmap is wider with 15 regions.
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.10, 1.00],
        width_ratios=[0.85, 1.30],
        hspace=0.42,
        wspace=0.55,
        left=0.06,
        right=0.93,
        top=0.96,
        bottom=0.16,
    )

    panel_a_world_map(fig, gs[0, :], panel_a_df)
    panel_b_feedback_loop(fig, gs[1, 0], rho)
    panel_c_signatures(fig, gs[1, 1], panel_c_df)

    out_pdf = ROOT / "fig_hero.pdf"
    out_png = ROOT / "fig_hero.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300, facecolor=BG)
    fig.savefig(out_png, bbox_inches="tight", dpi=300, facecolor=BG)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
