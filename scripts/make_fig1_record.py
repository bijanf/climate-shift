"""Figure 1 — "The forty-year satellite area record".

Rebuilt against paper/main_sciadv_v2.tex (\\label{fig:record}). Panels
(Science Advances full width, 18.4 cm):

    A   Equal-Earth map of the 24,104 glaciers with a positive 1990 area
        and a valid 2024 area; colour = fractional area loss 1990-2024,
        symbol size proportional to sqrt(db_area_km2). Fourteen of the
        15 regions contribute (New Zealand has no glacier with a valid
        classified area in both endpoint windows).
    B   Ensemble median of normalised area A(t)/A0, where A0 is the MEAN
        of the 1985-1987 observations (not the 1985 value), with a
        16-84% band, over per-region medians in grey (years with >= 50
        observed glaciers). The panel is annotated with its population:
        23,413 of 48,285 glaciers (48.49%), and with the fact that High
        Mountain Asia (South Asia West + East) contributes 19 of 9,731.
        2003 is OMITTED (see OMIT_YEARS): it is the Landsat-7
        scan-line-corrector year and the resulting coverage collapse,
        not ice loss, is what produced the 15-point step down and
        13-point recovery that dominated the previous version of this
        panel. Every year the panel drops -- 2003 and any region-year
        below the 50-glacier floor -- is drawn as a break in the curve,
        never interpolated across.
    C   Glaciers observed per year WITHIN THE 48,285-GLACIER ANALYSIS
        POPULATION, coloured by primary Landsat sensor epoch (L5 to
        1998, L7 1999-2012, L8 2013-2021, L9 from 2022). The home-shard
        area series covers 52,689 glaciers, 4,404 of them outside the
        analysis population; counting those made six bars stand above
        the study size, so the panel is restricted and the restriction
        is asserted at runtime.
    D   NEW (replaces the old distribution-shape panel, deleted with the
        bimodality claim). Area-mass rank correlation fitted on
        1985-2002 and on 2003-2024 separately, with bootstrap 95%
        intervals and the full-record value for reference. The
        1985-2002 interval contains zero; the point of the panel is that
        the cross-sectional information in the record is post-2002.

Every plotted value comes from an archived file under glacier_outputs/;
none is recomputed by hand and none is hard-coded. Sources per panel:
    A, B  glacier_outputs/paper/global_results_combined.csv
          glacier_outputs/paper/global_areas_region_<NN>.csv
          glacier_outputs/stage_a/verify_A2.4_sensor_epochs_1.json
          (b_zeros.pct_zero_by_year: the coverage evidence for the 2003
           omission, and the screen applied to every other year)
    C     glacier_outputs/paper/global_areas_region_<NN>.csv restricted
          to glacier_outputs/paper/global_results_combined.csv
          (the UNRESTRICTED counts are still cross-checked against
           glacier_outputs/stage_a/t9_annual_counts_cache.json, which
           must agree exactly -- that check verifies the series
           reconstruction, it is not what is plotted)
    D     glacier_outputs/stage_a/si_S07_temporal.json
          (full_available_sample: full_record_1985_2024,
           early_1985_2002, late_2003_2024), each interval verified
          against glacier_outputs/stage_a/si_S07_ci_regen.json, which
          regenerates it under a stated seed and replicate count

Headline numbers live in the caption, not in the figure; the two
in-panel annotations that do exist (panel B's population, panel D's
per-window n) are there because the audit found the figure misleading
without them. All of them are written to the caption-numbers JSON.

Output: paper/figures/fig1_record.pdf (+ .caption_numbers.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique, shard_members
from glacier_toolkit.visualize.journal_style import (
    BLUE,
    FULL_WIDTH_IN,
    GRAY_EDGE,
    GRAY_FILL,
    GRAY_LINE,
    GREEN,
    ORANGE,
    SEQUENTIAL_CMAP,
    SKY,
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# journal_style sets the *text* face to a Helvetica/Arial metric clone but
# leaves mathtext on matplotlib's default DejaVu set, so any $...$ in a label
# silently re-introduces DejaVu into the PDF. Point mathtext at the same
# family. Liberation Sans (Arial metrics) rather than Nimbus Sans (Helvetica
# metrics) because Nimbus ships here as CFF/OpenType only, and matplotlib
# writes a CFF stream while declaring /Subtype /CIDFontType2 + /FontFile2 —
# a PDF font-type mismatch that poppler flags and journal preflight rejects.
# Liberation Sans is a TrueType face and embeds cleanly as Type 42.
# This is a font *selection* inside the approved list, not a style override;
# see the report note recommending the same change in journal_style.py.
_SANS = "Liberation Sans"
plt.rcParams.update(
    {
        "font.sans-serif": ["Helvetica", "Arial", _SANS, "Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": _SANS,
        "mathtext.it": f"{_SANS}:italic",
        "mathtext.bf": f"{_SANS}:bold",
        "mathtext.sf": _SANS,
        "mathtext.cal": f"{_SANS}:italic",
        "mathtext.tt": _SANS,
    }
)

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
STAGE_A = ROOT / "glacier_outputs/stage_a"
COMBINED = PAPER / "global_results_combined.csv"
TEMPORAL_JSON = STAGE_A / "si_S07_temporal.json"
TEMPORAL_REGEN = STAGE_A / "si_S07_ci_regen.json"
COUNTS_CACHE = STAGE_A / "t9_annual_counts_cache.json"
ZERO_FRACTION_JSON = STAGE_A / "verify_A2.4_sensor_epochs_1.json"
OUT_PDF = ROOT / "paper/figures/fig1_record.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig1_record.caption_numbers.json"

# a3_1_sample_flow.json, definitions.fig1_frac_loss_trim
FRAC_LOSS_TRIM = (-0.5, 1.01)
# Map latitude window. The plotted glaciers span 35.3 S to 82.6 N, so cropping
# the Equal-Earth frame here loses no datum and lets the map fill the column
# width instead of leaving an empty Antarctic band.
MAP_LAT_RANGE = (-58.0, 86.0)

# Figure geometry, in inches, resolved explicitly so the colour bar and its
# labels are inside the canvas (the audit found a caption describing a colour
# bar that the figure had cropped away) and so the saved page is exactly
# FULL_WIDTH_IN = 18.4 cm.
FIG_H_IN = 5.6
MAP_LEFT_IN = 0.13
CBAR_W_IN = 0.10
CBAR_GAP_IN = 0.07
CBAR_TEXT_IN = 0.44  # tick labels + rotated colour-bar label
MAP_TOP = 0.985
BASELINE_YEARS = (1985, 1986, 1987)
MIN_BASELINE_YEARS = 2
MIN_REGION_N_PER_YEAR = 50

# Panel B: years withheld from the ensemble median, the band and the per-region
# curves. 2003 is the Landsat-7 scan-line-corrector year: 23.2% of in-domain
# glacier-years are unclassified (verify_A2.4_sensor_epochs_1.json,
# b_zeros.pct_zero_by_year), 100.0% in Svalbard, and the SLC gaps also cut the
# classified area of glaciers that ARE observed. In an unbalanced annual panel
# that reads as a 15-point loss and a 13-point recovery in two years. It is an
# instrument artefact, so it is dropped and the gap is drawn.
#
# Every other year is screened the same way at runtime (see coverage_excursions):
# 2003's local excursion is -0.141, the next largest is -0.063 in 2019, which is
# the highest-coverage year in the record and therefore not coverage-driven. No
# other year qualifies, and none is dropped -- the caption names 2003 alone.
OMIT_YEARS = (2003,)
# |median - mean(neighbouring medians)| above which a year is reported as a
# candidate artefact. Set to half the 2003 excursion.
EXCURSION_REPORT_THRESHOLD = 0.07

# L9 carries GREEN (not VERMILLION) so that VERMILLION is unambiguous in
# panel D, where it marks the interval that contains zero.
SENSOR_EPOCHS = [
    ("L5", 1985, 1998, BLUE),
    ("L7", 1999, 2012, ORANGE),
    ("L8", 2013, 2021, SKY),
    ("L9", 2022, 2024, GREEN),
]

# Panel D: (json key, y-axis label, colour, filled marker?)
D_WINDOWS = [
    ("early_1985_2002", "1985–2002", VERMILLION, False),
    ("late_2003_2024", "2003–2024", BLUE, True),
    ("full_record_1985_2024", "1985–2024", GRAY_EDGE, True),
]


def sensor_for_year(year: int) -> str:
    for name, y0, y1, _ in SENSOR_EPOCHS:
        if y0 <= year <= y1:
            return name
    raise ValueError(f"year {year} outside sensor epochs")


# ─────────────────────────────── data ────────────────────────────────────


def load_combined() -> pd.DataFrame:
    """The 48,285-glacier analysis population, plus the endpoint subset."""
    df = pd.read_csv(COMBINED, low_memory=False)
    assert_unique(df, context="fig1 combined")
    return df


def endpoint_subset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel A population: positive 1990 area, valid 2024 area, trimmed.

    Returns (trimmed, untrimmed). The untrimmed frame is kept so the
    caption-numbers JSON can state how many glaciers the trim removes --
    the audit found SI S3 glossing a trimmed count as "glaciers with valid
    endpoint areas", which it is not.
    """
    d = df.dropna(subset=["lat", "lon", "ice_area_1990", "ice_area_2024", "db_area_km2"])
    d = d[(d["ice_area_1990"] > 0) & (d["ice_area_2024"] >= 0)].copy()
    d["frac_loss"] = 1.0 - d["ice_area_2024"] / d["ice_area_1990"]
    lo, hi = FRAC_LOSS_TRIM
    return d[(d["frac_loss"] >= lo) & (d["frac_loss"] <= hi)].copy(), d


def load_canonical_area_series() -> pd.DataFrame:
    """Annual (glac_id, year, ice_area_km2), each glacier from its home shard."""
    parts = []
    for f in sorted(PAPER.glob("global_areas_region_*.csv")):
        tail = f.stem.split("_")[-1]
        if not tail.isdigit():
            continue
        members = shard_members(int(tail))
        if not members:
            continue
        df = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2"], low_memory=False)
        parts.append(df.loc[df["glac_id"].isin(members)])
    out = pd.concat(parts, ignore_index=True)
    return out.loc[out["ice_area_km2"].notna() & (out["ice_area_km2"] > 0)]


def normalise_to_baseline(areas: pd.DataFrame, population: set[str]) -> pd.DataFrame:
    """A(t)/A0 with A0 = mean of the observed 1985-1987 areas.

    Restricted to the 48,285-glacier analysis population so that the panel
    population is exactly the audited 23,413 (t9_annual_counts_cache.json,
    fig1B_n_with_baseline).
    """
    base = (
        areas.loc[areas["year"].isin(BASELINE_YEARS)]
        .groupby("glac_id")["ice_area_km2"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "A0", "count": "n_base"})
    )
    base = base.loc[base["n_base"] >= MIN_BASELINE_YEARS]
    base = base.loc[base.index.isin(population)]
    df = areas.merge(base[["A0"]], left_on="glac_id", right_index=True, how="inner")
    df["A_norm"] = df["ice_area_km2"] / df["A0"]
    return df


# ─────────────────────────────── panels ──────────────────────────────────


def map_aspect(projection) -> float:
    """Width / height of the projected map frame actually drawn."""
    import cartopy.crs as ccrs

    pts = projection.transform_points(
        ccrs.PlateCarree(),
        np.array([180.0, 0.0, 0.0]),
        np.array([0.0, MAP_LAT_RANGE[1], MAP_LAT_RANGE[0]]),
    )
    return float(2 * pts[0, 0] / (pts[1, 1] - pts[2, 1]))


def draw_map(ax, cax, df: pd.DataFrame) -> dict:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    ax.set_global()
    pts = ax.projection.transform_points(
        ccrs.PlateCarree(),
        np.array([0.0, 0.0]),
        np.array([MAP_LAT_RANGE[1], MAP_LAT_RANGE[0]]),
    )
    ax.set_ylim(pts[1, 1], pts[0, 1])
    ax.add_feature(cfeature.LAND, facecolor="#ececec", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor="#8a8a8a")

    vmin, vmax = -0.2, 0.6  # 5th-91st percentile; extended, never clipped away
    size = np.sqrt(df["db_area_km2"].to_numpy()) * 0.6
    sc = ax.scatter(
        df["lon"],
        df["lat"],
        c=df["frac_loss"],
        s=np.clip(size, 0.15, 12.0),
        cmap=SEQUENTIAL_CMAP,
        vmin=vmin,
        vmax=vmax,
        linewidths=0,
        alpha=0.75,
        transform=ccrs.PlateCarree(),
        rasterized=True,
        zorder=3,
    )
    sc.set_rasterized(True)
    ax.spines["geo"].set_linewidth(0.4)
    cbar = plt.colorbar(sc, cax=cax, orientation="vertical", extend="both")
    cbar.solids.set_rasterized(False)  # colour ramp stays vector
    # A vector colour ramp is a QuadMesh: without edgecolor="face" the quads
    # are stroked with no edge and antialiasing leaves a white hairline seam
    # between every pair, which prints as visible banding across the bar.
    cbar.solids.set_edgecolor("face")
    cbar.set_label("Fractional area loss, 1990–2024")
    cbar.set_ticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    cbar.outline.set_linewidth(0.4)
    cbar.ax.tick_params(width=0.4, length=2.0)
    return {"colour_vmin": vmin, "colour_vmax": vmax}


def year_stats(sub: pd.DataFrame) -> pd.DataFrame:
    """Per-year median, 16-84% band and sample size of A(t)/A0."""
    return sub.groupby("year")["A_norm"].agg(
        med="median",
        q16=lambda s: s.quantile(0.16),
        q84=lambda s: s.quantile(0.84),
        n="size",
    )


def gapped(frame: pd.DataFrame) -> pd.DataFrame:
    """Reindex onto a contiguous year axis so absent years become NaN.

    Without this the plot joins 2002 straight to 2004 and the reader cannot
    see that a year is missing -- which is exactly the failure the 2003
    omission is meant to cure, so it must not be reintroduced by the line.
    """
    years = range(int(frame.index.min()), int(frame.index.max()) + 1)
    return frame.reindex(years)


def finite_runs(values: np.ndarray) -> list[slice]:
    """Contiguous runs of finite values, so a band can be filled per run."""
    ok = np.isfinite(values)
    runs, start = [], None
    for i, good in enumerate(ok):
        if good and start is None:
            start = i
        elif not good and start is not None:
            runs.append(slice(start, i))
            start = None
    if start is not None:
        runs.append(slice(start, len(ok)))
    return runs


def coverage_excursions(stats: pd.DataFrame, n_population: int, zero_pct: dict) -> list[dict]:
    """Local excursion of the pooled median at every year, with its coverage.

    The excursion is median(y) - mean of the medians at the two adjacent
    *retained* years. It is the quantity that made 2003 look like ice loss, so
    the same measurement is reported for every other year rather than asserted
    to be small.
    """
    years = [int(y) for y in stats.index]
    out = []
    for i, y in enumerate(years):
        prev_y = years[i - 1] if i > 0 else None
        next_y = years[i + 1] if i + 1 < len(years) else None
        if prev_y is None or next_y is None:
            continue
        exc = float(stats.loc[y, "med"] - 0.5 * (stats.loc[prev_y, "med"] + stats.loc[next_y, "med"]))
        out.append(
            {
                "year": y,
                "excursion": round(exc, 4),
                "panel_coverage_pct": round(float(stats.loc[y, "n"]) / n_population * 100, 1),
                "unclassified_glacier_years_pct": zero_pct.get(str(y)),
            }
        )
    return sorted(out, key=lambda r: -abs(r["excursion"]))


def draw_ensemble(
    ax,
    norm: pd.DataFrame,
    combined: pd.DataFrame,
    note: str,
    omit_years: tuple[int, ...],
    zero_pct: dict,
) -> dict:
    norm = norm.merge(combined[["glac_id", "glacier_region"]], on="glac_id", how="left")
    n_panel = int(norm["glac_id"].nunique())

    # Everything the panel would have shown, kept for disclosure. The plotted
    # curves come from `retained`; `all_years` exists so the caption numbers can
    # state what the omitted year contained instead of hiding it.
    all_years = year_stats(norm)
    retained = norm.loc[~norm["year"].isin(omit_years)]

    y_lo, y_hi = 0.4, 1.25
    drawn_regions, region_end, clipped, region_gaps = [], {}, [], {}
    for region, sub in retained.groupby("glacier_region"):
        g = sub.groupby("year")["A_norm"].agg(med="median", n="size")
        g = g.loc[g["n"] >= MIN_REGION_N_PER_YEAR]
        if g.empty:
            continue
        drawn_regions.append(region)
        region_end[region] = round(float(g["med"].iloc[-1]), 4)
        for year, value in g["med"].items():
            if not (y_lo <= value <= y_hi):
                clipped.append([region, int(year), round(float(value), 4)])
        g = gapped(g)
        missing = [int(y) for y in g.index[g["med"].isna()]]
        if missing:
            region_gaps[region] = missing
        ax.plot(g.index, g["med"], color=GRAY_LINE, lw=0.4, alpha=0.75, zorder=2)

    # The omitted year, marked. A break alone is one year wide and reads as a
    # rendering slip; the shaded column says the gap is deliberate. No text --
    # the caption carries the reason.
    for year in omit_years:
        ax.axvspan(
            year - 0.5, year + 0.5, color=GRAY_FILL, alpha=0.45, lw=0, zorder=1
        )

    g = gapped(year_stats(retained))
    years = g.index.to_numpy(dtype=float)
    med = g["med"].to_numpy(dtype=float)
    q16 = g["q16"].to_numpy(dtype=float)
    q84 = g["q84"].to_numpy(dtype=float)
    for run in finite_runs(med):
        ax.fill_between(
            years[run], q16[run], q84[run], color=BLUE, alpha=0.18, lw=0, zorder=3
        )
        ax.plot(years[run], med[run], color=BLUE, lw=1.2, zorder=4)
    ax.axhline(1.0, color=GRAY_EDGE, lw=0.5, ls=(0, (3, 2)), alpha=0.6, zorder=1)

    ax.set_xlim(1985, 2024)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([1985, 1995, 2005, 2015, 2024])
    ax.set_xlabel("Year")
    # No sub/superscripts anywhere in this label: mathtext renders them at
    # 0.7 x the base size, which at the 7 pt axis-label size is 4.9 pt and
    # breaks the 5 pt floor. \overline is a rule, not a size change.
    # The denominator is the 1985-1987 MEAN, not the 1985 value; the old
    # label said A(t)/A_1985 and was wrong.
    ax.set_ylabel(
        "Normalised area " + r"$A(t)/\overline{A}$" + "\n"
        + r"$\overline{A}$" + ": 1985–1987 mean area"
    )
    ax.text(
        0.03,
        0.03,
        note,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6,
        color=GRAY_EDGE,
        linespacing=1.35,
        zorder=6,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.2),
    )
    last = int(g.index[g["med"].notna()].max())
    band_clipped = [
        [int(y), round(float(r.q16), 4)]
        for y, r in g.dropna(subset=["med"]).iterrows()
        if r.q16 < y_lo or r.q84 > y_hi
    ]
    excursions = coverage_excursions(all_years, n_panel, zero_pct)
    # The screen that decides whether a year is dropped is run on the panel as
    # drawn. Running it before the omission flags 2002 and 2004, but only
    # because their neighbour mean contains the depressed 2003 median -- they
    # are the shoulders of the pit, not excursions of their own.
    retained_excursions = coverage_excursions(year_stats(retained), n_panel, zero_pct)
    flagged = [
        r for r in retained_excursions
        if abs(r["excursion"]) >= EXCURSION_REPORT_THRESHOLD and r["year"] not in omit_years
    ]
    return {
        "regions_drawn_as_grey_curves": sorted(drawn_regions),
        "n_regions_drawn_as_grey_curves": len(drawn_regions),
        "median_normalised_area_2024": float(g.loc[last, "med"]),
        "band_2024_q16_q84": [float(g.loc[last, "q16"]), float(g.loc[last, "q84"])],
        "last_year_plotted": last,
        "region_curve_last_value": dict(sorted(region_end.items(), key=lambda kv: kv[1])),
        "y_axis_limits": [y_lo, y_hi],
        # Disclosure: features that run off the y-axis. All are known
        # zero-fill artefacts (Svalbard 2013 among them). Widening the axis to
        # hold them would spend 40% of the panel on artefacts, so they are
        # clipped -- but they are recorded here rather than left silent.
        "region_curve_points_clipped_by_y_axis": clipped,
        "band_years_clipped_by_y_axis": band_clipped,
        "omitted_years": list(omit_years),
        "omission_reason": (
            "Landsat-7 scan-line-corrector year: 23.2% of in-domain glacier-years "
            "unclassified (verify_A2.4_sensor_epochs_1.json b_zeros.pct_zero_2003), "
            "100.0% in Svalbard. Both the missing glaciers and the SLC gaps inside "
            "the glaciers that remain depress the pooled median."
        ),
        "omission_is_drawn_as": "curve break plus a shaded one-year column",
        # What the omitted year contained, so the omission is auditable: this
        # is the 15-point step down and 13-point recovery the panel used to show.
        "median_2002_2003_2004_before_omission": [
            round(float(all_years.loc[y, "med"]), 4) for y in (2002, 2003, 2004)
        ],
        "excursion_2003_before_omission": round(
            float(
                all_years.loc[2003, "med"]
                - 0.5 * (all_years.loc[2002, "med"] + all_years.loc[2004, "med"])
            ),
            4,
        ),
        # The same screen applied to every other year in the record, so that
        # "no other year is affected" is a measurement and not a claim.
        "excursion_definition": (
            "median(year) - mean of the medians at the two adjacent retained "
            "years; the quantity that made 2003 read as ice loss"
        ),
        "excursion_screen_threshold": EXCURSION_REPORT_THRESHOLD,
        "excursion_by_year_after_omission": retained_excursions,
        "excursion_by_year_before_omission": excursions,
        "excursion_before_omission_note": (
            "2002 (+0.0745) and 2004 (+0.0752) appear large in the "
            "before-omission table only because their neighbour mean contains "
            "the depressed 2003 median; they are the shoulders of the pit, and "
            "both fall below 0.01 once 2003 is removed"
        ),
        "other_years_above_screen_threshold": flagged,
        "largest_excursion_after_omission": retained_excursions[0],
        "largest_excursion_in_a_low_coverage_year_after_omission": min(
            (r for r in retained_excursions if r["panel_coverage_pct"] < 85.0),
            key=lambda r: -abs(r["excursion"]),
        ),
        # Region-years below the 50-glacier floor, drawn as breaks rather than
        # interpolated across. 2003 appears here for regions that also lose the
        # year to the omission.
        "region_curve_gaps_drawn_as_breaks": {k: v for k, v in sorted(region_gaps.items())},
    }


def draw_sensors(ax, areas: pd.DataFrame, population: set[str], n_population: int):
    """Panel C: glaciers observed per year, restricted to the analysis population.

    The canonical home-shard series covers 52,689 glaciers; the paper analyses
    48,285. Plotting the larger population put six bars above the study size and
    made the record look bigger than it is, so the panel counts only glaciers in
    global_results_combined.csv. The unrestricted counts are still returned, both
    because they are what t9_annual_counts_cache.json archives (so the series
    reconstruction stays verifiable) and because the difference is the origin of
    the "52,689 glaciers" figure quoted in the cover letter.
    """
    counts_all = areas.groupby("year")["glac_id"].nunique()
    counts = areas.loc[areas["glac_id"].isin(population)].groupby("year")["glac_id"].nunique()

    over = {int(y): int(c) for y, c in counts.items() if c > n_population}
    if over:
        raise SystemExit(
            f"panel C: {len(over)} year(s) count more glaciers than the "
            f"{n_population:,}-glacier analysis population: {over}"
        )

    years = counts.index.to_numpy()
    epoch_color = {n: c for n, _, _, c in SENSOR_EPOCHS}
    colors = [epoch_color[sensor_for_year(int(y))] for y in years]
    vals = counts.to_numpy() / 1000.0
    ax.bar(years, vals, width=0.85, color=colors, linewidth=0, zorder=2)

    top = float(vals.max()) * 1.16
    ax.set_ylim(0, top)
    for name, y0, y1, color in SENSOR_EPOCHS:
        mid = (max(y0, 1985) + min(y1, 2024)) / 2.0
        ax.text(
            mid, top * 0.985, name, ha="center", va="top",
            fontsize=6, color=color, fontweight="bold", zorder=3,
        )
    ax.set_xlim(1984, 2025)
    ax.set_xticks([1985, 1995, 2005, 2015, 2024])
    ax.set_xlabel("Year")
    ax.set_ylabel("Glaciers observed (thousands)")
    per_epoch = {}
    for name, y0, y1, _ in SENSOR_EPOCHS:
        vals = [int(c) for y, c in counts.items() if y0 <= y <= y1]
        per_epoch[name] = {"min": min(vals), "max": max(vals), "years": len(vals)}
    return (
        {int(y): int(c) for y, c in counts.items()},
        {int(y): int(c) for y, c in counts_all.items()},
        per_epoch,
    )


def load_temporal() -> tuple[dict, dict]:
    """Panel D's archive, plus the regeneration that pins its bootstrap draw.

    The audit found the figure plotting [-0.0121, +0.0214] while the manuscript
    quoted [-0.0115, +0.0218] -- two draws of one percentile bootstrap, with no
    archived seed to adjudicate them. si_S07_ci_regen.json refits the trends and
    reproduces the plotted interval under a stated seed and replicate count, so
    the figure is now the reproducible side of that disagreement. If it is
    missing the figure does not fall back silently.
    """
    temporal = json.loads(TEMPORAL_JSON.read_text())
    if not TEMPORAL_REGEN.exists():
        raise SystemExit(
            f"missing {TEMPORAL_REGEN}\n"
            "run: python scripts/stage_a/si_S07_ci_regen.py"
        )
    regen = json.loads(TEMPORAL_REGEN.read_text())
    for key, _, _, _ in D_WINDOWS:
        arch, new = temporal["full_available_sample"][key], regen["windows"][key]
        if [arch["n"], arch["spearman_rho"], arch["rho_ci95"]] != [
            new["n"], new["spearman_rho"], new["rho_ci95"]
        ]:
            raise SystemExit(
                f"panel D: {key} disagrees between si_S07_temporal.json "
                f"({arch['spearman_rho']}, {arch['rho_ci95']}) and the seeded "
                f"regeneration ({new['spearman_rho']}, {new['rho_ci95']})"
            )
    return temporal, regen


def draw_epoch_correlations(ax, temporal: dict) -> dict:
    """Panel D: rank correlation by fitting window, with bootstrap 95% CIs."""
    src = temporal["full_available_sample"]
    rows, labels = [], []
    for i, (key, label, color, filled) in enumerate(D_WINDOWS):
        rec = src[key]
        rho = float(rec["spearman_rho"])
        lo, hi = (float(v) for v in rec["rho_ci95"])
        n = int(rec["n"])
        rows.append({"window": key, "rho": rho, "ci95": [lo, hi], "n": n})
        labels.append(f"{label}\nn = {n:,}")

        ax.add_patch(
            Rectangle(
                (lo, i - 0.17),
                hi - lo,
                0.34,
                facecolor=color,
                edgecolor=color,
                alpha=0.35,
                lw=0.6,
                zorder=3,
            )
        )
        ax.vlines(rho, i - 0.26, i + 0.26, color=color, lw=1.4, zorder=5)
        ax.plot(
            [rho], [i], "o", color=color, ms=3.0,
            mfc=color if filled else "white", mew=0.9, zorder=6, clip_on=False,
        )

    ax.axvline(0.0, color=GRAY_EDGE, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.set_xlim(-0.06, 0.42)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylim(-0.55, len(D_WINDOWS) - 0.45)
    ax.set_yticks(range(len(D_WINDOWS)))
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"Spearman $\rho$ vs mass balance")
    ax.set_ylabel("Fitting window")
    for r in rows:
        r["ci_contains_zero"] = bool(r["ci95"][0] <= 0.0 <= r["ci95"][1])
    return {
        "windows": rows,
        "ci_level": "95%",
        "n_bootstrap": temporal["definitions"]["n_boot"],
        "min_years_in_window": temporal["definitions"]["min_years_in_window"],
        "rate_definition": temporal["definitions"]["fractional_rate_pct_yr"],
        "mass_reference": temporal["definitions"]["hugonnet_period"],
    }


# ──────────────────────────────── main ───────────────────────────────────


def main() -> int:
    import cartopy.crs as ccrs

    temporal, temporal_regen = load_temporal()
    cache = json.loads(COUNTS_CACHE.read_text())
    zero_pct = json.loads(ZERO_FRACTION_JSON.read_text())["b_zeros"]["pct_zero_by_year"]

    combined = load_combined()
    population = set(combined["glac_id"])
    endpoints, endpoints_untrimmed = endpoint_subset(combined)
    print(
        f"analysis population {len(combined):,}; "
        f"panel-A endpoint subset {len(endpoints):,} in "
        f"{endpoints['glacier_region'].nunique()} regions"
    )

    print("loading canonical area series (16 shards)...")
    areas = load_canonical_area_series()
    norm = normalise_to_baseline(areas, population)
    n_baseline = int(norm["glac_id"].nunique())
    pct_baseline = n_baseline / len(combined) * 100.0
    print(f"  panel-B baseline subset {n_baseline:,} ({pct_baseline:.2f}%)")

    # High Mountain Asia (South Asia West + South Asia East) shortfall, which
    # is why the panel is annotated rather than presented as global.
    hma = ["South Asia West", "South Asia East"]
    hma_pop = int(combined["glacier_region"].isin(hma).sum())
    hma_base = int(
        combined.loc[
            combined["glac_id"].isin(set(norm["glac_id"])) &
            combined["glacier_region"].isin(hma)
        ].shape[0]
    )

    # Contract checks against the audit's archived values.
    assert len(endpoints) == cache["fig1A_map_n"], len(endpoints)
    assert endpoints["glacier_region"].nunique() == cache["fig1A_map_n_regions"]
    assert n_baseline == cache["fig1B_n_with_baseline"], n_baseline
    assert round(pct_baseline, 2) == cache["fig1B_pct_of_analysis_population"]

    note = (
        "1985–87 baseline subset:\n"
        f"{n_baseline:,} of {len(combined):,} ({pct_baseline:.1f}%)\n"
        f"High Mtn Asia {hma_base} of {hma_pop:,}"
    )

    # Layout. The map is sized from the projection's own aspect ratio so the
    # frame fills the available width exactly, and the colour bar gets its own
    # explicitly reserved strip so neither it nor its labels can be cropped.
    # The figure is saved at its declared size (no tight bbox) so the delivered
    # PDF is exactly 18.4 cm wide and nothing is rescaled at \includegraphics
    # time -- rescaling is what pushed a sibling figure's text below 5 pt.
    proj = ccrs.EqualEarth()
    map_left = MAP_LEFT_IN / FULL_WIDTH_IN
    map_right = 1.0 - (CBAR_W_IN + CBAR_GAP_IN + CBAR_TEXT_IN) / FULL_WIDTH_IN
    map_w_in = (map_right - map_left) * FULL_WIDTH_IN
    map_h_in = map_w_in / map_aspect(proj)
    map_h = map_h_in / FIG_H_IN
    map_bottom = MAP_TOP - map_h

    fig = plt.figure(figsize=(FULL_WIDTH_IN, FIG_H_IN))
    ax_map = fig.add_axes(
        [map_left, map_bottom, map_right - map_left, map_h], projection=proj
    )
    ax_cbar = fig.add_axes(
        [
            map_right + CBAR_GAP_IN / FULL_WIDTH_IN,
            map_bottom + 0.10 * map_h,
            CBAR_W_IN / FULL_WIDTH_IN,
            0.80 * map_h,
        ]
    )
    gs_bot = fig.add_gridspec(
        1, 3, left=0.098, right=0.975, top=map_bottom - 0.075, bottom=0.095, wspace=0.48
    )
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])
    ax_d = fig.add_subplot(gs_bot[0, 2])

    map_meta = draw_map(ax_map, ax_cbar, endpoints)
    ens_meta = draw_ensemble(ax_b, norm, combined, note, OMIT_YEARS, zero_pct)
    counts, counts_all, per_epoch = draw_sensors(ax_c, areas, population, len(combined))
    d_meta = draw_epoch_correlations(ax_d, temporal)

    # The home-shard series is a LARGER population than the 48,285 the paper
    # analyses. Panel C now plots the analysis population; the unrestricted
    # counts are still checked against the archive, because that check is what
    # proves the series was reconstructed correctly, and their surplus is the
    # provenance of the "52,689 glaciers" figure quoted in the cover letter.
    c_pop_series = int(areas["glac_id"].nunique())
    years_over = sorted(int(y) for y, v in counts_all.items() if v > len(combined))

    if counts_all != {int(k): v for k, v in cache["glaciers_observed_per_year"].items()}:
        raise SystemExit("panel C annual counts disagree with t9_annual_counts_cache")
    if max(counts.values()) > len(combined):
        raise SystemExit("panel C: a bar exceeds the analysis population")

    panel_label(ax_map, "A", x=0.0, y=0.985)
    panel_label(ax_b, "B", x=-0.32)
    panel_label(ax_c, "C", x=-0.26)
    panel_label(ax_d, "D", x=-0.44)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)  # declared size, not a tight bbox
    print(f"wrote {OUT_PDF}")

    numbers = {
        "_sources": {
            "panelA_panelB": [
                "glacier_outputs/paper/global_results_combined.csv",
                "glacier_outputs/paper/global_areas_region_<NN>.csv",
            ],
            "panelB_coverage_evidence": [
                "glacier_outputs/stage_a/verify_A2.4_sensor_epochs_1.json"
                " (b_zeros.pct_zero_by_year, pct_zero_2003, svalbard_2003_pct_zero)",
            ],
            "panelC": [
                "glacier_outputs/paper/global_areas_region_<NN>.csv,"
                " restricted to glacier_outputs/paper/global_results_combined.csv",
                "glacier_outputs/stage_a/t9_annual_counts_cache.json"
                " (cross-check on the UNRESTRICTED counts only)",
            ],
            "panelD": [
                "glacier_outputs/stage_a/si_S07_temporal.json",
                "glacier_outputs/stage_a/si_S07_ci_regen.json (seeded regeneration)",
            ],
            "contract_checks": "glacier_outputs/stage_a/t9_annual_counts_cache.json",
        },
        "analysis_population": int(len(combined)),
        "panelA": {
            "n_glaciers": int(len(endpoints)),
            "n_regions": int(endpoints["glacier_region"].nunique()),
            "regions_absent": sorted(
                set(combined["glacier_region"]) - set(endpoints["glacier_region"])
            ),
            "median_fractional_loss_1990_2024": float(endpoints["frac_loss"].median()),
            "frac_loss_trim": list(FRAC_LOSS_TRIM),
            # 24,104 is NOT the endpoint-valid count; it is the endpoint-valid
            # count after the lower tail trim. The caption's "valid endpoint
            # coverage" needs the trim named, or it repeats the gloss the
            # audit flagged on 22,088.
            "n_endpoint_valid_before_trim": int(len(endpoints_untrimmed)),
            "n_removed_by_lower_trim": int(
                (endpoints_untrimmed["frac_loss"] < FRAC_LOSS_TRIM[0]).sum()
            ),
            "upper_trim_is_inert": bool(
                (endpoints_untrimmed["frac_loss"] > FRAC_LOSS_TRIM[1]).sum() == 0
            ),
            "pct_apparent_area_gain": round(float((endpoints["frac_loss"] < 0).mean() * 100), 2),
            "pct_saturating_colour_low": round(
                float((endpoints["frac_loss"] < map_meta["colour_vmin"]).mean() * 100), 2
            ),
            "pct_saturating_colour_high": round(
                float((endpoints["frac_loss"] > map_meta["colour_vmax"]).mean() * 100), 2
            ),
            "n_with_zero_2024_area_plotted_as_total_loss": int(
                (endpoints["ice_area_2024"] == 0).sum()
            ),
            "map_lat_window": list(MAP_LAT_RANGE),
            "plotted_lat_range": [
                round(float(endpoints["lat"].min()), 2),
                round(float(endpoints["lat"].max()), 2),
            ],
            # Marker AREA is proportional to sqrt(glacier area), so marker
            # DIAMETER goes as (glacier area)^0.25. The caption's "symbol size
            # scales with sqrt(area)" is only true if "size" means the marker's
            # area; it should say so.
            "marker_size_law": "marker area (pt^2) = 0.6 * sqrt(db_area_km2), clipped to [0.15, 12]",
            "n_markers_at_size_ceiling": int((np.sqrt(endpoints["db_area_km2"]) * 0.6 > 12).sum()),
            **map_meta,
        },
        "panelB": {
            "n_glaciers": n_baseline,
            "pct_of_analysis_population": round(pct_baseline, 2),
            "baseline_definition": (
                "mean of observed ice_area_km2 in 1985/1986/1987, "
                ">= 2 of the 3 years required"
            ),
            "high_mountain_asia_with_baseline": hma_base,
            "high_mountain_asia_population": hma_pop,
            "min_region_n_per_year_for_grey_curve": MIN_REGION_N_PER_YEAR,
            "band": "16–84%",
            "pct_decline_of_median_1985_to_2024": round(
                (1.0 - ens_meta["median_normalised_area_2024"]) * 100.0, 1
            ),
            **ens_meta,
        },
        "panelC": {
            "population": int(len(combined)),
            "population_note": (
                "the 48,285-glacier analysis population of "
                "global_results_combined.csv. A bar counts the glaciers in that "
                "population with a positive classified area in the year, so no "
                "bar can exceed the study size; asserted at runtime."
            ),
            "min_glaciers_observed": int(min(counts.values())),
            "min_year": int(min(counts, key=counts.get)),
            "max_glaciers_observed": int(max(counts.values())),
            "max_year": int(max(counts, key=counts.get)),
            "count_2003": counts[2003],
            "sensor_epochs": {n: [y0, y1] for n, y0, y1, _ in SENSOR_EPOCHS},
            "range_by_epoch": per_epoch,
            "counts_per_year": counts,
            # What the panel used to plot, and why it was wrong. The home-shard
            # series carries every glacier with a positive classified area,
            # including 4,404 outside the analysis population; six bars then
            # stood above the study size. This surplus population, 52,689, is
            # the number the cover letter quotes as the study size -- it is a
            # count of the raw series, not of the analysis table.
            "superset_series_population": c_pop_series,
            "n_glaciers_outside_analysis_population": c_pop_series - int(len(combined)),
            "superset_years_above_analysis_population": years_over,
            "superset_counts_reproduce_t9_annual_counts_cache": True,
            "superset_range_by_epoch_note": (
                "the unrestricted series peaks at 50,102 (2015); the analysis "
                "population peaks at 47,158 (2015), so main-text prose that "
                "describes panel C as 'stabilising near 50,000' now describes "
                "the superset, not the panel"
            ),
        },
        "panelD": {
            **d_meta,
            "bootstrap_seed": temporal_regen["method"]["seed"],
            "bootstrap_n_boot": temporal_regen["method"]["n_boot"],
            "bootstrap_method": temporal_regen["method"]["interval"],
            "regenerated_intervals": {
                k: v["rho_ci95"] for k, v in temporal_regen["windows"].items()
            },
            "regeneration_reproduces_archive": temporal_regen[
                "all_windows_reproduce_archived_si_S07"
            ],
            "seed_sensitivity_early_window": temporal_regen[
                "seed_sensitivity_early_1985_2002"
            ],
            "converged_early_window": temporal_regen["converged_early_1985_2002"],
            "competing_value_quoted_in_prose": temporal_regen[
                "competing_value_quoted_in_prose"
            ],
            "source_note": (
                "The plotted intervals are si_S07_temporal.json's, and "
                "si_S07_ci_regen.json reproduces all three of them exactly from "
                "the raw shards under seed 20260731 with 2,000 percentile "
                "bootstrap replicates. The manuscript and NUMBERS_LEDGER.csv "
                "quote a second draw of the same statistic, early CI "
                "[-0.0115, +0.0218]; that pair appears in no archived JSON, and "
                "the script the ledger credits it to bootstraps with 600 "
                "replicates against the 2,000 here. The point estimates are "
                "identical and the gap is inside the bootstrap's own "
                "Monte-Carlo scatter (5 seeds span [-0.0125, -0.0111] and "
                "[+0.0203, +0.0225]; 20,000 replicates give "
                "[-0.0118, +0.0219]). The reproducible value is the figure's, "
                "so the text should be aligned to [-0.0121, +0.0214], i.e. "
                "rounded [-0.012, +0.021]."
            ),
        },
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT_NUMBERS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
