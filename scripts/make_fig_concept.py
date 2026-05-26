"""Fig 1 — conceptual schematic: the Holocene corridor and its exit.

A three-panel theoretical figure inserted at the front of the
manuscript to communicate the dynamical-systems frame in five
seconds.  No glacier data is referenced; panels (a) and (b) are
explicit functional forms ($V(A) = (A-A_0)^2/2 + \\beta A$), and
panel (c) is a textbook Z-fold bifurcation curve.

Panels
------
    a   1850 — deep in the corridor.  Symmetric potential well
        $V(A)$, marble at the minimum, fast small-amplitude wobble.
    b   2024 — drifting toward the fold.  Tilted potential well
        (climate-forcing pushes the minimum left toward the fold
        edge), marble drifted, ghost marble at panel-a's position,
        slow large-amplitude wobble (rising AR1 = CSD).
    c   Z-fold bifurcation diagram.  Upper stable branch (Holocene
        corridor), lower stable branch ($A=0$), saddle/fold edges.
        Marbles for classical-dynamics regions (Wong blue) sit
        near the right fold edge; marbles for dynamically-buffered
        regions (Wong orange) sit deeper on the upper branch.
        A dashed trajectory (vermillion) shows an after-tip glacier
        sliding to the lower attractor.

Style
-----
    Wong palette identical to other figures.  No prose in figure;
    only axis labels, short marble class labels, panel letters.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
OUT_PDF = ROOT / "fig_concept.pdf"
OUT_PNG = ROOT / "fig_concept.png"

CLASSICAL = "#0072B2"  # Wong blue   — classical-dynamics regions
BUFFERED = "#E69F00"  # Wong orange — dynamically-buffered regions
TIPPING = "#D55E00"  # vermillion  — tipped / after-fold
HOLOCENE = "#56B4E9"  # sky blue    — corridor reference shading
TEXT = "#111111"
TEXT_DIM = "#444444"
GRID = "#DDDDDD"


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


def _wobble(
    centre_x: float,
    centre_y: float,
    *,
    amplitude: float,
    frequency: float,
    n: int = 200,
    color: str,
    lw: float = 1.0,
    dx_span: float = 0.55,
    ax,
) -> None:
    """Draw a damped-oscillation wobble line through (centre_x, centre_y).
    Larger frequency = faster recovery (more cycles per unit x).
    """
    x = np.linspace(centre_x - dx_span, centre_x + dx_span, n)
    decay = np.exp(-3.0 * np.abs(x - centre_x))
    y = centre_y + amplitude * np.sin(frequency * (x - centre_x)) * decay
    ax.plot(x, y, color=color, lw=lw, alpha=0.85, zorder=3)


def _potential_well(A: np.ndarray, *, A_min: float, beta: float) -> np.ndarray:
    """V(A) = (A - A_min)**2 / 2 + beta * A.
    beta = 0  → symmetric well centred at A_min (panel a).
    beta < 0  → tilted: minimum shifts left, right wall taller.
    """
    return 0.5 * (A - A_min) ** 2 + beta * A


def _draw_well_panel(
    ax,
    *,
    beta: float,
    panel_letter: str,
    subtitle: str = "",
    glacier_x_hint: float | None = None,
    wobble_freq: float,
    wobble_amp: float,
    ghost_x: float | None = None,
) -> None:
    """Render one potential-well panel (a or b)."""
    A = np.linspace(-1.2, 1.2, 400)
    V = _potential_well(A, A_min=0.0, beta=beta)
    ax.plot(A, V, color=CLASSICAL, lw=1.6, zorder=2)
    # Shade interior of the well (below the curve, above floor)
    floor_y = V.min() - 0.05
    ax.fill_between(A, V, V.max() + 0.05, color="white", zorder=1)

    # The marble — sits at the well's analytic minimum: A* = A_min - beta
    marble_x = -beta
    marble_y = _potential_well(np.array([marble_x]), A_min=0.0, beta=beta)[0]
    # Ghost marble (only on panel b) — shows displacement from panel-a position
    if ghost_x is not None:
        gy = _potential_well(np.array([ghost_x]), A_min=0.0, beta=beta)[0]
        ax.scatter(
            ghost_x,
            gy,
            s=180,
            facecolors="none",
            edgecolors=CLASSICAL,
            linewidths=1.0,
            alpha=0.55,
            zorder=4,
        )
    ax.scatter(marble_x, marble_y, s=200, c=CLASSICAL, edgecolors="white", linewidths=1.2, zorder=5)

    # Wobble line through the marble
    _wobble(
        marble_x,
        marble_y + 0.25,
        amplitude=wobble_amp,
        frequency=wobble_freq,
        color=TEXT_DIM,
        lw=0.8,
        dx_span=0.45,
        ax=ax,
    )

    # Mark the fold edge for context (panel b only — visually closer)
    if beta < 0:
        fold_x = -1.05
        fold_y = _potential_well(np.array([fold_x]), A_min=0.0, beta=beta)[0]
        ax.scatter(
            fold_x, fold_y, s=70, facecolors="white", edgecolors=TIPPING, linewidths=1.4, zorder=4
        )

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(floor_y, V.max() + 0.1)
    ax.set_xlabel(r"glacier area  $A$", fontsize=9.5)
    ax.set_ylabel(r"potential  $V(A)$", fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        -0.08,
        1.04,
        panel_letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    if subtitle:
        # Compact epoch label inside the plot area (e.g., "1850" or
        # "2024"), placed in the upper-right corner of the well panel.
        ax.text(
            0.97,
            0.95,
            subtitle,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            color=TEXT_DIM,
            ha="right",
            va="top",
        )


def _draw_bifurcation_panel(ax) -> None:
    """Panel c — Z-fold bifurcation curve with regime marbles.

    Normal form  T(A) = A - A^3/3 .  Stable branches where dT/dA < 0,
    i.e. |A| > 1.  Folds at A = ±1, T = ±2/3.
        - Upper stable branch:  A from +1 (right fold at T = +2/3)
                                  up to +1.7 (T ~ -0.07).
        - Lower stable branch:  A from -1 (left fold at T = -2/3)
                                  down to -1.7 (T ~ +0.07).
        - Unstable middle:      A in (-1, +1).
    Reading left → right is "increasing climate forcing".
    """
    A_up = np.linspace(1.0, 1.75, 200)
    A_lo = np.linspace(-2.20, -1.0, 250)
    A_un = np.linspace(-1.0, 1.0, 200)
    T_up = A_up - A_up**3 / 3.0
    T_lo = A_lo - A_lo**3 / 3.0
    T_un = A_un - A_un**3 / 3.0

    # Upper stable (Holocene corridor) — Wong blue
    ax.plot(T_up, A_up, color=CLASSICAL, lw=2.4, zorder=3, solid_capstyle="round")
    # Lower stable ($A = 0$ collapse branch) — grey, thinner
    ax.plot(T_lo, A_lo, color=TEXT_DIM, lw=1.6, zorder=3, solid_capstyle="round")
    # Unstable middle — dashed grey
    ax.plot(T_un, A_un, color=TEXT_DIM, lw=0.7, ls=(0, (3, 2)), zorder=2, alpha=0.7)

    # Fold (saddle-node) edges
    fold_right_T, fold_right_A = 2.0 / 3.0, 1.0  # upper-branch right fold
    fold_left_T, fold_left_A = -2.0 / 3.0, -1.0  # lower-branch left fold
    ax.scatter(
        [fold_right_T, fold_left_T],
        [fold_right_A, fold_left_A],
        s=100,
        facecolors="white",
        edgecolors=TIPPING,
        linewidths=1.5,
        zorder=5,
    )

    # ── Marbles ─────────────────────────────────────────────────
    # Buffered marble — high A, far from the right fold (Karakoram / CA).
    # Placed at upper-left of the upper-stable branch.  Label sits
    # below-left in clear space.
    buf_A = 1.65
    buf_T = buf_A - buf_A**3 / 3.0  # ≈ +0.15
    ax.scatter(buf_T, buf_A, s=200, c=BUFFERED, edgecolors="white", linewidths=1.4, zorder=6)
    ax.text(
        buf_T - 0.06,
        buf_A - 0.25,
        "dynamically-\nbuffered",
        fontsize=8.0,
        color=BUFFERED,
        ha="right",
        va="top",
        weight="bold",
    )

    # Classical marble — close to the right fold edge.  Label sits to
    # the right of the marker in clear space below the fold.
    cls_A = 1.05
    cls_T = cls_A - cls_A**3 / 3.0  # ≈ +0.667, right at the fold
    ax.scatter(cls_T, cls_A, s=200, c=CLASSICAL, edgecolors="white", linewidths=1.4, zorder=6)
    ax.text(
        cls_T - 0.04,
        cls_A - 0.25,
        "classical-\ndynamics",
        fontsize=8.0,
        color=CLASSICAL,
        ha="right",
        va="top",
        weight="bold",
    )

    # After-tip marble — on the lower stable branch, to the right of
    # the right fold (climate forcing past the tipping point).
    # Solve  T = A - A^3/3  numerically for A < -1 at T = 0.85.
    tip_T = 0.85
    roots = np.roots([1, 0, -3, 3 * tip_T])
    real_roots = [r.real for r in roots if abs(r.imag) < 1e-6 and r.real < -1]
    tip_A = real_roots[0] if real_roots else -1.6

    # Trajectory arrow from the right-fold edge down to the after-tip
    # marble — drawn FIRST so the marble sits on top of the arrow.
    arrow = FancyArrowPatch(
        (fold_right_T + 0.02, fold_right_A - 0.05),
        (tip_T - 0.08, tip_A + 0.15),
        connectionstyle="arc3,rad=-0.35",
        arrowstyle="->,head_length=9,head_width=6",
        color=TIPPING,
        lw=1.5,
        ls=(0, (4, 2)),
        alpha=0.95,
        zorder=4,
    )
    ax.add_patch(arrow)

    # Now plot the marble on top — clearly visible against the arrow.
    ax.scatter(tip_T, tip_A, s=200, c=TIPPING, edgecolors="white", linewidths=1.4, zorder=7)
    # Label sits to the LEFT of the marble at the same y-level — keeps
    # clear of both the arrow (which arcs into the marble from above)
    # and the lower y-axis boundary.
    ax.text(
        tip_T - 0.10,
        tip_A,
        "after-tip\n($A \\to 0$)",
        fontsize=8.0,
        color=TIPPING,
        ha="right",
        va="center",
        weight="bold",
    )

    # Branch labels — placed inside the plot in their respective
    # branch colour, well clear of the marbles and trajectory.
    ax.text(
        -1.05,
        1.30,
        "Holocene\ncorridor",
        color=CLASSICAL,
        fontsize=8.5,
        ha="left",
        va="center",
        style="italic",
    )
    ax.text(
        -0.95,
        -1.45,
        r"$A = 0$  (extinct)",
        color=TEXT_DIM,
        fontsize=8.5,
        ha="left",
        va="center",
        style="italic",
    )

    ax.set_xlim(-1.10, 1.10)
    ax.set_ylim(-2.40, 2.10)
    ax.set_xlabel(r"climate forcing  $T$  →", fontsize=9.5)
    ax.set_ylabel(r"glacier state  $A$", fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        -0.08,
        1.04,
        "c",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def main() -> None:
    apply_theme()

    fig = plt.figure(figsize=(13.0, 4.2), dpi=200)
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.0, 1.0, 1.25],
        wspace=0.30,
        left=0.055,
        right=0.985,
        top=0.88,
        bottom=0.16,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Panel a — 1850, deep in the corridor (symmetric well).
    _draw_well_panel(
        ax_a,
        beta=0.0,
        panel_letter="a",
        subtitle="1850",
        wobble_freq=22.0,
        wobble_amp=0.04,
    )

    # Panel b — 2024, drifting toward the fold.  beta > 0 tilts the
    # potential so the right wall is taller; the minimum moves LEFT to
    # A* = -beta, i.e.\ the glacier-area state SHRINKS.  The fold edge
    # at A ≈ -1 is now the danger boundary the marble is approaching.
    _draw_well_panel(
        ax_b,
        beta=+0.55,
        panel_letter="b",
        subtitle="2024",
        wobble_freq=7.0,
        wobble_amp=0.10,
        ghost_x=0.0,
    )

    # Panel c — Z-fold bifurcation with regime marbles
    _draw_bifurcation_panel(ax_c)

    # Top-level legend strip identifying marker classes
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CLASSICAL,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=10,
            label="classical-dynamics region",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=BUFFERED,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=10,
            label="dynamically-buffered region",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TIPPING,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=10,
            label="after-tip ($A \\to 0$)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=TIPPING,
            markeredgewidth=1.4,
            markersize=9,
            label="fold edge",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        frameon=False,
        ncol=4,
        fontsize=9,
        labelcolor=TEXT,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=2.0,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
