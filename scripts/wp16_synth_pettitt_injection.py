"""WP16 — Synthetic-injection Pettitt validation (R2 Recommendation 5).

Simulates annual-area time series with a KNOWN abrupt step in 2002,
corrupts them with realistic Landsat coverage gaps (pre-2000 sparse,
L7-SLC era 2003-2012 banded, L8/L9 era 2013-2024 dense), then asks:
how reliably does Pettitt 1979 recover the change-point under

   (a) the full Landsat record (1985-2024), versus
   (b) an L5-only subset (forced missing for years > 2010)?

We score loose (year in [2000,2004], p<0.10) and strict (year in
[2001,2003], p<0.10) true-positive rates, and the mean / SD of the
detected year per profile.

Empirical noise φ and step size are taken from
``glacier_resilience_metrics.csv`` (Greenland Periphery + Arctic Canada
South pooled).  We standardise per-rep so σ = 1.

Outputs
-------
    glacier_outputs/paper/pettitt_synthetic_injection.csv
    paper/figures/fig_pettitt_injection.pdf  (Springer Nature recipe)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("pdf")
import matplotlib.pyplot as plt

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

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.analyze.resilience import regime_shift_pettitt
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift")
RES_CSV = ROOT / "glacier_outputs/paper/glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "glacier_outputs/paper/pettitt_synthetic_injection.csv"
OUT_PDF = ROOT / "paper/figures/fig_pettitt_injection.pdf"

SEED = 42
N_REPS = 1000
YEAR_START = 1985
YEAR_END = 2024  # inclusive
N_YEARS = YEAR_END - YEAR_START + 1  # 40
TRUE_STEP_YEAR = 2002
L5_CUTOFF_YEAR = 2010

POOL_REGIONS = ("Greenland Periphery", "Arctic Canada South")

# Wong palette (colour-blind safe)
WONG = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "skyblue": "#56B4E9",
    "black": "#000000",
}


# ─────────────────────────────────────────────────────────────────────
# 1) Empirical inputs
# ─────────────────────────────────────────────────────────────────────


def empirical_phi_and_step() -> tuple[float, float]:
    """Return (phi_emp, step_size).

    phi_emp = median ar1_early of pooled classical regions.
    step_size: the CSV does not store mu_post − mu_pre directly, so we
    use the synthetic step prescribed by the protocol (1 standardised
    unit, sign negative — area contracts after the regime shift).
    """
    df = pd.read_csv(RES_CSV)
    assert_unique(df, context="wp16 metrics")
    pool = df[df["glacier_region"].isin(POOL_REGIONS)]
    phi = float(np.nanmedian(pool["ar1_early"]))
    # Step size — synthetic per protocol: -1 standardised unit
    step = -1.0
    return phi, step


# ─────────────────────────────────────────────────────────────────────
# 2) Coverage masks
# ─────────────────────────────────────────────────────────────────────


def full_record_mask(rng: np.random.Generator) -> np.ndarray:
    """True where the year IS observed.  Length = N_YEARS."""
    keep = np.ones(N_YEARS, dtype=bool)
    years = np.arange(YEAR_START, YEAR_END + 1)
    for i, y in enumerate(years):
        if y < 2000:
            p_missing = 0.30
        elif y < 2003:
            p_missing = 0.20
        elif y < 2013:
            # L7 SLC-failure era: 15% missing, with mild banded structure
            # (alternating-year bias: even years slightly worse)
            p_missing = 0.20 if (y % 2 == 0) else 0.10
        else:
            p_missing = 0.05
        if rng.random() < p_missing:
            keep[i] = False
    return keep


def l5_only_mask(rng: np.random.Generator) -> np.ndarray:
    """Same as full-record but force missing for years > L5_CUTOFF_YEAR."""
    keep = full_record_mask(rng)
    years = np.arange(YEAR_START, YEAR_END + 1)
    keep[years > L5_CUTOFF_YEAR] = False
    return keep


# ─────────────────────────────────────────────────────────────────────
# 3) AR(1) generator with step injection
# ─────────────────────────────────────────────────────────────────────


def simulate_series(rng: np.random.Generator, phi: float, step: float) -> np.ndarray:
    """AR(1) length-N_YEARS with σ=1, with a mean shift of ``step`` for
    years ≥ TRUE_STEP_YEAR."""
    n = N_YEARS
    x = np.zeros(n, dtype=float)
    # Innovations scaled so that stationary variance ≈ 1
    sigma_innov = np.sqrt(max(1.0 - phi * phi, 1e-9))
    x[0] = rng.normal(0.0, 1.0)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0.0, sigma_innov)
    # Inject step (subtract; step is signed — protocol asks -1)
    years = np.arange(YEAR_START, YEAR_END + 1)
    x[years >= TRUE_STEP_YEAR] += step
    return x


# ─────────────────────────────────────────────────────────────────────
# 4) Detection wrapper
# ─────────────────────────────────────────────────────────────────────


def detect(series_full: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Apply mask (set unobserved years to NaN), run Pettitt on the
    non-NaN subseries, and convert change-point index back to year.

    Returns (detected_year, p_value); year is NaN when n<5 obs.
    """
    years_all = np.arange(YEAR_START, YEAR_END + 1)
    obs_years = years_all[mask]
    obs_vals = series_full[mask]
    if len(obs_vals) < 5:
        return np.nan, np.nan
    res = regime_shift_pettitt(obs_vals)
    if res.change_idx < 0 or not np.isfinite(res.p_value):
        return np.nan, np.nan
    detected_year = float(obs_years[res.change_idx])
    return detected_year, float(res.p_value)


# ─────────────────────────────────────────────────────────────────────
# 5) Main simulation loop
# ─────────────────────────────────────────────────────────────────────


def run() -> pd.DataFrame:
    phi_emp, step_size = empirical_phi_and_step()
    print(f"Empirical phi (median ar1_early, pooled {POOL_REGIONS}): {phi_emp:.4f}")
    print(f"Step size (standardised units): {step_size:+.3f}")

    master_rng = np.random.default_rng(SEED)
    seeds = master_rng.integers(0, 2**31 - 1, size=N_REPS)

    rows_full = []
    rows_l5 = []
    for rep in range(N_REPS):
        rng = np.random.default_rng(seeds[rep])
        # 1. Series
        s = simulate_series(rng, phi_emp, step_size)
        # 2. Masks (use a *separate* rng stream from the same seed for
        # reproducibility, then advance)
        m_full = full_record_mask(rng)
        # Re-seed for L5 to share the same pre-2010 missingness pattern
        # within a rep (so L5 is a strict subset of full record)
        m_l5 = m_full.copy()
        years = np.arange(YEAR_START, YEAR_END + 1)
        m_l5[years > L5_CUTOFF_YEAR] = False
        # 3. Detect
        y_full, p_full = detect(s, m_full)
        y_l5, p_l5 = detect(s, m_l5)
        rows_full.append((y_full, p_full))
        rows_l5.append((y_l5, p_l5))

    def summarise(rows: list, profile: str) -> dict:
        arr = np.array(rows, dtype=float)
        years_det = arr[:, 0]
        pvals = arr[:, 1]
        valid = np.isfinite(years_det) & np.isfinite(pvals)
        sig = valid & (pvals < 0.10)
        loose = sig & (years_det >= 2000) & (years_det <= 2004)
        strict = sig & (years_det >= 2001) & (years_det <= 2003)
        return {
            "profile": profile,
            "n_reps": N_REPS,
            "true_step_year": TRUE_STEP_YEAR,
            "phi_emp": round(phi_emp, 6),
            "step_size": step_size,
            "detect_rate": float(sig.mean()),
            "loose_tp_rate": float(loose.mean()),
            "strict_tp_rate": float(strict.mean()),
            "mean_detected_year": float(np.nanmean(years_det[sig])) if sig.any() else np.nan,
            "sd_detected_year": float(np.nanstd(years_det[sig], ddof=1))
            if sig.sum() > 1
            else np.nan,
            "median_detected_year": float(np.nanmedian(years_det[sig])) if sig.any() else np.nan,
            "_years_det_all": years_det,
            "_pvals_all": pvals,
        }

    summ_full = summarise(rows_full, "full_record")
    summ_l5 = summarise(rows_l5, "l5_only")

    # Write CSV (excluding diagnostic arrays)
    out_df = pd.DataFrame(
        [
            {k: v for k, v in summ_full.items() if not k.startswith("_")},
            {k: v for k, v in summ_l5.items() if not k.startswith("_")},
        ]
    )
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    # Print summary
    print()
    print(
        f"{'profile':<14} {'detect':>8} {'loose_TP':>10} {'strict_TP':>10} "
        f"{'mean_y':>8} {'sd_y':>7} {'median_y':>9}"
    )
    for s in (summ_full, summ_l5):
        print(
            f"{s['profile']:<14} {s['detect_rate']:>8.3f} "
            f"{s['loose_tp_rate']:>10.3f} {s['strict_tp_rate']:>10.3f} "
            f"{s['mean_detected_year']:>8.2f} {s['sd_detected_year']:>7.2f} "
            f"{s['median_detected_year']:>9.1f}"
        )

    # Validation
    if summ_full["loose_tp_rate"] <= 0.50:
        print(
            f"\nWARNING: full-record loose_TP={summ_full['loose_tp_rate']:.3f} "
            f"≤ 0.50 — Pettitt should detect a clean −1σ step under this "
            f"coverage; investigate the simulator."
        )
    if summ_full["detect_rate"] < 0.30 and summ_l5["detect_rate"] < 0.30:
        print(
            "\nWARNING: both profiles have detect_rate < 0.30 — simulator is likely mis-configured."
        )

    # Plot
    make_figure(summ_full, summ_l5)
    print(f"\nWrote: {OUT_CSV}")
    print(f"Wrote: {OUT_PDF}")
    return out_df


def make_figure(summ_full: dict, summ_l5: dict) -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    # 180 mm 2-col == 7.087 in
    fig, axes = plt.subplots(1, 2, figsize=(7.087, 2.6), sharey=True)

    bins = np.arange(YEAR_START - 0.5, YEAR_END + 1.5, 1)
    panel_data = [
        ("a", summ_full, WONG["blue"]),
        ("b", summ_l5, WONG["orange"]),
    ]
    for ax, (letter, summ, color) in zip(axes, panel_data):
        years_det = summ["_years_det_all"]
        pvals = summ["_pvals_all"]
        sig_mask = np.isfinite(years_det) & np.isfinite(pvals) & (pvals < 0.10)
        ax.hist(
            years_det[sig_mask],
            bins=bins,
            color=color,
            edgecolor="white",
            linewidth=0.3,
            alpha=0.9,
        )
        ax.axvline(TRUE_STEP_YEAR, color=WONG["red"], linewidth=1.0, linestyle="--")
        ax.set_xlabel("Detected change-point year")
        ax.set_xlim(YEAR_START, YEAR_END)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", which="major", length=2.5, width=0.4)
        ax.text(
            0.02,
            0.95,
            letter,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
        )
    axes[0].set_ylabel("Count (significant reps, p < 0.10)")

    fig.tight_layout()
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
