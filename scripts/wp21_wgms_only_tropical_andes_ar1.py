"""WP21 — WGMS-only Tropical-Andes rolling-AR1 sensitivity.

Climate-scientist round-5 critique C2: Dussaillant 2025 temporally
downscales decadal Hugonnet 2021 geodetic baselines using a small set of
in-situ WGMS reference glaciers as annual templates.  Running rolling AR1
on the regional area-weighted mean SMB therefore measures the AR1 of two
coupled signals — the WGMS reference glaciers' year-to-year dynamics and
the Dussaillant temporal interpolation itself — rather than pure CSD of
the Tropical Andes ensemble.

This script bounds the contribution of the interpolation by restricting
the AR1 / Kendall-tau pipeline to the WGMS reference glaciers in the
Dussaillant Tropical-Andes (RGI region 16, "TRP" / "Low Latitudes")
sample.  Those are Zongo (RGI60-16.00543, WGMS_ID=26615) and Artesonraju
(RGI60-16.02485, WGMS_ID=35232) — the two in-region glaciers whose own
WGMS_IDs appear in the ``ID_gla_anom_used`` lists of other TRP glaciers
in the Dussaillant 2025 metadata.

The sample is tiny (n_WGMS = 2 strictly in-region; Echaurren in RGI 17
adds a third Andean reference but is outside the Low-Latitudes region
used in the paper).  We report the result transparently with explicit
n_WGMS in the figure caption.

Outputs
-------
glacier_outputs/paper/wgms_only_tropical_andes_csd.csv
glacier_outputs/paper/wgms_only_tropical_andes_summary.json
paper/figures/fig_wgms_only_sensitivity.pdf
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

REPO_ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(REPO_ROOT))

from glacier_toolkit.analyze.resilience import (
    csd_kendall_tau,
    detrend,
    rolling_ar1,
)
from glacier_toolkit.analyze.resilience_mass import (
    DEFAULT_MASS_CSV,
    ar1_surrogate,
    load_mass_balance,
)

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

WONG = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
}

# In-region (RGI 16 / TRP) WGMS reference glaciers used as anomaly templates
# in the Dussaillant 2025 TRP regional reconstruction.
WGMS_REF_RGI_TRP = [
    "RGI60-16.00543",  # Zongo, Bolivia (WGMS_ID 26615)
    "RGI60-16.02485",  # Artesonraju, Peru (WGMS_ID 35232)
]
# Andes-wide WGMS reference glacier (Central Andes, RGI 17 / SA2 region):
WGMS_REF_RGI_ANDES_EXTRA = [
    "RGI60-17.13715",  # Echaurren Norte, Chile (WGMS_ID 1344)
]

REGION_LABEL = "Low Latitudes"  # the paper's region name
YEAR_MIN, YEAR_MAX = 1976, 2024
WINDOW = 10
DETREND = "poly2"
N_REPS = 5000
SEED = 42
ALPHA = 0.05

OUT_CSV = REPO_ROOT / "glacier_outputs/paper/wgms_only_tropical_andes_csd.csv"
OUT_JSON = REPO_ROOT / "glacier_outputs/paper/wgms_only_tropical_andes_summary.json"
OUT_PDF = REPO_ROOT / "paper/figures/fig_wgms_only_sensitivity.pdf"


def area_weighted_mean(df: pd.DataFrame) -> pd.DataFrame:
    """Area-weighted regional mean SMB per year from a filtered subset."""
    df = df.copy()
    df["weighted"] = df["smb_m_we_yr"] * df["area_km2"]
    g = df.groupby("year", as_index=False).agg(
        weighted_sum=("weighted", "sum"),
        total_area=("area_km2", "sum"),
        n=("rgi_id", "nunique"),
    )
    g["smb_m_we_yr"] = g["weighted_sum"] / g["total_area"]
    return g[["year", "smb_m_we_yr", "n", "total_area"]].sort_values("year")


def tau_of(x: np.ndarray) -> tuple[float, float]:
    resid = detrend(x, method=DETREND)
    _, ar1_vals = rolling_ar1(resid, window=WINDOW)
    return csd_kendall_tau(ar1_vals)


def estimate_phi_sigma(resid: np.ndarray) -> tuple[float, float]:
    x = resid[np.isfinite(resid)]
    if len(x) < 4:
        return 0.0, float(np.nanstd(x)) if len(x) else 1.0
    phi = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    phi = float(np.clip(phi, -0.95, 0.95))
    sigma = float(np.nanstd(x))
    return phi, sigma


def ar1_null_pvalue(
    tau_obs: float,
    n_years: int,
    phi: float,
    sigma: float,
    n_reps: int = N_REPS,
    seed: int = SEED,
) -> tuple[float, np.ndarray]:
    """One-sided AR(1)-Gaussian surrogate null: P(tau_null >= tau_obs)."""
    rng = np.random.default_rng(seed)
    taus = np.full(n_reps, np.nan)
    for i in range(n_reps):
        x = ar1_surrogate(n_years, phi, rng, sigma=sigma)
        t, _ = tau_of(x)
        taus[i] = t
    finite = taus[np.isfinite(taus)]
    p = float(np.mean(finite >= tau_obs))
    return p, taus


def block_bootstrap_null(
    tau_obs: float,
    resid: np.ndarray,
    block_len: int = 5,
    n_reps: int = N_REPS,
    seed: int = SEED + 100,
) -> tuple[float, np.ndarray]:
    """Moving-block bootstrap one-sided p-value (matches WP18)."""
    rng = np.random.default_rng(seed)
    n = len(resid)
    taus = np.full(n_reps, np.nan)
    max_start = n - block_len
    n_blocks = int(np.ceil(n / block_len))
    if max_start < 0:
        return float("nan"), taus
    for i in range(n_reps):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        chunks = [resid[s : s + block_len] for s in starts]
        x = np.concatenate(chunks)[:n]
        t, _ = tau_of(x)
        taus[i] = t
    finite = taus[np.isfinite(taus)]
    p = float(np.mean(finite >= tau_obs))
    return p, taus


def run_one_subset(
    mass_df: pd.DataFrame,
    rgi_ids: list[str],
    label: str,
) -> dict:
    sub = mass_df[mass_df["rgi_id"].isin(rgi_ids)].copy()
    sub = sub[(sub["year"] >= YEAR_MIN) & (sub["year"] <= YEAR_MAX)]
    series = area_weighted_mean(sub)
    if len(series) < WINDOW + 5:
        return {
            "label": label,
            "rgi_ids": rgi_ids,
            "n_years": len(series),
            "kendall_tau_ar1": float("nan"),
            "p_iid": float("nan"),
            "p_ar1_surrogate": float("nan"),
            "p_block_bootstrap": float("nan"),
        }
    years = series["year"].to_numpy()
    smb = series["smb_m_we_yr"].to_numpy(dtype=float)
    tau_obs, p_iid = tau_of(smb)
    resid = detrend(smb, method=DETREND)
    centers, ar1_obs = rolling_ar1(resid, window=WINDOW)
    ar1_years = years[np.asarray(centers, dtype=int)] if len(centers) else np.array([])
    phi_hat, sigma_hat = estimate_phi_sigma(resid)
    p_ar1, _ = ar1_null_pvalue(tau_obs, n_years=len(smb), phi=phi_hat, sigma=sigma_hat)
    p_block, _ = block_bootstrap_null(tau_obs, resid[np.isfinite(resid)])
    return {
        "label": label,
        "rgi_ids": rgi_ids,
        "n_wgms_glaciers": int(sub["rgi_id"].nunique()),
        "n_years": len(smb),
        "year_min": int(years.min()),
        "year_max": int(years.max()),
        "kendall_tau_ar1": float(tau_obs),
        "p_iid": float(p_iid),
        "phi_estimated": float(phi_hat),
        "sigma_estimated": float(sigma_hat),
        "p_ar1_surrogate": float(p_ar1),
        "p_block_bootstrap": float(p_block),
        "years": years.tolist(),
        "smb_series": smb.tolist(),
        "ar1_years": ar1_years.tolist(),
        "ar1_rolling": ar1_obs.tolist(),
    }


def main() -> None:
    print("=" * 78)
    print("WP21 -- WGMS-only Tropical-Andes rolling-AR1 sensitivity")
    print("=" * 78)

    mass_df = load_mass_balance(DEFAULT_MASS_CSV)
    print(f"Loaded {len(mass_df):,} rows of Dussaillant 2025 annual SMB.")

    # Baseline: full TRP (Low Latitudes) regional area-weighted mean —
    # the existing area-vs-mass discordance is built on this series.
    full = mass_df[mass_df["glacier_region"] == REGION_LABEL]
    print(
        f"\nBaseline {REGION_LABEL}: {full['rgi_id'].nunique():,} glaciers, "
        f"{full['year'].min()}-{full['year'].max()}"
    )
    baseline = run_one_subset(mass_df, sorted(full["rgi_id"].unique()), label="full_tropical_andes")
    print(
        f"  Kendall-tau = {baseline['kendall_tau_ar1']:+.4f}  "
        f"p_iid = {baseline['p_iid']:.4g}  "
        f"p_AR1 = {baseline['p_ar1_surrogate']:.4g}  "
        f"p_block = {baseline['p_block_bootstrap']:.4g}"
    )

    # WGMS-only Tropical Andes (in-region, RGI 16)
    print("\nWGMS-only subset (in-region, RGI 16):")
    wgms_strict = run_one_subset(mass_df, WGMS_REF_RGI_TRP, label="wgms_in_region")
    print(
        f"  n_WGMS = {wgms_strict['n_wgms_glaciers']}  "
        f"Kendall-tau = {wgms_strict['kendall_tau_ar1']:+.4f}  "
        f"p_AR1 = {wgms_strict['p_ar1_surrogate']:.4g}  "
        f"p_block = {wgms_strict['p_block_bootstrap']:.4g}"
    )

    # Note: Echaurren (RGI60-17.13715) is the canonical WGMS Andes reference
    # but lives in Southern Andes (RGI 17); it is not in the aggregated
    # Tropical-Andes CSV, so the WGMS-only Tropical-Andes test is strictly
    # the n=2 RGI-16 case above.

    # ----------------------------------------------------------- CSV
    rows = []
    for r in (baseline, wgms_strict):
        rows.append(
            {
                "subset": r["label"],
                "n_wgms_glaciers": r.get("n_wgms_glaciers"),
                "n_years": r["n_years"],
                "year_min": r.get("year_min"),
                "year_max": r.get("year_max"),
                "kendall_tau_ar1": r["kendall_tau_ar1"],
                "p_iid": r["p_iid"],
                "p_ar1_surrogate": r["p_ar1_surrogate"],
                "p_block_bootstrap": r["p_block_bootstrap"],
                "phi_estimated": r.get("phi_estimated"),
                "sigma_estimated": r.get("sigma_estimated"),
            }
        )
    df_out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV.relative_to(REPO_ROOT)}")
    print(df_out.to_string(index=False))

    # ----------------------------------------------------------- JSON
    summary = {
        "region_label": REGION_LABEL,
        "year_min": YEAR_MIN,
        "year_max": YEAR_MAX,
        "window": WINDOW,
        "detrend": DETREND,
        "n_reps_per_method": N_REPS,
        "alpha": ALPHA,
        "subsets": {
            r["label"]: {
                "rgi_ids": r["rgi_ids"],
                "n_wgms_glaciers": r.get("n_wgms_glaciers"),
                "n_years": r["n_years"],
                "kendall_tau_ar1": r["kendall_tau_ar1"],
                "p_iid": r["p_iid"],
                "p_ar1_surrogate": r["p_ar1_surrogate"],
                "p_block_bootstrap": r["p_block_bootstrap"],
                "phi_estimated": r.get("phi_estimated"),
                "sigma_estimated": r.get("sigma_estimated"),
            }
            for r in (baseline, wgms_strict)
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)}")

    # ----------------------------------------------------------- figure
    fig_w_in = 88.0 / 25.4
    fig_h_in = 100.0 / 25.4
    fig, axes = plt.subplots(
        2, 1, figsize=(fig_w_in, fig_h_in), gridspec_kw={"height_ratios": [1.2, 1.0]}
    )

    ax = axes[0]
    # Plot the 3 SMB series side-by-side normalised to same y-axis
    for r, colour, ls, label in (
        (baseline, WONG["blue"], "-", f"Full Tropical Andes (n={baseline['n_wgms_glaciers']:,})"),
        (
            wgms_strict,
            WONG["vermillion"],
            "-",
            f"WGMS reference only (n={wgms_strict['n_wgms_glaciers']})",
        ),
    ):
        if not np.all(np.isfinite(r["smb_series"])):
            continue
        ax.plot(r["years"], r["smb_series"], color=colour, ls=ls, lw=0.8, label=label)
    ax.axhline(0, color="0.7", lw=0.4)
    ax.set_xlim(YEAR_MIN, YEAR_MAX)
    ax.set_ylabel(r"SMB (m w.e. yr$^{-1}$)")
    ax.set_title("a  Tropical Andes area-weighted mean SMB", loc="left", fontweight="bold")
    ax.legend(loc="lower left", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    # Rolling AR1 of detrended residuals
    for r, colour, ls in (
        (baseline, WONG["blue"], "-"),
        (wgms_strict, WONG["vermillion"], "-"),
    ):
        ar1 = np.asarray(r["ar1_rolling"], dtype=float)
        ax_years = np.asarray(r["ar1_years"])
        if len(ax_years) == len(ar1):
            ax.plot(ax_years, ar1, color=colour, ls=ls, lw=0.8)
    ax.set_xlim(YEAR_MIN, YEAR_MAX)
    ax.set_ylim(-1.0, 1.0)
    ax.axhline(0, color="0.7", lw=0.4)
    ax.set_xlabel("year")
    ax.set_ylabel(r"rolling lag-1 AR1 ($w$=10 yr)")
    ax.set_title("b  Rolling lag-1 AR1 of poly2-detrended SMB", loc="left", fontweight="bold")
    # annotate Kendall-tau + p
    txt = "\n".join(
        [
            f"Full TA: $\\tau={baseline['kendall_tau_ar1']:+.2f}$, p$_{{AR(1)}}$={baseline['p_ar1_surrogate']:.3f}",
            f"WGMS only: $\\tau={wgms_strict['kendall_tau_ar1']:+.2f}$, p$_{{AR(1)}}$={wgms_strict['p_ar1_surrogate']:.3f}",
        ]
    )
    ax.text(0.02, 0.96, txt, transform=ax.transAxes, fontsize=5, va="top", ha="left", color="0.1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PDF.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
