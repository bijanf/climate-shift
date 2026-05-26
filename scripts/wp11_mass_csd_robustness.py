"""Reviewer Point D — Robustness of the mass-CSD regional finding.

The headline regional mass-CSD result (Tropical Andes τ ≈ +0.49,
p < 1e-4) is computed on a SINGLE area-weighted regional-mean SMB time
series.  Reviewer charge: classical pseudoreplication — the p-value is
computed under an i.i.d. null but the data are autocorrelated and the
"sample size" is one realisation.

This script answers with three honest checks:

1. Moving-block bootstrap of the regional SMB residuals (L ∈ {5, 8, 10})
   — bounds the sampling variability of τ given the original AR structure.

2. Leave-one-glacier-out (LOGO) — re-derive the regional mean after
   dropping each glacier in turn, recompute the whole CSD pipeline,
   inspect the distribution of τ.  Tight distribution = robust to
   individual-glacier influence; sign-flip = fragile.

3. AR(1) surrogate test with the empirical φ — the correct null that
   accounts for autocorrelation.  Reports p_surrogate = fraction of
   surrogates with τ ≥ τ_observed.

Run from repo root:
    python -m scripts.wp11_mass_csd_robustness
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")  # vector backend per Nature-family guidelines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from glacier_toolkit.analyze.resilience import (
    csd_kendall_tau,
    detrend,
    rolling_ar1,
)
from glacier_toolkit.analyze.resilience_mass import (
    DEFAULT_MASS_CSV,
    ar1_surrogate,
    load_mass_balance,
    regional_mean_smb,
)

# ─────────────────────────────────────────────────────────────────────
# Nature-family matplotlib recipe
# ─────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────
REGIONS = ["Low Latitudes", "Southern Andes", "Greenland Periphery"]
REGION_DISPLAY = {
    "Low Latitudes": "Tropical Andes (Low Latitudes)",
    "Southern Andes": "Southern Andes",
    "Greenland Periphery": "Greenland Periphery",
}
YEAR_MIN = 1976
YEAR_MAX = 2024
WINDOW = 10
DETREND = "poly2"
N_BOOTSTRAP = 2000
N_SURROGATE = 2000
BLOCK_LENGTHS = [5, 8, 10]
SEED = 42

ROOT = Path("/home/bijanf/Documents/climate_shift")
OUT_CSV = ROOT / "glacier_outputs/paper/mass_csd_robustness.csv"
OUT_JSON = ROOT / "glacier_outputs/paper/mass_csd_robustness_summary.json"
OUT_FIG = ROOT / "paper/figures/fig_mass_csd_robustness.pdf"


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────


def csd_tau_from_series(smb: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Run the full Boers pipeline on one regional-mean SMB series.

    Returns (tau, p, residuals, ar1_series).
    """
    resid = detrend(smb, method=DETREND)
    _, ar1_vals = rolling_ar1(resid, window=WINDOW)
    tau, p = csd_kendall_tau(ar1_vals)
    return tau, p, resid, ar1_vals


def csd_tau_from_residuals(resid: np.ndarray) -> float:
    """Run rolling AR1 + Kendall τ on an already-detrended residual array."""
    # Already stationarised — but Boers detrends rolling-residuals once;
    # we still apply poly-2 to the bootstrap concatenation to mimic the
    # pipeline exactly.
    r2 = detrend(resid, method=DETREND)
    _, ar1_vals = rolling_ar1(r2, window=WINDOW)
    tau, _ = csd_kendall_tau(ar1_vals)
    return tau


def moving_block_bootstrap_tau(
    resid: np.ndarray,
    block_length: int,
    n_replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Moving-block bootstrap distribution of Kendall τ.

    Resample consecutive ``block_length``-year blocks WITH replacement
    from ``resid`` until the concatenation reaches ``len(resid)``, then
    truncate and recompute τ.
    """
    n = len(resid)
    n_blocks_needed = int(np.ceil(n / block_length))
    # Valid starting indices for a block of length L: 0 .. n-L
    max_start = n - block_length
    if max_start < 0:
        return np.full(n_replicates, np.nan)

    taus = np.full(n_replicates, np.nan)
    for i in range(n_replicates):
        starts = rng.integers(0, max_start + 1, size=n_blocks_needed)
        chunks = [resid[s : s + block_length] for s in starts]
        boot = np.concatenate(chunks)[:n]
        taus[i] = csd_tau_from_residuals(boot)
    return taus


def estimate_phi(resid: np.ndarray) -> float:
    """Lag-1 autocorrelation of the residual series (finite values only)."""
    x = resid[np.isfinite(resid)]
    if len(x) < 4:
        return 0.0
    a, b = x[:-1], x[1:]
    phi = float(np.corrcoef(a, b)[0, 1])
    # Clip to stationary range
    return float(np.clip(phi, -0.95, 0.95))


def ar1_surrogate_taus(
    n: int, phi: float, sigma: float, n_surr: int, rng: np.random.Generator
) -> np.ndarray:
    """Vector of τ values from ``n_surr`` AR(1) surrogates of length n."""
    taus = np.full(n_surr, np.nan)
    for i in range(n_surr):
        x = ar1_surrogate(n, phi, rng, sigma=sigma)
        taus[i] = csd_tau_from_residuals(x)
    return taus


def logo_taus(mass_df: pd.DataFrame, region: str) -> tuple[np.ndarray, list[str]]:
    """Leave-one-glacier-out distribution of τ for ``region``.

    For each unique glac_id in the region, drop it from the long table,
    rebuild the area-weighted regional mean SMB, recompute the full CSD
    pipeline, return the τ.
    """
    sub = mass_df[mass_df["glacier_region"] == region].copy()
    gids = sub["glac_id"].unique()
    taus: list[float] = []
    used_gids: list[str] = []
    for gid in gids:
        loo = sub[sub["glac_id"] != gid]
        if loo.empty:
            continue
        reg = regional_mean_smb(loo, year_min=YEAR_MIN, year_max=YEAR_MAX)
        g = reg[reg["glacier_region"] == region].sort_values("year")
        if len(g) < WINDOW + 5:
            continue
        smb = g["smb_m_we_yr"].to_numpy(dtype=float)
        tau, _, _, _ = csd_tau_from_series(smb)
        taus.append(tau)
        used_gids.append(gid)
    return np.array(taus), used_gids


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────


def main() -> None:
    rng = np.random.default_rng(SEED)
    print(f"[wp11] loading {DEFAULT_MASS_CSV}")
    mass_df = load_mass_balance(DEFAULT_MASS_CSV)

    # Regional-mean SMB for all regions
    reg_all = regional_mean_smb(mass_df, year_min=YEAR_MIN, year_max=YEAR_MAX)

    rows: list[dict] = []
    summary: dict = {}
    panel_data: dict[str, dict] = {}

    for region in REGIONS:
        print(f"\n[wp11] === {region} ===")
        g = reg_all[reg_all["glacier_region"] == region].sort_values("year")
        smb = g["smb_m_we_yr"].to_numpy(dtype=float)
        years = g["year"].to_numpy()
        n_glac = int(
            mass_df[
                (mass_df["glacier_region"] == region)
                & (mass_df["year"] >= YEAR_MIN)
                & (mass_df["year"] <= YEAR_MAX)
            ]["glac_id"].nunique()
        )

        # Observed pipeline
        tau_obs, p_iid, resid, ar1_vals = csd_tau_from_series(smb)
        print(f"  observed τ = {tau_obs:+.4f}  (iid p = {p_iid:.2e})")
        print(f"  n_years = {len(smb)}  n_glaciers = {n_glac}")

        # Phi from residuals (for surrogate test)
        phi_hat = estimate_phi(resid)
        sigma_hat = float(np.nanstd(resid))
        print(f"  AR(1) φ̂ = {phi_hat:+.3f}  σ̂ = {sigma_hat:.4f}")

        # ----- AR(1) surrogate test -----
        surr_taus = ar1_surrogate_taus(
            n=len(smb), phi=phi_hat, sigma=sigma_hat, n_surr=N_SURROGATE, rng=rng
        )
        finite_surr = surr_taus[np.isfinite(surr_taus)]
        # one-sided right-tail (does τ_obs exceed surrogate τ?)
        p_surr = float(np.mean(finite_surr >= tau_obs))
        print(
            f"  surrogate p = {p_surr:.4f}  "
            f"(τ_surr median={np.median(finite_surr):+.3f}, "
            f"95th={np.quantile(finite_surr, 0.95):+.3f})"
        )

        # ----- Moving-block bootstrap -----
        boot_at = {}
        for L in BLOCK_LENGTHS:
            taus = moving_block_bootstrap_tau(
                resid=resid[np.isfinite(resid)],
                block_length=L,
                n_replicates=N_BOOTSTRAP,
                rng=rng,
            )
            ftaus = taus[np.isfinite(taus)]
            ci_lo, ci_hi = np.quantile(ftaus, [0.025, 0.975])
            boot_at[L] = (ftaus, float(ci_lo), float(ci_hi))
            print(
                f"  bootstrap L={L:2d}: median={np.median(ftaus):+.3f}  "
                f"95% CI = [{ci_lo:+.3f}, {ci_hi:+.3f}]"
            )
            interp = ""
            if ci_lo > 0:
                interp = "CI excludes zero (positive sign robust)"
            elif ci_hi < 0:
                interp = "CI entirely negative"
            else:
                interp = "CI straddles zero (sign uncertain under block null)"
            rows.append(
                dict(
                    glacier_region=region,
                    method=f"block_bootstrap_L{L}",
                    block_length_or_n=L,
                    tau_observed=tau_obs,
                    ci_lo=ci_lo,
                    ci_hi=ci_hi,
                    p_surrogate=np.nan,
                    n_glaciers_in_region=n_glac,
                    interpretation=interp,
                )
            )

        # ----- Leave-one-glacier-out -----
        print(f"  running LOGO on {n_glac} glaciers …")
        logo_t, _gids = logo_taus(mass_df, region)
        flog = logo_t[np.isfinite(logo_t)]
        logo_min = float(np.min(flog))
        logo_max = float(np.max(flog))
        logo_p05 = float(np.quantile(flog, 0.05))
        logo_p50 = float(np.quantile(flog, 0.50))
        logo_p95 = float(np.quantile(flog, 0.95))
        logo_iqr = float(np.quantile(flog, 0.75) - np.quantile(flog, 0.25))
        sign_flip = bool(np.any(np.sign(flog) != np.sign(tau_obs)))
        print(
            f"  LOGO τ: min={logo_min:+.3f}  5%={logo_p05:+.3f}  "
            f"median={logo_p50:+.3f}  95%={logo_p95:+.3f}  max={logo_max:+.3f}  "
            f"IQR={logo_iqr:.3f}  sign_flip={sign_flip}"
        )
        logo_interp = f"IQR={logo_iqr:.3f}; " + (
            "sign flips for ≥1 glacier (fragile)" if sign_flip else "no sign flip (robust)"
        )
        rows.append(
            dict(
                glacier_region=region,
                method="leave_one_glacier_out",
                block_length_or_n=len(flog),
                tau_observed=tau_obs,
                ci_lo=logo_p05,
                ci_hi=logo_p95,
                p_surrogate=np.nan,
                n_glaciers_in_region=n_glac,
                interpretation=logo_interp,
            )
        )

        # surrogate row
        surr_interp = (
            "surrogate p < 0.05 (AR1-aware null rejected)"
            if p_surr < 0.05
            else "surrogate p ≥ 0.05 (AR1-aware null NOT rejected)"
        )
        rows.append(
            dict(
                glacier_region=region,
                method="ar1_surrogate",
                block_length_or_n=N_SURROGATE,
                tau_observed=tau_obs,
                ci_lo=float(np.quantile(finite_surr, 0.025)),
                ci_hi=float(np.quantile(finite_surr, 0.975)),
                p_surrogate=p_surr,
                n_glaciers_in_region=n_glac,
                interpretation=surr_interp,
            )
        )

        summary[region] = dict(
            tau_observed=float(tau_obs),
            p_value_iid=float(p_iid),
            phi_estimated=float(phi_hat),
            sigma_estimated=float(sigma_hat),
            n_years=len(smb),
            n_glaciers=int(n_glac),
            p_surrogate=float(p_surr),
            surrogate_null_median=float(np.median(finite_surr)),
            surrogate_null_95th=float(np.quantile(finite_surr, 0.95)),
            bootstrap_L8_ci_lo=float(boot_at[8][1]),
            bootstrap_L8_ci_hi=float(boot_at[8][2]),
            bootstrap_L5_ci_lo=float(boot_at[5][1]),
            bootstrap_L5_ci_hi=float(boot_at[5][2]),
            bootstrap_L10_ci_lo=float(boot_at[10][1]),
            bootstrap_L10_ci_hi=float(boot_at[10][2]),
            logo_n=len(flog),
            logo_min=logo_min,
            logo_p05=logo_p05,
            logo_p50=logo_p50,
            logo_p95=logo_p95,
            logo_max=logo_max,
            logo_iqr=logo_iqr,
            logo_sign_flip_any=sign_flip,
        )

        panel_data[region] = dict(
            years=years,
            smb=smb,
            resid=resid,
            ar1_vals=ar1_vals,
            tau_obs=tau_obs,
            boot_L8=boot_at[8][0],
            surr_taus=finite_surr,
            p_surr=p_surr,
        )

    # Write CSV + JSON
    df_out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\n[wp11] wrote {OUT_CSV}")
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"[wp11] wrote {OUT_JSON}")

    # ─────────────────────────────────────────────────────────────
    # Figure
    # ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 3, figsize=(180 / 25.4, 130 / 25.4), constrained_layout=True)
    panel_letters = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
    p_i = 0

    for r_idx, region in enumerate(REGIONS):
        d = panel_data[region]

        # column 1: residual time series
        ax = axes[r_idx, 0]
        ax.plot(d["years"], d["resid"], lw=0.6, color="#1f77b4")
        ax.axhline(0, color="0.6", lw=0.4, ls="--")
        ax.set_xlabel("year")
        ax.set_ylabel("SMB resid. (m w.e./yr)")
        ax.set_title(REGION_DISPLAY[region])
        ax.text(
            -0.18,
            1.05,
            panel_letters[p_i],
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
        )
        p_i += 1

        # column 2: rolling AR1
        ax = axes[r_idx, 1]
        n = len(d["smb"])
        centers = np.arange(WINDOW // 2, n - WINDOW // 2 + 1)
        yr_centers = d["years"][0] + centers
        ax.plot(yr_centers[: len(d["ar1_vals"])], d["ar1_vals"], lw=0.8, color="#d62728")
        ax.set_xlabel("year (window centre)")
        ax.set_ylabel("rolling AR1")
        ax.text(
            -0.22,
            1.05,
            panel_letters[p_i],
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
        )
        p_i += 1

        # column 3: null distributions + observed τ
        ax = axes[r_idx, 2]
        bins = np.linspace(-1, 1, 41)
        ax.hist(
            d["boot_L8"],
            bins=bins,
            color="#1f77b4",
            alpha=0.45,
            label="block boot. (L=8)",
            density=True,
        )
        ax.hist(
            d["surr_taus"],
            bins=bins,
            color="#7f7f7f",
            alpha=0.45,
            label="AR(1) surrogate",
            density=True,
        )
        ax.axvline(d["tau_obs"], color="k", lw=1.0)
        ax.set_xlabel(r"Kendall $\tau$")
        ax.set_ylabel("density")
        ax.set_xlim(-1, 1)
        ax.legend(frameon=False, loc="upper left")
        ax.text(
            -0.22,
            1.05,
            panel_letters[p_i],
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
        )
        p_i += 1

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"[wp11] wrote {OUT_FIG}")

    # ─────────────────────────────────────────────────────────────
    # Final summary print
    # ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("HEADLINE NUMBERS")
    print("=" * 70)
    for region in REGIONS:
        s = summary[region]
        print(
            f"\n{REGION_DISPLAY[region]:>38s}: "
            f"τ_obs={s['tau_observed']:+.3f}  "
            f"p_iid={s['p_value_iid']:.2e}  "
            f"p_surr={s['p_surrogate']:.4f}  "
            f"L8 CI=[{s['bootstrap_L8_ci_lo']:+.3f},{s['bootstrap_L8_ci_hi']:+.3f}]  "
            f"LOGO=[{s['logo_min']:+.3f}..{s['logo_max']:+.3f}]"
        )


if __name__ == "__main__":
    main()
