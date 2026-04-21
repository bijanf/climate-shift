"""
Multi-pathway decomposition of the temperature-retreat relationship.

A univariate cross-glacier Spearman ρ of retreat-rate vs warming-rate
conflates the direct thermodynamic effect of local air temperature with
indirect pathways that co-vary with temperature:

    Direct:      ΔT  →  surface melt  →  retreat
    Indirect:    ΔT  →  ΔP  →  accumulation  →  retreat (sign can flip)
                 ΔT  →  cloud/radiation  →  SEB  →  retreat
                 ΔT  →  humidity  →  sublimation  →  retreat (tropics)
                 elevation / latitude / debris → retreat  (confounders,
                                                           not mediated)

This module provides three complementary estimators to separate these:

  1. bivariate_regression(): OLS of retreat on (ΔT, ΔP) with standardised
     coefficients, so the two predictors can be compared directly.

  2. partial_correlation_with_controls(): Spearman ρ of (retreat vs ΔT)
     after residualising both sides on a set of covariates (ΔP, elevation,
     log-area, slope, terminus-type dummies). The remaining ρ measures
     the direct temperature pathway.

  3. mediation_decomposition(): total effect of ΔT on retreat decomposed
     into direct + indirect(ΔP). Implements the Baron–Kenny (1986) /
     Sobel approach in its simplest form:

         retreat = a0 + a1·ΔT + a2·ΔP + ε        (full model)
         retreat = b0 + b1·ΔT + ε                (reduced)
         ΔP      = c0 + c1·ΔT + ε                (mediator model)
         indirect effect   = c1 · a2
         direct effect     = a1
         total effect      = a1 + c1·a2 = b1 (if linearity holds)
         proportion mediated = (c1·a2) / b1

All of this is scale-invariant to per-glacier centring; the absolute
values are regional means over ~1985–2024.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _prepare(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Drop NaN rows in the requested columns and cast to float."""
    out = df[cols].dropna().copy()
    for c in cols:
        out[c] = out[c].astype(float)
    return out


def bivariate_regression(
    df: pd.DataFrame,
    y: str = "retreat_rate_km2_per_year",
    x1: str = "warming_rate_c_per_decade",
    x2: str = "precip_trend_mm_per_decade",
    standardize: bool = True,
) -> dict:
    """OLS of y on (x1, x2) with optional z-scoring.

    Returns coefficients, their standard errors, t-statistics, and
    p-values so the two predictors are comparable on the same scale.
    """
    d = _prepare(df, [y, x1, x2])
    n = len(d)
    if n < 10:
        return {"n": n, "error": "too few observations"}

    Y = d[y].values
    X1 = d[x1].values
    X2 = d[x2].values

    if standardize:
        Y = (Y - Y.mean()) / (Y.std(ddof=1) or 1.0)
        X1 = (X1 - X1.mean()) / (X1.std(ddof=1) or 1.0)
        X2 = (X2 - X2.mean()) / (X2.std(ddof=1) or 1.0)

    X = np.column_stack([np.ones(n), X1, X2])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    rss = float(resid @ resid)
    tss = float(((Y - Y.mean()) ** 2).sum())
    r_squared = 1 - rss / tss if tss > 0 else np.nan
    df_res = n - X.shape[1]
    sigma2 = rss / df_res if df_res > 0 else np.nan
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_stats = beta / se
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=df_res))

    return {
        "n": n,
        "standardize": standardize,
        "r_squared": r_squared,
        "intercept": {
            "beta": float(beta[0]),
            "se": float(se[0]),
            "t": float(t_stats[0]),
            "p": float(p_vals[0]),
        },
        x1: {
            "beta": float(beta[1]),
            "se": float(se[1]),
            "t": float(t_stats[1]),
            "p": float(p_vals[1]),
        },
        x2: {
            "beta": float(beta[2]),
            "se": float(se[2]),
            "t": float(t_stats[2]),
            "p": float(p_vals[2]),
        },
    }


def partial_spearman_with_controls(
    df: pd.DataFrame,
    x: str,
    y: str,
    controls: list[str],
) -> dict:
    """Spearman ρ of x vs y after OLS-residualising both on ``controls``.

    Ranks both x, y, and each control, then residualises via OLS, then
    correlates the residuals. This isolates the rank-order relationship
    not mediated through or confounded by the controls.
    """
    cols = [x, y, *controls]
    d = _prepare(df, cols)
    n = len(d)
    if n < len(controls) + 5:
        return {"n": n, "r": float("nan"), "p": float("nan"), "error": "insufficient data"}

    # Rank-transform everything (Spearman-style)
    ranked = d.rank(method="average")
    C = np.column_stack([np.ones(n), *(ranked[c].values for c in controls)])

    # Residualise x and y on the controls
    bx, *_ = np.linalg.lstsq(C, ranked[x].values, rcond=None)
    by, *_ = np.linalg.lstsq(C, ranked[y].values, rcond=None)
    rx = ranked[x].values - C @ bx
    ry = ranked[y].values - C @ by

    r, p = stats.pearsonr(rx, ry)
    return {"n": int(n), "r": float(r), "p": float(p), "controls": list(controls)}


def mediation_decomposition(
    df: pd.DataFrame,
    y: str = "retreat_rate_km2_per_year",
    x: str = "warming_rate_c_per_decade",
    mediator: str = "precip_trend_mm_per_decade",
) -> dict:
    """Baron–Kenny mediation: total = direct + indirect via mediator.

    Runs three OLS regressions and returns the direct effect, indirect
    effect, total effect, and proportion mediated. A Sobel z-statistic
    provides a significance test on the indirect path under normality.
    """
    d = _prepare(df, [y, x, mediator])
    n = len(d)
    if n < 10:
        return {"n": n, "error": "too few observations"}

    Y = d[y].values
    X = d[x].values
    M = d[mediator].values

    # 1. Total effect: y = b0 + b1·x
    b1, _b0, r_val, p_total, se_b1 = stats.linregress(X, Y)
    total = float(b1)

    # 2. Mediator path: m = c0 + c1·x
    c1, _c0, _, p_c1, se_c1 = stats.linregress(X, M)

    # 3. Full model: y = a0 + a1·x + a2·m
    A = np.column_stack([np.ones(n), X, M])
    a_beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
    a1, a2 = float(a_beta[1]), float(a_beta[2])
    resid = Y - A @ a_beta
    df_res = n - 3
    sigma2 = float(resid @ resid) / df_res
    cov = sigma2 * np.linalg.pinv(A.T @ A)
    se_a1 = float(np.sqrt(cov[1, 1]))
    se_a2 = float(np.sqrt(cov[2, 2]))

    indirect = float(c1) * a2
    # Sobel z for the indirect effect (first-order delta method)
    sobel_se = np.sqrt((a2**2) * (se_c1**2) + (c1**2) * (se_a2**2))
    sobel_z = indirect / sobel_se if sobel_se > 0 else np.nan
    sobel_p = (
        float(2 * (1 - stats.norm.cdf(abs(sobel_z)))) if np.isfinite(sobel_z) else float("nan")
    )

    prop_mediated = indirect / total if total != 0 else float("nan")

    return {
        "n": int(n),
        "total_effect": total,
        "total_p": float(p_total),
        "direct_effect": a1,
        "direct_se": se_a1,
        "direct_p": float(2 * (1 - stats.t.cdf(abs(a1 / se_a1), df=df_res)))
        if se_a1 > 0
        else float("nan"),
        "mediator_path_c1": float(c1),
        "mediator_path_p": float(p_c1),
        "mediator_to_outcome_a2": a2,
        "mediator_to_outcome_se": se_a2,
        "indirect_effect": indirect,
        "sobel_z": float(sobel_z) if np.isfinite(sobel_z) else float("nan"),
        "sobel_p": sobel_p,
        "proportion_mediated": float(prop_mediated),
    }


def per_region_multipathway(
    df: pd.DataFrame,
    y: str = "retreat_rate_km2_per_year",
    predictors: list[str] | None = None,
    group_col: str = "glacier_region",
    min_n: int = 30,
) -> pd.DataFrame:
    """Run multipathway analysis per region. Returns one row per region.

    For each region we report:
      - univariate Spearman ρ of y vs ΔT
      - bivariate standardised beta on ΔT after controlling for ΔP
      - partial Spearman ρ (ΔT, y) | controls
      - proportion of total ΔT effect mediated by ΔP
    """
    if predictors is None:
        predictors = [
            "warming_rate_c_per_decade",
            "precip_trend_mm_per_decade",
            "elevation_median_m",
            "slope_deg",
            "log_area",
        ]

    rows = []
    for region, sub in df.groupby(group_col):
        sub = sub.dropna(subset=[y, predictors[0]])
        if len(sub) < min_n:
            continue
        # Univariate
        uni = stats.spearmanr(sub["warming_rate_c_per_decade"], sub[y])
        uni_r, uni_p = float(uni.correlation), float(uni.pvalue)

        # Bivariate T + P (standardised)
        biv = bivariate_regression(
            sub, y=y, x1="warming_rate_c_per_decade", x2="precip_trend_mm_per_decade"
        )
        # Partial Spearman controlling for P + topography
        available_controls = [c for c in predictors[1:] if c in sub.columns]
        partial = partial_spearman_with_controls(
            sub, x="warming_rate_c_per_decade", y=y, controls=available_controls
        )
        # Mediation via P
        med = mediation_decomposition(
            sub, y=y, x="warming_rate_c_per_decade", mediator="precip_trend_mm_per_decade"
        )

        rows.append(
            {
                "region": region,
                "n": len(sub),
                "univariate_rho": uni_r,
                "univariate_p": uni_p,
                "biv_std_beta_T": biv.get("warming_rate_c_per_decade", {}).get(
                    "beta", float("nan")
                ),
                "biv_std_beta_T_p": biv.get("warming_rate_c_per_decade", {}).get("p", float("nan")),
                "biv_std_beta_P": biv.get("precip_trend_mm_per_decade", {}).get(
                    "beta", float("nan")
                ),
                "biv_std_beta_P_p": biv.get("precip_trend_mm_per_decade", {}).get(
                    "p", float("nan")
                ),
                "biv_r_squared": biv.get("r_squared", float("nan")),
                "partial_rho_T_given_controls": partial.get("r", float("nan")),
                "partial_p": partial.get("p", float("nan")),
                "n_controls_used": len(partial.get("controls", [])),
                "total_effect_T": med.get("total_effect", float("nan")),
                "direct_effect_T": med.get("direct_effect", float("nan")),
                "indirect_effect_via_P": med.get("indirect_effect", float("nan")),
                "proportion_mediated_by_P": med.get("proportion_mediated", float("nan")),
                "sobel_p": med.get("sobel_p", float("nan")),
            }
        )
    return pd.DataFrame(rows).sort_values("region")
