"""
Multi-variate and partial-regression analysis for the NC paper.

Reviewers will ask: "Is the climate-retreat relationship you report just
confounded by glacier size, elevation, region, or terminus type?" This
module provides partial-regression infrastructure to demonstrate that
the climate signal holds after controlling for these.

The headline statistic is the *partial correlation* ρ(warming, retreat |
size, elevation, region, terminus) — the climate-glacier coupling after
removing linear effects of covariates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ──────────────────────────────────────────────────────────────────────────────
# Partial correlation
# ──────────────────────────────────────────────────────────────────────────────


def partial_correlation(df, x, y, covariates, method="spearman"):
    """Compute partial correlation of x and y controlling for covariates.

    Method: regress x and y separately on covariates, then compute the
    correlation of residuals. For Spearman, apply rank transform first.

    Parameters
    ----------
    df : pandas.DataFrame
    x, y : str
        Column names of the two variables of interest.
    covariates : list of str
        Column names of controls.
    method : str
        'pearson' or 'spearman'.

    Returns
    -------
    dict
        Keys: r, p, n, method, covariates.
    """
    # Drop rows with NaN in any relevant column
    cols = [x, y, *covariates]
    clean = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(clean)

    if n < 10:
        return {
            "r": np.nan,
            "p": np.nan,
            "n": n,
            "method": method,
            "covariates": covariates,
            "error": "too few rows",
        }

    X = clean[covariates].values
    y_vec = clean[y].values
    x_vec = clean[x].values

    # Rank transform for Spearman
    if method == "spearman":
        X = np.column_stack([stats.rankdata(col) for col in X.T])
        x_vec = stats.rankdata(x_vec)
        y_vec = stats.rankdata(y_vec)

    # Regress x on covariates
    X_aug = np.column_stack([np.ones(n), X])
    beta_x, *_ = np.linalg.lstsq(X_aug, x_vec, rcond=None)
    resid_x = x_vec - X_aug @ beta_x

    # Regress y on covariates
    beta_y, *_ = np.linalg.lstsq(X_aug, y_vec, rcond=None)
    resid_y = y_vec - X_aug @ beta_y

    # Correlate residuals
    r, p = stats.pearsonr(resid_x, resid_y)

    return {
        "r": float(r),
        "p": float(p),
        "n": int(n),
        "method": method,
        "covariates": list(covariates),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Multi-variate OLS
# ──────────────────────────────────────────────────────────────────────────────


def multivariate_regression(df, y, predictors, standardize=True):
    """Multi-variate OLS predicting y from a set of predictors.

    Reports the coefficient and its significance for each predictor.
    If standardize=True, predictors are z-scored so coefficients become
    directly comparable (like beta weights in psych stats).

    Parameters
    ----------
    df : pandas.DataFrame
    y : str
    predictors : list of str
    standardize : bool

    Returns
    -------
    dict
        Keys: coefficients (dict of predictor -> dict with beta, se, t, p),
        r_squared, n, formula.
    """
    cols = [y, *predictors]
    clean = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(clean)

    if n < len(predictors) + 5:
        return {
            "coefficients": {},
            "r_squared": np.nan,
            "n": n,
            "error": "too few rows",
        }

    X = clean[predictors].values.astype(float)
    y_vec = clean[y].values.astype(float)

    if standardize:
        means = X.mean(axis=0)
        stds = X.std(axis=0, ddof=1)
        stds[stds == 0] = 1.0
        X = (X - means) / stds

    # Add intercept
    X_aug = np.column_stack([np.ones(n), X])

    # OLS
    try:
        beta, resid_ss, _, _ = np.linalg.lstsq(X_aug, y_vec, rcond=None)
    except np.linalg.LinAlgError:
        return {"coefficients": {}, "r_squared": np.nan, "n": n, "error": "singular"}

    # Residuals + R²
    y_hat = X_aug @ beta
    resid = y_vec - y_hat
    ss_tot = np.sum((y_vec - y_vec.mean()) ** 2)
    ss_res = np.sum(resid**2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    # Standard errors via residual variance
    df_resid = n - len(predictors) - 1
    if df_resid <= 0:
        return {"coefficients": {}, "r_squared": r_squared, "n": n, "error": "df_resid<=0"}

    sigma2 = ss_res / df_resid
    try:
        cov = sigma2 * np.linalg.inv(X_aug.T @ X_aug)
    except np.linalg.LinAlgError:
        cov = None

    coefficients = {}
    # intercept
    coefficients["(intercept)"] = {"beta": float(beta[0])}
    for i, pred in enumerate(predictors, start=1):
        beta_i = float(beta[i])
        if cov is not None:
            se_i = float(np.sqrt(cov[i, i]))
            t_i = beta_i / se_i if se_i > 0 else np.nan
            p_i = 2 * (1 - stats.t.cdf(abs(t_i), df_resid)) if not np.isnan(t_i) else np.nan
        else:
            se_i = t_i = p_i = np.nan
        coefficients[pred] = {
            "beta": beta_i,
            "se": se_i,
            "t": float(t_i) if not np.isnan(t_i) else None,
            "p": float(p_i) if not np.isnan(p_i) else None,
        }

    return {
        "coefficients": coefficients,
        "r_squared": float(r_squared),
        "n": n,
        "formula": f"{y} ~ " + " + ".join(predictors) + (" (standardized)" if standardize else ""),
    }


# ──────────────────────────────────────────────────────────────────────────────
# ANCOVA-style tests by terminus type
# ──────────────────────────────────────────────────────────────────────────────


def couple_by_stratum(df, x, y, stratum_col):
    """Compute climate-retreat coupling separately for each level of a stratum.

    Parameters
    ----------
    df : pandas.DataFrame
    x, y : str
        Column names (e.g. 'warming_rate_c_per_decade', 'retreat_rate_km2_per_year').
    stratum_col : str
        Column to stratify on (e.g. 'terminus_type' or 'glacier_region').

    Returns
    -------
    pandas.DataFrame
        One row per stratum with: stratum, n, spearman_r, spearman_p,
        pearson_r, pearson_p, slope, intercept, r_squared.
    """
    rows = []
    for stratum_val, group in df.groupby(stratum_col):
        clean = group[[x, y]].dropna()
        n = len(clean)
        if n < 5:
            rows.append({"stratum": stratum_val, "n": n, "error": "too few"})
            continue

        xv = clean[x].values
        yv = clean[y].values
        sr, sp = stats.spearmanr(xv, yv)
        pr, pp = stats.pearsonr(xv, yv)
        fit = stats.linregress(xv, yv)
        rows.append(
            {
                "stratum": stratum_val,
                "n": n,
                "spearman_r": float(sr),
                "spearman_p": float(sp),
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "slope": float(fit.slope),
                "intercept": float(fit.intercept),
                "r_squared": float(fit.rvalue**2),
            }
        )

    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# Prepare DataFrame for regression (encode categoricals, log-transform size)
# ──────────────────────────────────────────────────────────────────────────────


def prepare_for_regression(
    df, size_col="db_area_km2", region_col="glacier_region", terminus_col="terminus_type"
):
    """Add log-area and one-hot region/terminus dummies for regression.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    pandas.DataFrame with new columns:
      - log_area: log10(area + 1)
      - region_* : one-hot dummies (drops first for identifiability)
      - terminus_land : 1 if terminus_type == 'land' else 0
      - terminus_marine : 1 if 'marine' else 0 (lake is the reference)
    """
    out = df.copy()

    if size_col in out.columns:
        out["log_area"] = np.log10(out[size_col].clip(lower=0.01) + 1)

    if region_col in out.columns:
        dummies = pd.get_dummies(out[region_col], prefix="region", drop_first=True)
        out = pd.concat([out, dummies.astype(float)], axis=1)

    if terminus_col in out.columns:
        out["terminus_land"] = (out[terminus_col] == "land").astype(float)
        out["terminus_marine"] = (out[terminus_col] == "marine").astype(float)
        # 'lake' is the reference (both 0)

    return out
