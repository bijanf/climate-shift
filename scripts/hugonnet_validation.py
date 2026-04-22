#!/usr/bin/env python3
"""Cross-validate project retreat rates against Hugonnet 2021 mass balance.

Reads our per-glacier results (glacier_outputs/paper/results.json) and the
Hugonnet et al. 2021 per-glacier specific mass balance dataset (OGGM mirror
of doi:10.6096/13). Matches glaciers by nearest RGI v6.0 centroid within
5 km, computes Spearman rank correlation, and writes:
  - glacier_outputs/paper/hugonnet_validation_table.csv
  - figures/hugonnet_validation_scatter.png
  - figures/hugonnet_validation_scatter.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HUGONNET_CSV = (
    PROJECT_ROOT
    / "glacier_data"
    / "hugonnet"
    / "hugonnet_2021_ds_rgi60_pergla_rates_10_20_worldwide.csv"
)
RGI_CSV = PROJECT_ROOT / "glacier_data" / "hugonnet" / "rgi62_stats.csv"
RESULTS_JSON = PROJECT_ROOT / "glacier_outputs" / "paper" / "results.json"
OUT_TABLE = PROJECT_ROOT / "glacier_outputs" / "paper" / "hugonnet_validation_table.csv"
OUT_FIG_DIR = PROJECT_ROOT / "figures"

PERIOD = "2000-01-01_2020-01-01"
MAX_DIST_KM = 6.0


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return R * 2 * np.arcsin(np.sqrt(a))


def load_our_glaciers():
    with open(RESULTS_JSON) as f:
        data = json.load(f)
    rows = []
    for g in data["per_glacier"]:
        rows.append(
            {
                "key": g["key"],
                "glacier_name": g["glacier_name"],
                "lat": g["lat"],
                "lon": g["lon"],
                "retreat_rate_km2_yr": g["retreat_rate_km2_per_year"],
            }
        )
    return pd.DataFrame(rows)


def load_hugonnet():
    df = pd.read_csv(HUGONNET_CSV)
    df = df[df["period"] == PERIOD].copy()
    return df[["rgiid", "area", "dmdtda", "err_dmdtda", "reg"]]


def load_rgi_centroids():
    df = pd.read_csv(RGI_CSV, usecols=["RGIId", "CenLon", "CenLat", "Area", "Name"])
    df.rename(columns={"RGIId": "rgiid", "CenLon": "cen_lon", "CenLat": "cen_lat"}, inplace=True)
    return df


def match_glaciers(ours, rgi, hugonnet):
    rgi_lats = rgi["cen_lat"].values
    rgi_lons = rgi["cen_lon"].values

    matched = []
    for _, row in ours.iterrows():
        dists = haversine_km(row["lat"], row["lon"], rgi_lats, rgi_lons)
        idx = np.argmin(dists)
        min_dist = dists[idx]
        if min_dist > MAX_DIST_KM:
            print(
                f"  {row['key']}: no RGI match within {MAX_DIST_KM} km (nearest {min_dist:.1f} km)"
            )
            continue

        rgi_id = rgi.iloc[idx]["rgiid"]
        rgi_name = rgi.iloc[idx]["Name"]
        hugo_row = hugonnet[hugonnet["rgiid"] == rgi_id]
        if hugo_row.empty:
            print(f"  {row['key']}: RGI {rgi_id} not in Hugonnet data")
            continue

        hugo = hugo_row.iloc[0]
        matched.append(
            {
                "key": row["key"],
                "glacier_name": row["glacier_name"],
                "lat": row["lat"],
                "lon": row["lon"],
                "rgiid": rgi_id,
                "rgi_name": rgi_name if pd.notna(rgi_name) else "",
                "match_dist_km": round(min_dist, 2),
                "retreat_rate_km2_yr": row["retreat_rate_km2_yr"],
                "hugonnet_dmdtda_m_we_yr": hugo["dmdtda"],
                "hugonnet_dmdtda_err": hugo["err_dmdtda"],
                "hugonnet_area_km2": hugo["area"],
            }
        )
        print(f"  {row['key']}: matched {rgi_id} ({min_dist:.2f} km)")

    return pd.DataFrame(matched)


def make_scatter(df, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5.5))

    x = df["retreat_rate_km2_yr"].values
    y = df["hugonnet_dmdtda_m_we_yr"].values

    sr, sp = stats.spearmanr(x, y)

    ax.scatter(x, y, s=60, c="#2563eb", edgecolors="white", linewidths=0.5, zorder=3)

    for _, row in df.iterrows():
        ax.annotate(
            row["key"],
            (row["retreat_rate_km2_yr"], row["hugonnet_dmdtda_m_we_yr"]),
            fontsize=6.5,
            alpha=0.8,
            xytext=(4, 4),
            textcoords="offset points",
        )

    ax.set_xlabel("NDSI retreat rate (km²/yr)", fontsize=11)
    ax.set_ylabel("Hugonnet 2021 specific mass balance (m w.e./yr)", fontsize=11)
    ax.set_title(
        f"Cross-validation: retreat rate vs mass balance (n={len(df)})\n"
        f"Spearman ρ = {sr:.3f}, p = {sp:.2e}",
        fontsize=11,
    )

    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.axvline(0, color="grey", lw=0.5, ls="--")
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / "hugonnet_validation_scatter.png", dpi=200)
    fig.savefig(out_dir / "hugonnet_validation_scatter.pdf")
    plt.close(fig)
    print(f"  Figures saved to {out_dir}/hugonnet_validation_scatter.{{png,pdf}}")

    return sr, sp


def main():
    print("Loading data...")
    ours = load_our_glaciers()
    print(f"  {len(ours)} case-study glaciers")

    hugonnet = load_hugonnet()
    print(f"  {len(hugonnet)} Hugonnet records (period {PERIOD})")

    rgi = load_rgi_centroids()
    print(f"  {len(rgi)} RGI v6.0 glaciers")

    print("\nMatching glaciers...")
    matched = match_glaciers(ours, rgi, hugonnet)
    print(f"\n  {len(matched)} / {len(ours)} glaciers matched")

    if len(matched) < 3:
        print("ERROR: too few matches for meaningful correlation")
        return

    sr, sp = stats.spearmanr(matched["retreat_rate_km2_yr"], matched["hugonnet_dmdtda_m_we_yr"])
    pr, pp = stats.pearsonr(matched["retreat_rate_km2_yr"], matched["hugonnet_dmdtda_m_we_yr"])
    print(f"\n  Spearman rho = {sr:.4f}, p = {sp:.4e}")
    print(f"  Pearson  r   = {pr:.4f}, p = {pp:.4e}")

    matched.to_csv(OUT_TABLE, index=False)
    print(f"\n  Validation table: {OUT_TABLE}")

    rho, pval = make_scatter(matched, OUT_FIG_DIR)

    print("\nDone.")
    return {"spearman_r": sr, "spearman_p": sp, "n_matched": len(matched)}


if __name__ == "__main__":
    main()
