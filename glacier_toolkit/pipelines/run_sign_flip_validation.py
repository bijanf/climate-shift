#!/usr/bin/env python3
"""
Hugonnet sign-flip validation.

Checks whether the sign of the cross-glacier (warming, retreat) coupling
agrees between our NDSI-derived area trend and the independent Hugonnet
2021 per-glacier specific mass balance ``dmdtda`` (m w.e./yr, 2000-2020).

If both datasets show the same sign of regional coupling — in particular
the positive ρ in tropical / Southern-Hemisphere regions — the paradox
is physical, not an artefact of NDSI thinning-blindness. If only our
NDSI shows the positive sign, it suggests a sensor artefact (e.g.,
accumulation-zone snow retention biasing area upward at warmer-warmed
glaciers).

Outputs
-------
  sign_flip_per_region.csv  : one row per region with our ρ, Hugonnet ρ, n
  sign_flip_summary.json
  fig_sign_flip_comparison.(pdf|png)
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from scipy import stats

from ..canonical import assert_unique, deduplicate


def compute_per_region_hugonnet_coupling(matched_df: pd.DataFrame) -> pd.DataFrame:
    """For each region in matched_df, compute Spearman ρ of warming vs dmdtda.

    Also computes ρ of warming vs our retreat_rate so the two can be
    compared side-by-side. Expects matched_df to have:
      - warming_rate_c_per_decade
      - retreat_rate_km2_per_year
      - dmdtda
      - glacier_region (or _ours suffix)
    """
    region_col = (
        "glacier_region" if "glacier_region" in matched_df.columns else "glacier_region_ours"
    )
    warming_col = (
        "warming_rate_c_per_decade"
        if "warming_rate_c_per_decade" in matched_df.columns
        else "warming_rate_c_per_decade_ours"
    )
    retreat_col = (
        "retreat_rate_km2_per_year"
        if "retreat_rate_km2_per_year" in matched_df.columns
        else "retreat_rate_km2_per_year_ours"
    )

    rows = []
    for region, sub in matched_df.groupby(region_col):
        sub = sub.dropna(subset=[warming_col, retreat_col, "dmdtda"])
        if len(sub) < 20:
            continue

        # Our area-based coupling
        ours_r, ours_p = stats.spearmanr(sub[warming_col], sub[retreat_col])
        # Hugonnet mass-balance coupling
        # Note: dmdtda is negative for mass loss. ρ(warming, dmdtda) should
        # be negative for a "classical" coupling (more warming → more mass
        # loss → more-negative dmdtda).
        hugo_r, hugo_p = stats.spearmanr(sub[warming_col], sub["dmdtda"])

        # Agreement between the two datasets
        cross_r, cross_p = stats.spearmanr(sub[retreat_col], sub["dmdtda"])

        # Both retreat_rate and dmdtda use the same convention (negative =
        # glacier losing area/mass). "Agreement" means both datasets show
        # the same sign of the ρ(warming, *) coupling.
        rows.append(
            {
                "region": region,
                "n_matched": len(sub),
                "ours_rho_warming_vs_retreat": float(ours_r),
                "ours_p": float(ours_p),
                "hugonnet_rho_warming_vs_dmdtda": float(hugo_r),
                "hugonnet_p": float(hugo_p),
                "cross_dataset_rho_retreat_vs_dmdtda": float(cross_r),
                "cross_dataset_p": float(cross_p),
                "signs_agree": bool(ours_r * hugo_r > 0),
            }
        )
    return pd.DataFrame(rows).sort_values("region")


def _plot_sign_flip(per_region_df: pd.DataFrame, output_path):
    """Side-by-side bars: ours ρ vs Hugonnet ρ, per region."""
    import matplotlib.pyplot as plt
    import numpy as np

    from glacier_toolkit.config import C_ACC, C_BG, C_COOL, C_SUB, C_TEXT

    fig, ax = plt.subplots(1, 1, figsize=(10, 5), facecolor=C_BG)
    ax.set_facecolor(C_BG)

    regions = per_region_df["region"].astype(str).tolist()
    y = np.arange(len(regions))
    ours = per_region_df["ours_rho_warming_vs_retreat"].values
    # Do not flip signs — both retreat_rate and dmdtda use the same
    # "negative means glacier is losing" convention, so the ρ signs are
    # directly comparable.
    hugo = per_region_df["hugonnet_rho_warming_vs_dmdtda"].values
    ax.barh(y - 0.2, ours, 0.4, color=C_ACC, label="Our NDSI: ρ(ΔT, slope of area)")
    ax.barh(y + 0.2, hugo, 0.4, color=C_COOL, label="Hugonnet: ρ(ΔT, dmdtda)")
    ax.set_yticks(y)
    ax.set_yticklabels(regions, color=C_TEXT, fontsize=10)
    ax.axvline(0, color=C_SUB, lw=0.7)
    ax.set_xlabel("Spearman ρ (retreat-sense)", color=C_TEXT)
    ax.set_title(
        "Regional coupling sign: NDSI area trend vs Hugonnet mass balance",
        color=C_TEXT,
        fontsize=11,
    )
    ax.legend(loc="lower right", facecolor=C_BG, edgecolor=C_SUB, labelcolor=C_TEXT)
    for spine in ax.spines.values():
        spine.set_color(C_SUB)
    ax.tick_params(colors=C_TEXT)

    plt.tight_layout()
    fig.savefig(output_path.with_suffix(".pdf"), facecolor=C_BG, dpi=200)
    fig.savefig(output_path.with_suffix(".png"), facecolor=C_BG, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Hugonnet sign-flip validation")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-load cached combined dataframe and re-match Hugonnet",
    )
    args = parser.parse_args()

    from glacier_toolkit.acquire.hugonnet import find_hugonnet_files, load_hugonnet_pergla
    from glacier_toolkit.config import PAPER_OUT_DIR
    from glacier_toolkit.validate.hugonnet_validation import match_glaciers_by_rgi

    out_dir = PAPER_OUT_DIR / "sign_flip_validation"
    out_dir.mkdir(exist_ok=True, parents=True)

    # ── Load combined per-glacier results ────────────────────────────────
    combined_path = PAPER_OUT_DIR / "global_results_combined.csv"
    if not combined_path.exists() or args.refresh:
        # Build it from per-region CSVs
        frames = []
        region_files = sorted(
            p
            for p in PAPER_OUT_DIR.glob("global_results_region_*.csv")
            if p.stem.split("_")[-1].isdigit()
        )
        for f in region_files:
            region_id = int(f.stem.split("_")[-1])
            d = pd.read_csv(f)
            if "region_id" not in d.columns:
                d["region_id"] = region_id
            frames.append(d)
        combined = pd.concat(frames, ignore_index=True)
        combined = deduplicate(combined, context="sign_flip_combined")
        assert_unique(combined, context="sign_flip_combined")
        combined.to_csv(combined_path, index=False)
    else:
        combined = pd.read_csv(combined_path)
        assert_unique(combined, context="global_results_combined")

    print(
        f"  Combined df: {len(combined)} glaciers across {combined['glacier_region'].nunique()} regions"
    )

    # ── Load Hugonnet ────────────────────────────────────────────────────
    hugonnet_files = find_hugonnet_files()
    if not hugonnet_files:
        print("  ERROR: no Hugonnet files found in glacier_data/hugonnet/")
        return
    print(f"  Loading Hugonnet from {len(hugonnet_files)} file(s) ...")
    # load_hugonnet_pergla takes a single path and filters to the 2000-2020 period
    hugonnet_df = load_hugonnet_pergla(hugonnet_files[0])
    print(f"  Hugonnet: {len(hugonnet_df)} glacier-period rows (2000-2020 filter applied)")

    # ── Match by RGI ID ──────────────────────────────────────────────────
    matched = match_glaciers_by_rgi(combined, hugonnet_df)
    if matched.empty:
        print("  No matches by RGI ID.")
        return
    n_raw = len(matched)
    matched = deduplicate(matched, extra_keys=("period",), context="sign_flip_matched")
    assert_unique(matched, keys=("glac_id", "period"), context="sign_flip_matched")
    print(f"  Matched {n_raw} -> {len(matched)} glaciers after deduplication")

    # ── Per-region sign-flip table ───────────────────────────────────────
    # All regions are reported. SI Table S5 previously tabulated a hand-pruned
    # 6-region subset and claimed "five of six regions agree", omitting three
    # of the four disagreements present in the full table.
    table = compute_per_region_hugonnet_coupling(matched)
    table_path = out_dir / "sign_flip_per_region.csv"
    table.to_csv(table_path, index=False)

    print("\n  Per-region sign-flip check:")
    print("  (same convention: negative retreat_rate = shrinking; negative dmdtda = mass loss)\n")
    for _, r in table.iterrows():
        agree = "✓ agree" if r["signs_agree"] else "✗ DISAGREE"
        print(
            f"    {str(r['region'])[:28]:28s}  n={int(r['n_matched']):5d}  "
            f"ours ρ={r['ours_rho_warming_vs_retreat']:+.3f}  "
            f"hugo ρ={r['hugonnet_rho_warming_vs_dmdtda']:+.3f}  {agree}"
        )

    # ── Summary JSON ─────────────────────────────────────────────────────
    summary = {
        "n_matched_glaciers": len(matched),
        "n_regions": int(table["region"].nunique()),
        "per_region": table.to_dict("records"),
    }
    summary_path = out_dir / "sign_flip_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # ── Figure ───────────────────────────────────────────────────────────
    fig_path = out_dir / "fig_sign_flip_comparison"
    try:
        _plot_sign_flip(table, fig_path)
        print(f"\n  Figure: {fig_path.with_suffix('.pdf').name}")
    except Exception as exc:
        print(f"\n  Figure generation failed: {exc}")

    print(f"\n  All outputs in: {out_dir}\n")


if __name__ == "__main__":
    main()
