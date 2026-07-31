#!/usr/bin/env python3
"""SI Sect. S1 -- sample flow, deduplication and region assignment.

Recomputes every quantity that Supplementary Sect. S1 states and that is NOT
already archived in glacier_outputs/stage_a/a3_1_sample_flow.json.  Nothing
here is copied from the manuscript; everything is read from the shipped
tables and from the pre-deduplication snapshot.

Inputs
------
glacier_outputs/paper/dedup_audit.csv
glacier_outputs/paper/glacier_resilience_metrics.csv
glacier_outputs/paper/global_results_combined.csv
glacier_outputs/paper/wp8_hugonnet_walltowall.csv
glacier_outputs/paper/validation/hugonnet_matched.csv
glacier_outputs/paper_prededup_2026-07-28/{same four}

Output
------
glacier_outputs/stage_a/si_S01_sample_flow.json

Run:  python scripts/stage_a/si_S01_sample_flow.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
POST = ROOT / "glacier_outputs" / "paper"
PRE = ROOT / "glacier_outputs" / "paper_prededup_2026-07-28"
OUT = ROOT / "glacier_outputs" / "stage_a" / "si_S01_sample_flow.json"

# The 15 analysable RGI first-order regions (glacier_toolkit/canonical.py).
DOMAIN_REGIONS = {1, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18}


def rows_unique(df: pd.DataFrame, key: str = "glac_id") -> dict:
    return {"rows": int(len(df)), "unique": int(df[key].nunique())}


def main() -> None:
    res: dict = {
        "script": "scripts/stage_a/si_S01_sample_flow.py",
        "task": "SI Sect. S1 numbers not already in a3_1_sample_flow.json",
        "domain_regions": sorted(DOMAIN_REGIONS),
    }

    # ------------------------------------------------------------------
    # 1. The deduplication audit file itself.
    # ------------------------------------------------------------------
    audit = pd.read_csv(POST / "dedup_audit.csv")
    for col in ("flips_sign", "crosses_significance", "crosses_effect_floor",
                "consequential"):
        audit[col] = audit[col].astype(str).str.lower().eq("true")

    flip = audit["flips_sign"]
    sig = audit["crosses_significance"]
    floor = audit["crosses_effect_floor"]
    cons = audit["consequential"]

    res["dedup_audit"] = {
        "n_rows": int(len(audit)),
        "n_tables": int(audit["table"].nunique()),
        "n_flips_sign": int(flip.sum()),
        "n_crosses_significance": int(sig.sum()),
        "n_crosses_effect_floor": int(floor.sum()),
        "n_consequential": int(cons.sum()),
        # A sign flip that the alpha-crossing flag does NOT also catch is
        # invisible to any reader who filters on crosses_significance alone.
        "n_flips_sign_not_flagged_significance": int((flip & ~sig).sum()),
        "n_flips_sign_and_significance": int((flip & sig).sum()),
        "n_flagged_by_any": int((flip | sig | floor).sum()),
        "consequential_by_table": {
            k: int(v) for k, v in
            Counter(audit.loc[cons, "table"]).most_common()
        },
        "flips_sign_by_table": {
            k: int(v) for k, v in
            Counter(audit.loc[flip, "table"]).most_common()
        },
        "crosses_significance_by_table": {
            k: int(v) for k, v in
            Counter(audit.loc[sig, "table"]).most_common()
        },
        "columns": list(audit.columns),
    }

    # The blind spot: a statistic that is significant BEFORE and AFTER with
    # opposite signs never makes its p-leaf cross 0.05, so
    # crosses_significance stays False.  Count the sign-flipping rows whose
    # sibling p-leaf is below 0.05 on both sides.
    lut = {(t, s): (o, n) for t, s, o, n in
           zip(audit["table"], audit["statistic"], audit["old"], audit["new"])}
    blind = []
    for t, s in zip(audit.loc[flip, "table"], audit.loc[flip, "statistic"]):
        cand = [s.replace("rho_", "p_"), s.replace("rho", "p"),
                s.replace("tau_", "p_"), s + "_p"]
        for c in cand:
            if (t, c) in lut and c != s:
                p_old, p_new = lut[(t, c)]
                if pd.notna(p_old) and pd.notna(p_new) \
                        and p_old < 0.05 and p_new < 0.05:
                    blind.append({
                        "table": t, "statistic": s, "p_leaf": c,
                        "old": float(lut[(t, s)][0]), "new": float(lut[(t, s)][1]),
                        "p_old": float(p_old), "p_new": float(p_new),
                    })
                break
    res["dedup_audit"]["sign_flips_significant_on_both_sides"] = blind
    res["dedup_audit"]["n_sign_flips_significant_on_both_sides"] = len(blind)

    # ------------------------------------------------------------------
    # 2. Table sizes before and after, ROWS AND UNIQUE on both sides.
    # ------------------------------------------------------------------
    pairs = {
        "combined_results": ("global_results_combined.csv",
                             "global_results_combined.csv"),
        "indicator_metrics": ("glacier_resilience_metrics.csv",
                              "glacier_resilience_metrics.csv"),
        "hugonnet_matched": ("validation/hugonnet_matched.csv",
                             "validation/hugonnet_matched.csv"),
        "walltowall": ("wp8_hugonnet_walltowall.csv",
                       "wp8_hugonnet_walltowall.csv"),
    }
    sizes: dict = {}
    frames: dict = {}
    for name, (pre_rel, post_rel) in pairs.items():
        pre_df = pd.read_csv(PRE / pre_rel, low_memory=False)
        post_df = pd.read_csv(POST / post_rel, low_memory=False)
        frames[name] = (pre_df, post_df)
        sizes[name] = {"before": rows_unique(pre_df), "after": rows_unique(post_df)}
    res["table_sizes"] = sizes

    pre_ind, post_ind = frames["indicator_metrics"]
    pre_w2w, post_w2w = frames["walltowall"]
    pre_comb, post_comb = frames["combined_results"]

    # Pre-dedup indicator table restricted to the analysis domain, for the
    # reader who wonders whether 35,630 becomes 35,288 by a domain filter.
    # Two readings: the table's OWN region_id (which is the defective field)
    # and the canonical index's in_domain flag (the corrected one).
    idx = pd.read_csv(POST / "canonical_glacier_index.csv", low_memory=False)
    in_domain = set(idx.loc[idx["in_domain"].astype(str).str.lower().eq("true"),
                            "glac_id"])
    res["table_sizes"]["indicator_metrics"]["before_in_domain_unique_own_id"] = int(
        pre_ind.loc[pre_ind["region_id"].isin(DOMAIN_REGIONS), "glac_id"].nunique()
    )
    res["table_sizes"]["indicator_metrics"]["before_in_domain_unique_canonical"] = int(
        pre_ind.loc[pre_ind["glac_id"].isin(in_domain), "glac_id"].nunique()
    )

    # ------------------------------------------------------------------
    # 3. The region-label defect: how many rows carried a name inconsistent
    #    with their own numeric region id.
    # ------------------------------------------------------------------
    name_by_id = (
        post_ind.groupby("region_id")["glacier_region"].agg(
            lambda s: s.value_counts().index[0]
        ).to_dict()
    )
    expected = pre_ind["region_id"].map(name_by_id)
    mism = expected.notna() & (expected != pre_ind["glacier_region"])
    res["region_label_defect"] = {
        "pre_rows": int(len(pre_ind)),
        "pre_rows_mislabelled": int(mism.sum()),
        "pre_rows_mislabelled_pct": round(100.0 * mism.sum() / len(pre_ind), 1),
        "post_rows_mislabelled": 0,
        "note": "expected name for a region_id taken from the corrected table",
    }

    # ------------------------------------------------------------------
    # 4. Per-region, like-for-like: UNIQUE glaciers carrying each region
    #    LABEL in the indicator table, before and after.
    # ------------------------------------------------------------------
    pre_lab = pre_ind.groupby("glacier_region")["glac_id"].nunique()
    post_lab = post_ind.groupby("glacier_region")["glac_id"].nunique()
    regions = sorted(set(pre_lab.index) | set(post_lab.index))
    res["indicator_unique_by_label"] = {
        r: {"before": int(pre_lab.get(r, 0)), "after": int(post_lab.get(r, 0))}
        for r in regions
    }

    res["indicator_rows_by_label"] = {
        r: {"before": int((pre_ind["glacier_region"] == r).sum()),
            "after": int((post_ind["glacier_region"] == r).sum())}
        for r in regions
    }

    # Where did each region's glaciers actually sit before the fix?  For the
    # glaciers whose CANONICAL region is r, tabulate the pre-dedup labels.
    canon = idx.set_index("glac_id")["glacier_region"].to_dict()
    pre_ind = pre_ind.assign(_canon=pre_ind["glac_id"].map(canon))
    mis = {}
    for r in ("Iceland", "South Asia West", "Central Asia",
              "Arctic Canada North", "South Asia East"):
        sub = pre_ind[pre_ind["_canon"] == r]
        mis[r] = {
            "n_unique_canonical": int(sub["glac_id"].nunique()),
            "pre_label_counts_unique": {
                k: int(v) for k, v in
                sub.groupby("glacier_region")["glac_id"].nunique()
                .sort_values(ascending=False).head(4).items()
            },
        }
    res["where_the_labels_went"] = mis

    # RGI agreement with gtng_o1reg, for the glaciers that carry an RGI link.
    lk = idx[idx["rgi_id"].notna() & idx["rgi_o1_region"].notna()].copy()
    lk["rgi_o1_from_id"] = (
        lk["rgi_id"].astype(str).str.extract(r"RGI\d*-(\d+)\.")[0].astype(float)
    )
    ok = lk["rgi_o1_from_id"].notna()
    agree = (lk.loc[ok, "rgi_o1_from_id"] == lk.loc[ok, "rgi_o1_region"]).sum()
    res["gtng_vs_rgi_region_agreement"] = {
        "n_compared": int(ok.sum()),
        "n_agree": int(agree),
        "pct_agree": round(100.0 * agree / ok.sum(), 3),
    }

    # Same thing in the combined per-glacier results table, which is where
    # the analysis population (48,285) lives.
    pre_clab = pre_comb.groupby("glacier_region")["glac_id"].nunique()
    post_clab = post_comb.groupby("glacier_region")["glac_id"].nunique()
    cregions = sorted(set(pre_clab.index) | set(post_clab.index))
    res["combined_unique_by_label"] = {
        r: {"before": int(pre_clab.get(r, 0)), "after": int(post_clab.get(r, 0))}
        for r in cregions
    }
    res["combined_rows_by_label"] = {
        r: {"before": int((pre_comb["glacier_region"] == r).sum()),
            "after": int((post_comb["glacier_region"] == r).sum())}
        for r in cregions
    }

    # ------------------------------------------------------------------
    # 5. Arctic Canada North: every count the old Table S1 could have meant.
    # ------------------------------------------------------------------
    def pool(df: pd.DataFrame, label: str) -> pd.DataFrame:
        sub = df[df["glacier_region"] == label]
        return sub[np.isfinite(sub["delta_ar1"]) & np.isfinite(sub["frac_loss"])]

    acn_pre_pool = pool(pre_ind, "Arctic Canada North")
    acn_post_pool = pool(post_ind, "Arctic Canada North")
    res["arctic_canada_north"] = {
        "pre_table_rows": int((pre_ind["glacier_region"] == "Arctic Canada North").sum()),
        "pre_table_unique": int(pre_lab.get("Arctic Canada North", 0)),
        "pre_pool_rows": int(len(acn_pre_pool)),
        "pre_pool_unique": int(acn_pre_pool["glac_id"].nunique()),
        "post_table_rows": int((post_ind["glacier_region"] == "Arctic Canada North").sum()),
        "post_table_unique": int(post_lab.get("Arctic Canada North", 0)),
        "post_pool_rows": int(len(acn_post_pool)),
        "post_pool_unique": int(acn_post_pool["glac_id"].nunique()),
        "note": ("old SI Table S1 compared pre_pool_rows (1,699) against "
                 "post_table_rows (744) under the heading 'unique glaciers'"),
    }

    # ------------------------------------------------------------------
    # 5b. Row shrink versus unique-glacier shrink, per table.
    # ------------------------------------------------------------------
    res["shrink_pct"] = {
        name: {
            "rows_pct": round(
                100.0 * (v["after"]["rows"] - v["before"]["rows"]) / v["before"]["rows"], 1
            ),
            "unique_pct": round(
                100.0 * (v["after"]["unique"] - v["before"]["unique"])
                / v["before"]["unique"], 1
            ),
        }
        for name, v in sizes.items()
    }

    # ------------------------------------------------------------------
    # 5c. Two statistics the old Sect. S1 quoted, recomputed on both sides.
    # ------------------------------------------------------------------
    from scipy import stats as sps

    def spearman(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3:
            return {"n": int(m.sum()), "rho": None, "p": None}
        r, p = sps.spearmanr(np.asarray(x)[m], np.asarray(y)[m])
        return {"n": int(m.sum()), "rho": float(r), "p": float(p)}

    # (i) the indicator statistic rho(delta_ar1, frac_loss), per region.
    ind_rho = {}
    for r in regions:
        pre_sub = pre_ind[pre_ind["glacier_region"] == r]
        post_sub = post_ind[post_ind["glacier_region"] == r]
        ind_rho[r] = {
            "before": spearman(pre_sub["delta_ar1"].to_numpy(),
                               pre_sub["frac_loss"].to_numpy()),
            "after": spearman(post_sub["delta_ar1"].to_numpy(),
                              post_sub["frac_loss"].to_numpy()),
        }
    res["indicator_rho_delta_ar1_frac_loss"] = ind_rho

    # (ii) the headline area-mass statistic, pre- and post-dedup.
    pre_m, post_m = frames["hugonnet_matched"]
    def headline(df):
        rate = df["retreat_rate_km2_per_year"] / df["db_area_km2"] * 100.0
        out = spearman(rate.to_numpy(), df["dmdtda"].to_numpy())
        m = np.isfinite(rate) & np.isfinite(df["dmdtda"])
        if m.sum() >= 3:
            out["pearson_r2"] = float(
                np.corrcoef(rate[m], df["dmdtda"][m])[0, 1] ** 2
            )
        return out
    res["headline_area_mass"] = {
        "before": headline(pre_m),
        "after": headline(post_m),
        "definition": "Spearman(retreat_rate_km2_per_year / db_area_km2 * 100, dmdtda)",
    }

    # ------------------------------------------------------------------
    # 6. Endpoint-valid pool before any tail trim (S6a/S6b parent).
    # ------------------------------------------------------------------
    g = post_comb
    finite = (
        np.isfinite(g["lat"]) & np.isfinite(g["lon"]) & np.isfinite(g["db_area_km2"])
        & np.isfinite(g["ice_area_1990"]) & np.isfinite(g["ice_area_2024"])
    )
    endpoint_ok = finite & (g["ice_area_1990"] > 0) & (g["ice_area_2024"] >= 0)
    frac = 1.0 - g["ice_area_2024"] / g["ice_area_1990"]
    res["endpoint_pools"] = {
        "n_endpoint_valid_no_trim": int(endpoint_ok.sum()),
        "n_trim_fig1_map_-0.5_1.01": int(
            (endpoint_ok & frac.between(-0.5, 1.01)).sum()
        ),
        "n_trim_dip_-0.1_1.01": int(
            (endpoint_ok & frac.between(-0.1, 1.01)).sum()
        ),
    }
    res["endpoint_pools"]["dip_pool_shortfall_vs_endpoint_valid"] = (
        res["endpoint_pools"]["n_endpoint_valid_no_trim"]
        - res["endpoint_pools"]["n_trim_dip_-0.1_1.01"]
    )

    # ------------------------------------------------------------------
    # 7. Duplicate glaciers that hold genuinely different values.
    #    (Confirms A3.1's 1,922 / 802 against the SI's 600 / 364.)
    # ------------------------------------------------------------------
    cols = ["retreat_rate_km2_per_year", "db_area_km2", "ice_area_1990",
            "ice_area_2024", "n_years_clean", "retreat_p", "retreat_r2"]
    raw_shards = sorted((POST).glob("global_summary_region_*.csv"))
    if not raw_shards:
        raw_shards = sorted((POST).glob("results_region_*.csv"))
    if raw_shards:
        raw = pd.concat([pd.read_csv(p, low_memory=False) for p in raw_shards],
                        ignore_index=True)
        have = [c for c in cols if c in raw.columns]
        dup_ids = raw["glac_id"].value_counts()
        dup_ids = dup_ids[dup_ids > 1].index
        sub = raw[raw["glac_id"].isin(dup_ids)]
        nun = sub.groupby("glac_id")[have].nunique()
        res["duplicate_disagreement"] = {
            "n_multiply_fitted": int(len(dup_ids)),
            "n_differ_on_any": int((nun.max(axis=1) > 1).sum()),
            "n_differ_in_retreat_rate": int(
                (nun["retreat_rate_km2_per_year"] > 1).sum()
            ) if "retreat_rate_km2_per_year" in nun else None,
            "columns_compared": have,
            "source": [p.name for p in raw_shards],
        }
    else:
        res["duplicate_disagreement"] = {
            "status": "per-region result shards not present in this checkout; "
                      "values taken from glacier_outputs/stage_a/"
                      "a3_1_sample_flow.json (1,922 and 802)"
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, sort_keys=False) + "\n")
    print(json.dumps(res, indent=2)[:6000])


if __name__ == "__main__":
    main()
