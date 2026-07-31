"""T7 — the bimodality paragraph (main:139-152, SI Sect. S3 / Table S3, Fig. 1D).

Real Reviewer #2: "define or remove".

Two assertions to test.

  (a) Benjamini-Hochberg across the 14 regional Hartigan dip P-values leaves ONE
      rejection, not the three the manuscript reports as "reject strict
      unimodality in three of fourteen testable regions".

  (b) SI Table S3 reproduces only on fractional loss CLIPPED to [0, 1], while the
      Fig. 1D caption calls the panel "(unclipped)". Clipping collapses every
      apparent-growth glacier onto an atom at exactly 0.0 — which is precisely
      the kind of feature a dip test detects.

What this script computes, on the SI Table S3 pool (endpoint-valid, unclipped
fractional loss trimmed to [-0.1, 1.01]; n should be 22,088):

  1. Per-region and global Hartigan dip statistic + P, Ashman's D and GMM dBIC,
     on four value variants of the SAME pool:
        clipped   -- values clip(0, 1)              <- what the code actually ran
        unclipped -- raw values, no clip            <- what the Fig. 1D caption says
        excluded  -- raw values, apparent-growth glaciers DROPPED, not clipped
        (and, separately, the Fig. 1D pool itself, trim [-0.5, 1.01], unclipped)
  2. Benjamini-Hochberg over the regional P-values, rejections under each variant.
  3. The size of the point mass: how many glaciers have unclipped loss < 0, and
     what the dip does when they are excluded rather than clipped.
  4. Gaussian-mixture BIC model selection over k = 1..6, clipped vs unclipped.

Writes glacier_outputs/stage_a/t7_bimodality.json. Manuscript sources are read
only; nothing under paper/ is modified.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import diptest
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

ROOT = Path("/home/bijanf/Documents/climate_shift")
COMBINED = ROOT / "glacier_outputs/paper/global_results_combined.csv"
OUT = ROOT / "glacier_outputs/stage_a/t7_bimodality.json"

# make_fig_retreat_distribution.py:load_frac_loss -> SI Table S3 pool
DIP_TRIM = (-0.1, 1.01)
# make_fig1_record.py:load_combined -> Fig. 1A/1D pool
FIG1_TRIM = (-0.5, 1.01)

ALPHA = 0.05
N_BOOT = 1000
KMAX = 6

# --- Table S3 as printed in paper/SI_sciadv.tex:217-245 (READ ONLY) ----------
TABLE_S3 = {
    "South Asia West": dict(n=1761, med=0.012, d=0.005, p=0.996, rejects=False),
    "Arctic Canada North": dict(n=488, med=0.083, d=0.010, p=0.992, rejects=False),
    "Central Asia": dict(n=3102, med=0.099, d=0.004, p=0.985, rejects=False),
    "Southern Andes": dict(n=430, med=0.103, d=0.013, p=0.943, rejects=False),
    "Arctic Canada South": dict(n=3587, med=0.113, d=0.003, p=0.995, rejects=False),
    "Greenland Periphery": dict(n=4895, med=0.147, d=0.007, p=0.165, rejects=False),
    "Alaska": dict(n=2605, med=0.241, d=0.008, p=0.438, rejects=False),
    "South Asia East": dict(n=1032, med=0.253, d=0.018, p=0.022, rejects=True),
    "Caucasus and Middle East": dict(n=365, med=0.326, d=0.026, p=0.086, rejects=False),
    "Central Europe": dict(n=630, med=0.386, d=0.069, p=0.0005, rejects=True),
    "Svalbard": dict(n=1170, med=0.427, d=0.010, p=0.665, rejects=False),
    "Iceland": dict(n=158, med=0.527, d=0.044, p=0.026, rejects=True),
    "Low Latitudes": dict(n=1142, med=0.551, d=0.008, p=0.914, rejects=False),
    "Scandinavia": dict(n=723, med=0.702, d=0.013, p=0.556, rejects=False),
}
TABLE_S3_GLOBAL = dict(n=22088, med=0.146, d=0.005, p=4e-4)
MS_CLAIMED_REJECTIONS = 3
MS_CLAIMED_ASHMAN_GLOBAL = 1.995  # SI:199 ("D = 1.995"); main:140 rounds to 2.0
MS_CLAIMED_DBIC_GLOBAL = -9469.0  # SI:200


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


# ---------------------------------------------------------------- statistics


def ashman_and_bic(x: np.ndarray, seed: int = 0, kmax: int = KMAX) -> dict:
    """Ashman's D from the 2-component fit, plus BIC over k = 1..kmax."""
    X = np.asarray(x, dtype=float).reshape(-1, 1)
    bics = {}
    g2 = None
    for k in range(1, kmax + 1):
        if len(X) <= k * 3:
            continue
        g = GaussianMixture(
            n_components=k, random_state=seed, n_init=8, max_iter=600
        ).fit(X)
        bics[k] = float(g.bic(X))
        if k == 2:
            g2 = g
    g1_bic = bics.get(1, np.nan)
    out = dict(
        bic_by_k={str(k): v for k, v in bics.items()},
        best_k=int(min(bics, key=bics.get)) if bics else None,
        dBIC_2_minus_1=(bics[2] - g1_bic) if (2 in bics and np.isfinite(g1_bic)) else np.nan,
    )
    if g2 is not None:
        mu = g2.means_.ravel()
        sd = np.sqrt(g2.covariances_.ravel())
        w = g2.weights_.ravel()
        o = np.argsort(mu)
        mu_lo, mu_hi = mu[o]
        sd_lo, sd_hi = sd[o]
        w_lo, w_hi = w[o]
        out.update(
            ashman_D=float(np.sqrt(2) * abs(mu_hi - mu_lo) / np.sqrt(sd_lo**2 + sd_hi**2)),
            mu_lo=float(mu_lo), mu_hi=float(mu_hi),
            sd_lo=float(sd_lo), sd_hi=float(sd_hi),
            w_lo=float(w_lo), w_hi=float(w_hi),
        )
    else:
        out.update(ashman_D=np.nan)
    return out


def dip_of(x: np.ndarray) -> tuple[float, float]:
    d, p = diptest.diptest(np.asarray(x, dtype=float))
    return float(d), float(p)


def dip_boot_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = 12345) -> list[float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    n = len(x)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        ds[i] = diptest.dipstat(x[rng.integers(0, n, n)])
    return [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]


def bh(pvals: dict[str, float], alpha: float = ALPHA) -> dict:
    """Benjamini-Hochberg step-up. Returns adjusted P and the rejection set."""
    names = list(pvals)
    p = np.array([pvals[k] for k in names], dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    thresh = alpha * (np.arange(1, m + 1) / m)
    below = p_sorted <= thresh
    k = int(np.max(np.nonzero(below)[0]) + 1) if below.any() else 0
    rejected_sorted = np.zeros(m, dtype=bool)
    rejected_sorted[:k] = True
    # adjusted p-values (step-up monotone)
    q_sorted = np.minimum.accumulate((p_sorted * m / np.arange(1, m + 1))[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0, 1)
    q = np.empty(m)
    rej = np.zeros(m, dtype=bool)
    q[order] = q_sorted
    rej[order] = rejected_sorted
    return dict(
        m=m,
        alpha=alpha,
        n_rejections=int(rej.sum()),
        rejected=[names[i] for i in range(m) if rej[i]],
        q_by_region={names[i]: float(q[i]) for i in range(m)},
        raw_rejections_uncorrected=[names[i] for i in range(m) if p[i] < alpha],
        n_raw_rejections_uncorrected=int((p < alpha).sum()),
    )


# ---------------------------------------------------------------------- main


def main() -> int:
    print(f"reading {COMBINED}")
    df = pd.read_csv(
        COMBINED,
        usecols=["glac_id", "glacier_region", "ice_area_1990", "ice_area_2024"],
        low_memory=False,
    )
    n_all = len(df)
    assert df["glac_id"].is_unique, "combined table is not unique on glac_id"

    ep = df.dropna(subset=["ice_area_1990", "ice_area_2024", "glacier_region"]).copy()
    ep = ep[(ep.ice_area_1990 > 0) & (ep.ice_area_2024 >= 0)].copy()
    ep["raw"] = 1.0 - ep.ice_area_2024 / ep.ice_area_1990
    n_endpoint_valid = len(ep)

    pool = ep[(ep.raw >= DIP_TRIM[0]) & (ep.raw <= DIP_TRIM[1])].copy()
    pool["clipped"] = pool["raw"].clip(0.0, 1.0)
    pool["unclipped"] = pool["raw"]
    n_pool = len(pool)

    fig1 = ep[(ep.raw >= FIG1_TRIM[0]) & (ep.raw <= FIG1_TRIM[1])].copy()
    n_fig1 = len(fig1)

    print(f"  {n_all:,} rows; {n_endpoint_valid:,} endpoint-valid")
    print(f"  SI Table S3 pool  (trim {DIP_TRIM}) n = {n_pool:,}   [claimed 22,088]")
    print(f"  Fig. 1A/1D pool   (trim {FIG1_TRIM}) n = {n_fig1:,}   [claimed 24,104]")

    # ---- 3. the point mass ------------------------------------------------
    neg_pool = int((pool["raw"] < 0).sum())
    zero_after_clip = int((pool["clipped"] == 0.0).sum())
    exact_zero_before = int((pool["raw"] == 0.0).sum())
    neg_fig1 = int((fig1["raw"] < 0).sum())
    neg_endpoint = int((ep["raw"] < 0).sum())
    point_mass = dict(
        n_pool=n_pool,
        n_apparent_growth_in_S3_pool=neg_pool,
        frac_apparent_growth_in_S3_pool=neg_pool / n_pool,
        n_at_exactly_zero_after_clipping=zero_after_clip,
        n_at_exactly_zero_before_clipping=exact_zero_before,
        atom_created_by_clipping=zero_after_clip - exact_zero_before,
        n_apparent_growth_in_fig1_pool=neg_fig1,
        n_fig1_pool=n_fig1,
        n_apparent_growth_endpoint_valid=neg_endpoint,
        n_endpoint_valid=n_endpoint_valid,
        n_dropped_by_S3_lower_trim=int((ep["raw"] < DIP_TRIM[0]).sum()),
        min_raw_in_S3_pool=float(pool["raw"].min()),
        max_raw_in_S3_pool=float(pool["raw"].max()),
    )
    print(
        f"  apparent growth (raw < 0) in S3 pool: {neg_pool:,} "
        f"({100 * neg_pool / n_pool:.2f}%); clipping makes an atom of "
        f"{zero_after_clip:,} at exactly 0.0"
    )

    # ---- 1. per-region dip + Ashman on each variant ------------------------
    regions = sorted(pool["glacier_region"].unique())
    variants = {
        "clipped": lambda g: g["clipped"].to_numpy(),
        "unclipped": lambda g: g["unclipped"].to_numpy(),
        "excluded": lambda g: g.loc[g["raw"] >= 0, "raw"].to_numpy(),
    }

    per_region: dict[str, dict] = {v: {} for v in variants}
    pvals: dict[str, dict[str, float]] = {v: {} for v in variants}

    for vname, getter in variants.items():
        for r in regions:
            g = pool[pool.glacier_region == r]
            x = getter(g)
            if len(x) < 30:
                continue
            d, p = dip_of(x)
            gm = ashman_and_bic(x, seed=abs(hash(r)) % 10_000)
            per_region[vname][r] = dict(
                n=int(len(x)),
                n_negative_raw=int((g["raw"] < 0).sum()),
                median=float(np.median(x)),
                dip=d,
                dip_p=p,
                ashman_D=gm["ashman_D"],
                dBIC_2_minus_1=gm["dBIC_2_minus_1"],
                best_k_by_bic=gm["best_k"],
                bic_by_k=gm["bic_by_k"],
            )
            pvals[vname][r] = p

    # global rows
    global_stats = {}
    for vname, getter in variants.items():
        x = getter(pool)
        d, p = dip_of(x)
        gm = ashman_and_bic(x, seed=0)
        global_stats[vname] = dict(
            n=int(len(x)),
            median=float(np.median(x)),
            dip=d,
            dip_p=p,
            dip_ci95_boot=dip_boot_ci(x),
            ashman_D=gm["ashman_D"],
            dBIC_2_minus_1=gm["dBIC_2_minus_1"],
            best_k_by_bic=gm["best_k"],
            bic_by_k=gm["bic_by_k"],
            gmm2_components=dict(
                mu_lo=gm.get("mu_lo"), mu_hi=gm.get("mu_hi"),
                sd_lo=gm.get("sd_lo"), sd_hi=gm.get("sd_hi"),
                w_lo=gm.get("w_lo"), w_hi=gm.get("w_hi"),
            ),
        )

    # the Fig. 1D pool as actually plotted (trim [-0.5, 1.01], unclipped)
    x_fig1 = fig1["raw"].to_numpy()
    d_f, p_f = dip_of(x_fig1)
    gm_f = ashman_and_bic(x_fig1, seed=0)
    global_stats["fig1d_pool_unclipped"] = dict(
        n=int(len(x_fig1)),
        median=float(np.median(x_fig1)),
        dip=d_f,
        dip_p=p_f,
        dip_ci95_boot=dip_boot_ci(x_fig1),
        ashman_D=gm_f["ashman_D"],
        dBIC_2_minus_1=gm_f["dBIC_2_minus_1"],
        best_k_by_bic=gm_f["best_k"],
        bic_by_k=gm_f["bic_by_k"],
        gmm2_components=dict(
            mu_lo=gm_f.get("mu_lo"), mu_hi=gm_f.get("mu_hi"),
            sd_lo=gm_f.get("sd_lo"), sd_hi=gm_f.get("sd_hi"),
            w_lo=gm_f.get("w_lo"), w_hi=gm_f.get("w_hi"),
        ),
    )
    # and the same pool clipped, for symmetry
    x_fig1c = fig1["raw"].clip(0.0, 1.0).to_numpy()
    d_fc, p_fc = dip_of(x_fig1c)
    gm_fc = ashman_and_bic(x_fig1c, seed=0)
    global_stats["fig1d_pool_clipped"] = dict(
        n=int(len(x_fig1c)), median=float(np.median(x_fig1c)), dip=d_fc, dip_p=p_fc,
        ashman_D=gm_fc["ashman_D"], dBIC_2_minus_1=gm_fc["dBIC_2_minus_1"],
        best_k_by_bic=gm_fc["best_k"], bic_by_k=gm_fc["bic_by_k"],
    )

    # ---- 4b. wider BIC scan + Ashman seed stability -----------------------
    # "Two-component mixtures improve BIC" is a RESTRICTED comparison (k=2 vs
    # k=1). The model-selection question is whether BIC PICKS 2 out of a range.
    wide = {}
    for vname, getter in variants.items():
        x = getter(pool).reshape(-1, 1)
        bics = {}
        for k in range(1, 13):
            bics[k] = float(
                GaussianMixture(n_components=k, random_state=0, n_init=4,
                                max_iter=600).fit(x).bic(x)
            )
        wide[vname] = dict(
            bic_by_k={str(k): v for k, v in bics.items()},
            best_k=int(min(bics, key=bics.get)),
            monotone_decreasing=bool(all(bics[k + 1] < bics[k] for k in range(1, 12))),
        )
    x_f = fig1["raw"].to_numpy().reshape(-1, 1)
    bics_f = {
        k: float(GaussianMixture(n_components=k, random_state=0, n_init=4,
                                 max_iter=600).fit(x_f).bic(x_f))
        for k in range(1, 13)
    }
    wide["fig1d_pool_unclipped"] = dict(
        bic_by_k={str(k): v for k, v in bics_f.items()},
        best_k=int(min(bics_f, key=bics_f.get)),
        monotone_decreasing=bool(all(bics_f[k + 1] < bics_f[k] for k in range(1, 12))),
    )

    ashman_seeds = {}
    for vname, getter in variants.items():
        x = getter(pool).reshape(-1, 1)
        ds = []
        for s in range(10):
            gm = GaussianMixture(n_components=2, random_state=s, n_init=8,
                                 max_iter=600).fit(x)
            mu = gm.means_.ravel()
            sd = np.sqrt(gm.covariances_.ravel())
            ds.append(float(np.sqrt(2) * abs(mu[1] - mu[0]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2)))
        ashman_seeds[vname] = dict(
            values=ds, min=float(min(ds)), max=float(max(ds)),
            median=float(np.median(ds)),
            n_seeds_above_2=int(sum(d > 2.0 for d in ds)),
        )

    dip_identical_clip_vs_unclip = bool(
        np.isclose(global_stats["clipped"]["dip"], global_stats["unclipped"]["dip"],
                   rtol=0, atol=1e-12)
    )

    # ---- 2. Benjamini-Hochberg -------------------------------------------
    bh_out = {v: bh(pvals[v]) for v in variants}

    # ---- the two supporting claims in SI:207-209 / main:149-150 -----------
    # "The three rejecting regions are among the smallest pools and the three
    #  with the highest median loss" (SI:207-209); "the three rejecting regions
    #  are the smallest pools" (main:149-150).
    rej3 = bh_out["clipped"]["raw_rejections_uncorrected"]
    by_n = sorted(per_region["clipped"], key=lambda r: per_region["clipped"][r]["n"])
    by_med = sorted(
        per_region["clipped"], key=lambda r: per_region["clipped"][r]["median"], reverse=True
    )
    supporting = dict(
        rejecting_regions_uncorrected=sorted(rej3),
        rank_by_pool_size_smallest_first={r: by_n.index(r) + 1 for r in rej3},
        three_smallest_pools=by_n[:3],
        rejecting_are_the_three_smallest=bool(set(rej3) == set(by_n[:3])),
        rank_by_median_loss_largest_first={r: by_med.index(r) + 1 for r in rej3},
        three_highest_median_loss=by_med[:3],
        rejecting_are_the_three_highest_median=bool(set(rej3) == set(by_med[:3])),
    )
    print("\n=== SI:207-209 / main:149-150 supporting claims ===")
    for k, v in supporting.items():
        print(f"  {k:44s} {v}")

    # ---- reproduction check against Table S3 as printed -------------------
    repro = {}
    for r, claimed in TABLE_S3.items():
        row = {}
        for vname in variants:
            got = per_region[vname].get(r)
            if got is None:
                row[vname] = None
                continue
            row[vname] = dict(
                n=got["n"], median=round(got["median"], 4),
                dip=round(got["dip"], 5), dip_p=round(got["dip_p"], 5),
                n_matches=(got["n"] == claimed["n"]),
                dip_matches_3dp=(abs(got["dip"] - claimed["d"]) < 0.0005),
                p_matches_2dp=(abs(got["dip_p"] - claimed["p"]) < 0.005),
            )
        repro[r] = dict(claimed=claimed, recomputed=row)

    # Table S3's GLOBAL row: n and d belong to the 22,088 pool, but the median
    # it prints (0.146) is the 24,104 Fig. 1A pool's median.
    global_row = dict(
        claimed=TABLE_S3_GLOBAL,
        median_of_S3_pool_n22088=float(pool["clipped"].median()),
        median_of_fig1_pool_n24104=float(fig1["raw"].clip(0, 1).median()),
        median_matches_own_pool=bool(
            abs(float(pool["clipped"].median()) - TABLE_S3_GLOBAL["med"]) < 0.0005
        ),
        median_matches_fig1_pool=bool(
            abs(float(fig1["raw"].clip(0, 1).median()) - TABLE_S3_GLOBAL["med"]) < 0.0005
        ),
    )
    print("\n=== Table S3 'Global' row ===")
    for k, v in global_row.items():
        print(f"  {k:36s} {v}")

    n_dip_match_clipped = sum(
        1 for r in TABLE_S3 if repro[r]["recomputed"]["clipped"]
        and repro[r]["recomputed"]["clipped"]["dip_matches_3dp"]
    )
    n_dip_match_unclipped = sum(
        1 for r in TABLE_S3 if repro[r]["recomputed"]["unclipped"]
        and repro[r]["recomputed"]["unclipped"]["dip_matches_3dp"]
    )
    n_n_match = sum(
        1 for r in TABLE_S3 if repro[r]["recomputed"]["clipped"]
        and repro[r]["recomputed"]["clipped"]["n_matches"]
    )

    # ---- print ------------------------------------------------------------
    def fmt(v):
        return "  n/a " if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.4f}"

    print("\n=== per-region dip test, SI Table S3 pool (n = %d) ===" % n_pool)
    hdr = (
        f"{'region':26s} {'n':>6s} | {'d_clip':>7s} {'P_clip':>7s} | "
        f"{'d_uncl':>7s} {'P_uncl':>7s} | {'d_excl':>7s} {'P_excl':>7s} | "
        f"{'S3 d':>6s} {'S3 P':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(regions, key=lambda r: per_region["clipped"][r]["median"]):
        c = per_region["clipped"][r]
        u = per_region["unclipped"][r]
        e = per_region["excluded"].get(r, {})
        s3 = TABLE_S3.get(r)
        print(
            f"{r:26s} {c['n']:6d} | {c['dip']:7.4f} {c['dip_p']:7.4f} | "
            f"{u['dip']:7.4f} {u['dip_p']:7.4f} | "
            f"{e.get('dip', float('nan')):7.4f} {e.get('dip_p', float('nan')):7.4f} | "
            f"{s3['d'] if s3 else float('nan'):6.3f} {s3['p'] if s3 else float('nan'):7.4f}"
        )
    g = global_stats
    print(
        f"{'GLOBAL':26s} {g['clipped']['n']:6d} | "
        f"{g['clipped']['dip']:7.4f} {g['clipped']['dip_p']:7.4f} | "
        f"{g['unclipped']['dip']:7.4f} {g['unclipped']['dip_p']:7.4f} | "
        f"{g['excluded']['dip']:7.4f} {g['excluded']['dip_p']:7.4f} | "
        f"{TABLE_S3_GLOBAL['d']:6.3f} {TABLE_S3_GLOBAL['p']:7.4f}"
    )

    print("\n=== Ashman's D and GMM BIC choice ===")
    print(f"{'variant':22s} {'AshmanD':>8s} {'dBIC(2-1)':>11s} {'best k':>7s}")
    for vname in ["clipped", "unclipped", "excluded", "fig1d_pool_unclipped",
                  "fig1d_pool_clipped"]:
        s = global_stats[vname]
        print(f"{vname:22s} {s['ashman_D']:8.3f} {s['dBIC_2_minus_1']:11.1f} "
              f"{s['best_k_by_bic']:7d}")
    print(f"manuscript (SI:199-200): Ashman D = {MS_CLAIMED_ASHMAN_GLOBAL}, "
          f"dBIC = {MS_CLAIMED_DBIC_GLOBAL}")

    print("\n=== Ashman D across 10 GMM seeds (is the D<2 claim seed-stable?) ===")
    for vname, s in ashman_seeds.items():
        print(f"  {vname:10s} median {s['median']:.3f}  range [{s['min']:.3f}, "
              f"{s['max']:.3f}]  seeds with D > 2: {s['n_seeds_above_2']}/10")

    print("\n=== BIC over k = 1..12 (does BIC PICK 2 components?) ===")
    for vname, s in wide.items():
        print(f"  {vname:22s} best k = {s['best_k']:2d}  "
              f"monotone decreasing to k=12: {s['monotone_decreasing']}")
    print(f"  global dip identical clipped vs unclipped: {dip_identical_clip_vs_unclip} "
          f"({global_stats['clipped']['dip']:.9f} vs "
          f"{global_stats['unclipped']['dip']:.9f})")

    print("\n=== Benjamini-Hochberg over the regional P-values (alpha = 0.05) ===")
    print(f"manuscript claims {MS_CLAIMED_REJECTIONS} of 14 regions reject "
          "(uncorrected).")
    for vname in variants:
        b = bh_out[vname]
        print(
            f"  {vname:10s}  uncorrected {b['n_raw_rejections_uncorrected']} "
            f"{sorted(b['raw_rejections_uncorrected'])}  ->  BH "
            f"{b['n_rejections']} {sorted(b['rejected'])}"
        )

    print("\n=== the point mass ===")
    for k, v in point_mass.items():
        print(f"  {k:42s} {v}")

    # ---- verdicts ---------------------------------------------------------
    findings = {
        "table_s3_reproduces_on_clipped": n_dip_match_clipped,
        "table_s3_reproduces_on_unclipped": n_dip_match_unclipped,
        "table_s3_n_reproduces": n_n_match,
        "ms_claimed_uncorrected_rejections": MS_CLAIMED_REJECTIONS,
        "recomputed_uncorrected_rejections_clipped":
            bh_out["clipped"]["n_raw_rejections_uncorrected"],
        "bh_rejections_clipped": bh_out["clipped"]["n_rejections"],
        "bh_rejections_unclipped": bh_out["unclipped"]["n_rejections"],
        "bh_rejections_excluded": bh_out["excluded"]["n_rejections"],
        "gmm_best_k_unclipped_global": global_stats["unclipped"]["best_k_by_bic"],
        "gmm_best_k_clipped_global": global_stats["clipped"]["best_k_by_bic"],
        "gmm_best_k_fig1d_unclipped": global_stats["fig1d_pool_unclipped"]["best_k_by_bic"],
        "gmm_best_k_over_1_to_12": {v: wide[v]["best_k"] for v in wide},
        "gmm_bic_monotone_decreasing_to_k12": {
            v: wide[v]["monotone_decreasing"] for v in wide
        },
        "ashman_D_above_2_unclipped_seeds": ashman_seeds["unclipped"]["n_seeds_above_2"],
        "global_dip_identical_clipped_vs_unclipped": dip_identical_clip_vs_unclip,
    }

    payload = dict(
        item="T7_bimodality",
        git_sha=git_sha(),
        branch=subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT,
            capture_output=True, text=True).stdout.strip(),
        source=str(COMBINED),
        definitions=dict(
            fractional_loss="1 - ice_area_2024 / ice_area_1990",
            S3_pool_trim=list(DIP_TRIM),
            fig1_pool_trim=list(FIG1_TRIM),
            clipped="values clip(0, 1) AFTER the trim (make_fig_retreat_distribution.py:96)",
            unclipped="raw values after the trim (make_fig1_record.py:77 frac_loss_raw)",
            excluded="raw values with raw < 0 dropped rather than clipped",
            alpha=ALPHA,
            n_boot=N_BOOT,
            diptest_pvalue="diptest 0.11 interpolation table, deterministic",
        ),
        sample_sizes=dict(
            n_rows=n_all, n_endpoint_valid=n_endpoint_valid,
            n_S3_pool=n_pool, n_fig1_pool=n_fig1,
        ),
        point_mass=point_mass,
        per_region=per_region,
        global_stats=global_stats,
        gmm_bic_scan_k1_to_12=wide,
        ashman_D_seed_stability=ashman_seeds,
        benjamini_hochberg=bh_out,
        supporting_claims_SI_207_209=supporting,
        table_s3_global_row=global_row,
        table_s3_reproduction=repro,
        manuscript_claims=dict(
            main_143_145="dip tests reject strict unimodality in three of fourteen "
                         "testable regions - Central Europe (d=0.069, P<0.001), South "
                         "Asia East (d=0.018, P=0.022), Iceland (d=0.044, P=0.026)",
            main_146_147="globally d = 0.0052 (P = 4e-4, n = 22,088)",
            main_140_141="Ashman's D = 2.0 globally, below the D > 2 separation threshold",
            SI_199_200="D = 1.995, dBIC = -9469 on n = 22,088",
            fig1D_caption_main_496_498="Distribution of fractional area change "
                                       "(unclipped; log density) with one- and "
                                       "two-component Gaussian-mixture fits",
            no_BH_correction_applied_anywhere_in_S3=True,
        ),
        findings=findings,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
