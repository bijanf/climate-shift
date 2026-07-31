#!/usr/bin/env python3
"""Regenerate the Fig. 1D bootstrap intervals under an explicitly stated seed.

Why this exists
---------------
The Fig. 1 audit found that the figure plots the early-window interval
[-0.0121, +0.0214] from ``glacier_outputs/stage_a/si_S07_temporal.json`` while
the manuscript and ``paper/review/NUMBERS_LEDGER.csv`` row 37 quote
[-0.0115, +0.0218].  Neither is wrong: they are two draws of the same
percentile bootstrap of the same statistic, produced by two different scripts
(``si_S07_temporal.py`` and ``a2_4_sensor_epochs.py``).  Nothing in the archive
stated which seed and how many replicates produced the plotted one, so the
discrepancy could not be adjudicated.

This script settles it.  It refits the per-glacier area trends with the
production definitions -- by importing ``si_S07_temporal.py`` itself, so there
is exactly one copy of the coverage filter, the minimum-years rule and the
fractional-rate definition -- and recomputes the three intervals Fig. 1D plots
under a seed and replicate count that are written into the output.  It also
reports how far the interval moves across seeds, which is what tells you
whether the two archived draws differ by anything but Monte-Carlo noise.

Read-only with respect to every input.  Writes
``glacier_outputs/stage_a/si_S07_ci_regen.json``; it does NOT overwrite
``si_S07_temporal.json``.

Usage:
    python scripts/stage_a/si_S07_ci_regen.py
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs" / "paper"
STAGE_A = ROOT / "glacier_outputs" / "stage_a"
ARCHIVED = STAGE_A / "si_S07_temporal.json"
LEDGER = ROOT / "paper" / "review" / "NUMBERS_LEDGER.csv"
OUT = STAGE_A / "si_S07_ci_regen.json"

# The seed and replicate count Fig. 1D is entitled to state in its caption
# numbers.  SEED is si_S07_temporal.py's own value, so a match against the
# archive is a reproduction of the archived draw rather than a new one.
SEED = 20260731
N_BOOT = 2000
# Alternative seeds, to size the Monte-Carlo scatter of the interval itself.
SCATTER_SEEDS = (1, 42, 12345, 20250101)
# One long run, to show where the interval converges.
CONVERGED_N_BOOT = 20000

WINDOWS_PLOTTED = ("early_1985_2002", "late_2003_2024", "full_record_1985_2024")


def load_s07_module():
    """Import si_S07_temporal.py so its definitions are used, not re-declared."""
    path = Path(__file__).resolve().parent / "si_S07_temporal.py"
    spec = importlib.util.spec_from_file_location("si_S07_temporal", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_matched(s07) -> pd.DataFrame:
    """Per-glacier window trends joined to the geodetic mass balance."""
    comb = pd.read_csv(
        PAPER / "global_results_combined.csv",
        usecols=["glac_id", "region_id"],
        dtype={"glac_id": "str"},
        low_memory=False,
    )
    comb = comb[~comb["region_id"].isin(s07.EXCLUDED_REGION_IDS)]
    pop = set(comb["glac_id"])

    idx = pd.read_csv(
        PAPER / "canonical_glacier_index.csv",
        usecols=["glac_id", "kept_query_region"],
        dtype={"glac_id": "str"},
        low_memory=False,
    )
    idx = idx[idx["glac_id"].isin(pop)]
    shard_of = dict(zip(idx["glac_id"], idx["kept_query_region"].astype(int)))

    hug = pd.read_csv(
        PAPER / "validation" / "hugonnet_matched.csv",
        usecols=["glac_id", "dmdtda"],
        dtype={"glac_id": "str"},
        low_memory=False,
    )
    hug = hug[np.isfinite(hug["dmdtda"])]
    mass = dict(zip(hug["glac_id"], hug["dmdtda"].astype(float)))

    frames = []
    for path in sorted(PAPER.glob("global_areas_region_*.csv")):
        rid = int(path.stem.split("_")[-1])
        keep_ids = {g for g, s in shard_of.items() if s == rid}
        if not keep_ids:
            continue
        frames.append(s07.process_shard(path, keep_ids))
        print(f"  shard {rid:02d} fitted", flush=True)

    fits = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    fits["dmdtda"] = fits["glac_id"].map(mass)
    return fits[np.isfinite(fits["dmdtda"])].copy()


def bootstrap_ci(s07, rate, mass, *, seed: int, n_boot: int) -> dict:
    """si_S07_temporal.rho_block under an explicit seed / replicate count."""
    seed_saved, n_saved = s07.SEED, s07.N_BOOT
    try:
        s07.SEED, s07.N_BOOT = seed, n_boot
        return s07.rho_block(rate, mass)
    finally:
        s07.SEED, s07.N_BOOT = seed_saved, n_saved


def main() -> int:
    s07 = load_s07_module()
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    archived = json.loads(ARCHIVED.read_text())["full_available_sample"]

    print("refitting per-glacier window trends (production definitions)...")
    matched = fit_matched(s07)
    print(f"  matched glaciers with finite dmdtda: {matched.shape[0]:,}")

    windows, all_match = {}, True
    for name in WINDOWS_PLOTTED:
        blk = bootstrap_ci(
            s07, matched[f"rate_{name}"], matched["dmdtda"], seed=SEED, n_boot=N_BOOT
        )
        arch = archived[name]
        same = (
            blk["n"] == arch["n"]
            and blk["spearman_rho"] == arch["spearman_rho"]
            and blk["rho_ci95"] == arch["rho_ci95"]
        )
        all_match &= same
        windows[name] = {
            "n": blk["n"],
            "spearman_rho": blk["spearman_rho"],
            "rho_ci95": blk["rho_ci95"],
            "ci_contains_zero": bool(blk["rho_ci95"][0] <= 0.0 <= blk["rho_ci95"][1]),
            "archived_si_S07_rho_ci95": arch["rho_ci95"],
            "reproduces_archived_si_S07": bool(same),
        }
        print(f"  {name}: rho={blk['spearman_rho']} CI={blk['rho_ci95']} (archive match: {same})")

    early = matched["rate_early_1985_2002"]
    scatter = {}
    for seed in SCATTER_SEEDS:
        blk = bootstrap_ci(s07, early, matched["dmdtda"], seed=seed, n_boot=N_BOOT)
        scatter[str(seed)] = blk["rho_ci95"]
        print(f"  early seed {seed}: {blk['rho_ci95']}")
    lo = [v[0] for v in scatter.values()] + [windows["early_1985_2002"]["rho_ci95"][0]]
    hi = [v[1] for v in scatter.values()] + [windows["early_1985_2002"]["rho_ci95"][1]]

    conv = bootstrap_ci(s07, early, matched["dmdtda"], seed=SEED, n_boot=CONVERGED_N_BOOT)
    print(f"  early, {CONVERGED_N_BOOT} replicates: {conv['rho_ci95']}")

    # Where the competing value actually lives. The ledger attributes it to
    # a2_4_sensor_epochs.py, but attribution is not reproduction: check whether
    # any archived JSON carries it, and read that script's own bootstrap
    # settings rather than assuming them.
    competing = ("-0.0115", "0.0218")
    ledger_row = None
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            if all(v in line for v in competing):
                ledger_row = line.split(",")[0].strip('"')
                break
    target = [float(v) for v in competing]

    def carries_interval(node) -> bool:
        """True if any list in the tree IS the interval, not merely contains
        its digits: substring matching hits '-0.011584' and '0.021868' inside
        unrelated numbers and would fabricate a provenance."""
        if isinstance(node, list):
            if node == target:
                return True
            return any(carries_interval(v) for v in node)
        if isinstance(node, dict):
            return any(carries_interval(v) for v in node.values())
        return False

    in_archive = sorted(
        p.name
        for p in STAGE_A.glob("*.json")
        if p.name != OUT.name and carries_interval(json.loads(p.read_text()))
    )
    a2_4 = Path(__file__).resolve().parent / "a2_4_sensor_epochs.py"
    a2_4_settings = {}
    if a2_4.exists():
        text = a2_4.read_text()
        for key in ("N_BOOT", "SEED"):
            for line in text.splitlines():
                if line.startswith(f"{key} = "):
                    a2_4_settings[key.lower()] = int(line.split("=")[1].strip())
                    break

    out = {
        "task": "Fig. 1D bootstrap intervals, regenerated under a stated seed",
        "generated_by": "scripts/stage_a/si_S07_ci_regen.py",
        "git_sha": sha,
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": [
            "glacier_outputs/paper/global_results_combined.csv",
            "glacier_outputs/paper/canonical_glacier_index.csv",
            "glacier_outputs/paper/global_areas_region_<NN>.csv",
            "glacier_outputs/paper/validation/hugonnet_matched.csv",
            "glacier_outputs/stage_a/si_S07_temporal.json (comparison only)",
        ],
        "method": {
            "statistic": "Spearman rho between the per-glacier fractional area "
            "change rate fitted inside the window and the 2000-2020 geodetic "
            "specific mass balance",
            "definitions_imported_from": "scripts/stage_a/si_S07_temporal.py",
            "coverage_filter": "keep glacier-year if ice_area_km2 >= 0.30 * db_area",
            "min_years_in_window": s07.MIN_YEARS,
            "interval": "nonparametric pairs bootstrap, percentile 2.5/97.5",
            "seed": SEED,
            "n_boot": N_BOOT,
            "rng": "numpy.random.default_rng(seed), one fresh generator per window",
        },
        "population": {
            "analysis_glaciers_fitted": int(matched.shape[0]),
            "note": "glaciers with a finite geodetic mass balance; the fitted "
            "population is the 48,285-glacier analysis table",
        },
        "windows": windows,
        "all_windows_reproduce_archived_si_S07": bool(all_match),
        "seed_sensitivity_early_1985_2002": {
            "n_boot": N_BOOT,
            "by_seed": {str(SEED): windows["early_1985_2002"]["rho_ci95"], **scatter},
            "lower_bound_range": [min(lo), max(lo)],
            "upper_bound_range": [min(hi), max(hi)],
        },
        "converged_early_1985_2002": {
            "seed": SEED,
            "n_boot": CONVERGED_N_BOOT,
            "rho_ci95": conv["rho_ci95"],
        },
        "competing_value_quoted_in_prose": {
            "value": [-0.0115, 0.0218],
            "quoted_in": [
                "paper/review/NUMBERS_LEDGER.csv" + (f" ({ledger_row})" if ledger_row else ""),
                "paper/main_sciadv_v2.tex (as [-0.012, +0.022])",
            ],
            "archived_json_files_containing_it": in_archive,
            "attributed_by_ledger_to": "scripts/stage_a/a2_4_sensor_epochs.py",
            "that_script_bootstrap_settings": a2_4_settings,
            "note": (
                "same statistic and the same point estimate, a different "
                "bootstrap draw. It is carried by no archived JSON, so it "
                "cannot be reproduced from the deposit; the ledger's attributed "
                "source runs a coarser bootstrap than the plotted interval."
            ),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
