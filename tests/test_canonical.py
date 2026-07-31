"""Tests for glacier_toolkit.canonical — rules R1-R4 on synthetic fixtures.

Each fixture reproduces, in miniature, one of the real defects the module
exists to repair:

  A — cross-region bounding-box duplication (HOMER appears in two shards)
  B — region labels taken from a ``keep="first"`` join (dedup must relabel)
  C — a glacier's own duplicate rows counted as its nearest neighbours (wp26)
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import glacier_toolkit.canonical as canonical
from glacier_toolkit.acquire.glims_regions import RGI_REGION_NAMES
from glacier_toolkit.acquire.rgi_stats import enrich_with_rgi
from glacier_toolkit.canonical import (
    assert_region_consistent,
    assert_unique,
    build_canonical_index,
    deduplicate,
    resolve_rgi_link,
    shard_members,
)
from glacier_toolkit.config import PAPER_OUT_DIR

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"

_SHARD_COLS = ["glac_id", "gtng_o1reg", "gtng_o2reg", "db_area", "centroid_lat", "centroid_lon"]


def _write_shard(directory: Path, query_region: int, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows, columns=_SHARD_COLS)
    frame.to_csv(directory / f"global_areas_region_{query_region:02d}.csv", index=False)


@pytest.fixture
def synthetic_shards(tmp_path):
    """Five glaciers across three shards, covering every dedup rule.

    HOMER    home region 14, extracted by shards 13 AND 14 (defect A);
             the two copies carry different db_area so keep="first" is
             distinguishable from the home-shard rule.
    CENTRAL  home region 13, single extraction.
    ADJACENT home region 15, but shard 15 was never queried — only the
             neighbouring shard 14 saw it (adjacent-query fallback).
    KIWI     home region 18, single extraction.
    OUTSIDER home region 19 (outside the analysis domain), leaked into
             the shard-18 bounding box.
    """
    _write_shard(
        tmp_path,
        13,
        [
            {"glac_id": "HOMER", "gtng_o1reg": 14, "gtng_o2reg": "14-01",
             "db_area": 5.0, "centroid_lat": 35.0, "centroid_lon": 76.0},
            {"glac_id": "CENTRAL", "gtng_o1reg": 13, "gtng_o2reg": "13-01",
             "db_area": 2.0, "centroid_lat": 42.0, "centroid_lon": 78.0},
        ],
    )
    _write_shard(
        tmp_path,
        14,
        [
            {"glac_id": "HOMER", "gtng_o1reg": 14, "gtng_o2reg": "14-01",
             "db_area": 5.5, "centroid_lat": 35.0, "centroid_lon": 76.0},
            {"glac_id": "ADJACENT", "gtng_o1reg": 15, "gtng_o2reg": "15-01",
             "db_area": 3.0, "centroid_lat": 28.0, "centroid_lon": 84.0},
        ],
    )
    _write_shard(
        tmp_path,
        18,
        [
            {"glac_id": "KIWI", "gtng_o1reg": 18, "gtng_o2reg": "18-01",
             "db_area": 1.5, "centroid_lat": -43.5, "centroid_lon": 170.0},
            {"glac_id": "OUTSIDER", "gtng_o1reg": 19, "gtng_o2reg": "19-01",
             "db_area": 4.0, "centroid_lat": -62.0, "centroid_lon": 178.0},
        ],
    )
    return tmp_path


@pytest.fixture
def synthetic_index(synthetic_shards, monkeypatch):
    """Canonical index built from the synthetic shards, patched into the module
    so deduplicate()/shard_members() resolve against it instead of real data."""
    index = build_canonical_index(synthetic_shards, project_root=synthetic_shards, write=False)
    monkeypatch.setattr(canonical, "load_canonical_index", lambda: index)
    return index


# ── Index construction (rules R1-R3) ─────────────────────────────────────────


def test_index_is_unique_and_region_comes_from_gtng(synthetic_index):
    """One row per glacier; region is the gtng_o1reg attribute, never the shard."""
    assert synthetic_index["glac_id"].is_unique
    assert len(synthetic_index) == 5

    by_id = synthetic_index.set_index("glac_id")
    assert by_id.loc["HOMER", "rgi_o1_region"] == 14
    assert by_id.loc["ADJACENT", "rgi_o1_region"] == 15  # not 14, its query shard
    expected_names = synthetic_index["rgi_o1_region"].map(RGI_REGION_NAMES)
    assert (synthetic_index["glacier_region"] == expected_names).all()


def test_home_shard_preferred_over_keep_first(synthetic_index):
    """HOMER's shard-13 copy comes first in scan order; the shard-14 (home)
    copy must win anyway, carrying its own attribute values."""
    homer = synthetic_index.set_index("glac_id").loc["HOMER"]
    assert homer["kept_query_region"] == 14
    assert homer["region_source"] == "home_shard"
    assert homer["db_area"] == pytest.approx(5.5)  # keep="first" would give 5.0


def test_adjacent_query_fallback(synthetic_index):
    """A glacier whose home shard was never extracted is kept from the
    adjacent query and flagged, with its true region preserved."""
    adjacent = synthetic_index.set_index("glac_id").loc["ADJACENT"]
    assert adjacent["region_source"] == "adjacent_query"
    assert adjacent["kept_query_region"] == 14
    assert adjacent["rgi_o1_region"] == 15
    assert bool(adjacent["in_domain"])


def test_out_of_domain_flagged_not_relabelled(synthetic_index):
    """Region-19 leakage is flagged out of domain, never absorbed into 18."""
    outsider = synthetic_index.set_index("glac_id").loc["OUTSIDER"]
    assert not bool(outsider["in_domain"])
    assert outsider["rgi_o1_region"] == 19


def test_conflicting_gtng_attribute_raises(tmp_path):
    """If the same glacier carried different gtng_o1reg in two shards the
    attribute would be unusable as a key — the build must refuse."""
    _write_shard(
        tmp_path,
        13,
        [{"glac_id": "SPLIT", "gtng_o1reg": 13, "gtng_o2reg": "13-01",
          "db_area": 1.0, "centroid_lat": 40.0, "centroid_lon": 75.0}],
    )
    _write_shard(
        tmp_path,
        14,
        [{"glac_id": "SPLIT", "gtng_o1reg": 14, "gtng_o2reg": "14-01",
          "db_area": 1.0, "centroid_lat": 40.0, "centroid_lon": 75.0}],
    )
    with pytest.raises(ValueError, match="conflicting gtng_o1reg"):
        build_canonical_index(tmp_path, project_root=tmp_path, write=False)


def test_shard_members_partition_the_domain(synthetic_index):
    """Looping shards and filtering on shard_members visits every in-domain
    glacier exactly once and never an out-of-domain one."""
    seen: list[str] = []
    for qreg in (13, 14, 18):
        seen.extend(shard_members(qreg))
    assert sorted(seen) == ["ADJACENT", "CENTRAL", "HOMER", "KIWI"]
    assert "OUTSIDER" not in seen
    assert "HOMER" not in shard_members(13)  # only its home shard yields it


# ── deduplicate() (defects A and B) ──────────────────────────────────────────


def test_deduplicate_keeps_home_row_and_relabels(synthetic_index):
    """The home shard's *values* survive; the canonical labels overwrite
    whatever the frame carried (the defect-B repair)."""
    frame = pd.DataFrame(
        {
            "glac_id": ["HOMER", "HOMER", "CENTRAL", "OUTSIDER", "GHOST"],
            "region_id": [13, 14, 13, 18, 13],  # OUTSIDER mislabelled as 18
            "glacier_region": ["Central Asia"] * 5,  # stale labels everywhere
            "retreat_rate": [-0.111, -0.222, -0.033, -0.044, -0.055],
        }
    )
    out = deduplicate(frame, context="test")

    assert sorted(out["glac_id"]) == ["CENTRAL", "HOMER"]  # GHOST + OUTSIDER dropped
    homer = out.set_index("glac_id").loc["HOMER"]
    assert homer["retreat_rate"] == pytest.approx(-0.222)  # the region-14 row's value
    assert homer["region_id"] == 14
    assert homer["glacier_region"] == RGI_REGION_NAMES[14]
    central = out.set_index("glac_id").loc["CENTRAL"]
    assert central["glacier_region"] == RGI_REGION_NAMES[13]


def test_deduplicate_extra_keys_keeps_one_row_per_key(synthetic_index):
    """Long frames deduplicate on (glac_id, extra_keys), not glac_id alone."""
    frame = pd.DataFrame(
        {
            "glac_id": ["HOMER", "HOMER", "HOMER"],
            "region_id": [13, 14, 14],
            "period": ["2000-2010", "2000-2010", "2010-2020"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    out = deduplicate(frame, extra_keys=("period",), context="test")
    assert len(out) == 2
    kept = out.set_index("period")["value"]
    assert kept["2000-2010"] == pytest.approx(2.0)  # home row, not first row
    assert kept["2010-2020"] == pytest.approx(3.0)


def test_assert_unique_raises_with_sample(synthetic_index):
    clean = pd.DataFrame({"glac_id": ["A", "B"]})
    assert_unique(clean, context="test")  # no raise

    dirty = pd.DataFrame({"glac_id": ["A", "A", "B"]})
    with pytest.raises(AssertionError, match="duplicate rows"):
        assert_unique(dirty, context="test")


def test_region_consistency_guard(synthetic_index):
    """The direct defect-B test: label/id mismatch and domain escape raise."""
    good = pd.DataFrame(
        {"glac_id": ["A"], "region_id": [14], "glacier_region": [RGI_REGION_NAMES[14]]}
    )
    assert_region_consistent(good, context="test")  # no raise

    mislabelled = pd.DataFrame(
        {"glac_id": ["A"], "region_id": [14], "glacier_region": [RGI_REGION_NAMES[13]]}
    )
    with pytest.raises(AssertionError, match="defect B"):
        assert_region_consistent(mislabelled, context="test")

    stray = pd.DataFrame(
        {"glac_id": ["A"], "region_id": [19], "glacier_region": [RGI_REGION_NAMES[19]]}
    )
    with pytest.raises(AssertionError, match="outside the analysis domain"):
        assert_region_consistent(stray, context="test")


# ── RGI link (rule R4) ───────────────────────────────────────────────────────


@pytest.fixture
def rgi_fanout():
    """Reproduces the real G286287E46621S fan-out: six RGI polygons for one
    GLIMS id, largest 5.118 km2 — plus a 1:1 glacier and an exact-area tie."""
    return pd.DataFrame(
        {
            "GLIMSId": ["G286287E46621S"] * 6 + ["G042097E43196N", "TIED", "TIED"],
            "RGIId": [
                "RGI60-17.15816",
                "RGI60-17.15817",
                "RGI60-17.15818",
                "RGI60-17.15819",
                "RGI60-17.15820",
                "RGI60-17.15821",
                "RGI60-12.00001",
                "RGI60-13.00002",
                "RGI60-13.00001",
            ],
            "TerminusType": ["Land-terminating"] * 9,
            "Area": [5.118, 3.2, 1.1, 0.9, 0.4, 0.2, 2.5, 1.0, 1.0],
        }
    )


def test_resolve_rgi_link_is_one_to_one(rgi_fanout):
    picked = resolve_rgi_link(rgi_fanout)
    assert picked["GLIMSId"].is_unique
    assert len(picked) == 3

    by_glims = picked.set_index("GLIMSId")
    fanout = by_glims.loc["G286287E46621S"]
    assert fanout["RGIId"] == "RGI60-17.15816"  # largest Area of the six
    assert fanout["n_rgi_candidates"] == 6
    assert bool(fanout["rgi_link_ambiguous"])

    single = by_glims.loc["G042097E43196N"]
    assert single["n_rgi_candidates"] == 1
    assert not bool(single["rgi_link_ambiguous"])


def test_resolve_rgi_link_ties_break_lexicographically(rgi_fanout):
    picked = resolve_rgi_link(rgi_fanout).set_index("GLIMSId")
    assert picked.loc["TIED", "RGIId"] == "RGI60-13.00001"  # equal Area, lower id


def test_enrich_with_rgi_preserves_row_count(rgi_fanout):
    """The 1:many inventory must not fan our rows out (the wp8 1.98x bug)."""
    ours = pd.DataFrame(
        {
            "glac_id": ["G286287E46621S", "G042097E43196N", "UNMATCHED"],
            "retreat_rate": [-0.1, -0.2, -0.3],
        }
    )
    merged = enrich_with_rgi(ours, rgi_df=rgi_fanout)
    assert len(merged) == len(ours)
    by_id = merged.set_index("glac_id")
    assert by_id.loc["G286287E46621S", "rgi_id"] == "RGI60-17.15816"
    assert by_id.loc["G286287E46621S", "rgi_area_km2"] == pytest.approx(5.118)
    assert pd.isna(by_id.loc["UNMATCHED", "rgi_id"])


# ── wp26 neighbour concordance (defect C) ────────────────────────────────────


def test_neighbor_discordance_excludes_same_glacier():
    """Duplicate rows of a glacier sit at distance 0 with identical sign; they
    must not be counted as (always-concordant) neighbours of themselves."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        wp26 = importlib.import_module("wp26_neighbor_concordance")
    finally:
        sys.path.remove(str(SCRIPTS_DIR))

    # DUP twice at the same coordinates (sign +1), OPP ~1 km east (sign -1).
    glacier_id = np.array(["DUP", "DUP", "OPP"])
    region = np.array(["X", "X", "X"])
    lon = np.array([76.0, 76.0, 76.012])
    lat = np.array([35.0, 35.0, 35.0])
    sign = np.array([1, 1, -1])
    significant = np.array([True, True, True])

    result = wp26.compute_neighbor_discordance(
        glacier_id, region, lon, lat, sign, significant, k=5, radius_km=30.0
    )

    # Every glacier's only *distinct* neighbour carries the opposite sign, so
    # fraction_opposite is 1.0 everywhere. Counting the duplicate as its own
    # neighbour would have reported 0.5 for the DUP rows (the published 16%).
    dup_rows = result[result["glac_id"] == "DUP"]
    assert (dup_rows["fraction_opposite"] == 1.0).all()
    assert (dup_rows["n_significant_neighbors"] == 1).all()
    opp_row = result[result["glac_id"] == "OPP"].iloc[0]
    assert opp_row["fraction_opposite"] == 1.0


# ── Acceptance: frozen post-dedup headline (needs real pipeline outputs) ─────

_WALLTOWALL_JSON = PAPER_OUT_DIR / "wp8_hugonnet_walltowall.json"


@pytest.mark.skipif(
    not _WALLTOWALL_JSON.exists(),
    reason="requires full pipeline outputs (not shipped in CI)",
)
def test_walltowall_headline_frozen():
    """Freeze the corrected wall-to-wall coupling so silent regressions of the
    dedup (or a stale index) are caught the next time the suite runs."""
    stats = json.loads(_WALLTOWALL_JSON.read_text())
    assert stats["n_global"] == 18357
    assert stats["rho_delta_ar1"] == pytest.approx(0.0549, abs=1e-3)
    assert stats["rho_ar1_kendall_tau"] == pytest.approx(0.1114, abs=1e-3)
