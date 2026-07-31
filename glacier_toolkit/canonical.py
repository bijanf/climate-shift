#!/usr/bin/env python3
"""Canonical glacier identity, region assignment, and deduplication.

Why this module exists
----------------------
The global NDSI extraction queried GLIMS with **region bounding boxes**, not
RGI region polygons. Neighbouring glaciers therefore leak into adjacent
queries, and a glacier near a regional boundary is extracted once per box it
falls inside. Two independent defects follow:

**A — cross-region duplication.** ``G078122E32427N`` (RGI60-14.13879) appears
three times in the master table, once each under Central Asia (13), South Asia
West (14) and South Asia East (15). Derived tables that join two duplicated
frames multiply the inflation (``wp8_hugonnet_walltowall.csv`` is 1.98x).

**B — wrong region labels.** ``compute_glacier_climate_csd`` took
``glacier_region`` from a ``drop_duplicates(keep="first")`` lookup while
setting ``region_id`` from the loop counter, so the two disagreed on 29% of
rows. In the pre-fix tables "South Asia West" held 8 glaciers, "Iceland" did
not exist at all, and "Central Asia" carried 25,425 rows against a true unique
count of 10,239. Every per-region statistic was computed on mislabelled pools.

The fix
-------
GLIMS already stamps the GTN-G/RGI first-order region code on every polygon as
``gtng_o1reg``. Across all 16 area shards (75,995 glacier-shard pairs, 55,129
distinct glaciers) that attribute has **zero nulls, zero per-glacier
conflicts**, and reproduces RGI 6.0's own ``O1Region`` for 99.989% of the
glaciers where a cross-check is possible. Region assignment is therefore a
lookup against an authoritative attribute, not a heuristic — which is what
makes it defensible in one sentence to a referee.

Rules
-----
R1  Region := ``gtng_o1reg``; ``glacier_region`` := ``RGI_REGION_NAMES[...]``.
    Never taken from a summary join.
R2  Analysis domain := :data:`DOMAIN_REGIONS`. Regions 2, 9, 10 and 19 are
    excluded — see :data:`EXCLUDED_REGIONS` for the reason in each case.
R3  Keep the record computed from the glacier's *home shard*
    (``query_region == gtng_o1reg``). Not ``keep="first"``: 600 duplicated
    glaciers carry genuinely different values across copies because
    ``deduplicate_by_largest`` may select a different multi-temporal GLIMS
    polygon inside each bounding box. Glaciers with no home shard are kept
    from an adjacent one and flagged ``region_source="adjacent_query"``.
R4  ``glac_id`` is the analysis unit. The RGI join is a 1:1 decoration —
    largest ``Area``, ties broken lexicographically on ``RGIId``.

Usage
-----
    from glacier_toolkit.canonical import deduplicate, assert_unique

    df = deduplicate(pd.read_csv(path))
    assert_unique(df, context="my_analysis")

Build (or rebuild) the index::

    python -m glacier_toolkit.canonical --build
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable, Sequence
from functools import lru_cache
from pathlib import Path

import pandas as pd

from glacier_toolkit.acquire.glims_regions import RGI_REGION_NAMES
from glacier_toolkit.config import PAPER_OUT_DIR

__all__ = [
    "DOMAIN_REGIONS",
    "EXCLUDED_REGIONS",
    "INDEX_PATH",
    "INDEX_VERSION",
    "assert_region_consistent",
    "assert_unique",
    "build_canonical_index",
    "canonical_region",
    "deduplicate",
    "load_canonical_index",
    "region_labels",
    "resolve_rgi_link",
    "shard_members",
    "stamp_provenance",
]

# ── Constants ────────────────────────────────────────────────────────────────

INDEX_VERSION = "1.0"
INDEX_PATH = PAPER_OUT_DIR / "canonical_glacier_index.csv"

#: RGI first-order regions with a complete 40-year NDSI extraction.
DOMAIN_REGIONS: frozenset[int] = frozenset({1, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18})

#: Regions deliberately outside the analysis domain, with the reason. Glaciers
#: in these regions leak into neighbouring bounding-box queries and would
#: otherwise be reported as a biased edge sample of an unqueried region.
EXCLUDED_REGIONS: dict[int, str] = {
    2: "not queried (no area shard)",
    9: "incomplete extraction: global_areas_region_09.csv holds 3 of 40 years",
    10: "not queried (no area shard)",
    19: "not queried (no area shard)",
}

#: Columns read from each area shard when building the index.
_INDEX_SOURCE_COLS = [
    "glac_id",
    "gtng_o1reg",
    "gtng_o2reg",
    "db_area",
    "centroid_lat",
    "centroid_lon",
]

_RGI_STATS_REL = Path("glacier_data") / "hugonnet" / "rgi62_stats.csv"


# ── Index construction ───────────────────────────────────────────────────────


def _shard_region(path: Path) -> int:
    """Extract the query-region id encoded in an area-shard filename."""
    return int(path.stem.split("_")[-1])


def _scan_area_shards(paper_dir: Path) -> pd.DataFrame:
    """Collect (glac_id, gtng_o1reg, query_region, ...) from every area shard.

    Returns one row per (glacier, query region) pair, deduplicated over years.
    """
    shards = sorted(paper_dir.glob("global_areas_region_*.csv"))
    if not shards:
        raise FileNotFoundError(f"No global_areas_region_*.csv shards under {paper_dir}")

    frames: list[pd.DataFrame] = []
    for shard in shards:
        qreg = _shard_region(shard)
        part = pd.read_csv(shard, usecols=_INDEX_SOURCE_COLS, low_memory=False)
        part = part.drop_duplicates(subset="glac_id", keep="first")
        part["query_region"] = qreg
        frames.append(part)
        print(f"    shard {qreg:02d}: {len(part):>6,} glaciers")

    return pd.concat(frames, ignore_index=True)


def _assert_region_attribute_is_sound(pairs: pd.DataFrame) -> None:
    """Verify the two invariants that make ``gtng_o1reg`` usable as the key."""
    n_null = int(pairs["gtng_o1reg"].isna().sum())
    if n_null:
        raise ValueError(
            f"gtng_o1reg is null on {n_null} of {len(pairs)} glacier-shard pairs; "
            "the attribute cannot be used as the canonical region key."
        )

    conflicts = pairs.groupby("glac_id")["gtng_o1reg"].nunique()
    bad = conflicts[conflicts > 1]
    if len(bad):
        sample = ", ".join(map(str, bad.index[:5]))
        raise ValueError(
            f"{len(bad)} glaciers carry conflicting gtng_o1reg across shards "
            f"(e.g. {sample}); the attribute is not self-consistent."
        )


def resolve_rgi_link(
    rgi_stats: pd.DataFrame,
    *,
    glims_col: str = "GLIMSId",
    id_col: str = "RGIId",
    area_col: str = "Area",
) -> pd.DataFrame:
    """Collapse the 1:many GLIMS->RGI fan-out to exactly one RGI id (rule R4).

    Keeps the RGI polygon with the largest ``Area``; ties are broken
    lexicographically on ``RGIId`` so the choice is deterministic. Records
    ``n_rgi_candidates`` and ``rgi_link_ambiguous`` so the SI can report how
    many glaciers were affected (8, in the current inventory).
    """
    counts = rgi_stats.groupby(glims_col)[id_col].transform("size")
    ordered = rgi_stats.assign(_n_candidates=counts).sort_values(
        [glims_col, area_col, id_col], ascending=[True, False, True], kind="mergesort"
    )
    picked = ordered.drop_duplicates(subset=glims_col, keep="first").copy()
    picked["rgi_link_ambiguous"] = picked["_n_candidates"] > 1
    return picked.rename(columns={"_n_candidates": "n_rgi_candidates"})


def _attach_rgi(index: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    """Decorate the index with a 1:1 RGI link, if the inventory is available."""
    rgi_path = project_root / _RGI_STATS_REL
    if not rgi_path.exists():
        print(f"    RGI inventory not found at {rgi_path}; skipping RGI decoration")
        for col in ("rgi_id", "rgi_area_km2", "n_rgi_candidates", "rgi_link_ambiguous"):
            index[col] = pd.NA
        return index

    rgi = pd.read_csv(rgi_path, usecols=["RGIId", "GLIMSId", "Area", "O1Region"], low_memory=False)
    picked = resolve_rgi_link(rgi)
    n_fanout = int(picked["rgi_link_ambiguous"].sum())
    print(f"    RGI: {len(rgi):,} polygons -> {len(picked):,} GLIMS ids ({n_fanout} fan out)")

    merged = index.merge(
        picked[["GLIMSId", "RGIId", "Area", "O1Region", "n_rgi_candidates", "rgi_link_ambiguous"]],
        left_on="glac_id",
        right_on="GLIMSId",
        how="left",
    ).drop(columns=["GLIMSId"])

    return merged.rename(
        columns={"RGIId": "rgi_id", "Area": "rgi_area_km2", "O1Region": "rgi_o1region_reference"}
    )


def _index_checksum(index: pd.DataFrame) -> str:
    """Stable content hash over the (glacier -> region) mapping."""
    payload = (
        index[["glac_id", "rgi_o1_region"]]
        .sort_values("glac_id", kind="mergesort")
        .to_csv(index=False)
        .encode()
    )
    return hashlib.sha256(payload).hexdigest()[:16]


def build_canonical_index(
    paper_dir: Path | None = None,
    *,
    project_root: Path | None = None,
    write: bool = True,
) -> pd.DataFrame:
    """Build the canonical glacier index from the raw area shards.

    One row per globally unique ``glac_id``, carrying its authoritative region,
    whether a home shard exists, whether it falls inside the analysis domain,
    and a 1:1 RGI link.
    """
    paper_dir = paper_dir or PAPER_OUT_DIR
    project_root = project_root or PAPER_OUT_DIR.parent.parent

    print("  Scanning area shards...")
    pairs = _scan_area_shards(paper_dir)
    _assert_region_attribute_is_sound(pairs)
    print(f"    {len(pairs):,} glacier-shard pairs; {pairs['glac_id'].nunique():,} unique glaciers")

    pairs["_is_home"] = pairs["query_region"] == pairs["gtng_o1reg"]
    # Prefer the home shard; otherwise the lowest-numbered adjacent query.
    ordered = pairs.sort_values(
        ["glac_id", "_is_home", "query_region"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    index = ordered.drop_duplicates(subset="glac_id", keep="first").copy()

    index["rgi_o1_region"] = index["gtng_o1reg"].astype(int)
    index["glacier_region"] = index["rgi_o1_region"].map(RGI_REGION_NAMES)
    index["home_shard_available"] = index["_is_home"]
    # The single shard a producer should process this glacier from. Lets the
    # region loop skip non-home shards outright instead of computing HMA
    # glaciers three times and deduplicating afterwards.
    index["kept_query_region"] = index["query_region"].astype(int)
    index["region_source"] = index["_is_home"].map({True: "home_shard", False: "adjacent_query"})
    index["in_domain"] = index["rgi_o1_region"].isin(DOMAIN_REGIONS)

    index = _attach_rgi(index, project_root)

    index["index_version"] = INDEX_VERSION
    index["index_sha256"] = _index_checksum(index)

    keep = [
        "glac_id",
        "rgi_o1_region",
        "gtng_o2reg",
        "glacier_region",
        "home_shard_available",
        "kept_query_region",
        "region_source",
        "in_domain",
        "rgi_id",
        "n_rgi_candidates",
        "rgi_link_ambiguous",
        "rgi_area_km2",
        "centroid_lat",
        "centroid_lon",
        "db_area",
        "index_version",
        "index_sha256",
    ]
    index = index[[c for c in keep if c in index.columns]].sort_values(
        "glac_id", kind="mergesort", ignore_index=True
    )

    n_domain = int(index["in_domain"].sum())
    n_adjacent = int((index["region_source"] == "adjacent_query").sum())
    print(f"\n  Canonical index: {len(index):,} glaciers, {n_domain:,} in domain")
    print(f"    {n_adjacent} glaciers have no home shard (kept from an adjacent query)")
    for rid, reason in sorted(EXCLUDED_REGIONS.items()):
        n_out = int((index["rgi_o1_region"] == rid).sum())
        if n_out:
            print(f"    excluded region {rid:>2} ({RGI_REGION_NAMES[rid]}): {n_out:,} - {reason}")

    if write:
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        index.to_csv(INDEX_PATH, index=False)
        print(f"\n  Wrote {INDEX_PATH} (sha256 {index['index_sha256'].iloc[0]})")

    return index


# ── Index access ─────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def load_canonical_index() -> pd.DataFrame:
    """Load the canonical index, building it on first use if absent."""
    if not INDEX_PATH.exists():
        print(f"  Canonical index missing at {INDEX_PATH}; building it now.")
        return build_canonical_index()
    return pd.read_csv(INDEX_PATH, low_memory=False)


def canonical_region(glac_ids: Iterable[str]) -> pd.Series:
    """Map glacier ids to their canonical RGI first-order region code."""
    index = load_canonical_index().set_index("glac_id")["rgi_o1_region"]
    return pd.Series(list(glac_ids), name="rgi_o1_region").map(index)


def shard_members(query_region: int, *, in_domain_only: bool = True) -> set[str]:
    """Glaciers a producer should process when reading area shard ``query_region``.

    Every in-domain glacier belongs to exactly one shard, so looping over the
    shards and filtering on this set visits each glacier once. That is both the
    fix for defect A and a ~30% saving on the per-glacier CSD pass, which would
    otherwise recompute every High Mountain Asia boundary glacier three times.
    """
    index = load_canonical_index()
    sel = index["kept_query_region"] == int(query_region)
    if in_domain_only:
        sel &= index["in_domain"].astype(bool)
    return set(index.loc[sel, "glac_id"])


def region_labels() -> pd.DataFrame:
    """``glac_id -> (region_id, glacier_region)`` lookup for producers (rule R1)."""
    index = load_canonical_index()
    return index[["glac_id", "rgi_o1_region", "glacier_region"]].rename(
        columns={"rgi_o1_region": "region_id"}
    )


# ── Deduplication ────────────────────────────────────────────────────────────


def assert_unique(
    df: pd.DataFrame,
    keys: Sequence[str] = ("glac_id",),
    context: str = "",
) -> None:
    """Raise if ``df`` carries duplicate rows on ``keys``.

    Call this at the top of every consumer and immediately before every
    ``to_csv``. The error message carries a sample of the offending ids so the
    failure is diagnosable without re-reading the frame.
    """
    present = [k for k in keys if k in df.columns]
    if not present:
        return

    dup_mask = df.duplicated(subset=present, keep=False)
    n_dup = int(dup_mask.sum())
    if not n_dup:
        return

    sample = df.loc[dup_mask, present].head(6).to_dict("records")
    where = f" in {context}" if context else ""
    raise AssertionError(
        f"{n_dup:,} duplicate rows on {tuple(present)}{where} "
        f"({df[present[0]].nunique():,} unique vs {len(df):,} rows). Sample: {sample}. "
        "Apply glacier_toolkit.canonical.deduplicate() before writing."
    )


def deduplicate(
    df: pd.DataFrame,
    *,
    id_col: str = "glac_id",
    region_col: str = "region_id",
    extra_keys: Sequence[str] = (),
    restrict_to_domain: bool = True,
    relabel_region: bool = True,
    context: str = "",
) -> pd.DataFrame:
    """Apply rules R1-R3: one row per glacier, correctly labelled and in domain.

    Parameters
    ----------
    df
        Any frame carrying ``id_col``. If it also carries ``region_col``, that
        column is treated as the *query* region and used to identify the home
        shard (rule R3) before being overwritten with the canonical value.
    extra_keys
        Additional key columns for long frames, e.g. ``("year",)`` for
        per-glacier-per-year tables or ``("period",)`` for Hugonnet epochs.
    restrict_to_domain
        Drop glaciers outside :data:`DOMAIN_REGIONS` (rule R2).
    relabel_region
        Overwrite ``region_id`` and ``glacier_region`` from the index (rule R1).
        This is what repairs defect B.
    """
    if id_col not in df.columns:
        raise KeyError(f"deduplicate() needs column {id_col!r}; got {list(df.columns)[:12]}")

    index = load_canonical_index()
    # Private names so the merge cannot collide with a stale `glacier_region`
    # already on `df` — that collision silently preserved the wrong label.
    lookup = index[["glac_id", "rgi_o1_region", "glacier_region", "region_source"]].rename(
        columns={
            "glac_id": id_col,
            "rgi_o1_region": "_canon_region_id",
            "glacier_region": "_canon_region_name",
            "region_source": "_canon_region_source",
        }
    )
    lookup["_canon_in_domain"] = index["rgi_o1_region"].isin(DOMAIN_REGIONS).to_numpy()

    out = df.merge(lookup, on=id_col, how="left")

    n_unknown = int(out["_canon_region_id"].isna().sum())
    if n_unknown:
        print(
            f"    [dedup{' ' + context if context else ''}] {n_unknown:,} rows have no canonical "
            "index entry and are dropped"
        )
        out = out[out["_canon_region_id"].notna()].copy()

    if restrict_to_domain:
        n_before = len(out)
        out = out[out["_canon_in_domain"].astype(bool)].copy()
        if len(out) != n_before:
            print(
                f"    [dedup{' ' + context if context else ''}] dropped "
                f"{n_before - len(out):,} rows outside the analysis domain"
            )

    # Rule R3: prefer the row produced by the glacier's home shard.
    if region_col in out.columns:
        same = pd.to_numeric(out[region_col], errors="coerce") == out["_canon_region_id"]
        out["_is_home"] = same.fillna(False).astype(bool)
    else:
        out["_is_home"] = True

    keys = [id_col, *[k for k in extra_keys if k in out.columns]]
    out = out.sort_values(
        [*keys, "_is_home"], ascending=[*([True] * len(keys)), False], kind="mergesort"
    )
    out = out.drop_duplicates(subset=keys, keep="first").drop(columns=["_is_home"])

    # Rule R1: the canonical labels win, unconditionally. This is the repair for
    # defect B, so both columns are overwritten together and never independently.
    if relabel_region:
        out[region_col] = out["_canon_region_id"].astype(int)
        out["glacier_region"] = out["_canon_region_name"]
        out["region_source"] = out["_canon_region_source"]

    out = out.drop(columns=[c for c in out.columns if c.startswith("_canon_")])
    out = out.reset_index(drop=True)
    if relabel_region:
        assert_region_consistent(out, region_col=region_col, context=context)
    return out


def assert_region_consistent(
    df: pd.DataFrame,
    *,
    region_col: str = "region_id",
    context: str = "",
) -> None:
    """Raise if ``region_col`` and ``glacier_region`` disagree, or leave the domain.

    This is the direct test for defect B. It failed on 14,458 of 50,088 rows of
    the pre-fix ``glacier_resilience_metrics.csv``.
    """
    if region_col not in df.columns:
        return
    where = f" in {context}" if context else ""

    stray = (
        set(pd.to_numeric(df[region_col], errors="coerce").dropna().astype(int)) - DOMAIN_REGIONS
    )
    if stray:
        raise AssertionError(f"regions outside the analysis domain{where}: {sorted(stray)}")

    if "glacier_region" not in df.columns:
        return
    expected = pd.to_numeric(df[region_col], errors="coerce").map(RGI_REGION_NAMES)
    bad = df["glacier_region"].astype(str) != expected.astype(str)
    n_bad = int(bad.sum())
    if n_bad:
        sample = (
            df.loc[bad, [region_col, "glacier_region"]].drop_duplicates().head(5).to_dict("records")
        )
        raise AssertionError(
            f"{n_bad:,} rows{where} have glacier_region inconsistent with {region_col} "
            f"(defect B). Sample: {sample}"
        )


def stamp_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the index version and checksum so derived tables are traceable."""
    index = load_canonical_index()
    out = df.copy()
    out["index_version"] = INDEX_VERSION
    out["index_sha256"] = index["index_sha256"].iloc[0] if len(index) else ""
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true", help="Rebuild the canonical index")
    parser.add_argument("--summary", action="store_true", help="Print per-region counts")
    args = parser.parse_args()

    index = build_canonical_index() if args.build else load_canonical_index()

    if args.summary or not args.build:
        domain = index[index["in_domain"].astype(bool)]
        counts = domain.groupby(["rgi_o1_region", "glacier_region"]).size()
        print(f"\n  In-domain glaciers by region ({len(domain):,} total):\n")
        for (rid, name), n in counts.items():
            print(f"    {rid:>2}  {name:<28} {n:>7,}")


if __name__ == "__main__":
    main()
