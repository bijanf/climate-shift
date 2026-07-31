#!/usr/bin/env python3
"""Audit every statistic that moved when the canonical dedup was applied.

Read-only diff of the pre-dedup snapshot (``paper_prededup_2026-07-28``)
against the current ``glacier_outputs/paper`` tree:

  - every numeric leaf of every JSON summary present in both trees
    (nested dicts flattened; per-region lists keyed by region name, not
    position, so a changed region set still lines up);
  - row counts, unique-glacier counts, and per-region glacier counts for
    every CSV present in both trees.

One output row per (table, statistic) with old, new, delta, delta_pct and
three referee-facing booleans:

  flips_sign            old and new have opposite sign
  crosses_significance  a p-like statistic crosses alpha = 0.05
  crosses_effect_floor  a correlation-like statistic crosses |rho| = 0.15
                        (the wp9 classification floor)

Writes glacier_outputs/paper/dedup_audit.csv — the source table for SI §N1.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift")
SNAPSHOT = ROOT / "glacier_outputs" / "paper_prededup_2026-07-28"
CURRENT = ROOT / "glacier_outputs" / "paper"
OUT_CSV = CURRENT / "dedup_audit.csv"

ALPHA = 0.05
EFFECT_FLOOR = 0.15
MAX_CSV_BYTES = 200_000_000

#: Files that exist on one side by construction, not because of the dedup.
SKIP_NAMES = re.compile(
    r"global_areas_region_|canonical_glacier_index|dedup_audit|precheck_size_normalisation"
)

_P_TOKENS = {"p", "pval", "pvalue"}
_EFFECT_TOKENS = {"rho", "tau", "r", "corr", "spearman", "pearson"}


def _tokens(statistic: str) -> set[str]:
    leaf = statistic.split(".")[-1]
    leaf = re.sub(r"\[.*?\]", "", leaf)
    return set(leaf.lower().replace("-", "_").split("_"))


def _is_p_like(statistic: str) -> bool:
    return bool(_tokens(statistic) & _P_TOKENS) or "p_value" in statistic


def _is_effect_like(statistic: str) -> bool:
    return bool(_tokens(statistic) & _EFFECT_TOKENS)


def _flatten(obj: Any, prefix: str = "") -> dict[str, float]:
    """Numeric leaves of a JSON document as {dotted.path: value}."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(_flatten(val, path))
    elif isinstance(obj, list):
        # Lists of per-region records are keyed by the region name so the
        # comparison survives a changed region set; other lists by position.
        for pos, item in enumerate(obj[:500]):
            key = None
            if isinstance(item, dict):
                for candidate in ("region", "glacier_region", "family", "metric"):
                    if isinstance(item.get(candidate), str):
                        key = item[candidate]
                        break
            label = key if key is not None else str(pos)
            out.update(_flatten(item, f"{prefix}[{label}]"))
    elif isinstance(obj, (bool, int, float)):
        out[prefix] = float(obj)
    return out


def _json_stats(path: Path) -> dict[str, float]:
    try:
        return _flatten(json.loads(path.read_text()))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"  ! unreadable JSON {path.name}: {exc}")
        return {}


def _csv_stats(path: Path) -> dict[str, float]:
    """Row count, unique glaciers, and per-region glacier counts."""
    stats: dict[str, float] = {}
    if path.stat().st_size > MAX_CSV_BYTES:
        with open(path, "rb") as fh:
            stats["n_rows"] = float(sum(1 for _ in fh) - 1)
        return stats

    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in ("glac_id", "glacier_region", "region") if c in header]
    if usecols:
        df = pd.read_csv(path, usecols=usecols, low_memory=False)
    else:
        df = pd.read_csv(path, usecols=[header[0]], low_memory=False)
    stats["n_rows"] = float(len(df))

    if "glac_id" in df.columns:
        stats["n_unique_glac_id"] = float(df["glac_id"].nunique())
        region_col = next((c for c in ("glacier_region", "region") if c in df.columns), None)
        if region_col:
            per_region = df.groupby(region_col)["glac_id"].nunique()
            for region, n in per_region.items():
                stats[f"n_glaciers[{region}]"] = float(n)
    return stats


def _collect(tree: Path) -> dict[str, dict[str, float]]:
    tables: dict[str, dict[str, float]] = {}
    for path in sorted(tree.rglob("*")):
        if path.suffix not in {".json", ".csv"} or SKIP_NAMES.search(path.name):
            continue
        rel = str(path.relative_to(tree))
        tables[rel] = _json_stats(path) if path.suffix == ".json" else _csv_stats(path)
    return tables


def main() -> None:
    if not SNAPSHOT.exists():
        raise FileNotFoundError(f"Pre-dedup snapshot not found: {SNAPSHOT}")

    print(f"Scanning snapshot  {SNAPSHOT.name} ...")
    old_tables = _collect(SNAPSHOT)
    print(f"Scanning current   {CURRENT.name} ...")
    new_tables = _collect(CURRENT)

    rows: list[dict[str, Any]] = []
    for table in sorted(set(old_tables) | set(new_tables)):
        old_stats = old_tables.get(table)
        new_stats = new_tables.get(table)
        if old_stats is None or new_stats is None:
            rows.append(
                {
                    "table": table,
                    "statistic": "(table only in "
                    + ("current tree)" if old_stats is None else "snapshot)"),
                    "old": math.nan,
                    "new": math.nan,
                    "delta": math.nan,
                    "delta_pct": math.nan,
                    "flips_sign": False,
                    "crosses_significance": False,
                    "crosses_effect_floor": False,
                }
            )
            continue

        for statistic in sorted(set(old_stats) | set(new_stats)):
            old = old_stats.get(statistic, math.nan)
            new = new_stats.get(statistic, math.nan)
            delta = new - old
            delta_pct = 100.0 * delta / abs(old) if old not in (0.0,) else math.nan
            both = not (math.isnan(old) or math.isnan(new))
            rows.append(
                {
                    "table": table,
                    "statistic": statistic,
                    "old": old,
                    "new": new,
                    "delta": delta,
                    "delta_pct": delta_pct,
                    "flips_sign": both and old * new < 0,
                    "crosses_significance": both
                    and _is_p_like(statistic)
                    and (old < ALPHA) != (new < ALPHA),
                    "crosses_effect_floor": both
                    and _is_effect_like(statistic)
                    and (abs(old) >= EFFECT_FLOOR) != (abs(new) >= EFFECT_FLOOR),
                }
            )

    audit = pd.DataFrame(rows)
    audit["consequential"] = (
        audit["flips_sign"] | audit["crosses_significance"] | audit["crosses_effect_floor"]
    )
    audit = audit.sort_values(
        ["consequential", "table", "statistic"], ascending=[False, True, True]
    ).reset_index(drop=True)
    audit.to_csv(OUT_CSV, index=False)

    n_conseq = int(audit["consequential"].sum())
    print(f"\n{len(audit):,} (table, statistic) pairs compared -> {OUT_CSV}")
    print(f"{n_conseq} consequential changes (sign flip / alpha crossing / floor crossing):\n")
    show = audit[audit["consequential"]]
    for _, row in show.head(40).iterrows():
        kinds = [
            label
            for flag, label in [
                (row["flips_sign"], "SIGN"),
                (row["crosses_significance"], "ALPHA"),
                (row["crosses_effect_floor"], "FLOOR"),
            ]
            if flag
        ]
        print(
            f"  {','.join(kinds):>10}  {row['table']}  {row['statistic']}  "
            f"{row['old']:+.4g} -> {row['new']:+.4g}"
        )
    if len(show) > 40:
        print(f"  ... and {len(show) - 40} more (see CSV)")


if __name__ == "__main__":
    main()
