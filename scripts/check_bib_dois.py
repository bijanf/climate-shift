"""Resolve every DOI in a BibTeX file and compare metadata with the entry.

Non-negotiable N-1 of the resubmission plan: the previous bibliography
carried two entries whose DOI pointed at a real paper with the wrong first
author. This script makes that class of error mechanically detectable.

For each entry with a ``doi`` field it queries the Crossref REST API and
reports:
  - UNRESOLVED    the DOI does not resolve
  - AUTHOR        the first author's family name differs from Crossref
  - YEAR          the year differs by more than one (online/print lag)
  - TITLE         title similarity below 0.75
  - OK            everything matches
Entries with no DOI (books, datasets) are listed for manual checking.

Usage:
    python scripts/check_bib_dois.py paper/references_sciadv.bib
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

CROSSREF = "https://api.crossref.org/works/"
MAILTO = "bijan.fallah01@gmail.com"
TITLE_FLOOR = 0.75


#: TeX accent commands — \"o, \'e, \~n, \c{c} … — dropped to their base letter
#: so that M{\"o}lg compares equal to Crossref's "Molg".
_TEX_ACCENT = re.compile(r"\\[\"'`^~=.uvHtcdbr]\s*\{?(\w)\}?")


def strip_tex(value: str) -> str:
    """Reduce a BibTeX field to comparable plain text."""
    value = _TEX_ACCENT.sub(r"\1", value)
    value = re.sub(r"[{}\\]", "", value)
    value = re.sub(r"\s+", " ", value)
    value = unicodedata.normalize("NFKD", value)
    return "".join(c for c in value if not unicodedata.combining(c)).strip()


def parse_bib(text: str) -> list[dict[str, str]]:
    """Split a .bib into entries with their fields (flat, no nesting)."""
    entries = []
    for match in re.finditer(r"@(\w+)\s*\{([^,]+),", text):
        kind, key = match.group(1).lower(), match.group(2).strip()
        start = match.end()
        depth, i = 1, match.start()
        # Walk from the opening brace to its match to bound the entry body.
        i = text.index("{", match.start())
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    body = text[start:j]
                    break
        else:
            body = text[start:]
        fields: dict[str, str] = {"__kind__": kind, "__key__": key}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            name = fm.group(1).lower()
            rest = body[fm.end():].lstrip()
            if not rest:
                continue
            if rest[0] == "{":
                depth = 0
                for j, ch in enumerate(rest):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            fields[name] = rest[1:j]
                            break
            else:
                fields[name] = rest.split(",", 1)[0].strip()
        entries.append(fields)
    return entries


def crossref(doi: str) -> dict | None:
    url = CROSSREF + urllib.parse.quote(doi) + f"?mailto={MAILTO}"
    req = urllib.request.Request(url, headers={"User-Agent": f"bibcheck ({MAILTO})"})
    try:
        with urllib.request.urlopen(req, timeout=30) as fh:
            return json.load(fh)["message"]
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError):
        return None


def first_family(entry: dict[str, str]) -> str:
    authors = strip_tex(entry.get("author", ""))
    if not authors:
        return ""
    first = authors.split(" and ")[0]
    if "," in first:
        return first.split(",")[0].strip().lower()
    return first.split()[-1].strip().lower()


def check(entry: dict[str, str]) -> tuple[str, str]:
    doi = entry.get("doi", "").strip()
    key = entry["__key__"]
    if not doi:
        return "NO-DOI", f"{key}: no DOI field (verify by hand)"

    meta = crossref(doi)
    if meta is None:
        return "UNRESOLVED", f"{key}: {doi} did not resolve"

    problems = []
    cr_authors = meta.get("author") or []
    cr_family = strip_tex(cr_authors[0].get("family", "")).lower() if cr_authors else ""
    bib_family = first_family(entry)
    if cr_family and bib_family and cr_family != bib_family:
        problems.append(f"AUTHOR bib={bib_family!r} crossref={cr_family!r}")

    cr_year = None
    for field in ("published-print", "published-online", "issued"):
        parts = (meta.get(field) or {}).get("date-parts") or []
        if parts and parts[0]:
            cr_year = parts[0][0]
            break
    bib_year = entry.get("year", "").strip()
    if cr_year and bib_year.isdigit() and abs(int(bib_year) - cr_year) > 1:
        problems.append(f"YEAR bib={bib_year} crossref={cr_year}")

    cr_title = strip_tex((meta.get("title") or [""])[0]).lower()
    bib_title = strip_tex(entry.get("title", "")).lower()
    if cr_title and bib_title:
        ratio = SequenceMatcher(None, cr_title, bib_title).ratio()
        if ratio < TITLE_FLOOR:
            problems.append(f"TITLE similarity {ratio:.2f}: crossref={cr_title!r}")

    if problems:
        return "MISMATCH", f"{key}: " + "; ".join(problems)
    return "OK", f"{key}: {doi}"


def main() -> int:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/references_sciadv.bib")
    entries = parse_bib(path.read_text())
    print(f"{path}: {len(entries)} entries\n")

    buckets: dict[str, list[str]] = {}
    for entry in entries:
        status, message = check(entry)
        buckets.setdefault(status, []).append(message)
        print(f"  [{status:<10}] {message}")
        time.sleep(0.2)  # be polite to Crossref

    print()
    for status in ("MISMATCH", "UNRESOLVED", "NO-DOI", "OK"):
        if status in buckets:
            print(f"{status}: {len(buckets[status])}")
    return 1 if buckets.get("MISMATCH") or buckets.get("UNRESOLVED") else 0


if __name__ == "__main__":
    sys.exit(main())
