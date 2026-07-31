"""Independently verify every DOI proposed for citation gap GAP2_proxy_literature.

Stage-A gate. A previous agent proposed 29 references (19 tagged GAP 2 -- the
remote-sensing proxy literature the manuscript argues with -- and 10 tagged
GAP 4 -- the applied/downstream literature). This script re-verifies all of
them from scratch against Crossref and keeps only the survivors.

Nothing bibliographic is trusted from the proposing agent. The ONLY things
hard-coded per candidate are

  * the DOI string,
  * the CLAIM the proposer made about it (first author / year / title), which
    is what we are testing, and
  * human-written prose (which manuscript line it supports, tier, gap).

Author list, journal, volume, pages and the authoritative title/year come
from api.crossref.org at run time and are written to the JSON and the .bib
verbatim (modulo TeX escaping).

Acceptance rule -- identical to scripts/check_bib_dois.py, which is the
repository's existing bibliography gate:
  UNRESOLVED  DOI does not resolve                       -> REJECT
  AUTHOR      Crossref first-author family != claimed    -> REJECT
  YEAR        |claimed - crossref| > 1                    -> REJECT
  TITLE       SequenceMatcher ratio < 0.75               -> REJECT
  otherwise                                              -> ACCEPT

Outputs:
  glacier_outputs/stage_a/a4_1_verify_gap2_dois.json
  paper/review/bib_candidates_GAP2_proxy_literature.bib   (survivors only)

Usage:
    python scripts/stage_a/a4_1_verify_gap2_dois.py
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

# Reuse the repository's own comparison logic and tolerances verbatim.
from check_bib_dois import TITLE_FLOOR, parse_bib, strip_tex  # noqa: E402

CROSSREF_WORK = "https://api.crossref.org/works/"
CROSSREF_QUERY = "https://api.crossref.org/works"
MAILTO = "bijan.fallah01@gmail.com"
UA = f"stage-a-bibcheck ({MAILTO})"

OUT_JSON = REPO / "glacier_outputs" / "stage_a" / "a4_1_verify_gap2_dois.json"
OUT_BIB = REPO / "paper" / "review" / "bib_candidates_GAP2_proxy_literature.bib"
MAIN_TEX = REPO / "paper" / "main_sciadv.tex"
SI_TEX = REPO / "paper" / "SI_sciadv.tex"
EXISTING_BIB = REPO / "paper" / "references_sciadv.bib"

# --------------------------------------------------------------------------
# The proposed candidates. doi + the proposer's CLAIM (what we are testing)
# + human rationale. No other bibliographic data is hard-coded.
# --------------------------------------------------------------------------
CANDIDATES: list[dict] = [
    dict(bibkey="bamber2007", gap="2", tier=1,
         doi="10.1016/j.gloplacha.2006.11.031",
         claim_first_author="Bamber", claim_year="2007",
         claim_title="A review of remote sensing methods for glacier mass balance determination",
         claim_venue="Global and Planetary Change 59, 138-148",
         which_claim="main:69-76 'Planform area is the only glacier state variable observable annually, globally, and across four decades from space'; main:90-95 'What has been missing is a quantitative, glacier-by-glacier answer at the global scale'."),
    dict(bibkey="berthier2023", gap="2", tier=1,
         doi="10.1088/1361-6633/acaf8e",
         claim_first_author="Berthier", claim_year="2023",
         claim_title="Measuring glacier mass changes from space---a review",
         claim_venue="Reports on Progress in Physics 86, 036801",
         which_claim="main:97-110 'a single homogeneous measurement system'; main:300-313 'annual or biennial region-wide geodetic differencing as the backbone'."),
    dict(bibkey="banerjee2023", gap="2", tier=1,
         doi="10.1017/jog.2022.89",
         claim_first_author="Banerjee", claim_year="2023",
         claim_title="Disaggregating geodetic glacier mass balance to annual scale using remote-sensing proxies",
         claim_venue="Journal of Glaciology 69, 683-692",
         which_claim="main:97-110; main:393-409 (Methods, mass-balance matching); main:334-337 on preferring decadal geodetic anchors over the Dussaillant annual series."),
    dict(bibkey="rabatel2005", gap="2", tier=1,
         doi="10.3189/172756505781829106",
         claim_first_author="Rabatel", claim_year="2005",
         claim_title="Using remote-sensing data to determine equilibrium-line altitude and mass-balance time series: validation on three French glaciers, 1994-2002",
         claim_venue="Journal of Glaciology 51, 539-546",
         which_claim="main:154-176 'raises the explained variance only to R^2 = 0.144'; 'Area monitoring is an ordinal, not a metric, instrument.'"),
    dict(bibkey="davaze2020", gap="2", tier=1,
         doi="10.3389/feart.2020.00149",
         claim_first_author="Davaze", claim_year="2020",
         claim_title="Region-Wide Annual Glacier Surface Mass Balance for the European Alps From 2000 to 2016",
         claim_venue="Frontiers in Earth Science 8, article 149",
         which_claim="main:154-176 (skill of a satellite proxy for specific mass balance); main:276-279 (Central Europe blind fraction 75%); main:300-313 'Uses that require magnitude'."),
    dict(bibkey="florentine2023", gap="2", tier=1,
         doi="10.1017/jog.2023.86",
         claim_first_author="Florentine", claim_year="2023",
         claim_title="How to handle glacier area change in geodetic mass balance",
         claim_venue="Journal of Glaciology 69, 2169-2175",
         which_claim="main:393-409 (Methods, size normalisation) 'The reference area is the only admissible denominator'."),
    dict(bibkey="farinotti2013", gap="2", tier=1,
         doi="10.5194/tc-7-1707-2013",
         claim_first_author="Farinotti", claim_year="2013",
         claim_title="An upper-bound estimate for the accuracy of glacier volume-area scaling",
         claim_venue="The Cryosphere 7, 1707-1720",
         which_claim="main:154-176 'Five sixths of the variance in specific mass balance is unavailable to the area record under any functional form'; main:429-443 'mean thickness from volume-area scaling'."),
    dict(bibkey="bahr2015", gap="2", tier=1,
         doi="10.1002/2014RG000470",
         claim_first_author="Bahr", claim_year="2015",
         claim_title="A review of volume-area scaling of glaciers",
         claim_venue="Reviews of Geophysics 53, 95-140",
         which_claim="main:429-443 'mean thickness from volume-area scaling \\citep{bahr1997}'; main:154-176."),
    dict(bibkey="hoelzle2003", gap="2", tier=1,
         doi="10.1016/S0921-8181(02)00223-0",
         claim_first_author="Hoelzle", claim_year="2003",
         claim_title="Secular glacier mass balances derived from cumulative glacier length changes",
         claim_venue="Global and Planetary Change 36, 295-306",
         which_claim="main:90-95 'how much of the variance in mass loss does the area record actually carry'."),
    dict(bibkey="scherler2011", gap="2", tier=1,
         doi="10.1038/ngeo1068",
         claim_first_author="Scherler", claim_year="2011",
         claim_title="Spatially variable response of Himalayan glaciers to climate change affected by debris cover",
         claim_venue="Nature Geoscience 4, 156-159",
         which_claim="main:269-284 (R5) 'losing mass by thinning within stable outlines'; main:326-333 'debris-covered tongues are systematically under-detected'."),
    dict(bibkey="elsberg2001", gap="2", tier=2,
         doi="10.3189/172756501781831783",
         claim_first_author="Elsberg", claim_year="2001",
         claim_title="Quantifying the effects of climate and surface change on glacier mass balance",
         claim_venue="Journal of Glaciology 47, 649-658",
         which_claim="main:393-409 (Methods); main:154-176 and main:177-184 'two unrelated measurement systems agree on the ordering'."),
    dict(bibkey="braithwaite1984", gap="2", tier=2,
         doi="10.3189/S0022143000006237",
         claim_first_author="Braithwaite", claim_year="1984",
         claim_title="Can the Mass Balance of a Glacier be Estimated from its Equilibrium-Line Altitude?",
         claim_venue="Journal of Glaciology 30, 364-368",
         which_claim="main:154-176 'the magnitude of its mass loss cannot usefully be read off its area trend'."),
    dict(bibkey="barandun2018", gap="2", tier=2,
         doi="10.5194/tc-12-1899-2018",
         claim_first_author="Barandun", claim_year="2018",
         claim_title="Multi-decadal mass balance series of three Kyrgyz glaciers inferred from modelling constrained with repeated snow line observations",
         claim_venue="The Cryosphere 12, 1899-1919",
         which_claim="main:97-110; main:154-176; main:276-279 (blind fraction in Central and South Asia)."),
    dict(bibkey="zemp2013", gap="2", tier=2,
         doi="10.5194/tc-7-1227-2013",
         claim_first_author="Zemp", claim_year="2013",
         claim_title="Reanalysing glacier mass balance measurement series",
         claim_venue="The Cryosphere 7, 1227-1245",
         which_claim="main:445-462 (Statistical conventions); main:393-409 (matching a satellite series to a geodetic series)."),
    dict(bibkey="haeberli1995", gap="2", tier=2,
         doi="10.3189/S0260305500015834",
         claim_first_author="Haeberli", claim_year="1995",
         claim_title="Application of inventory data for estimating characteristics of and regional climate-change effects on mountain glaciers: a pilot study with the European Alps",
         claim_venue="Annals of Glaciology 21, 206-212",
         which_claim="main:90-95; main:236-254 (R4 response times); main:429-443 (Methods, response time and admissibility)."),
    dict(bibkey="zemp2015", gap="2", tier=2,
         doi="10.3189/2015JoG15J017",
         claim_first_author="Zemp", claim_year="2015",
         claim_title="Historically unprecedented global glacier decline in the early 21st century",
         claim_venue="Journal of Glaciology 61, 745-762",
         which_claim="main:69-76 'It anchors global glacier inventories, underlies regional change assessments'; main:300-313."),
    dict(bibkey="paul2015", gap="2", tier=2,
         doi="10.1016/j.rse.2013.07.043",
         claim_first_author="Paul", claim_year="2015",
         claim_title="The glaciers climate change initiative: Methods for creating glacier area, elevation change and velocity products",
         claim_venue="Remote Sensing of Environment 162, 408-426",
         which_claim="main:42-44 / main:69-76 'Global glacier monitoring increasingly treats satellite-derived planform area as a proxy for glacier state ... It anchors global glacier inventories'."),
    dict(bibkey="huss2012", gap="2", tier=3,
         doi="10.3189/2012JoG11J216",
         claim_first_author="Huss", claim_year="2012",
         claim_title="Conventional versus reference-surface mass balance",
         claim_venue="Journal of Glaciology 58, 278-286",
         which_claim="main:393-409 (Methods); main:154-176 (how much of the area-mass association could be definitional)."),
    dict(bibkey="racoviteanu2008", gap="2", tier=3,
         doi="10.3390/s8053355",
         claim_first_author="Racoviteanu", claim_year="2008",
         claim_title="Optical Remote Sensing of Glacier Characteristics: A Review with Focus on the Himalaya",
         claim_venue="Sensors 8, 3355-3383",
         which_claim="main:377-391 (Methods, NDSI classification); main:326-333 'debris-covered tongues are systematically under-detected'."),
    dict(bibkey="immerzeel2020", gap="4", tier=1,
         doi="10.1038/s41586-019-1822-y",
         claim_first_author="Immerzeel", claim_year="2020",
         claim_title="Importance and vulnerability of the world's water towers",
         claim_venue="Nature 577, 364-369",
         which_claim="main:300-313 'water-resource projection'; main:276-284 'the most societally exposed mountain ranges'."),
    dict(bibkey="huss2018", gap="4", tier=1,
         doi="10.1038/s41558-017-0049-x",
         claim_first_author="Huss", claim_year="2018",
         claim_title="Global-scale hydrological response to future glacier mass loss",
         claim_venue="Nature Climate Change 8, 135-140",
         which_claim="main:300-313 'water-resource projection'; main:269-284 (R5, the consequence of a 25% blind fraction)."),
    dict(bibkey="rounce2023", gap="4", tier=1,
         doi="10.1126/science.abo1324",
         claim_first_author="Rounce", claim_year="2023",
         claim_title="Global glacier change in the 21st century: Every increase in temperature matters",
         claim_venue="Science 379, 78-83",
         which_claim="main:300-313 'Uses that require magnitude'; main:298 'Three practical conclusions follow.'"),
    dict(bibkey="zemp2019", gap="4", tier=1,
         doi="10.1038/s41586-019-1071-0",
         claim_first_author="Zemp", claim_year="2019",
         claim_title="Global glacier mass changes and their contributions to sea-level rise from 1961 to 2016",
         claim_venue="Nature 568, 382-386",
         which_claim="main:300-313 'sea-level attribution'; main:97-110."),
    dict(bibkey="glambie2025", gap="4", tier=1,
         doi="10.1038/s41586-024-08545-z",
         claim_first_author="The GlaMBIE Team", claim_year="2025",
         claim_title="Community estimate of global glacier mass changes from 2000 to 2023",
         claim_venue="Nature 639, 382-388",
         which_claim="main:300-313 'A monitoring system fit for those purposes must be referenced to mass'; main:97-110."),
    dict(bibkey="farinotti2019", gap="2+4", tier=1,
         doi="10.1038/s41561-019-0300-3",
         claim_first_author="Farinotti", claim_year="2019",
         claim_title="A consensus estimate for the ice thickness distribution of all glaciers on Earth",
         claim_venue="Nature Geoscience 12, 168-173",
         which_claim="main:300-313 'hazard assessment tied to mass thresholds'; main:429-443 (thickness from volume-area scaling)."),
    dict(bibkey="taylor2023", gap="4", tier=1,
         doi="10.1038/s41467-023-36033-x",
         claim_first_author="Taylor", claim_year="2023",
         claim_title="Glacial lake outburst floods threaten millions globally",
         claim_venue="Nature Communications 14, article 487",
         which_claim="main:300-313 'hazard assessment tied to mass thresholds'; main:280-284 'the Alps, much of the Himalaya, the Patagonian icefields' margins'."),
    dict(bibkey="kaser2010", gap="4", tier=2,
         doi="10.1073/pnas.1008162107",
         claim_first_author="Kaser", claim_year="2010",
         claim_title="Contribution potential of glaciers to water availability in different climate regimes",
         claim_venue="Proceedings of the National Academy of Sciences 107, 20223-20227",
         which_claim="main:300-313 'water-resource projection'; main:225-234 (the tropical/Low-Latitudes result)."),
    dict(bibkey="pritchard2019", gap="4", tier=2,
         doi="10.1038/s41586-019-1240-1",
         claim_first_author="Pritchard", claim_year="2019",
         claim_title="Asia's shrinking glaciers protect large populations from drought stress",
         claim_venue="Nature 569, 649-654",
         which_claim="main:300-313; main:276-279 '59% in South Asia East'."),
    dict(bibkey="shugar2020", gap="4", tier=2,
         doi="10.1038/s41558-020-0855-4",
         claim_first_author="Shugar", claim_year="2020",
         claim_title="Rapid worldwide growth of glacial lakes since 1990",
         claim_venue="Nature Climate Change 10, 939-945",
         which_claim="main:300-313 'hazard assessment tied to mass thresholds'; main:69-76 (satellite planform area as the operational observable)."),
]

# Candidate the proposing agent flagged as having NO DOI. One genuine Crossref
# bibliographic-query attempt is made for it; if that fails it is rejected with
# every bibliographic detail preserved for manual entry.
NO_DOI_CANDIDATES: list[dict] = [
    dict(
        bibkey="cogley2011",
        gap="2",
        claim_first_author="Cogley",
        claim_year="2011",
        claim_title="Glossary of Glacier Mass Balance and Related Terms",
        claim_venue="IHP-VII Technical Documents in Hydrology No. 86, IACS Contribution No. 2, UNESCO-IHP, Paris",
        claim_authors="Cogley, J. G. and Hock, R. and Rasmussen, L. A. and Arendt, A. A. and Bauder, A. and Braithwaite, R. J. and Jansson, P. and Kaser, G. and Moller, M. and Nicholson, L. and Zemp, M.",
        which_claim="main:393-409 (Methods) -- the community definitional authority for how glacier area enters mass-balance quantities.",
        query="Glossary of Glacier Mass Balance and Related Terms",
    ),
]


# --------------------------------------------------------------------------
# Crossref access
# --------------------------------------------------------------------------
def _get(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as fh:
                return json.load(fh)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(2 * (attempt + 1))
    return None


def crossref_work(doi: str) -> dict | None:
    payload = _get(CROSSREF_WORK + urllib.parse.quote(doi) + f"?mailto={MAILTO}")
    if payload is None:
        return None
    return payload.get("message")


def crossref_bibliographic(query: str, rows: int = 5) -> list[dict]:
    params = urllib.parse.urlencode(
        {"query.bibliographic": query, "rows": rows, "mailto": MAILTO}
    )
    payload = _get(f"{CROSSREF_QUERY}?{params}")
    if payload is None:
        return []
    return (payload.get("message") or {}).get("items") or []


# --------------------------------------------------------------------------
# Comparison (same rules as scripts/check_bib_dois.py)
# --------------------------------------------------------------------------
def cr_first_family(meta: dict) -> str:
    authors = meta.get("author") or []
    if not authors:
        return ""
    a = authors[0]
    return strip_tex(a.get("family") or a.get("name") or "")


def cr_year(meta: dict) -> int | None:
    for field in ("published-print", "published-online", "issued"):
        parts = (meta.get(field) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def cr_title(meta: dict) -> str:
    titles = meta.get("title") or [""]
    t = titles[0] if titles else ""
    t = re.sub(r"<[^>]+>", "", t)          # strip JATS markup
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def claimed_family(claim: str) -> str:
    """Family name from the proposer's claim; corporate names kept whole."""
    c = strip_tex(claim).strip()
    if "," in c:
        return c.split(",")[0].strip()
    return c


def verify(cand: dict) -> dict:
    meta = crossref_work(cand["doi"])
    rec = dict(cand)
    if meta is None:
        rec["status"] = "REJECT"
        rec["problems"] = ["UNRESOLVED: DOI did not resolve at api.crossref.org"]
        rec["crossref"] = None
        return rec

    fam = cr_first_family(meta)
    year = cr_year(meta)
    title = cr_title(meta)
    authors = [
        {"family": a.get("family"), "given": a.get("given"), "name": a.get("name")}
        for a in (meta.get("author") or [])
    ]
    rec["crossref"] = {
        "doi": meta.get("DOI"),
        "first_author": fam,
        "authors": authors,
        "year": str(year) if year else None,
        "title": title,
        "container_title": (meta.get("container-title") or [""])[0],
        "volume": meta.get("volume"),
        "issue": meta.get("issue"),
        "page": meta.get("page"),
        "article_number": meta.get("article-number"),
        "type": meta.get("type"),
        "published_print": (meta.get("published-print") or {}).get("date-parts"),
        "published_online": (meta.get("published-online") or {}).get("date-parts"),
        "issued": (meta.get("issued") or {}).get("date-parts"),
    }

    problems: list[str] = []

    claim_fam = claimed_family(cand["claim_first_author"])
    if not fam:
        problems.append("AUTHOR: Crossref returned no author list")
    elif fam.lower() != claim_fam.lower():
        problems.append(
            f"AUTHOR claimed={claim_fam!r} crossref={fam!r}"
        )

    if year is None:
        problems.append("YEAR: Crossref returned no date")
    elif abs(int(cand["claim_year"]) - year) > 1:
        problems.append(f"YEAR claimed={cand['claim_year']} crossref={year}")

    ratio = SequenceMatcher(
        None, strip_tex(title).lower(), strip_tex(cand["claim_title"]).lower()
    ).ratio()
    rec["title_similarity"] = round(ratio, 4)
    if ratio < TITLE_FLOOR:
        problems.append(f"TITLE similarity {ratio:.2f} < {TITLE_FLOOR}: crossref={title!r}")

    # Non-fatal cross-check of the proposer's claimed venue string. Journal,
    # volume and pages are NOT part of the reject rule (check_bib_dois.py does
    # not test them) but a mismatch is worth reporting, since the .bib takes
    # these fields from Crossref and the proposer's prose may quote them.
    venue_notes: list[str] = []
    claim_venue = cand.get("claim_venue", "")
    cv_norm = strip_tex(claim_venue).lower()
    journal = strip_tex(rec["crossref"]["container_title"] or "").lower()
    if journal and journal.split(":")[0] not in cv_norm:
        venue_notes.append(
            f"JOURNAL claimed venue {claim_venue!r} does not contain crossref "
            f"container {rec['crossref']['container_title']!r}"
        )
    vol = rec["crossref"].get("volume")
    if vol and not re.search(rf"\b{re.escape(str(vol))}\b", cv_norm):
        venue_notes.append(f"VOLUME crossref={vol} not found in claimed venue string")
    pg = rec["crossref"].get("page") or rec["crossref"].get("article_number")
    if pg:
        first_page = str(pg).split("-")[0]
        if not re.search(rf"\b{re.escape(first_page)}\b", cv_norm):
            venue_notes.append(
                f"PAGES crossref={pg} first page not found in claimed venue string"
            )
    rec["venue_notes"] = venue_notes

    rec["problems"] = problems
    rec["status"] = "REJECT" if problems else "ACCEPT"
    return rec


# --------------------------------------------------------------------------
# BibTeX emission
# --------------------------------------------------------------------------
_TEX_MAP = {
    "á": "{\\'a}", "é": "{\\'e}", "í": "{\\'i}", "ó": "{\\'o}",
    "ú": "{\\'u}", "Á": "{\\'A}", "É": "{\\'E}", "Í": "{\\'I}",
    "Ó": "{\\'O}", "Ú": "{\\'U}", "à": "{\\`a}", "è": "{\\`e}",
    "ì": "{\\`i}", "ò": "{\\`o}", "ù": "{\\`u}", "â": "{\\^a}",
    "ê": "{\\^e}", "î": "{\\^i}", "ô": "{\\^o}", "û": "{\\^u}",
    "ä": "{\\\"a}", "ë": "{\\\"e}", "ï": "{\\\"i}", "ö": "{\\\"o}",
    "ü": "{\\\"u}", "Ä": "{\\\"A}", "Ö": "{\\\"O}", "Ü": "{\\\"U}",
    "ñ": "{\\~n}", "ã": "{\\~a}", "õ": "{\\~o}", "ç": "{\\c{c}}",
    "Ç": "{\\c{C}}", "å": "{\\aa}", "Å": "{\\AA}", "ø": "{\\o}",
    "Ø": "{\\O}", "ß": "{\\ss}", "ć": "{\\'c}", "č": "{\\v{c}}",
    "š": "{\\v{s}}", "ž": "{\\v{z}}", "ł": "{\\l}", "Ł": "{\\L}",
    "æ": "{\\ae}", "ę": "{\\k{e}}", "ą": "{\\k{a}}",
    "đ": "{\\dj}", "Đ": "{\\DJ}", "ð": "{\\dh}", "Ð": "{\\DH}",
    "þ": "{\\th}", "Þ": "{\\TH}",
    # Crossref titles carry U+2010 HYPHEN / U+2011 NB-HYPHEN where the
    # publisher typeset an ordinary hyphen; both become "-" in BibTeX.
    "‐": "-", "‑": "-",
    "’": "'", "‘": "'", "“": "``", "”": "''",
    "–": "--", "—": "---", "−": "-", " ": " ",
}


def tex_escape(text: str) -> str:
    out = []
    for ch in text:
        if ch in _TEX_MAP:
            out.append(_TEX_MAP[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            plain = "".join(c for c in decomp if not unicodedata.combining(c))
            # Fail loudly rather than leak a raw non-ASCII byte into the .bib.
            if any(ord(c) > 127 for c in plain):
                raise ValueError(
                    f"un-escapable character {ch!r} (U+{ord(ch):04X}, "
                    f"{unicodedata.name(ch, '?')}) in {text!r}; add it to _TEX_MAP"
                )
            out.append(plain)
    return "".join(out)


#: Proper nouns in these titles that must keep their capitals under a
#: title-lowercasing bibliography style. Curated by hand; nothing else in the
#: Crossref title is altered.
_PROTECT = [
    "European Alps", "Himalaya", "Kyrgyz", "French", "Earth", "Asia",
]


def protect_proper_nouns(title: str) -> str:
    for token in _PROTECT:
        # Skip the first word: BibTeX styles never lowercase it, so bracing it
        # would only add noise.
        for m in re.finditer(rf"(?<!\{{)\b{re.escape(token)}\b(?!\}})", title):
            if m.start() == 0:
                continue
            title = title[: m.start()] + "{" + token + "}" + title[m.end():]
            break
    return title


def bib_authors(authors: list[dict]) -> str:
    parts = []
    for a in authors:
        if a.get("family"):
            given = (a.get("given") or "").strip()
            parts.append(f"{a['family']}, {given}".strip().rstrip(","))
        elif a.get("name"):
            parts.append("{" + a["name"] + "}")
    return tex_escape(" and ".join(parts))


def bib_entry(rec: dict) -> str:
    cr = rec["crossref"]
    lines = [f"@article{{{rec['bibkey']},"]
    lines.append(f"  author  = {{{bib_authors(cr['authors'])}}},")
    lines.append(f"  title   = {{{protect_proper_nouns(tex_escape(cr['title']))}}},")
    lines.append(f"  journal = {{{tex_escape(cr['container_title'])}}},")
    if cr.get("volume"):
        lines.append(f"  volume  = {{{cr['volume']}}},")
    page = cr.get("page")
    if page:
        lines.append(f"  pages   = {{{page.replace('-', '--')}}},")
    elif cr.get("article_number"):
        lines.append(f"  pages   = {{{cr['article_number']}}},")
    lines.append(f"  year    = {{{cr['year']}}},")
    # Crossref returns the DOI lowercased; emit the registered/submitted form,
    # which is what resolved. DOIs are case-insensitive, but the rest of
    # references_sciadv.bib uses the publisher's mixed case.
    lines.append(f"  doi     = {{{rec['doi']}}}")
    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    existing_dois = {
        e.get("doi", "").strip().lower()
        for e in parse_bib(EXISTING_BIB.read_text())
        if e.get("doi")
    }
    existing_keys = {e["__key__"] for e in parse_bib(EXISTING_BIB.read_text())}

    print(f"git sha {sha}")
    print(f"paper/references_sciadv.bib: {len(existing_keys)} entries, "
          f"{len(existing_dois)} with DOIs")
    print(f"verifying {len(CANDIDATES)} proposed DOIs against Crossref\n")

    results = []
    for cand in CANDIDATES:
        rec = verify(cand)
        rec["already_in_bib"] = cand["doi"].lower() in existing_dois
        rec["bibkey_collides_with_existing"] = cand["bibkey"] in existing_keys
        cr = rec.get("crossref") or {}
        print(
            f"  [{rec['status']:<6}] {rec['bibkey']:<16} {cand['doi']:<34} "
            f"cr_author={cr.get('first_author') or '-':<16} "
            f"cr_year={cr.get('year') or '-':<6} "
            f"title_sim={rec.get('title_similarity', float('nan')):.3f}"
        )
        for p in rec["problems"]:
            print(f"           -> {p}")
        for note in rec.get("venue_notes", []):
            print(f"           -> note (non-fatal) {note}")
        if rec["already_in_bib"]:
            print("           -> NOTE already present in references_sciadv.bib")
        if rec["bibkey_collides_with_existing"]:
            print("           -> NOTE bibkey collides with an existing key")
        results.append(rec)
        time.sleep(0.3)

    # One genuine bibliographic-query attempt for the DOI-less candidate.
    no_doi_results = []
    for cand in NO_DOI_CANDIDATES:
        print(f"\nbibliographic query for DOI-less candidate {cand['bibkey']}: "
              f"{cand['query']!r}")
        items = crossref_bibliographic(cand["query"])
        hits = []
        best = None
        for it in items:
            t = cr_title(it)
            ratio = SequenceMatcher(
                None, strip_tex(t).lower(), strip_tex(cand["claim_title"]).lower()
            ).ratio()
            hit = {
                "doi": it.get("DOI"), "title": t, "first_author": cr_first_family(it),
                "year": str(cr_year(it) or ""), "type": it.get("type"),
                "container_title": (it.get("container-title") or [""])[0],
                "title_similarity": round(ratio, 4),
            }
            hits.append(hit)
            print(f"    cand DOI={hit['doi']} sim={ratio:.3f} "
                  f"author={hit['first_author']!r} year={hit['year']} title={t!r}")
            if ratio >= TITLE_FLOOR and (
                hit["first_author"].lower() == cand["claim_first_author"].lower()
            ):
                if best is None or ratio > best["title_similarity"]:
                    best = hit
        rec = dict(cand)
        rec["crossref_query_hits"] = hits
        if best is None:
            rec["status"] = "REJECT"
            rec["problems"] = ["no DOI found - full details preserved for manual entry"]
            print("    -> no acceptable match; REJECT (manual entry required)")
        else:
            rec["status"] = "NEEDS_MANUAL_REVIEW"
            rec["problems"] = [f"candidate DOI found by bibliographic query: {best['doi']}"]
            print(f"    -> candidate DOI {best['doi']} found; flagged for manual review")
        no_doi_results.append(rec)

    accepted = [r for r in results if r["status"] == "ACCEPT"]
    rejected = [r for r in results if r["status"] != "ACCEPT"] + [
        r for r in no_doi_results if r["status"] != "ACCEPT"
    ]

    # ---- BibTeX fragment (survivors only) --------------------------------
    OUT_BIB.parent.mkdir(parents=True, exist_ok=True)
    out = [
        "% Candidate references for citation gap GAP2_proxy_literature",
        "% (remote-sensing proxy literature, gap 2) and the applied/downstream",
        "% literature (gap 4), proposed by Stage-A agent a3_2 and independently",
        "% re-verified against api.crossref.org by",
        "% scripts/stage_a/a4_1_verify_gap2_dois.py.",
        "%",
        f"% Generated {_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f" at git sha {sha}.",
        f"% {len(accepted)} of {len(CANDIDATES)} proposed DOIs survived verification"
        f" (first author, year within 1, title similarity >= {TITLE_FLOOR}).",
        "% Author, title, journal, volume, pages and year are taken VERBATIM from",
        "% Crossref -- nothing here was typed from memory. TeX accent escaping and",
        "% brace protection of a curated list of proper nouns are the only edits.",
        "%",
        "% THIS IS A CANDIDATE FRAGMENT. The authors merge into",
        "% paper/references_sciadv.bib; this file does not.",
        "",
    ]
    for rec in accepted:
        out.append(f"% GAP {rec['gap']}, tier {rec['tier']}. Supports: {rec['which_claim']}")
        out.append(bib_entry(rec))
        out.append("")
    OUT_BIB.write_text("\n".join(out))

    # ---- JSON ------------------------------------------------------------
    payload = {
        "script": "scripts/stage_a/a4_1_verify_gap2_dois.py",
        "gap": "GAP2_proxy_literature (plus GAP 4 candidates returned in the same set)",
        "git_sha": sha,
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manuscript_md5": {
            "paper/main_sciadv.tex": md5(MAIN_TEX),
            "paper/SI_sciadv.tex": md5(SI_TEX),
        },
        "verification_rule": {
            "source": "scripts/check_bib_dois.py (imported, not modified)",
            "author": "Crossref first-author family must equal the claimed first author (case-insensitive, TeX-stripped)",
            "year": "abs(claimed - crossref) <= 1",
            "title_similarity_floor": TITLE_FLOOR,
            "crossref_year_precedence": "published-print, then published-online, then issued",
        },
        "n_candidates_with_doi": len(CANDIDATES),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "n_no_doi_candidates": len(NO_DOI_CANDIDATES),
        "bib_fragment_path": str(OUT_BIB.relative_to(REPO)),
        "accepted": accepted,
        "rejected": rejected,
        "no_doi_candidates": no_doi_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1))

    print(f"\nACCEPT {len(accepted)} / {len(CANDIDATES)}   REJECT {len(rejected)}")
    print(f"wrote {OUT_BIB}")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
