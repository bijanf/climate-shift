"""A1.7 --- Citation Gap 1 (the uncited premise) and Gap 3 (the observable's
own error literature).

This script does two things, and it is deliberately arranged so that a reader
can tell them apart:

  PART A -- NEGATIVE EVIDENCE FOR GAP 1.
      The manuscript's abstract (main:42-44) asserts that "rolling-window
      statistics computed from [satellite-derived planform area] as indicators
      of destabilisation" are something glacier monitoring "increasingly"
      does.  The Introduction (main:69-76) supports that clause with
      \\citep{boers2021,dakos2012}, neither of which touches glacier area.
      Rather than record "three web searches found nothing", this part issues
      a fixed, re-runnable set of boolean title+abstract queries against the
      OpenAlex REST API and stores the hit COUNT and the top hits for each.
      A reader can re-run it and get the same evidence.  This turns the claim
      "no such literature exists" from an assertion into a measurement.

  PART B -- POSITIVE CANDIDATES, GAP 1 AND GAP 3.
      Every candidate reference is looked up by DOI against the Crossref REST
      API.  Nothing bibliographic in the output is typed from memory: the
      author list, year, title and container title in each ``crossref`` block
      are verbatim from api.crossref.org.  A candidate whose DOI does not
      resolve is emitted with ``doi_verified = false`` and must be treated as
      NONE_FOUND.

Read-only with respect to the manuscript.  The .tex md5s are recorded so a
reviewer can confirm they were not touched.

Usage
-----
    python scripts/stage_a/a1_7_citation_gap_1_3.py

Output
------
    glacier_outputs/stage_a/a1_7_citation_gap_1_3.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAIN_TEX = REPO / "paper" / "main_sciadv.tex"
SI_TEX = REPO / "paper" / "SI_sciadv.tex"
BIB = REPO / "paper" / "references_sciadv.bib"
OUT_JSON = REPO / "glacier_outputs" / "stage_a" / "a1_7_citation_gap_1_3.json"

CROSSREF = "https://api.crossref.org/works"
OPENALEX = "https://api.openalex.org/works"
MAILTO = "stage-a-audit@example.invalid"
SLEEP = 0.35


# ----------------------------------------------------------------------
# HTTP helpers.  These never fabricate; they return what the API gave, or None.
# ----------------------------------------------------------------------
def _get(url: str, timeout: int = 40) -> dict | None:
    req = urllib.request.Request(
        url, headers={"User-Agent": f"stage-a-audit (mailto:{MAILTO})"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                return json.loads(fh.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                print(f"    [http] FAILED {url[:110]} -> {exc}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _flatten_crossref(item: dict) -> dict:
    authors = item.get("author", []) or []
    names = []
    for a in authors:
        fam = a.get("family") or a.get("name") or ""
        giv = a.get("given") or ""
        names.append(f"{fam}, {giv}".strip().rstrip(","))
    date = (
        item.get("published-print")
        or item.get("published-online")
        or item.get("published")
        or item.get("issued")
        or {}
    )
    parts = date.get("date-parts", [[None]])
    year = parts[0][0] if parts and parts[0] else None
    title = item.get("title") or []
    ctitle = item.get("container-title") or []
    return {
        "doi": item.get("DOI"),
        "type": item.get("type"),
        "title": title[0] if title else None,
        "container_title": ctitle[0] if ctitle else None,
        "publisher": item.get("publisher"),
        "year": year,
        "volume": item.get("volume"),
        "issue": item.get("issue"),
        "page": item.get("page"),
        "authors": names,
        "n_authors": len(names),
        "first_author": names[0].split(",")[0] if names else None,
        "url": f"https://doi.org/{item['DOI']}" if item.get("DOI") else None,
    }


def _flatten_datacite(attrs: dict) -> dict:
    names = []
    for a in attrs.get("creators", []) or []:
        fam = a.get("familyName") or ""
        giv = a.get("givenName") or ""
        if fam or giv:
            names.append(f"{fam}, {giv}".strip().rstrip(","))
        elif a.get("name"):
            names.append(a["name"])
    titles = attrs.get("titles") or []
    return {
        "doi": (attrs.get("doi") or "").lower() or None,
        "type": (attrs.get("types") or {}).get("resourceTypeGeneral"),
        "title": titles[0].get("title") if titles else None,
        "container_title": (attrs.get("publisher") or {}).get("name")
        if isinstance(attrs.get("publisher"), dict)
        else attrs.get("publisher"),
        "publisher": attrs.get("publisher"),
        "year": attrs.get("publicationYear"),
        "volume": None,
        "issue": None,
        "page": None,
        "authors": names,
        "n_authors": len(names),
        "first_author": names[0].split(",")[0] if names else None,
        "url": f"https://doi.org/{attrs.get('doi')}" if attrs.get("doi") else None,
        "registry": "datacite",
    }


def resolve_doi(doi: str) -> dict | None:
    """Crossref first; DataCite fallback (arXiv/Zenodo DOIs live there)."""
    js = _get(f"{CROSSREF}/{urllib.parse.quote(doi)}?mailto={MAILTO}")
    time.sleep(SLEEP)
    if js and js.get("status") == "ok":
        rec = _flatten_crossref(js["message"])
        rec["registry"] = "crossref"
        return rec
    js = _get(f"https://api.datacite.org/dois/{urllib.parse.quote(doi)}")
    time.sleep(SLEEP)
    if js and isinstance(js.get("data"), dict):
        return _flatten_datacite(js["data"].get("attributes", {}))
    return None


def openalex_boolean(filter_expr: str, per_page: int = 10) -> dict:
    """Run one OpenAlex title_and_abstract boolean search; record count + hits."""
    url = f"{OPENALEX}?" + urllib.parse.urlencode(
        {"filter": filter_expr, "per-page": per_page, "mailto": MAILTO}
    )
    js = _get(url)
    time.sleep(SLEEP)
    if not js:
        return {"filter": filter_expr, "count": None, "hits": None, "error": "request failed"}
    hits = []
    for w in js.get("results", []):
        src = ((w.get("primary_location") or {}).get("source") or {}) or {}
        hits.append(
            {
                "year": w.get("publication_year"),
                "title": w.get("title"),
                "venue": src.get("display_name"),
                "doi": w.get("doi"),
                "type": w.get("type"),
            }
        )
    return {
        "filter": filter_expr,
        "count": js.get("meta", {}).get("count"),
        "hits": hits,
    }


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------
# PART A.  The queries that evidence the GAP 1 negative.
# Each entry: (label, OpenAlex filter, what a hit would have meant).
# ----------------------------------------------------------------------
NEGATIVE_QUERIES: list[dict] = [
    dict(
        label="csd_and_glacier",
        filter='title_and_abstract.search:"critical slowing down" AND glacier',
        would_mean="a paper computing critical-slowing-down indicators on a glacier variable",
    ),
    dict(
        label="ews_and_glacier_area",
        filter='title_and_abstract.search:"early warning" AND "glacier area"',
        would_mean="a paper computing early-warning signals on glacier AREA specifically",
    ),
    dict(
        label="autocorrelation_and_glacier_area",
        filter='title_and_abstract.search:"autocorrelation" AND "glacier area"',
        would_mean="any paper relating autocorrelation to glacier area at all",
    ),
    dict(
        label="resilience_and_glacier_area",
        filter='title_and_abstract.search:"resilience" AND "glacier area"',
        would_mean="a paper framing glacier area as a resilience indicator",
    ),
    dict(
        label="ews_and_cryosphere",
        filter='title_and_abstract.search:"early warning signals" AND cryosphere',
        would_mean="cryosphere-wide EWS programme papers",
    ),
    dict(
        label="csd_and_remote_sensing",
        filter='title_and_abstract.search:"critical slowing down" AND "remote sensing"',
        would_mean="the satellite-based CSD literature; shows which systems it covers",
    ),
    dict(
        label="ews_satellite_timeseries",
        filter='title_and_abstract.search:"early warning signal" AND "satellite" AND "time series"',
        would_mean="the satellite EWS literature; shows which systems it covers",
    ),
    dict(
        label="lag1_ac_and_satellite",
        filter='title_and_abstract.search:"lag-1 autocorrelation" AND "satellite"',
        would_mean="explicit rolling-AR(1)-on-satellite-record papers",
    ),
    dict(
        label="tipping_point_and_glacier_extent",
        filter='title_and_abstract.search:"tipping point" AND "glacier extent"',
        would_mean="a paper treating glacier extent as the tipping-point observable",
    ),
    dict(
        label="regime_shift_and_glacier",
        filter='title_and_abstract.search:"regime shift" AND "glacier"',
        would_mean="the regime-shift-in-glaciers framing the manuscript argues against",
    ),
    dict(
        label="floquet_and_glacier",
        filter='title_and_abstract.search:"glacier" AND "Floquet"',
        would_mean="THE POSITIVE FIND: stability-eigenvalue indicators applied to "
        "glaciers (Smith, Morr, Bookhagen & Boers 2026, Nat. Commun.)",
    ),
    dict(
        label="glacier_velocity_stability_resilience",
        filter='title_and_abstract.search:"glacier velocity" AND ("stability" OR "resilience")',
        would_mean="indicator work on the glacier VELOCITY record rather than area",
    ),
    dict(
        label="itslive_corpus",
        filter='title_and_abstract.search:"ITS_LIVE"',
        would_mean="size of the satellite glacier-velocity literature that the "
        "indicator work draws on",
    ),
    # Controls: prove the query machinery finds literature where it exists.
    dict(
        label="CONTROL_csd_and_vegetation",
        filter='title_and_abstract.search:"critical slowing down" AND vegetation',
        would_mean="CONTROL - vegetation CSD is known to exist; a low count would "
        "indicate the query form is broken, not that the field is empty",
    ),
    dict(
        label="CONTROL_ews_and_AMOC",
        filter='title_and_abstract.search:"early warning" AND "Atlantic Meridional Overturning"',
        would_mean="CONTROL - AMOC EWS is known to exist",
    ),
]


# ----------------------------------------------------------------------
# PART B.  Candidate references.  `doi` is a HYPOTHESIS until Crossref
# confirms it; the confirmed metadata is echoed verbatim into the output.
# ----------------------------------------------------------------------
CANDIDATES: list[dict] = [
    # ---------- GAP 1a: area as the state variable of glacier monitoring ----------
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.3189/172756400781820192",
        which_claim="main:42-43 'Global glacier monitoring increasingly treats "
        "satellite-derived planform area as a proxy for glacier state'; "
        "main:69-72 'It anchors global glacier inventories ... underlies "
        "regional change assessments'",
        why="The founding statement of the operational glacier-monitoring "
        "architecture (GTN-G / GCOS tiers). Defines glacier area and length "
        "as the variables the global observing system is built to track. This "
        "is the programme-level referent the first half of the premise lacks.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.3189/172756407782871512",
        which_claim="main:42-43, main:69-72",
        why="States in its title that mountain glaciers are monitored as 'key "
        "indicators of global climate change', and sets out the multi-tier "
        "scheme in which repeat area inventories are one of the tiers.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.1175/BAMS-D-13-00047.1",
        which_claim="main:42-43",
        why="Defines the Essential Climate Variable concept under which "
        "'Glaciers' is an ECV whose specified products include area. The "
        "formal reason area is treated as a state variable at all.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.1016/j.rse.2013.07.043",
        which_claim="main:42-43; also main:377-383 (the Landsat area pipeline)",
        why="ESA Glaciers_cci: the operational satellite production line that "
        "generates glacier AREA as an ECV product. This is the strongest "
        "single referent for 'monitoring treats satellite-derived planform "
        "area as a proxy for glacier state'.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.1029/2004GL020816",
        which_claim="main:42-43; main:71-72 'underlies regional change assessments'",
        why="Infers glacier STATE ('disintegration ... massive down-wasting "
        "rather than a dynamic response') directly from Landsat-derived area "
        "change for ~930 Alpine glaciers. A concrete, highly cited instance of "
        "the inference the manuscript is testing.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.3189/2015JoG15J017",
        which_claim="main:42-43",
        why="WGMS global assessment combining length, area and mass series; "
        "documents the observing network in which area change is a first-class "
        "monitored quantity.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.3189/172756410790595778",
        which_claim="main:42-43; main:377-386",
        why="The GLIMS/RGI community protocol for compiling glacier inventory "
        "data from digital sources. Establishes that repeat area inventories "
        "are the standard instrument, and specifies how they should be made.",
    ),
    dict(
        gap="1a_area_as_state_proxy",
        doi="10.1038/s41586-024-08545-z",
        which_claim="main:42-43; main:100-102 (why mass is the independent record)",
        why="GlaMBIE community intercomparison of global glacier MASS change. "
        "Useful as the counterpoint: the modern global state assessment is "
        "mass-based, which is itself an argument about what area is and is not "
        "asked to do. Cite carefully - it cuts both ways for the premise.",
    ),
    # ---------- GAP 1b: indicators on a satellite glacier record ----------
    dict(
        gap="1b_THE_TARGET",
        doi="10.1038/s41467-026-68944-w",
        which_claim="main:42-44 'rolling-window statistics computed from it as "
        "indicators of destabilisation'; main:72-74 '\\citep{boers2021,dakos2012}'",
        why="THE PAPER THE MANUSCRIPT IS LOOKING FOR, and it is not in the bib. "
        "Nature Communications, 6 Feb 2026, by Boers' group - the same group as "
        "the currently cited boers2021. Computes moving-window stability "
        "indicators (Floquet multipliers, i.e. the eigenvalue generalisation of "
        "the AR(1) restoring rate) on SATELLITE-DERIVED glacier data (ITS_LIVE "
        "v2, 2014-2025) for two glaciers (Alaska RGI2000-v7.0-G-01-13271, "
        "Karakoram RGI2000-v7.0-G-13-05693) and predicts surge onset. "
        "CRITICAL QUALIFICATION: the variable is SURFACE VELOCITY, not planform "
        "area. The paper contains no area/extent indicator. So it establishes "
        "the practice exists for satellite glacier records - the manuscript is "
        "not attacking a straw man - but it does NOT establish that anyone "
        "computes these indicators on AREA. The manuscript's premise must be "
        "narrowed to that distinction, which is a stronger claim anyway. "
        "It also states, verbatim, that instrumentation changes 'leave traces "
        "especially in the variance of a time series, but also in the "
        "autocorrelation' - which is the manuscript's own Landsat sensor-epoch "
        "concern, stated by the people whose method it is.",
    ),
    dict(
        gap="1b_THE_TARGET",
        doi="10.48550/arXiv.2604.24345",
        which_claim="main:42-44; main:72-74",
        why="Companion preprint (Smith, Morr, Schoetz & Boers, 27 Apr 2026): a "
        "regression/Langevin resilience estimator, again demonstrated on "
        "ITS_LIVE glacier velocity for the Karakoram surge glacier, explicitly "
        "'a drop-in replacement for widely-used autocorrelation-based "
        "resilience estimates'. PREPRINT, not peer reviewed - cite as such, or "
        "cite the Nature Communications paper instead. Registered with "
        "DataCite, not Crossref.",
    ),
    dict(
        gap="1b_THE_TARGET",
        doi="10.5194/egusphere-egu26-20432",
        which_claim="main:42-44 - specifically the AREA half of the second clause",
        why="The only item found anywhere that computes critical-slowing-down "
        "indicators on a glacier AREA time series: van der Laan et al., "
        "Greenland peripheral glaciers, OGGM large forcing ensembles, "
        "'analyz[ing] the resulting time series of glacier volume, area and "
        "mass balance for early warning signals ... indicators of critical "
        "slowing down such as increasing variance and autocorrelation'. "
        "CRITICAL QUALIFICATION: this is MODEL output, not a satellite record, "
        "and it is an EGU General Assembly ABSTRACT, not a peer-reviewed paper. "
        "It evidences that the practice is arriving at glacier area; it cannot "
        "carry the weight of 'monitoring increasingly treats'.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1016/j.qsa.2025.100286",
        which_claim="main:42-44 (the second half of the premise); main:72-74",
        why="CLOSEST REAL REFERENT FOUND. Uses annual Landsat clean-ice glacier "
        "AREA (1984-2023, Cordillera Blanca) as the state variable and concludes "
        "glaciers 'have passed a significant mass balance threshold' and 'have "
        "become less resilient'. It infers loss of resilience and a threshold "
        "crossing from a satellite area record. IMPORTANT CAVEAT: it does NOT "
        "compute rolling-window AR(1) or variance; the resilience claim is made "
        "from area/snow-cover correlations and a break in level. So it supports "
        "'this inference is being drawn from area' but not 'rolling-window CSD "
        "indicators are being computed on area'.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1073/pnas.2024192118",
        which_claim="main:72-74 '\\citep{boers2021,dakos2012}'",
        why="The cryosphere CSD paper the manuscript most plausibly means. "
        "NOTE: the currently cited boers2021 key is the AMOC paper "
        "(Nat. Clim. Chang.); THIS is Boers & Rypdal's Greenland Ice Sheet "
        "paper. Variables are ice-core melt intensity and modelled ice-sheet "
        "HEIGHT, not satellite area. If the authors intended a cryospheric "
        "precedent, this is it, and the bib currently does not contain it.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.5194/tc-15-1501-2021",
        which_claim="main:72-74",
        why="Computes early-warning indicators (variance, lag-1 AC) for a "
        "GLACIER - Pine Island - and finds they do detect the approach to "
        "marine ice-sheet instability. Model output, not observation, and the "
        "variable is ice flux / grounding-line position, not area. The nearest "
        "thing in the literature to 'indicators on a glacier'.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1038/s41467-023-44609-w",
        which_claim="main:42-44, main:72-74 'increasingly used as the input to "
        "time-series indicators intended to flag ... destabilisation'",
        why="A programmatic Nature Communications paper arguing that satellite "
        "remote sensing should be used to anticipate tipping points across "
        "systems including the cryosphere. This is the best support available "
        "for 'increasingly' - it documents the intent and the push, even where "
        "the glacier-area application has not yet been executed. Reframes the "
        "premise from 'is being done' to 'is being called for'.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1007/s10712-020-09604-6",
        which_claim="main:72-74",
        why="'Early Warning from Space for a Few Key Tipping Points' - the "
        "earlier statement of the same programme. Verify the cryosphere "
        "coverage before citing.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1038/s41558-022-01352-2",
        which_claim="main:72-74",
        why="The methodological template being extrapolated to glaciers: "
        "global rolling-window AR(1) computed on a satellite record to infer "
        "resilience change. If the manuscript wants to say 'this is what people "
        "do with satellite records', this is the paper that shows it - on "
        "vegetation, not ice.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1038/s41586-022-04959-9",
        which_claim="main:72-74",
        why="Same template, Nature, forests. Establishes the practice is "
        "mainstream in remote sensing generally.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1038/nclimate3108",
        which_claim="main:72-74",
        why="Earliest high-profile 'remotely sensed resilience' paper; the "
        "origin of the practice the manuscript is generalising from.",
    ),
    dict(
        gap="1b_indicators_on_area",
        doi="10.1038/ncomms15811",
        which_claim="main:72-74",
        why="Tidal marshes; CSD detected in a remotely sensed geophysical "
        "system. Rounds out the 'which systems have been done' list.",
    ),
    # ---------- GAP 1b, the cautionary side: cryosphere EWS that failed ----------
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.1002/2015GL066297",
        which_claim="main:72-74, and R4 (main abstract 'response-time "
        "admissibility criterion that no region satisfies')",
        why="STRONGEST SUPPORT FOR THE PAPER'S OWN CONCLUSION, and currently "
        "uncited. Shows EWS indicators produce FALSE alarms of abrupt Arctic "
        "sea-ice loss - a cryospheric observable where the indicators were "
        "computed and were wrong. The manuscript's R4 is the glacier analogue "
        "of this result and should say so.",
    ),
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.5194/tc-10-1631-2016",
        which_claim="main:72-74; R4",
        why="'Statistical indicators of Arctic sea-ice stability - prospects "
        "and limitations'. The Cryosphere. Direct precedent, in the same "
        "journal family, for asking whether a cryospheric record can support "
        "stability indicators at all.",
    ),
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.5194/esd-14-173-2023",
        which_claim="R4 (record-length admissibility) and main:386-391 "
        "(the Landsat sensor-epoch handling)",
        why="Shows resilience/AR(1) estimates are corrupted when the record is "
        "stitched from multiple instruments. The manuscript's record IS "
        "stitched (L5/L7/L8/L9, with the 2003 SLC failure inside it). This is "
        "the citation for why that matters, and it is a stronger argument than "
        "the L5-only sensitivity test alone.",
    ),
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.1038/s41559-023-02194-7",
        which_claim="R4; main:72-74",
        why="Resilience estimates depend on properties of the observable "
        "itself, not only on the system. Exactly the manuscript's thesis, "
        "demonstrated on a different observable.",
    ),
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.1038/s41558-025-02328-8",
        which_claim="main:72-74; R4",
        why="'Ambiguity of early warning signals for climate tipping points' "
        "(2025). Recent, high-profile statement that EWS are ambiguous - a "
        "natural companion to the manuscript's negative result.",
    ),
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.5194/tc-7-275-2013",
        which_claim="main:72-74",
        why="Tipping-point statistics computed on a satellite cryosphere "
        "record (Arctic sea-ice cover). The one case where the manuscript's "
        "premise IS satisfied for a satellite-derived cryospheric area-like "
        "variable - though sea-ice extent, not glacier area.",
    ),
    dict(
        gap="1b_indicator_failure_precedent",
        doi="10.3389/fclim.2021.702585",
        which_claim="main:133-138 (the regime-shift framing R1 argues against)",
        why="'Regime Shifts in Glacier and Ice Sheet Response to Climate "
        "Change'. Names the regime-shift framing for glaciers explicitly. The "
        "manuscript's R1 (single-mode continuum, no forbidden zone) is a "
        "direct empirical answer to this framing and should engage with it.",
    ),
    # ---------- GAP 3: the observable's own error literature ----------
    dict(
        gap="3_interanalyst_spread",
        doi="10.3189/2013AoG63A296",
        which_claim="main:377-386 (the NDSI pipeline); main:327-330 "
        "('Honest limits')",
        why="THE round-robin. Multiple operators digitised the SAME glaciers "
        "from the same imagery; quantifies inter-analyst spread (small for "
        "clean ice, large for debris-covered ice). This is precisely the "
        "'published inter-comparison where multiple operators mapped the same "
        "glaciers' the audit asked for, and it is the single most load-bearing "
        "missing citation in Gap 3.",
    ),
    dict(
        gap="3_error_budget",
        doi="10.1016/j.rse.2017.08.038",
        which_claim="main:377-386; main:327-330",
        why="Glaciers_cci systematic error budget for satellite glacier AREA "
        "(plus elevation change and velocity), with a tiered protocol for what "
        "an analyst should report. If the manuscript wants an external "
        "standard against which its own area errors can be judged, this is it.",
    ),
    dict(
        gap="3_error_budget",
        doi="10.3189/172756410790595804",
        which_claim="main:377-386",
        why="GLIMS 2008 workshop consensus on the challenges of mapping "
        "glacier parameters from space: debris, seasonal snow, shadow, clouds, "
        "and the divide problem, in one citable place.",
    ),
    dict(
        gap="3_debris",
        doi="10.1016/j.rse.2003.11.007",
        which_claim="main:328-329 'debris-covered tongues are systematically "
        "under-detected'",
        why="The primary methods paper for why band-ratio / NDSI methods miss "
        "debris-covered tongues, and what has to be added (DEM, thermal) to "
        "recover them. Directly supports the manuscript's own stated limit.",
    ),
    dict(
        gap="3_debris",
        doi="10.1029/2018GL080158",
        which_claim="main:328-329; and R2/R5 (which glaciers area monitoring "
        "cannot see)",
        why="Global map of supraglacial debris-cover extent. Lets the authors "
        "state HOW MUCH of the 48,285-glacier population is affected instead "
        "of conceding the limitation qualitatively.",
    ),
    dict(
        gap="3_debris",
        doi="10.1038/s41561-020-0615-0",
        which_claim="main:328-329",
        why="Independent global debris-cover inventory. Two independent global "
        "estimates make the debris caveat quantitative and defensible.",
    ),
    dict(
        gap="3_debris",
        doi="10.5194/essd-10-1807-2018",
        which_claim="main:328-329",
        why="A Landsat inventory built specifically to confront debris-cover "
        "mapping difficulty in Karakoram/Pamir - regions inside the "
        "manuscript's population. Quantifies the error the manuscript inherits.",
    ),
    dict(
        gap="3_seasonal_snow",
        doi="10.1016/j.rse.2013.08.026",
        which_claim="main:379-380 'cloud-masked median summer composites'",
        why="Quantifies how atmospheric correction and residual seasonal snow "
        "change measured glacier AREA over a Landsat time series in the tropics "
        "(Cordillera Blanca). One of the few papers to isolate this error on an "
        "area time series rather than on a single inventory date.",
    ),
    dict(
        gap="3_seasonal_snow",
        doi="10.3390/s8053355",
        which_claim="main:328-330; main:379-383",
        why="Review of optical glacier remote sensing centred on the Himalaya: "
        "debris cover and seasonal-snow contamination treated together. Also "
        "closes part of Gap 2 (proxy literature).",
    ),
    dict(
        gap="3_seasonal_snow",
        doi="10.3189/002214309789471003",
        which_claim="main:379-383",
        why="A Landsat inventory paper whose stated 'challenges' are seasonal "
        "snow and shadow in a maritime setting; documents how scene selection "
        "controls the retrieved area.",
    ),
    dict(
        gap="3_seasonal_snow",
        doi="10.3390/rs8010016",
        which_claim="main:379-386 (the automated multi-year classification)",
        why="Automated multi-year persistent-ice-and-snow mapping from Landsat "
        "- the same automation regime as this manuscript, with its accuracy "
        "reported. A methodological peer rather than a critic.",
    ),
    dict(
        gap="3_shadow_cloud_relief",
        doi="10.3390/rs8070575",
        which_claim="main:379-383",
        why="Quantifies how glacier extents differ between sensors and how "
        "shadow and surface facies affect the retrieved outline; includes a "
        "direct Landsat-8 comparison, so it bears on the manuscript's "
        "cross-sensor homogeneity claim as well.",
    ),
    dict(
        gap="3_shadow_cloud_relief",
        doi="10.1016/j.rse.2014.12.014",
        which_claim="main:379-380 'cloud-masked'",
        why="Fmask - the cloud/cloud-shadow/SNOW detection algorithm behind "
        "Landsat Collection cloud masks. Note the algorithm explicitly "
        "confuses snow and cloud in some regimes, which is a first-order "
        "concern for a glacier product.",
    ),
    dict(
        gap="3_shadow_cloud_relief",
        doi="10.1016/j.rse.2017.03.026",
        which_claim="main:379-380",
        why="Validation of the operational Landsat cloud mask, with reported "
        "omission/commission over snow and ice. Quantifies how good the "
        "manuscript's cloud masking actually is.",
    ),
    dict(
        gap="3_shadow_cloud_relief",
        doi="10.3390/geosciences8050174",
        which_claim="main:45-46 ('glaciers larger than 1 km^2'); main:327-330",
        why="Demonstrates that satellite monitoring of very small glaciers is "
        "dominated by mapping error. Supports the manuscript's >=1 km^2 cut as "
        "a defensible choice rather than an arbitrary one.",
    ),
    dict(
        gap="3_sensor_history",
        doi="10.1109/JSTARS.2016.2527063",
        which_claim="main:377-391 (annual area from a Landsat time series)",
        why="Regional glacier mapping from an optical satellite TIME SERIES - "
        "the closest methodological precedent to this manuscript's pipeline, "
        "and it reports how retrieved area varies scene to scene. Should be "
        "cited as the prior art the pipeline extends.",
    ),
    dict(
        gap="3_sensor_history",
        doi="10.1016/j.rse.2010.12.010",
        which_claim="main:388-391 (the Landsat-7 SLC failure)",
        why="The standard SLC-off gap-filling reference. NOTE: it is a generic "
        "Landsat method paper, NOT a glacier study. See notes - no publication "
        "quantifying the SLC-off effect on glacier AREA time series was found.",
    ),
    dict(
        gap="3_sensor_history",
        doi="10.1016/j.rse.2007.08.011",
        which_claim="main:126-131 (glaciers observed per year); main:379-380",
        why="Quantifies cloud-free Landsat availability globally, which is the "
        "direct control on the manuscript's per-year glacier count and on how "
        "many years survive the 30% coverage filter.",
    ),
    dict(
        gap="3_sensor_history",
        doi="10.1016/j.rse.2019.02.015",
        which_claim="main:386-391 (sensor epochs, SLC failure)",
        why="Authoritative statement of Landsat mission status and known "
        "sensor artefacts, including the SLC failure. The citable source for "
        "the epoch definitions the manuscript asserts.",
    ),
    dict(
        gap="3_sensor_history",
        doi="10.1016/j.rse.2016.04.008",
        which_claim="main:380-381 ('Collection 2 surface reflectance, "
        "harmonised to the Landsat-8 reference \\citep{roy2016}')",
        why="Performance of the Landsat surface-reflectance product itself. "
        "roy2016 covers L7->L8 harmonisation but not the SR retrieval error "
        "that both sensors carry into the NDSI.",
    ),
    dict(
        gap="3_automated_mapping",
        doi="10.1109/JSTARS.2013.2274668",
        which_claim="main:382-386 (NDSI threshold classification)",
        why="Head-to-head comparison of pixel-based (i.e. thresholded index) "
        "and object-based glacier classification, with accuracies. Establishes "
        "what a fixed NDSI threshold can and cannot achieve.",
    ),
    dict(
        gap="3_automated_mapping",
        doi="10.1016/0034-4257(95)00137-P",
        which_claim="main:382-383 ('NDSI threshold of 0.4 \\citep{dozier1989}')",
        why="dozier1989 defines the index; the 0.4 THRESHOLD the manuscript "
        "uses comes from the MODIS snow-mapping line of work. The threshold is "
        "currently asserted without its own source.",
    ),
    dict(
        gap="3_automated_mapping",
        doi="10.5194/tc-8-1885-2014",
        which_claim="main:327-330; R1",
        why="Repeat national inventories quantifying how much of a measured "
        "area change is real versus method-dependent - a regional-scale "
        "reality check on the manuscript's 40-year area trends.",
    ),
    dict(
        gap="3_automated_mapping",
        doi="10.1177/0309133309348112",
        which_claim="main:377-386",
        why="Review of glacier-mapping methods and their error characteristics; "
        "useful single entry point if the authors want one citation rather "
        "than five.",
    ),
]


def main() -> int:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()

    main_txt = MAIN_TEX.read_text(encoding="utf-8")
    main_lines = main_txt.splitlines()

    print("=" * 78)
    print("A1.7  Citation Gap 1 (uncited premise) and Gap 3 (observable error lit.)")
    print("=" * 78)
    print(f"git sha             : {sha}")
    print(f"main_sciadv.tex md5 : {md5(MAIN_TEX)}")
    print(f"SI_sciadv.tex md5   : {md5(SI_TEX)}")
    print()
    print("-- the sentence under audit (main:42-44) --")
    for i in range(41, 45):
        print(f"  {i + 1:4d}| {main_lines[i]}")
    print()
    print("-- its Introduction counterpart (main:69-76) --")
    for i in range(68, 76):
        print(f"  {i + 1:4d}| {main_lines[i]}")
    print()

    # ---------------- PART A ----------------
    print("-" * 78)
    print("PART A  Negative evidence for Gap 1: OpenAlex boolean title+abstract search")
    print("-" * 78)
    neg = []
    for q in NEGATIVE_QUERIES:
        res = openalex_boolean(q["filter"], per_page=10)
        res["label"] = q["label"]
        res["a_hit_would_mean"] = q["would_mean"]
        neg.append(res)
        cnt = res.get("count")
        print(f"  {q['label']:34s} count={str(cnt):>5s}   {q['filter'][:74]}")
        for h in (res.get("hits") or [])[:3]:
            print(f"        - {h['year']} {str(h['title'])[:86]}")
    print()

    # ---------------- PART B ----------------
    print("-" * 78)
    print("PART B  Crossref verification of candidate references")
    print("-" * 78)
    out = []
    for cand in CANDIDATES:
        rec = dict(cand)
        print(f"  {cand['gap']:32s} {cand['doi']:32s} ", end="", flush=True)
        meta = resolve_doi(cand["doi"])
        if meta:
            rec["doi_verified"] = True
            rec["crossref"] = meta
            print(
                f"OK  {meta['first_author']} {meta['year']}  "
                f"{(meta['container_title'] or '')[:34]}"
            )
        else:
            rec["doi_verified"] = False
            rec["crossref"] = None
            rec["doi"] = "NONE_FOUND"
            rec["unverified_doi_string"] = cand["doi"]
            print("NOT RESOLVED -> reported as NONE_FOUND")
        out.append(rec)

    n_ok = sum(1 for r in out if r["doi_verified"])
    print()
    print(f"verified {n_ok}/{len(out)} candidate DOIs against Crossref")

    payload = {
        "analysis": "a1_7_citation_gap_1_3",
        "git_sha": sha,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manuscript": {
            "main_tex": str(MAIN_TEX.relative_to(REPO)),
            "main_md5": md5(MAIN_TEX),
            "si_tex": str(SI_TEX.relative_to(REPO)),
            "si_md5": md5(SI_TEX),
            "abstract_premise_lines_42_44": main_lines[41:44],
            "introduction_lines_69_76": main_lines[68:76],
            "methods_landsat_lines_377_392": main_lines[376:392],
            "bib_keys": sorted(
                line.split("{", 1)[1].rstrip(",\n")
                for line in BIB.read_text(encoding="utf-8").splitlines()
                if line.startswith("@")
            ),
        },
        "gap1_negative_evidence": {
            "method": "OpenAlex REST API, filter=title_and_abstract.search with "
            "boolean AND of quoted phrases. Counts are whole-corpus counts, not "
            "page counts. Re-runnable.",
            "queries": neg,
        },
        "candidates": out,
        "verified_doi_count": n_ok,
        "candidate_count": len(out),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
