#!/usr/bin/env python3
"""Stage A4.2 -- verify every DOI proposed for citation gap GAP1_GAP3.

The proposing agent (a1_7_citation_gap_1_3.py) returned 51 candidate
references for "GAP1_GAP3_premise_and_observable" (main_sciadv.tex lines
42-44, 69-76, 377-392).  This script re-verifies each one *independently*
against the Crossref REST API using the same comparison rules and
tolerances as ``scripts/check_bib_dois.py``:

  - DOI must resolve at https://api.crossref.org/works/<doi>
  - Crossref first-author family name must equal the claimed first author
  - Crossref year must be within 1 of the claimed year (print/online lag)
  - Title similarity (difflib ratio, normalised) must be >= 0.75

Anything that fails is REJECTED and never reaches the BibTeX fragment.
A DataCite fallback (https://api.datacite.org/dois/<doi>) is tried for
DOIs Crossref does not know about (arXiv preprints register with DataCite);
a DataCite-only resolution is reported in full but is NOT promoted to a
Crossref verification and does not enter the fragment.

Outputs
  glacier_outputs/stage_a/a4_2_verify_gap1_gap3_dois.json
  paper/review/bib_candidates_GAP1_GAP3_premise_and_observable.bib

Neither paper/main_sciadv.tex, paper/SI_sciadv.tex nor
paper/references_sciadv.bib is written by this script; the md5s of the two
manuscript files are asserted unchanged before exit.

Usage:
    python scripts/stage_a/a4_2_verify_gap1_gap3_dois.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "glacier_outputs" / "stage_a" / "a4_2_verify_gap1_gap3_dois.json"
OUT_BIB = REPO / "paper" / "review" / "bib_candidates_GAP1_GAP3_premise_and_observable.bib"
MAIN_TEX = REPO / "paper" / "main_sciadv.tex"
SI_TEX = REPO / "paper" / "SI_sciadv.tex"
MAIN_BIB = REPO / "paper" / "references_sciadv.bib"
SIBLING_BIBS = [
    REPO / "paper" / "review" / "bib_candidates_GAP2_proxy_literature.bib",
    REPO / "paper" / "review" / "bib_candidates_GAP5_si_methods.bib",
]

CROSSREF = "https://api.crossref.org/works/"
DATACITE = "https://api.datacite.org/dois/"
MAILTO = "bijan.fallah01@gmail.com"
TITLE_FLOOR = 0.75          # identical to check_bib_dois.py
YEAR_TOLERANCE = 1          # identical to check_bib_dois.py

GAP = "GAP1_GAP3_premise_and_observable"

# --------------------------------------------------------------------------
# The 51 candidates exactly as proposed.  first_author is the claimed first
# author FAMILY name, year/title/venue the claimed metadata, which_claim the
# manuscript location the proposer says it supports.
# --------------------------------------------------------------------------
CANDIDATES: list[dict[str, str]] = [
    dict(first_author="Smith", year="2026",
         title="Predicting instabilities in transient landforms and interconnected ecosystems",
         venue="Nature Communications", doi="10.1038/s41467-026-68944-w",
         which_claim="main:42-44 'rolling-window statistics computed from it as indicators of destabilisation'; main:72-74 \\citep{boers2021,dakos2012}"),
    dict(first_author="van der Laan", year="2026",
         title="Early warning signals and tipping behaviour in Greenland's glacier periphery from large forcing ensembles",
         venue="EGU General Assembly 2026 abstract", doi="10.5194/egusphere-egu26-20432",
         which_claim="main:42-44, the AREA half of the second clause"),
    dict(first_author="Smith", year="2026",
         title="Estimating the Resilience of Non-Stationary Systems",
         venue="arXiv preprint", doi="10.48550/arXiv.2604.24345",
         which_claim="main:42-44; main:72-74"),
    dict(first_author="Giraldo Malca", year="2025",
         title="The loss of glacier resilience due to climate change throughout the Cordillera Blanca, Peru between 1984 and 2023",
         venue="Quaternary Science Advances", doi="10.1016/j.qsa.2025.100286",
         which_claim="main:42-44 second half; main:72-74"),
    dict(first_author="Boers", year="2021",
         title="Critical slowing down suggests that the western Greenland Ice Sheet is close to a tipping point",
         venue="Proceedings of the National Academy of Sciences", doi="10.1073/pnas.2024192118",
         which_claim="main:72-74 \\citep{boers2021,dakos2012} -- NOTE the existing key boers2021 is the AMOC paper"),
    dict(first_author="Rosier", year="2021",
         title="The tipping points and early warning indicators for Pine Island Glacier, West Antarctica",
         venue="The Cryosphere", doi="10.5194/tc-15-1501-2021",
         which_claim="main:72-74"),
    dict(first_author="Lenton", year="2024",
         title="Remotely sensing potential climate change tipping points across scales",
         venue="Nature Communications", doi="10.1038/s41467-023-44609-w",
         which_claim="main:42-44; main:72-74 'increasingly used as the input to time-series indicators'"),
    dict(first_author="Swingedouw", year="2020",
         title="Early Warning from Space for a Few Key Tipping Points in Physical, Biological, and Social-Ecological Systems",
         venue="Surveys in Geophysics", doi="10.1007/s10712-020-09604-6",
         which_claim="main:72-74 -- proposer could NOT verify cryosphere content, check before citing"),
    dict(first_author="Smith", year="2022",
         title="Empirical evidence for recent global shifts in vegetation resilience",
         venue="Nature Climate Change", doi="10.1038/s41558-022-01352-2",
         which_claim="main:72-74"),
    dict(first_author="Forzieri", year="2022",
         title="Emerging signals of declining forest resilience under climate change",
         venue="Nature", doi="10.1038/s41586-022-04959-9",
         which_claim="main:72-74"),
    dict(first_author="Verbesselt", year="2016",
         title="Remotely sensed resilience of tropical forests",
         venue="Nature Climate Change", doi="10.1038/nclimate3108",
         which_claim="main:72-74"),
    dict(first_author="van Belzen", year="2017",
         title="Vegetation recovery in tidal marshes reveals critical slowing down under increased inundation",
         venue="Nature Communications", doi="10.1038/ncomms15811",
         which_claim="main:72-74"),
    dict(first_author="Wagner", year="2015",
         title="False alarms: How early warning signals falsely predict abrupt sea ice loss",
         venue="Geophysical Research Letters", doi="10.1002/2015GL066297",
         which_claim="main:72-74; R4 response-time admissibility criterion"),
    dict(first_author="Bathiany", year="2016",
         title="Statistical indicators of Arctic sea-ice stability - prospects and limitations",
         venue="The Cryosphere", doi="10.5194/tc-10-1631-2016",
         which_claim="main:72-74; R4"),
    dict(first_author="Smith", year="2023",
         title="Reliability of resilience estimation based on multi-instrument time series",
         venue="Earth System Dynamics", doi="10.5194/esd-14-173-2023",
         which_claim="R4; main:386-391 sensor epochs and the Landsat-7 SLC failure"),
    dict(first_author="Smith", year="2023",
         title="Reliability of vegetation resilience estimates depends on biomass density",
         venue="Nature Ecology & Evolution", doi="10.1038/s41559-023-02194-7",
         which_claim="R4; main:72-74"),
    dict(first_author="Rietkerk", year="2025",
         title="Ambiguity of early warning signals for climate tipping points",
         venue="Nature Climate Change", doi="10.1038/s41558-025-02328-8",
         which_claim="main:72-74; R4"),
    dict(first_author="Livina", year="2013",
         title="A recent tipping point in the Arctic sea-ice cover: abrupt and persistent increase in the seasonal cycle since 2007",
         venue="The Cryosphere", doi="10.5194/tc-7-275-2013",
         which_claim="main:72-74"),
    dict(first_author="Marshall", year="2021",
         title="Regime Shifts in Glacier and Ice Sheet Response to Climate Change: Examples From the Northern Hemisphere",
         venue="Frontiers in Climate", doi="10.3389/fclim.2021.702585",
         which_claim="main:133-138 the regime-shift framing R1 argues against"),
    dict(first_author="Haeberli", year="2000",
         title="Glacier monitoring within the Global Climate Observing System",
         venue="Annals of Glaciology", doi="10.3189/172756400781820192",
         which_claim="main:42-43 'satellite-derived planform area as a proxy for glacier state'; main:69-72"),
    dict(first_author="Haeberli", year="2007",
         title="Integrated monitoring of mountain glaciers as key indicators of global climate change: the European Alps",
         venue="Annals of Glaciology", doi="10.3189/172756407782871512",
         which_claim="main:42-43; main:69-72"),
    dict(first_author="Bojinski", year="2014",
         title="The Concept of Essential Climate Variables in Support of Climate Research, Applications, and Policy",
         venue="Bulletin of the American Meteorological Society", doi="10.1175/BAMS-D-13-00047.1",
         which_claim="main:42-43"),
    dict(first_author="Paul", year="2015",
         title="The glaciers climate change initiative: Methods for creating glacier area, elevation change and velocity products",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2013.07.043",
         which_claim="main:42-43; main:377-383 the Landsat area pipeline"),
    dict(first_author="Paul", year="2004",
         title="Rapid disintegration of Alpine glaciers observed with satellite data",
         venue="Geophysical Research Letters", doi="10.1029/2004GL020816",
         which_claim="main:42-43; main:71-72 'underlies regional change assessments'"),
    dict(first_author="Zemp", year="2015",
         title="Historically unprecedented global glacier decline in the early 21st century",
         venue="Journal of Glaciology", doi="10.3189/2015JoG15J017",
         which_claim="main:42-43"),
    dict(first_author="Paul", year="2009",
         title="Recommendations for the compilation of glacier inventory data from digital sources",
         venue="Annals of Glaciology", doi="10.3189/172756410790595778",
         which_claim="main:42-43; main:377-386"),
    dict(first_author="The GlaMBIE Team", year="2025",
         title="Community estimate of global glacier mass changes from 2000 to 2023",
         venue="Nature", doi="10.1038/s41586-024-08545-z",
         which_claim="main:42-43; main:100-102 why mass is the independent record"),
    dict(first_author="Paul", year="2013",
         title="On the accuracy of glacier outlines derived from remote-sensing data",
         venue="Annals of Glaciology", doi="10.3189/2013AoG63A296",
         which_claim="main:377-386 the NDSI pipeline; main:327-330 'Honest limits'"),
    dict(first_author="Paul", year="2017",
         title="Error sources and guidelines for quality assessment of glacier area, elevation change, and velocity products derived from satellite data in the Glaciers_cci project",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2017.08.038",
         which_claim="main:377-386; main:327-330"),
    dict(first_author="Racoviteanu", year="2009",
         title="Challenges and recommendations in mapping of glacier parameters from space: results of the 2008 Global Land Ice Measurements from Space (GLIMS) workshop, Boulder, Colorado, USA",
         venue="Annals of Glaciology", doi="10.3189/172756410790595804",
         which_claim="main:377-386"),
    dict(first_author="Paul", year="2004",
         title="Combining satellite multispectral image data and a digital elevation model for mapping debris-covered glaciers",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2003.11.007",
         which_claim="main:328-329 'debris-covered tongues are systematically under-detected'"),
    dict(first_author="Scherler", year="2018",
         title="Global Assessment of Supraglacial Debris-Cover Extents",
         venue="Geophysical Research Letters", doi="10.1029/2018GL080158",
         which_claim="main:328-329; R2/R5"),
    dict(first_author="Herreid", year="2020",
         title="The state of rock debris covering Earth's glaciers",
         venue="Nature Geoscience", doi="10.1038/s41561-020-0615-0",
         which_claim="main:328-329"),
    dict(first_author="Molg", year="2018",
         title="A consistent glacier inventory for Karakoram and Pamir derived from Landsat data: distribution of debris cover and mapping challenges",
         venue="Earth System Science Data", doi="10.5194/essd-10-1807-2018",
         which_claim="main:328-329"),
    dict(first_author="Burns", year="2014",
         title="Using atmospherically-corrected Landsat imagery to measure glacier area change in the Cordillera Blanca, Peru from 1987 to 2010",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2013.08.026",
         which_claim="main:379-380 'cloud-masked median summer composites'"),
    dict(first_author="Racoviteanu", year="2008",
         title="Optical Remote Sensing of Glacier Characteristics: A Review with Focus on the Himalaya",
         venue="Sensors", doi="10.3390/s8053355",
         which_claim="main:328-330; main:379-383"),
    dict(first_author="Paul", year="2009",
         title="A new glacier inventory for the Svartisen region, Norway, from Landsat ETM+ data: challenges and change assessment",
         venue="Journal of Glaciology", doi="10.3189/002214309789471003",
         which_claim="main:379-383"),
    dict(first_author="Selkowitz", year="2015",
         title="An Automated Approach for Mapping Persistent Ice and Snow Cover over High Latitude Regions",
         venue="Remote Sensing", doi="10.3390/rs8010016",
         which_claim="main:379-386 the automated multi-year classification"),
    dict(first_author="Paul", year="2016",
         title="Glacier Remote Sensing Using Sentinel-2. Part II: Mapping Glacier Extents and Surface Facies, and Comparison to Landsat 8",
         venue="Remote Sensing", doi="10.3390/rs8070575",
         which_claim="main:379-383"),
    dict(first_author="Zhu", year="2015",
         title="Improvement and expansion of the Fmask algorithm: cloud, cloud shadow, and snow detection for Landsats 4-7, 8, and Sentinel 2 images",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2014.12.014",
         which_claim="main:379-380 'cloud-masked'"),
    dict(first_author="Foga", year="2017",
         title="Cloud detection algorithm comparison and validation for operational Landsat data products",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2017.03.026",
         which_claim="main:379-380"),
    dict(first_author="Prinz", year="2018",
         title="Mapping the Loss of Mt. Kenya's Glaciers: An Example of the Challenges of Satellite Monitoring of Very Small Glaciers",
         venue="Geosciences", doi="10.3390/geosciences8050174",
         which_claim="main:45-46 'glaciers larger than 1 km^2'; main:327-330"),
    dict(first_author="Winsvold", year="2016",
         title="Regional Glacier Mapping Using Optical Satellite Data Time Series",
         venue="IEEE JSTARS", doi="10.1109/JSTARS.2016.2527063",
         which_claim="main:377-391 annual area from a Landsat time series"),
    dict(first_author="Chen", year="2011",
         title="A simple and effective method for filling gaps in Landsat ETM+ SLC-off images",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2010.12.010",
         which_claim="main:388-391 the Landsat-7 scan-line-corrector failure (generic method paper, not a glacier study)"),
    dict(first_author="Ju", year="2008",
         title="The availability of cloud-free Landsat ETM+ data over the conterminous United States and globally",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2007.08.011",
         which_claim="main:126-131 glaciers observed per year; main:379-380"),
    dict(first_author="Wulder", year="2019",
         title="Current status of Landsat program, science, and applications",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2019.02.015",
         which_claim="main:386-391 sensor epochs, SLC failure"),
    dict(first_author="Vermote", year="2016",
         title="Preliminary analysis of the performance of the Landsat 8/OLI land surface reflectance product",
         venue="Remote Sensing of Environment", doi="10.1016/j.rse.2016.04.008",
         which_claim="main:380-381 Collection 2 surface reflectance"),
    dict(first_author="Rastner", year="2014",
         title="A Comparison of Pixel- and Object-Based Glacier Classification With Optical Satellite Images",
         venue="IEEE JSTARS", doi="10.1109/JSTARS.2013.2274668",
         which_claim="main:382-386 NDSI threshold classification"),
    dict(first_author="Hall", year="1995",
         title="Development of methods for mapping global snow cover using moderate resolution imaging spectroradiometer data",
         venue="Remote Sensing of Environment", doi="10.1016/0034-4257(95)00137-P",
         which_claim="main:382-383 'a Normalised Difference Snow Index threshold of 0.4'"),
    dict(first_author="Winsvold", year="2014",
         title="Glacier area and length changes in Norway from repeat inventories",
         venue="The Cryosphere", doi="10.5194/tc-8-1885-2014",
         which_claim="main:327-330; R1"),
    dict(first_author="Bhambri", year="2009",
         title="Glacier mapping: a review with special reference to the Indian Himalayas",
         venue="Progress in Physical Geography: Earth and Environment", doi="10.1177/0309133309348112",
         which_claim="main:377-386"),
]

# --------------------------------------------------------------------------
# Caveats carried forward from the proposing agent, or observable directly in
# the Crossref record.  These are NOT verification failures -- every entry
# below passed -- they are things the authors must know before citing.
# Keyed by DOI.  Nothing here is invented; each is either a quotation of the
# proposer's own stated qualification or a fact visible in the registry record.
# --------------------------------------------------------------------------
CAVEATS: dict[str, str] = {
    "10.1038/s41467-026-68944-w":
        "the variable is glacier SURFACE VELOCITY (ITS_LIVE), not planform area; "
        "the paper computes no area or extent indicator",
    "10.5194/egusphere-egu26-20432":
        "Crossref type is posted-content: an EGU General Assembly abstract, not a "
        "peer-reviewed paper, and the time series are OGGM MODEL output, not satellite",
    "10.1016/j.qsa.2025.100286":
        "infers loss of resilience from Landsat AREA, but by correlation and a level "
        "break at 2012, not by rolling-window AR(1) or variance",
    "10.1073/pnas.2024192118":
        "the existing bib key boers2021 points at the AMOC paper (Nature Climate "
        "Change, 10.1038/s41558-021-01097-4); this Greenland Ice Sheet paper is a "
        "DIFFERENT work and is absent from the bibliography",
    "10.1007/s10712-020-09604-6":
        "the proposing agent could not open the full text and could NOT verify how "
        "much cryosphere content this carries -- check before citing",
    "10.1038/s41586-024-08545-z":
        "cuts against the premise as much as for it: the flagship global glacier "
        "state assessment is MASS-based, not area-based",
    "10.1016/j.rse.2017.08.038":
        "its abstract does NOT mention the Landsat-7 SLC-off failure -- do not cite "
        "it for that",
    "10.1016/j.rse.2010.12.010":
        "a generic Landsat gap-filling method paper, NOT a glacier study; no "
        "publication was found quantifying the SLC-off effect on glacier AREA series",
    "10.3390/rs8010016":
        "Crossref issues this as 2015 but the record is volume 8, i.e. the 2016 "
        "issue of Remote Sensing; it is widely cited as 2016 -- check before keying",
    "10.1016/j.rse.2013.07.043":
        "Crossref print year is 2015; it appeared online in 2013 and is sometimes "
        "cited as 2013",
    "10.1016/j.rse.2013.08.026":
        "the DOI is rse.2013.08.026, not the .09.026 that circulates in some "
        "reference lists",
}

# --------------------------------------------------------------------------
# text normalisation, following scripts/check_bib_dois.py
# --------------------------------------------------------------------------
_TEX_ACCENT = re.compile(r"\\[\"'`^~=.uvHtcdbr]\s*\{?(\w)\}?")


def strip_tex(value: str) -> str:
    value = _TEX_ACCENT.sub(r"\1", value)
    value = re.sub(r"[{}\\]", "", value)
    value = re.sub(r"\s+", " ", value)
    value = unicodedata.normalize("NFKD", value)
    return "".join(c for c in value if not unicodedata.combining(c)).strip()


def norm_name(value: str) -> str:
    """Family-name comparison key: accents dropped, punctuation dropped."""
    value = strip_tex(value).lower()
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def clean_title(value: str) -> str:
    """Crossref titles carry JATS markup and HTML entities."""
    value = re.sub(r"<[^>]+>", "", value)
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def title_key(value: str) -> str:
    return strip_tex(clean_title(value)).lower()


# --------------------------------------------------------------------------
# registry access
# --------------------------------------------------------------------------
def _get_json(url: str, accept: str | None = None) -> dict | None:
    headers = {"User-Agent": f"stage-a-bibcheck ({MAILTO})"}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as fh:
                return json.load(fh)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(1.5 * (attempt + 1))
    return None


def crossref(doi: str) -> dict | None:
    url = CROSSREF + urllib.parse.quote(doi) + f"?mailto={MAILTO}"
    payload = _get_json(url)
    return None if payload is None else payload.get("message")


def datacite(doi: str) -> dict | None:
    url = DATACITE + urllib.parse.quote(doi)
    payload = _get_json(url, accept="application/vnd.api+json")
    return None if payload is None else (payload.get("data") or {}).get("attributes")


def crossref_bibliographic(query: str, rows: int = 5) -> list[dict]:
    """One genuine attempt to find a DOI from a free-text bibliographic query."""
    url = (CROSSREF.rstrip("/")
           + "?query.bibliographic=" + urllib.parse.quote(query)
           + f"&rows={rows}&mailto={MAILTO}")
    payload = _get_json(url)
    if payload is None:
        return []
    return (payload.get("message") or {}).get("items") or []


# --------------------------------------------------------------------------
# metadata extraction
# --------------------------------------------------------------------------
def crossref_year(meta: dict) -> int | None:
    for field in ("published-print", "published-online", "issued", "created"):
        parts = (meta.get(field) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def crossref_all_years(meta: dict) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for field in ("published-print", "published-online", "issued", "created"):
        parts = (meta.get(field) or {}).get("date-parts") or []
        out[field] = int(parts[0][0]) if parts and parts[0] and parts[0][0] else None
    return out


def crossref_first_author(meta: dict) -> tuple[str, str]:
    """Return (family_or_name, kind) where kind is 'family' | 'name' | 'none'."""
    authors = meta.get("author") or []
    if not authors:
        return "", "none"
    a = authors[0]
    if a.get("family"):
        return clean_title(a["family"]), "family"
    if a.get("name"):
        return clean_title(a["name"]), "name"
    return "", "none"


def name_matches(claimed: str, found: str) -> tuple[bool, str]:
    """Family-name comparison, strict with one named exception.

    Exception: compound surnames and name particles.  "Giraldo Malca" vs
    "Malca", "van der Laan" vs "Laan" -- one is a contiguous token
    subsequence of the other.  Everything else is a mismatch.
    """
    c, f = norm_name(claimed), norm_name(found)
    if not c or not f:
        return False, "one side empty"
    if c == f:
        return True, "exact"
    ct, ft = c.split(), f.split()
    if len(ct) != len(ft):
        short, long_ = (ct, ft) if len(ct) < len(ft) else (ft, ct)
        for i in range(len(long_) - len(short) + 1):
            if long_[i:i + len(short)] == short:
                return True, "token-subsequence (compound surname)"
    return False, "differ"


# --------------------------------------------------------------------------
# BibTeX emission
# --------------------------------------------------------------------------
_ACCENT_TEX = {
    "\u00e0": r"\`a", "\u00e1": r"\'a", "\u00e2": r"\^a", "\u00e3": r"\~a", "\u00e4": r'\"a',
    "\u00e5": r"{\aa}", "\u00e6": r"{\ae}", "\u00e7": r"\c{c}",
    "\u00e8": r"\`e", "\u00e9": r"\'e", "\u00ea": r"\^e", "\u00eb": r'\"e',
    "\u00ec": r"\`i", "\u00ed": r"\'i", "\u00ee": r"\^i", "\u00ef": r'\"i',
    "\u00f1": r"\~n",
    "\u00f2": r"\`o", "\u00f3": r"\'o", "\u00f4": r"\^o", "\u00f5": r"\~o", "\u00f6": r'\"o',
    "\u00f8": r"{\o}", "\u0153": r"{\oe}",
    "\u00f9": r"\`u", "\u00fa": r"\'u", "\u00fb": r"\^u", "\u00fc": r'\"u',
    "\u00fd": r"\'y", "\u00ff": r'\"y', "\u00df": r"{\ss}",
    "\u0107": r"\'c", "\u010d": r"\v{c}", "\u0111": r"{\dj}", "\u011b": r"\v{e}",
    "\u0142": r"{\l}", "\u0144": r"\'n", "\u0159": r"\v{r}", "\u015b": r"\'s",
    "\u0161": r"\v{s}", "\u017a": r"\'z", "\u017c": r"\.z", "\u017e": r"\v{z}",
    "\u0105": r"\k{a}", "\u0119": r"\k{e}", "\u016f": r"\r{u}", "\u0151": r"\H{o}",
    "\u0171": r"\H{u}", "\u0131": r"{\i}",
}
_PUNCT_TEX = {
    "\u2013": "--", "\u2014": "---", "\u2018": "`", "\u2019": "'",
    "\u201c": "``", "\u201d": "''", "\u2212": "-", "\u00a0": " ",
    "\u00b0": r"$^\circ$",
}


def _accent_for(ch: str) -> str | None:
    if ch in _ACCENT_TEX:
        return _ACCENT_TEX[ch]
    low = ch.lower()
    if low in _ACCENT_TEX:
        rep = _ACCENT_TEX[low]
        # uppercase the base letter of the accent command: \"o -> \"O
        return re.sub(r"([a-z])(?![\s\S]*[a-z])", lambda m: m.group(1).upper(), rep, count=1)
    return None


def to_tex(value: str) -> str:
    out = []
    for ch in value:
        if ch in _PUNCT_TEX:
            out.append(_PUNCT_TEX[ch])
            continue
        if ord(ch) < 128:
            out.append(ch)
            continue
        rep = _accent_for(ch)
        if rep is not None:
            out.append(rep)
        else:
            nfkd = unicodedata.normalize("NFKD", ch)
            stripped = "".join(c for c in nfkd if not unicodedata.combining(c))
            out.append(stripped if stripped.isascii() else "")
    text = "".join(out)
    text = text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    return re.sub(r"\s+", " ", text).strip()


def format_authors(meta: dict) -> str:
    parts = []
    for a in meta.get("author") or []:
        fam, giv = a.get("family"), a.get("given")
        if fam and giv:
            parts.append(f"{clean_title(fam)}, {clean_title(giv)}")
        elif fam:
            parts.append(clean_title(fam))
        elif a.get("name"):
            parts.append("{" + clean_title(a["name"]) + "}")
    return " and ".join(parts)


def bibkey_base(family: str, year: str) -> str:
    key = norm_name(family)
    key = re.sub(r"^the\s+", "", key)          # "The GlaMBIE Team" -> glambieteam
    key = re.sub(r"[^a-z0-9]", "", key)
    return key + str(year)


def emit_entry(key: str, meta: dict, doi: str, kind: str) -> str:
    authors = to_tex(format_authors(meta))
    title = to_tex(clean_title((meta.get("title") or [""])[0]))
    container = meta.get("container-title") or []
    journal = to_tex(clean_title(container[0])) if container else ""
    volume = clean_title(str(meta.get("volume") or ""))
    pages = clean_title(str(meta.get("page") or ""))
    if not pages and meta.get("article-number"):
        pages = clean_title(str(meta["article-number"]))
    pages = re.sub(r"(?<!-)-(?!-)", "--", pages)
    year = crossref_year(meta)

    lines = [f"@{kind}{{{key},",
             f"  author  = {{{authors}}},",
             f"  title   = {{{title}}},"]
    if journal:
        lines.append(f"  journal = {{{journal}}},")
    elif meta.get("publisher"):
        # posted-content (preprints, conference abstracts) has no container
        lines.append(f"  howpublished = {{{to_tex(clean_title(str(meta['publisher'])))}}},")
    if volume:
        lines.append(f"  volume  = {{{volume}}},")
    if pages:
        lines.append(f"  pages   = {{{pages}}},")
    lines.append(f"  year    = {{{year}}},")
    lines.append(f"  doi     = {{{doi}}}")
    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
def existing_keys(paths) -> set[str]:
    keys: set[str] = set()
    for p in paths:
        if p.exists():
            keys |= set(re.findall(r"^@\w+\{([^,]+),", p.read_text(), flags=re.M))
    return keys


def existing_dois(paths) -> dict[str, str]:
    """doi(lower) -> 'file:key'."""
    found: dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        text = p.read_text()
        for m in re.finditer(r"^@\w+\{([^,]+),(.*?)\n\}", text, flags=re.M | re.S):
            key, body = m.group(1), m.group(2)
            dm = re.search(r"doi\s*=\s*\{([^}]+)\}", body, flags=re.I)
            if dm:
                found[dm.group(1).strip().lower()] = f"{p.name}:{key}"
    return found


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                         capture_output=True, text=True).stdout.strip()
    main_md5_before, si_md5_before = md5(MAIN_TEX), md5(SI_TEX)

    print("=" * 78)
    print(f"Stage A4.2  verify DOIs for {GAP}")
    print(f"git sha {sha}   {len(CANDIDATES)} candidates")
    print(f"rules: title similarity >= {TITLE_FLOOR}, |year diff| <= {YEAR_TOLERANCE},")
    print("       Crossref first-author family must match the claim")
    print("=" * 78)

    accepted: list[dict] = []
    rejected: list[dict] = []
    datacite_only: list[dict] = []
    n = len(CANDIDATES)

    for i, cand in enumerate(CANDIDATES, 1):
        doi = cand["doi"].strip()
        record = {
            "doi": doi,
            "title_claimed": cand["title"],
            "first_author_claimed": cand["first_author"],
            "year_claimed": cand["year"],
            "venue_claimed": cand["venue"],
            "which_claim": cand["which_claim"],
        }
        if doi in CAVEATS:
            record["caveat"] = CAVEATS[doi]
        meta = crossref(doi)

        if meta is None:
            # --- Crossref does not know it.  Try DataCite, then one genuine
            #     Crossref bibliographic query on the claimed title.
            dc = datacite(doi)
            hits = crossref_bibliographic(f"{cand['first_author']} {cand['title']}", rows=3)
            best = None
            if hits:
                h = hits[0]
                htitle = clean_title((h.get("title") or [""])[0])
                best = {
                    "doi": h.get("DOI", ""),
                    "title": htitle,
                    "similarity": round(SequenceMatcher(
                        None, title_key(htitle), title_key(cand["title"])).ratio(), 3),
                }
            record["crossref_bibliographic_best_hit"] = best

            if dc is None:
                record["registry"] = "none"
                record["reason"] = (
                    "DOI does not resolve at Crossref or DataCite"
                    + (f"; nearest Crossref bibliographic hit was {best['doi']} "
                       f"(title similarity {best['similarity']})" if best else
                       "; a Crossref bibliographic query for the claimed title returned nothing"))
                rejected.append(record)
                print(f"[{i:2d}/{n}] REJECT  {doi}  -- unresolved at both registries")
                time.sleep(0.25)
                continue

            dc_titles = [t.get("title", "") for t in (dc.get("titles") or [])]
            dc_title = clean_title(dc_titles[0]) if dc_titles else ""
            creators = dc.get("creators") or []
            dc_family = ""
            if creators:
                dc_family = creators[0].get("familyName") or creators[0].get("name") or ""
                if "," in dc_family:
                    dc_family = dc_family.split(",")[0]
            dc_year = dc.get("publicationYear")
            ratio = (SequenceMatcher(None, title_key(dc_title),
                                     title_key(cand["title"])).ratio() if dc_title else 0.0)
            ok_name, how = name_matches(cand["first_author"], dc_family)
            ok_year = (dc_year is not None
                       and abs(int(cand["year"]) - int(dc_year)) <= YEAR_TOLERANCE)
            agrees = ok_name and ok_year and ratio >= TITLE_FLOOR
            record.update({
                "registry": "datacite",
                "datacite_first_author": clean_title(dc_family),
                "datacite_year": str(dc_year) if dc_year else "",
                "datacite_title": dc_title,
                "datacite_type": (dc.get("types") or {}).get("resourceTypeGeneral", ""),
                "title_similarity": round(ratio, 3),
                "name_match": ok_name, "name_match_how": how, "year_match": ok_year,
                "reason": (
                    "not registered with Crossref; the DataCite record agrees with the "
                    "claim on author, year and title, but this is a preprint DOI and the "
                    "verification rule for this stage is Crossref -- excluded from the "
                    "fragment, safe to add BY HAND as @misc if the authors want the preprint"
                    if agrees else
                    "not registered with Crossref, and the DataCite record does not match "
                    "the claimed author/year/title"),
            })
            datacite_only.append(record)
            rejected.append(record)
            print(f"[{i:2d}/{n}] DATACITE-ONLY {doi}  name={ok_name} year={ok_year} "
                  f"title~{ratio:.2f}")
            time.sleep(0.25)
            continue

        cr_family, family_kind = crossref_first_author(meta)
        cr_title = clean_title((meta.get("title") or [""])[0])
        cr_year = crossref_year(meta)
        cr_years = crossref_all_years(meta)
        container = meta.get("container-title") or []
        cr_venue = clean_title(container[0]) if container else ""

        problems = []
        ok_name, how = name_matches(cand["first_author"], cr_family)
        if family_kind == "none":
            problems.append("AUTHOR: the Crossref record carries no author list")
        elif not ok_name:
            problems.append(f"AUTHOR claimed={cand['first_author']!r} crossref={cr_family!r}")

        # Year: pass if ANY Crossref date field lands within tolerance.  Print
        # and online years genuinely differ by more than a year for some
        # Elsevier records (in-press -> issue assignment).
        year_ok = any(v is not None and abs(int(cand["year"]) - v) <= YEAR_TOLERANCE
                      for v in cr_years.values())
        if not year_ok:
            problems.append(f"YEAR claimed={cand['year']} crossref={cr_years}")

        ratio = SequenceMatcher(None, title_key(cr_title), title_key(cand["title"])).ratio()
        if ratio < TITLE_FLOOR:
            problems.append(f"TITLE similarity {ratio:.2f} crossref={cr_title!r}")

        record.update({
            "registry": "crossref",
            "crossref_first_author": cr_family,
            "crossref_year": str(cr_year) if cr_year else "",
            "crossref_year_fields": cr_years,
            "crossref_title": cr_title,
            "crossref_container": cr_venue,
            "crossref_type": meta.get("type", ""),
            "title_similarity": round(ratio, 3),
            "name_match_how": how if ok_name else "differ",
        })

        if problems:
            record["reason"] = "; ".join(problems)
            rejected.append(record)
            print(f"[{i:2d}/{n}] REJECT  {doi}  -- {record['reason']}")
        else:
            record["_meta"] = meta
            accepted.append(record)
            flag = "" if how == "exact" else f"  ({how})"
            print(f"[{i:2d}/{n}] OK      {doi}  {cr_family} {cr_year} title~{ratio:.2f}{flag}")
        time.sleep(0.25)

    # ---------------- bibkeys, with collision handling ----------------------
    reserved = existing_keys([MAIN_BIB] + SIBLING_BIBS)
    grouped: dict[str, list[dict]] = {}
    for rec in accepted:
        base = bibkey_base(rec["crossref_first_author"] or rec["first_author_claimed"],
                           rec["crossref_year"] or rec["year_claimed"])
        grouped.setdefault(base, []).append(rec)

    key_notes: list[str] = []
    letters = "abcdefghijklmnopqrstuvwxyz"
    for base, recs in sorted(grouped.items()):
        recs.sort(key=lambda r: title_key(r["crossref_title"]))
        clash_external = base in reserved
        if len(recs) == 1 and not clash_external:
            recs[0]["bibkey"] = base
            continue
        j = 0
        for r in recs:
            while f"{base}{letters[j]}" in reserved:
                j += 1
            r["bibkey"] = f"{base}{letters[j]}"
            j += 1
        if clash_external:
            key_notes.append(
                f"'{base}' is already a key in an existing .bib, so this fragment uses "
                + ", ".join(r["bibkey"] for r in recs))
        if len(recs) > 1:
            key_notes.append(
                f"'{base}' collides within this fragment: "
                + "; ".join(f"{r['bibkey']} = {r['crossref_title'][:70]}" for r in recs))

    # ---------------- duplicate detection ----------------------------------
    prior = existing_dois([MAIN_BIB] + SIBLING_BIBS)
    dup_existing = []
    for rec in accepted:
        hit = prior.get(rec["doi"].lower())
        if hit:
            dup_existing.append({"doi": rec["doi"], "bibkey": rec["bibkey"], "already_in": hit})
            rec["duplicate_of"] = hit

    seen: dict[str, str] = {}
    dup_within = []
    for cand in CANDIDATES:
        d = cand["doi"].lower()
        if d in seen:
            dup_within.append({"doi": cand["doi"], "titles": [seen[d], cand["title"]]})
        seen[d] = cand["title"]

    # ---------------- write the fragment -----------------------------------
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        f"% BibTeX fragment for citation gap {GAP}",
        "% Manuscript targets: main_sciadv.tex lines 42-44, 69-76, 377-392.",
        "% Generated by scripts/stage_a/a4_2_verify_gap1_gap3_dois.py",
        f"% git sha {sha}, generated {stamp}",
        "%",
        f"% {len(CANDIDATES)} candidates were proposed; {len(accepted)} survived independent",
        f"% Crossref verification (first-author family name, year within {YEAR_TOLERANCE},",
        f"% title similarity >= {TITLE_FLOOR}); {len(rejected)} were rejected.  Every rejection",
        "% and its reason is in glacier_outputs/stage_a/a4_2_verify_gap1_gap3_dois.json.",
        "%",
        "% Every author, title, journal, volume, page and year below is verbatim from the",
        "% Crossref API record for the DOI on the same entry.  Nothing was typed from",
        "% memory.  Title capitalisation is Crossref's -- add {brace protection} for",
        "% proper nouns before merging if the bibliography style lowercases titles.",
        "%",
        "% DO NOT merge blindly: entries marked DUPLICATE already exist in",
        "% paper/references_sciadv.bib or in a sibling gap fragment, and entries",
        "% marked CAVEAT carry a qualification the citing sentence must respect.",
        "",
    ]
    for rec in sorted(accepted, key=lambda r: r["bibkey"]):
        lines.append(f"% supports: {rec['which_claim']}")
        if rec.get("caveat"):
            lines.append(f"% CAVEAT: {rec['caveat']}")
        if rec.get("duplicate_of"):
            lines.append(f"% DUPLICATE: this DOI is already present as {rec['duplicate_of']}")
        kind = "article" if rec["crossref_type"] in ("journal-article", "") else "misc"
        lines.append(emit_entry(rec["bibkey"], rec["_meta"], rec["doi"], kind))
        lines.append("")
    OUT_BIB.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIB.write_text("\n".join(lines))

    # ---------------- JSON --------------------------------------------------
    for rec in accepted:
        rec.pop("_meta", None)
    payload = {
        "script": "scripts/stage_a/a4_2_verify_gap1_gap3_dois.py",
        "gap": GAP,
        "git_sha": sha,
        "generated_utc": stamp,
        "manuscript_md5": {"main_sciadv.tex": md5(MAIN_TEX), "SI_sciadv.tex": md5(SI_TEX)},
        "verification_rule": {
            "registry": "https://api.crossref.org/works/<doi>",
            "fallback": "https://api.datacite.org/dois/<doi> (reported in full, never accepted)",
            "title_similarity_floor": TITLE_FLOOR,
            "year_tolerance": YEAR_TOLERANCE,
            "first_author": "Crossref family name must match the claim; compound-surname "
                            "token subsequence is the only allowed exception",
            "source": "same comparison and tolerances as scripts/check_bib_dois.py",
        },
        "n_candidates": len(CANDIDATES),
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "n_datacite_only": len(datacite_only),
        "bibkey_notes": key_notes,
        "duplicate_dois_within_proposal": dup_within,
        "duplicates_with_existing_bibs": dup_existing,
        "bib_fragment_path": str(OUT_BIB.relative_to(REPO)),
        "accepted": accepted,
        "rejected": rejected,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    # ---------------- report -----------------------------------------------
    print()
    print("=" * 78)
    print(f"ACCEPTED {len(accepted)} / {len(CANDIDATES)}")
    print(f"REJECTED {len(rejected)} / {len(CANDIDATES)}")
    for r in rejected:
        print(f"  - {r['doi']}  ({r['first_author_claimed']} {r['year_claimed']}): {r['reason']}")
    if key_notes:
        print("\nBIBKEY NOTES")
        for note in key_notes:
            print(f"  - {note}")
    if dup_existing:
        print("\nDOIs ALREADY IN AN EXISTING .bib (do not merge twice)")
        for d in dup_existing:
            print(f"  - {d['doi']} -> {d['already_in']}")
    if dup_within:
        print("\nDUPLICATE DOIs WITHIN THE PROPOSAL")
        for d in dup_within:
            print(f"  - {d['doi']}: {d['titles']}")
    print(f"\nwrote {OUT_BIB}")
    print(f"wrote {OUT_JSON}")

    assert md5(MAIN_TEX) == main_md5_before, "main_sciadv.tex changed -- must not happen"
    assert md5(SI_TEX) == si_md5_before, "SI_sciadv.tex changed -- must not happen"
    print(f"\nmanuscript md5 unchanged: main={main_md5_before} SI={si_md5_before}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
