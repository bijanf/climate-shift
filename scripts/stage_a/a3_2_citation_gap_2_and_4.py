"""A3.2 --- Citation Gap 2 (proxy literature) and Gap 4 (applied literature).

Context
-------
The Nature Communications editor's single stated ground for rejecting the
previous manuscript was "there is a lack of comparison to published
proxy-based studies".  ``paper/review/CITATION_GAP_REGISTER.md`` locates the
same failure in the current manuscript:

  Gap 2 --- the manuscript evaluates satellite-derived planform area as a proxy
            for glacier mass balance against geodetic mass balance, and cites
            none of the established literature that does exactly this for other
            proxies (snowline / ELA / AAR / extent / elevation change), none of
            the literature on how glacier area change is handled *inside*
            geodetic mass balance, and none of the literature that quantifies
            how well glacier geometry predicts glacier mass.
  Gap 4 --- the manuscript quantifies a consequence in R5 ("for one in four
            glaciers, mass change exceeding 0.25 m w.e. yr^-1 is invisible to
            area monitoring") and cites nobody who is harmed by that
            invisibility: no glacier hydrology, no sea-level, no hazard.

What this script does
---------------------
The candidate list below was assembled by hand from repeated web searches
(July 2026).  For each candidate this script records ONLY a DOI and a short
human-written rationale.  Every other bibliographic field --- first author,
year, title, container title, volume, page --- is fetched live from the
**Crossref REST API** and written to the JSON exactly as Crossref returned it.
Nothing bibliographic is typed from memory.

That design is deliberate: ``scripts/check_bib_dois.py`` exists because this
bibliography previously carried two entries whose DOI resolved to a real paper
with the *wrong first author*.  A candidate whose DOI fails to resolve is
emitted with ``doi = "NONE_FOUND"`` and ``crossref = null`` so that it cannot
silently enter the .bib.

The manuscript is opened read-only; its md5 is recorded so a reviewer can
confirm it was not modified.

Usage
-----
    python scripts/stage_a/a3_2_citation_gap_2_and_4.py

Output
------
    glacier_outputs/stage_a/a3_2_citation_gap_2_and_4.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAIN_TEX = REPO / "paper" / "main_sciadv.tex"
SI_TEX = REPO / "paper" / "SI_sciadv.tex"
BIB = REPO / "paper" / "references_sciadv.bib"
OUT_JSON = REPO / "glacier_outputs" / "stage_a" / "a3_2_citation_gap_2_and_4.json"

CROSSREF_WORK = "https://api.crossref.org/works/"
MAILTO = "stage-a-audit@example.invalid"  # polite-pool identification only
SLEEP = 0.5


# ----------------------------------------------------------------------
# Candidate list.  ONLY `doi`, `gap`, `tier`, `which_claim` and
# `why_this_paper` are human-written.  All bibliographic metadata comes
# from Crossref at run time.
#
# `which_claim` quotes the manuscript line the reference supports; line
# numbers refer to paper/main_sciadv.tex at the md5 recorded in the JSON.
# ----------------------------------------------------------------------
CANDIDATES = [
    # ------------------------------------------------------------------
    # GAP 2 --- the proxy literature the paper is arguing with
    # ------------------------------------------------------------------
    dict(
        doi="10.1016/j.gloplacha.2006.11.031",
        gap="2",
        tier=1,
        which_claim=(
            "main:69-76 'Planform area is the only glacier state variable "
            "observable annually, globally, and across four decades from "
            "space ... The question is what the convenient observable "
            "actually measures.' and main:90-95 'What has been missing is a "
            "quantitative, glacier-by-glacier answer at the global scale'."
        ),
        why_this_paper=(
            "The canonical review of remote-sensing proxies for glacier mass "
            "balance. It enumerates and appraises exactly the alternatives "
            "this paper is implicitly competing with -- elevation change, ice "
            "flux, repeat measurement of changes in spatial extent, snowline "
            "elevation and accumulation-area ratio -- and states their "
            "strengths and weaknesses. This single reference is the most "
            "direct answer available to the Nature Communications editor's "
            "'lack of comparison to published proxy-based studies'. Its "
            "absence from a paper whose entire subject is the skill of an "
            "area proxy is the defect a referee will name first."
        ),
    ),
    dict(
        doi="10.1088/1361-6633/acaf8e",
        gap="2",
        tier=1,
        which_claim=(
            "main:97-110 'Here we answer all three questions with a single "
            "homogeneous measurement system' and main:300-313 'A monitoring "
            "system fit for those purposes must be referenced to mass ... "
            "annual or biennial region-wide geodetic differencing as the "
            "backbone'."
        ),
        why_this_paper=(
            "The current state-of-the-art review of how glacier mass change "
            "is measured from space (DEM differencing, altimetry, gravimetry, "
            "InSAR). The Discussion prescribes 'region-wide geodetic "
            "differencing as the backbone' of a future monitoring system "
            "without citing anything on whether that is feasible at the "
            "cadence proposed; this review is where a referee will look for "
            "that support, and it is also the modern successor to Bamber & "
            "Rivera for the proxy-comparison requirement."
        ),
    ),
    dict(
        doi="10.1017/jog.2022.89",
        gap="2",
        tier=1,
        which_claim=(
            "main:97-110 'What has been missing is a quantitative, "
            "glacier-by-glacier answer' / main:393-409 (Methods, mass-balance "
            "matching), and main:334-337 on the temporal disaggregation of "
            "the Dussaillant et al. annual series."
        ),
        why_this_paper=(
            "This is the closest published competing method to what the "
            "manuscript evaluates: it disaggregates decadal geodetic mass "
            "balance to annual resolution using remote-sensing proxies, i.e. "
            "it is an existing, published attempt to make satellite proxies "
            "carry annual mass information. The manuscript's own justification "
            "for preferring the decadal Hugonnet anchors over the "
            "Dussaillant annual series (main:334-337) is an argument about "
            "temporal disaggregation made without citing the disaggregation "
            "literature. The register names this gap explicitly."
        ),
    ),
    dict(
        doi="10.3189/172756505781829106",
        gap="2",
        tier=1,
        which_claim=(
            "main:154-176, in particular 'raises the explained variance only "
            "to R^2 = 0.144' and 'Area monitoring is an ordinal, not a "
            "metric, instrument.'"
        ),
        why_this_paper=(
            "Provides the number the paper's R^2 must be compared against. "
            "Validates snowline-derived ELA as an annual mass-balance proxy on "
            "three French glaciers and reports r^2 > 0.89 against glaciological "
            "measurements. A referee reading 'area explains under a sixth of "
            "the variance' will immediately ask what a competing satellite "
            "proxy achieves on the same target; without this citation the "
            "manuscript's headline has no scale."
        ),
    ),
    dict(
        doi="10.3389/feart.2020.00149",
        gap="2",
        tier=1,
        which_claim=(
            "main:154-176 (R2, the skill of a satellite proxy for specific "
            "mass balance) and main:300-313 'Uses that require magnitude ... "
            "are not [supported]'."
        ),
        why_this_paper=(
            "Region-wide *annual* glacier surface mass balance for the whole "
            "European Alps from optical remote sensing, 2000-2016 -- a "
            "regional-scale demonstration that a satellite proxy other than "
            "area can deliver magnitudes, not just ordering. It is the "
            "strongest existing counter-example to the manuscript's implicit "
            "'satellites cannot meter mass' framing, and the paper is weaker "
            "for not engaging with it. Note that Central Europe is also the "
            "region where the manuscript reports its highest blind fraction "
            "(75%, main:276-279), so the two results are in direct tension "
            "and must be reconciled in the text."
        ),
    ),
    dict(
        doi="10.5194/tc-12-1899-2018",
        gap="2",
        tier=2,
        which_claim=(
            "main:97-110 and main:154-176 (what satellite proxies other than "
            "area can recover about mass balance)."
        ),
        why_this_paper=(
            "The High Mountain Asia counterpart to Rabatel/Davaze: multi-"
            "decadal mass-balance series reconstructed by constraining a mass-"
            "balance model with repeated satellite snow-line observations. "
            "Establishes that in exactly the regions where the manuscript "
            "reports the largest blind fractions (South Asia East, Central "
            "Asia) a non-area satellite proxy already delivers mass-balance "
            "series."
        ),
    ),
    dict(
        doi="10.3189/S0022143000006237",
        gap="2",
        tier=2,
        which_claim=(
            "main:154-176 'a glacier losing area faster than its peers is very "
            "likely losing mass faster than its peers, even though the "
            "magnitude of its mass loss cannot usefully be read off its area "
            "trend.'"
        ),
        why_this_paper=(
            "The founding paper of the 'can a geometric observable stand in "
            "for mass balance?' literature -- it asks precisely the "
            "manuscript's question for the ELA rather than for area, and "
            "answers it quantitatively. It is the historical anchor for the "
            "rank-versus-magnitude distinction the manuscript claims as its "
            "contribution."
        ),
    ),
    dict(
        doi="10.1017/jog.2023.86",
        gap="2",
        tier=1,
        which_claim=(
            "main:393-409 (Methods, 'Mass balance matching and size "
            "normalisation'), specifically 'Area trends are ordinary "
            "least-squares slopes of annual area, converted to fractional "
            "rates (%/yr) by the GLIMS reference area' and 'The reference area "
            "is the only admissible denominator'."
        ),
        why_this_paper=(
            "Directly addresses the manuscript's own methodological choice. It "
            "quantifies the bias introduced into specific geodetic mass "
            "balance by using a fixed (maximum) glacier area rather than a "
            "time-evolving footprint -- reported as an underestimate of up to "
            "19% in the test cases -- and shows the bias scales with relative "
            "area change and with mass-balance magnitude. The manuscript "
            "normalises area trends by a *fixed* GLIMS reference area and "
            "correlates them against Hugonnet specific mass balances that "
            "themselves rest on an area convention; this reference is the "
            "published treatment of that exact interaction and is not cited. "
            "It is also a live threat to R2: the denominators on the two axes "
            "are not guaranteed to be consistent."
        ),
    ),
    dict(
        doi="10.3189/172756501781831783",
        gap="2",
        tier=2,
        which_claim=(
            "main:393-409 (Methods) and main:154-176 (the meaning of a "
            "correlation between an area rate and a specific mass balance)."
        ),
        why_this_paper=(
            "The primary source for the conventional versus reference-surface "
            "mass-balance distinction: it is the formal statement that "
            "changing glacier area is *inside* the definition of specific mass "
            "balance, not external to it. The manuscript treats area change "
            "and specific mass balance as two independent measurements of the "
            "same system; a glaciologist referee will point out that they are "
            "not fully independent by construction, and this is the reference "
            "that says so."
        ),
    ),
    dict(
        doi="10.3189/2012JoG11J216",
        gap="2",
        tier=3,
        which_claim=(
            "main:393-409 (Methods) and main:154-176 (R2 interpretation)."
        ),
        why_this_paper=(
            "Quantifies how large the conventional/reference-surface "
            "difference actually is for real glacier series, i.e. how much of "
            "the area-mass association the manuscript measures could be "
            "definitional rather than physical. Lower priority than Elsberg "
            "et al. only because it is the follow-up rather than the primary "
            "statement."
        ),
    ),
    dict(
        doi="10.5194/tc-7-1227-2013",
        gap="2",
        tier=2,
        which_claim=(
            "main:445-462 (Statistical conventions) and main:393-409 "
            "(matching a satellite series to a geodetic series)."
        ),
        why_this_paper=(
            "The community-standard framework for reanalysing and homogenising "
            "glacier mass-balance series, including the treatment of glacier "
            "area change and the validation of glaciological series against "
            "geodetic ones. The manuscript performs a glaciological-versus-"
            "geodetic style comparison at 25,000-glacier scale without citing "
            "the protocol the field uses for exactly that comparison."
        ),
    ),
    dict(
        doi="10.1016/S0921-8181(02)00223-0",
        gap="2",
        tier=1,
        which_claim=(
            "main:90-95 'What has been missing is a quantitative, "
            "glacier-by-glacier answer at the global scale: how much of the "
            "variance in mass loss does the area record actually carry'."
        ),
        why_this_paper=(
            "A published quantification of the inverse of the manuscript's "
            "question: it *derives* secular mass balances from cumulative "
            "glacier length change via a continuity argument. If glacier "
            "geometry change can be inverted for mass balance at all, the "
            "manuscript must say why that inversion works at century scale and "
            "fails at the 40-year, per-glacier scale it studies. Leaving this "
            "uncited makes the paper look unaware that the geometry-to-mass "
            "inversion is standard practice."
        ),
    ),
    dict(
        doi="10.3189/S0260305500015834",
        gap="2",
        tier=2,
        which_claim=(
            "main:90-95, main:236-254 (R4 response times) and main:429-443 "
            "(Methods, response time and admissibility)."
        ),
        why_this_paper=(
            "The classic demonstration that glacier *inventory* variables -- "
            "area, length, elevation range -- can be parameterised into mass "
            "balance and response time at regional scale. It is simultaneously "
            "(a) a proxy-literature reference for Gap 2 and (b) the "
            "provenance of the inventory-based response-time estimation the "
            "manuscript reinvents in R4 from Johannesson/Bahr/Roe-Baker."
        ),
    ),
    dict(
        doi="10.5194/tc-7-1707-2013",
        gap="2",
        tier=1,
        which_claim=(
            "main:154-176 'Five sixths of the variance in specific mass "
            "balance is unavailable to the area record under any functional "
            "form' and main:429-443 'mean thickness from volume-area scaling'."
        ),
        why_this_paper=(
            "The nearest thing in the literature to a prior answer to the "
            "manuscript's question. It quantifies, as an explicit upper bound, "
            "how accurately glacier *area* predicts glacier *volume* -- the "
            "stock analogue of the manuscript's flux question -- and finds "
            "large per-glacier error even under ideal conditions, with total "
            "volume recoverable to ~30% only for populations of thousands of "
            "glaciers. That is an area-cannot-meter-mass result already in "
            "print, and it both supports the manuscript's conclusion and "
            "reduces its novelty. It also directly bounds the manuscript's own "
            "Bahr-scaling thickness step in R4, which is currently presented "
            "without an error statement in the main text."
        ),
    ),
    dict(
        doi="10.1002/2014RG000470",
        gap="2",
        tier=1,
        which_claim=(
            "main:429-443 'with mean thickness H from volume-area scaling "
            "\\citep{bahr1997}' and main:154-176."
        ),
        why_this_paper=(
            "The review of volume-area scaling by the authors of the scaling "
            "law the manuscript already uses. The manuscript cites bahr1997 "
            "for the exponent but not the review that sets out where the "
            "scaling is and is not valid and how much scatter to expect on an "
            "individual glacier. Since the whole of R4 rests on Bahr "
            "thicknesses, a referee will ask for this. It is also the "
            "literature statement that area does carry a systematic, "
            "physically derived amount of information about ice volume -- the "
            "premise the manuscript is testing in the rate domain."
        ),
    ),
    dict(
        doi="10.1038/ngeo1068",
        gap="2",
        tier=1,
        which_claim=(
            "main:269-284 (R5) 'highest exactly where glaciers are small, "
            "debris-covered, or losing mass by thinning within stable "
            "outlines' and main:326-333 'debris-covered tongues are "
            "systematically under-detected'."
        ),
        why_this_paper=(
            "The published precedent for R5's blind fraction: it reports that "
            "roughly a third of the greater-Himalayan glaciers analysed were "
            "stationary or advancing at their fronts over 2000-2008, with "
            "supraglacial debris cover as the control, in a region losing mass. "
            "R5's claim -- material mass change invisible to a planform "
            "observable, concentrated on debris-covered glaciers -- is a "
            "global generalisation of this result, and presenting it with no "
            "citation reads as unawareness of the precedent."
        ),
    ),
    dict(
        doi="10.3189/2015JoG15J017",
        gap="2",
        tier=2,
        which_claim=(
            "main:69-76 'It anchors global glacier inventories, underlies "
            "regional change assessments' and main:300-313."
        ),
        why_this_paper=(
            "The global compilation that actually places front variation, area "
            "change and mass balance side by side as the field's three change "
            "indicators, with an explicit statement of what each can and "
            "cannot support. It is the operational baseline the manuscript's "
            "'area is an ordinal instrument' recommendation would revise, and "
            "the reference for the claim that area monitoring 'underlies "
            "regional change assessments'."
        ),
    ),
    dict(
        doi="10.1016/j.rse.2013.07.043",
        gap="2",
        tier=2,
        which_claim=(
            "main:42-44 / main:69-76 'Global glacier monitoring increasingly "
            "treats satellite-derived planform area as a proxy for glacier "
            "state ... It anchors global glacier inventories'."
        ),
        why_this_paper=(
            "The methods paper for the ESA Glaciers_cci product line, which is "
            "the operational system that produces satellite glacier area (with "
            "elevation change and velocity) as an Essential Climate Variable "
            "product. If the manuscript wants to claim that monitoring "
            "'increasingly treats satellite-derived planform area as a proxy "
            "for glacier state', this is the concrete institutional referent "
            "-- and it is also evidence that the operational community "
            "delivers area *alongside* elevation change rather than instead of "
            "it, which the manuscript should acknowledge. Partly overlaps "
            "Gap 1 and Gap 3."
        ),
    ),
    dict(
        doi="10.3390/s8053355",
        gap="2",
        tier=3,
        which_claim=(
            "main:377-391 (Methods, NDSI classification) and main:326-333 "
            "('debris-covered tongues are systematically under-detected')."
        ),
        why_this_paper=(
            "Review of optical remote sensing of glacier characteristics with "
            "a Himalayan focus, covering the proxies (snowline, AAR, extent) "
            "and the failure modes (debris cover, seasonal snow) that set the "
            "error budget of the manuscript's own NDSI area retrieval. Named "
            "in the register under Gap 2; it overlaps substantially with Gap 3 "
            "and should be coordinated with whoever closes that gap."
        ),
    ),

    # ------------------------------------------------------------------
    # GAP 4 --- the applied literature: who is harmed by the blind spot
    # ------------------------------------------------------------------
    dict(
        doi="10.1038/s41586-019-1822-y",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'Uses that require magnitude --- water-resource "
            "projection, sea-level attribution, hazard assessment tied to mass "
            "thresholds --- are not [supported]' and main:276-284 'the blind "
            "fraction ... concentrated in the most societally exposed mountain "
            "ranges'."
        ),
        why_this_paper=(
            "The reference that establishes *who* the exposed population is "
            "and where. It ranks the world's glacierised mountain ranges by "
            "water-supply importance and downstream socio-economic "
            "dependence, so it converts the manuscript's phrase 'the most "
            "societally exposed mountain ranges' from an assertion into a "
            "citable ranking. Nothing in the current bibliography supports "
            "that phrase."
        ),
    ),
    dict(
        doi="10.1038/s41558-017-0049-x",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'water-resource projection' and main:269-284 (R5, "
            "the consequence of a 25% blind fraction)."
        ),
        why_this_paper=(
            "The canonical global glacier-runoff projection, and a downstream "
            "user whose peak-water timing depends directly on modelled glacier "
            "mass, not on area. It is the concrete demonstration that a "
            "mass-magnitude error propagates into a water-availability "
            "projection, which is exactly the harm R5 asserts without support."
        ),
    ),
    dict(
        doi="10.1073/pnas.1008162107",
        gap="4",
        tier=2,
        which_claim=(
            "main:300-313 'water-resource projection' and main:225-234 (the "
            "tropical result)."
        ),
        why_this_paper=(
            "Quantifies the contribution potential of glaciers to water "
            "availability by climate regime, including the low-latitude "
            "regimes where the manuscript's R3 tropical result and R5 blind "
            "fraction are both largest. It is the paper that says how much a "
            "mass-monitoring error matters per unit of population served, "
            "regime by regime."
        ),
    ),
    dict(
        doi="10.1038/s41586-019-1240-1",
        gap="4",
        tier=2,
        which_claim=(
            "main:300-313 and main:276-284 ('47% in the Southern Andes, 59% in "
            "South Asia East')."
        ),
        why_this_paper=(
            "Quantifies the drought-buffering service of Asian glacier melt "
            "for downstream populations, i.e. it puts a number of people "
            "against the mass flux the manuscript says area monitoring cannot "
            "see in South Asia. Directly supplies the missing 'who is harmed' "
            "for the region with the manuscript's second-highest blind "
            "fraction."
        ),
    ),
    dict(
        doi="10.1126/science.abo1324",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'Uses that require magnitude' and main:298 'Three "
            "practical conclusions follow.'"
        ),
        why_this_paper=(
            "The current global glacier projection benchmark. Its per-glacier "
            "projections are initialised from inventory geometry (RGI area) "
            "and calibrated to geodetic mass balance -- so it is simultaneously "
            "a downstream user of area inventories and a downstream user of "
            "the Hugonnet product the manuscript uses as truth. If area "
            "carries under a sixth of the variance in mass change, this is the "
            "paper whose initialisation the finding bears on."
        ),
    ),
    dict(
        doi="10.1038/s41586-019-1071-0",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'sea-level attribution' and main:97-110."
        ),
        why_this_paper=(
            "The reference global glacier contribution to sea-level rise, "
            "built by combining sparse glaciological series with geodetic "
            "samples and extrapolating over inventory area. It is the "
            "clearest case of a headline global number whose error budget "
            "depends on how well a small observed sample can be scaled by "
            "area -- the assumption the manuscript is attacking."
        ),
    ),
    dict(
        doi="10.1038/s41586-024-08545-z",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'A monitoring system fit for those purposes must be "
            "referenced to mass ... annual or biennial region-wide geodetic "
            "differencing as the backbone' and main:97-110."
        ),
        why_this_paper=(
            "The community intercomparison that reconciles glaciological, "
            "DEM-differencing, altimetry and gravimetry estimates of global "
            "glacier mass change for 2000-2023. It is the state of the art the "
            "manuscript's monitoring recommendation must be positioned "
            "against, and its existence weakens any implication that "
            "mass-referenced global monitoring does not yet exist. Omitting "
            "the field's flagship 2025 result from a 2026 submission is the "
            "kind of omission an editor reads as inattention."
        ),
    ),
    dict(
        doi="10.1038/s41561-019-0300-3",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'hazard assessment tied to mass thresholds' and "
            "main:429-443 (thickness from volume-area scaling)."
        ),
        why_this_paper=(
            "The consensus global ice-thickness product. Every one of its "
            "member models takes glacier *outlines* -- planform area -- as "
            "primary input and returns ice volume, so it is the single "
            "clearest example of a widely used downstream product that "
            "converts area into mass. It is simultaneously a Gap 4 downstream "
            "user and a Gap 2 quantification of the area-to-mass step, and it "
            "is the reference standard against which the manuscript's own Bahr "
            "thickness estimates should be benchmarked."
        ),
    ),
    dict(
        doi="10.1038/s41467-023-36033-x",
        gap="4",
        tier=1,
        which_claim=(
            "main:300-313 'hazard assessment tied to mass thresholds' and "
            "main:280-284 ('the Alps, much of the Himalaya, the Patagonian "
            "icefields' margins')."
        ),
        why_this_paper=(
            "Quantifies global human exposure to glacial lake outburst floods "
            "and identifies the exposed basins. It supplies the specific "
            "population-at-risk figure that the manuscript's hazard clause "
            "currently asserts without any citation, and its exposure hotspots "
            "coincide with the manuscript's highest blind-fraction regions."
        ),
    ),
    dict(
        doi="10.1038/s41558-020-0855-4",
        gap="4",
        tier=2,
        which_claim=(
            "main:300-313 'hazard assessment tied to mass thresholds' and "
            "main:69-76 (satellite planform area as the operational "
            "observable)."
        ),
        why_this_paper=(
            "The global satellite inventory of glacial-lake area growth. It is "
            "the case where the hazard community *does* rely on satellite "
            "planform area as its primary observable, which makes it the "
            "sharpest illustration of the manuscript's own point: an "
            "area-derived hazard indicator inherits whatever the area record "
            "cannot see about the parent glacier's mass."
        ),
    ),
]


# ----------------------------------------------------------------------
# Crossref: return exactly what the API gives, or None.
# ----------------------------------------------------------------------
def crossref_by_doi(doi: str) -> dict | None:
    url = CROSSREF_WORK + urllib.parse.quote(doi, safe="")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"stage-a-audit/1.0 (mailto:{MAILTO})"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as fh:
            payload = json.load(fh)
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, TimeoutError) as exc:
        print(f"    !! Crossref lookup FAILED for {doi}: {exc}", file=sys.stderr)
        return None
    msg = payload.get("message")
    if not isinstance(msg, dict):
        return None
    return msg


def first_author(msg: dict) -> str | None:
    authors = msg.get("author") or []
    for a in authors:
        if a.get("sequence") == "first":
            return a.get("family") or a.get("name")
    if authors:
        return authors[0].get("family") or authors[0].get("name")
    return None


def year_of(msg: dict) -> str | None:
    for key in ("published-print", "published", "issued", "created"):
        dp = (msg.get(key) or {}).get("date-parts") or []
        if dp and dp[0] and dp[0][0]:
            return str(dp[0][0])
    return None


def md5(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.md5(path.read_bytes()).hexdigest()


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "UNKNOWN"


def bib_dois() -> set[str]:
    """DOIs already present in the manuscript bibliography (lower-cased)."""
    if not BIB.exists():
        return set()
    out = set()
    for line in BIB.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.lower().startswith("doi"):
            _, _, val = s.partition("=")
            val = val.strip().strip("{},").strip()
            if val:
                out.add(val.lower())
    return out


def main() -> int:
    existing = bib_dois()
    print(f"bibliography already carries {len(existing)} DOIs")
    print(f"resolving {len(CANDIDATES)} candidates against Crossref ...\n")

    resolved, unresolved = [], []
    for cand in CANDIDATES:
        doi = cand["doi"]
        msg = crossref_by_doi(doi)
        time.sleep(SLEEP)
        rec = {
            "gap": cand["gap"],
            "tier": cand["tier"],
            "which_claim": cand["which_claim"],
            "why_this_paper": cand["why_this_paper"],
            "already_in_bib": doi.lower() in existing,
        }
        if msg is None:
            rec["doi"] = "NONE_FOUND"
            rec["doi_attempted"] = doi
            rec["crossref"] = None
            unresolved.append(doi)
            print(f"  [UNRESOLVED] {doi}")
        else:
            rec["doi"] = msg.get("DOI") or doi
            rec["crossref"] = {
                "doi": msg.get("DOI"),
                "first_author": first_author(msg),
                "all_author_families": [
                    (a.get("family") or a.get("name")) for a in (msg.get("author") or [])
                ][:12],
                "year": year_of(msg),
                "title": (msg.get("title") or [None])[0],
                "container_title": (msg.get("container-title") or [None])[0],
                "volume": msg.get("volume"),
                "page": msg.get("page"),
                "type": msg.get("type"),
                "published_print": (msg.get("published-print") or {}).get("date-parts"),
                "published_online": (msg.get("published-online") or {}).get("date-parts"),
            }
            resolved.append(rec)
            c = rec["crossref"]
            flag = " (ALREADY IN BIB)" if rec["already_in_bib"] else ""
            print(
                f"  gap{rec['gap']} T{rec['tier']}  {c['first_author']} {c['year']} "
                f"| {c['container_title']} | {c['doi']}{flag}"
            )
            print(f"        {c['title']}")

    out = {
        "script": "scripts/stage_a/a3_2_citation_gap_2_and_4.py",
        "git_sha": git_sha(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manuscript_md5": {
            "paper/main_sciadv.tex": md5(MAIN_TEX),
            "paper/SI_sciadv.tex": md5(SI_TEX),
        },
        "n_candidates": len(CANDIDATES),
        "n_resolved": len(resolved),
        "n_unresolved": len(unresolved),
        "unresolved_dois": unresolved,
        "bibliography_doi_count": len(existing),
        "candidates": resolved + [
            {
                "gap": c["gap"], "tier": c["tier"], "doi": "NONE_FOUND",
                "doi_attempted": c["doi"], "crossref": None,
                "which_claim": c["which_claim"],
                "why_this_paper": c["why_this_paper"],
                "already_in_bib": False,
            }
            for c in CANDIDATES if c["doi"] in unresolved
        ],
        "negative_results": [
            "Repeated searches (July 2026) for a published per-glacier or "
            "regional-scale quantification of how much variance in glacier "
            "MASS change is explained by glacier AREA change returned no such "
            "study. The closest in print is Farinotti & Huss (2013), which "
            "bounds the accuracy of the area->VOLUME (stock) inversion rather "
            "than the area-rate->mass-rate (flux) relation the manuscript "
            "measures. On present evidence the manuscript's headline result "
            "appears to be new; absence of search evidence is not evidence of "
            "absence.",
            "No study was found that computes critical-slowing-down or "
            "early-warning rolling-window indicators on satellite glacier-AREA "
            "time series. This reproduces the A1.6 finding for Gap 1 and is "
            "recorded here only because Gap 2 searches repeatedly surfaced the "
            "same void.",
            "Cogley et al. (2011), 'Glossary of Glacier Mass Balance and "
            "Related Terms' (IHP-VII Technical Documents in Hydrology No. 86, "
            "UNESCO-IHP), is the community's definitional authority for how "
            "glacier area enters mass-balance quantities and would be a "
            "natural citation at main:393-409. No DOI was located for it, so "
            "it is deliberately NOT included in the candidate list above.",
        ],
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nresolved {len(resolved)}/{len(CANDIDATES)}; unresolved: {unresolved or 'none'}")
    print(f"git sha {out['git_sha']}")
    print(f"main_sciadv.tex md5 {out['manuscript_md5']['paper/main_sciadv.tex']}")
    print(f"wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
