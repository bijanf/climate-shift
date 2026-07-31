"""Verify every DOI proposed for citation gap GAP5_si_methods against Crossref.

Stage-A audit, Tier 1. Another agent proposed 36 references to close the
"Supplementary Materials cite nothing" gap. A fabricated or misattributed
reference in a resubmission that was rejected partly for under-citation would
be catastrophic, so every proposed DOI is re-resolved here independently and
compared against the claim.

The comparison logic and its tolerances are those of ``scripts/check_bib_dois.py``
(title similarity floor 0.75, year within 1, first-author family name exact
after accent stripping); that module is imported, not modified. Two documented
extensions are applied on top of it and are recorded per record so a reader can
undo them:

  * HTML markup (``<i>EM</i>``) is stripped from Crossref titles before
    comparison — Crossref stores it literally for Dempster et al. (1977).
  * If the shorter of the two titles is a prefix of the longer after
    normalisation (a subtitle that one side omits), the record is accepted with
    status OK-SUBTITLE rather than rejected. Every such case is listed.

For candidates the proposing agent returned as NONE_FOUND, one genuine
Crossref bibliographic query is attempted before the candidate is rejected.

Outputs
-------
glacier_outputs/stage_a/a4_1_verify_gap5_dois.json    machine-readable verdicts
paper/review/bib_candidates_GAP5_si_methods.bib       survivors only

Nothing is written to paper/references_sciadv.bib, paper/main_sciadv.tex or
paper/SI_sciadv.tex. Requires network access to api.crossref.org.

Usage:
    python scripts/stage_a/a4_1_verify_gap5_dois.py
"""

from __future__ import annotations

import html as htmllib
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

# Reuse — do not modify — the audited comparison helpers.
from check_bib_dois import MAILTO, TITLE_FLOOR, crossref, strip_tex  # noqa: E402

JSON_OUT = REPO / "glacier_outputs" / "stage_a" / "a4_1_verify_gap5_dois.json"
BIB_OUT = REPO / "paper" / "review" / "bib_candidates_GAP5_si_methods.bib"
GAP = "GAP5_si_methods"

# Files this script must never touch; their md5s are asserted before and after.
PROTECTED = {
    "paper/main_sciadv.tex": "2675fedeb824bf95b363b0a5791f05d0",
    "paper/SI_sciadv.tex": "49faf7751fdc893651dc124d806fc9af",
}

# ---------------------------------------------------------------------------
# The proposal under audit. Every field here is the CLAIM being tested; nothing
# in this table is treated as true until Crossref agrees.
# `bibkey` is chosen here (lowercase surname + year, the style of
# references_sciadv.bib) with collisions resolved explicitly.
# ---------------------------------------------------------------------------
CANDIDATES = [
    dict(
        bibkey="hartigan1985",
        first_author="Hartigan, J. A. (with Hartigan, P. M.)",
        year="1985",
        title="The Dip Test of Unimodality",
        venue="The Annals of Statistics 13(1), 70-84",
        doi="10.1214/aos/1176346577",
        entry_type="article",
        which_claim="SI:202 Hartigan dip tests reject strict unimodality in 3 of 14 regions and globally (d=0.0052, P=4e-4); SI:210; SI Table S3 caption SI:217; main:143",
        tier=1,
    ),
    dict(
        bibkey="ashman1994",
        first_author="Ashman, Keith A.",
        year="1994",
        title="Detecting bimodality in astronomical datasets",
        venue="The Astronomical Journal 108, 2348",
        doi="10.1086/117248",
        entry_type="article",
        which_claim="SI:196-198 Ashman's D inflated by skewness, globally D=1.995; main:141-142 below the D>2 separation threshold",
        tier=1,
    ),
    dict(
        bibkey="schwarz1978",
        first_author="Schwarz, Gideon",
        year="1978",
        title="Estimating the Dimension of a Model",
        venue="The Annals of Statistics 6(2), 461-464",
        doi="10.1214/aos/1176344136",
        entry_type="article",
        which_claim="SI:196 two-component Gaussian mixtures improve BIC; SI:199 Delta BIC = -9469 on n=22,088; main:141",
        tier=1,
    ),
    dict(
        bibkey="fraley2002",
        first_author="Fraley, Chris",
        year="2002",
        title="Model-Based Clustering, Discriminant Analysis, and Density Estimation",
        venue="Journal of the American Statistical Association 97(458), 611-631",
        doi="10.1198/016214502760047131",
        entry_type="article",
        which_claim="SI:196 two-component Gaussian mixtures; SI:213 fitted mixture components overlap; main:141; Fig. 1D caption main:497-498",
        tier=1,
    ),
    dict(
        bibkey="cleveland1979",
        first_author="Cleveland, William S.",
        year="1979",
        title="Robust Locally Weighted Regression and Smoothing Scatterplots",
        venue="Journal of the American Statistical Association 74(368), 829-836",
        doi="10.1080/01621459.1979.10481038",
        entry_type="article",
        which_claim="SI:320 Table S5 LOWESS (span 0.3) 0.1439; SI:327; SI:431 LOESS detrending; main:163-166 R^2=0.144; abstract main:50-51",
        tier=1,
    ),
    dict(
        bibkey="stone1974",
        first_author="Stone, M.",
        year="1974",
        title="Cross-Validatory Choice and Assessment of Statistical Predictions",
        venue="Journal of the Royal Statistical Society, Series B 36(2), 111-133",
        doi="10.1111/j.2517-6161.1974.tb00994.x",
        entry_type="article",
        which_claim="SI:305-306 five-fold cross-validation so added flexibility cannot buy fit; SI:312 Table S5 caption; main:164",
        tier=1,
    ),
    dict(
        bibkey="kraskov2004",
        first_author="Kraskov, Alexander",
        year="2004",
        title="Estimating mutual information",
        venue="Physical Review E 69(6), 066138",
        doi="10.1103/PhysRevE.69.066138",
        entry_type="article",
        which_claim="SI:322 Table S5 mutual information 0.111 nats; main:166 mutual information 0.11 nats",
        tier=1,
    ),
    dict(
        bibkey="hosking1981",
        first_author="Hosking, J. R. M.",
        year="1981",
        title="Fractional differencing",
        venue="Biometrika 68(1), 165-176",
        doi="10.1093/biomet/68.1.165",
        entry_type="article",
        which_claim="SI:431-432 ARFIMA and threshold-AR surrogate families reproduce the same floor; main:258-259",
        tier=1,
    ),
    dict(
        bibkey="granger1980",
        first_author="Granger, C. W. J.",
        year="1980",
        title="An Introduction to Long-Memory Time Series Models and Fractional Differencing",
        venue="Journal of Time Series Analysis 1(1), 15-29",
        doi="10.1111/j.1467-9892.1980.tb00297.x",
        entry_type="article",
        which_claim="SI:431-432 ARFIMA surrogate families; main:258-259",
        tier=1,
    ),
    dict(
        bibkey="tong1980",
        first_author="Tong, H. (with Lim, K. S.)",
        year="1980",
        title="Threshold Autoregression, Limit Cycles and Cyclical Data",
        venue="Journal of the Royal Statistical Society, Series B 42(3), 245-268",
        doi="10.1111/j.2517-6161.1980.tb01126.x",
        entry_type="article",
        which_claim="SI:431-432 threshold-AR surrogate families; main:259",
        tier=1,
    ),
    dict(
        bibkey="pettitt1979",
        first_author="Pettitt, A. N.",
        year="1979",
        title="A Non-Parametric Approach to the Change-Point Problem",
        venue="Journal of the Royal Statistical Society, Series C (Applied Statistics) 28(2), 126-135",
        doi="10.2307/2346729",
        entry_type="article",
        which_claim="SI:447-448 change-point detection truncated to years <=2010; SI:455-456; main:390 L5-only sensitivity re-analysis of all change-point statistics",
        tier=1,
    ),
    dict(
        bibkey="farinotti2019",
        first_author="Farinotti, Daniel",
        year="2019",
        title="A consensus estimate for the ice thickness distribution of all glaciers on Earth",
        venue="Nature Geoscience 12(3), 168-173",
        doi="10.1038/s41561-019-0300-3",
        entry_type="article",
        which_claim="SI:522-523 a consensus-thickness product differing from volume-area scaling by a factor of two moves tau_R by the same factor",
        tier=1,
    ),
    dict(
        bibkey="bahr1997",
        first_author="Bahr, David B.",
        year="1997",
        title="The physical basis of glacier volume-area scaling",
        venue="Journal of Geophysical Research: Solid Earth 102(B9)",
        doi="10.1029/97JB01696",
        entry_type="article",
        which_claim="SI:516-517 Bahr volume-area scaling for Hbar; SI:522",
        tier=1,
        already_in_bib="bahr1997",
    ),
    dict(
        bibkey="benjamini1995",
        first_author="Benjamini, Yoav",
        year="1995",
        title="Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing",
        venue="Journal of the Royal Statistical Society, Series B 57(1), 289-300",
        doi="10.1111/j.2517-6161.1995.tb02031.x",
        entry_type="article",
        which_claim="main:456 Regional hypothesis families are Benjamini-Hochberg corrected at q=0.05 within family. No SI occurrence.",
        tier=2,
    ),
    dict(
        bibkey="davies1987",
        first_author="Davies, R. B.",
        year="1987",
        title="Tests for Hurst effect",
        venue="Biometrika 74(1), 95-101",
        doi="10.1093/biomet/74.1.95",
        entry_type="article",
        which_claim="SI:431-432 how the ARFIMA surrogates were realised (Davies-Harte FFT simulator, wp17:102)",
        tier=2,
    ),
    dict(
        bibkey="savric2019",
        first_author="Savric, Bojan",
        year="2019",
        title="The Equal Earth map projection",
        venue="International Journal of Geographical Information Science 33(3), 454-465",
        doi="10.1080/13658816.2018.1504949",
        entry_type="article",
        which_claim="main:489 Fig. 1A caption Equal-Earth map of 24,104 glaciers; main:567 Fig. 5A caption",
        tier=2,
    ),
    dict(
        bibkey="uhlenbeck1930",
        first_author="Uhlenbeck, G. E.",
        year="1930",
        title="On the Theory of the Brownian Motion",
        venue="Physical Review 36(5), 823-841",
        doi="10.1103/PhysRev.36.823",
        entry_type="article",
        which_claim="main:437-439 For an Ornstein-Uhlenbeck system sampled annually, the rolling lag-1 autocorrelation over a window w estimates the recovery rate only when w/tau_R >~ 1",
        tier=2,
    ),
    dict(
        bibkey="weatherhead1998",
        first_author="Weatherhead, Elizabeth C.",
        year="1998",
        title="Factors affecting the detection of trends: Statistical considerations and applications to environmental data",
        venue="Journal of Geophysical Research: Atmospheres 103(D14), 17149-17161",
        doi="10.1029/98JD00995",
        entry_type="article",
        which_claim="SI:256-259 minimum detectable trend construction behind the 25.2% blind fraction; SI Table S4",
        tier=2,
    ),
    dict(
        bibkey="hall1995",
        first_author="Hall, Dorothy K.",
        year="1995",
        title="Development of methods for mapping global snow cover using moderate resolution imaging spectroradiometer data",
        venue="Remote Sensing of Environment 54(2), 127-140",
        doi="10.1016/0034-4257(95)00137-P",
        entry_type="article",
        which_claim="main:385-386 NDSI threshold of 0.4 (dozier1989 covers the index, not the 0.4 threshold); SI:186",
        tier=2,
    ),
    dict(
        bibkey="paul2013",
        first_author="Paul, F.",
        year="2013",
        title="On the accuracy of glacier outlines derived from remote-sensing data",
        venue="Annals of Glaciology 54(63), 171-182",
        doi="10.3189/2013AoG63A296",
        entry_type="article",
        which_claim="SI:183-188 GLIMS vs RGI delineation, fractional rates as extreme as -1209%/yr; main:328-329 debris-covered tongues systematically under-detected",
        tier=2,
    ),
    dict(
        bibkey="harris2020numpy",
        first_author="Harris, Charles R.",
        year="2020",
        title="Array programming with NumPy",
        venue="Nature 585(7825), 357-362",
        doi="10.1038/s41586-020-2649-2",
        entry_type="article",
        which_claim="main:459-460 Analyses use Python 3.13 (NumPy, pandas, SciPy, scikit-learn, statsmodels, Cartopy, Matplotlib)",
        tier=2,
        key_note="KEY COLLISION: references_sciadv.bib already uses harris2020 for Harris, Osborn, Jones & Lister (2020) CRU TS v4. This entry deliberately uses harris2020numpy.",
    ),
    dict(
        bibkey="virtanen2020",
        first_author="Virtanen, Pauli",
        year="2020",
        title="SciPy 1.0: fundamental algorithms for scientific computing in Python",
        venue="Nature Methods 17(3), 261-272",
        doi="10.1038/s41592-019-0686-2",
        entry_type="article",
        which_claim="main:459-460 software stack; SciPy supplies pearsonr/spearmanr/t-quantiles/cKDTree",
        tier=2,
    ),
    dict(
        bibkey="hunter2007",
        first_author="Hunter, John D.",
        year="2007",
        title="Matplotlib: A 2D Graphics Environment",
        venue="Computing in Science & Engineering 9(3), 90-95",
        doi="10.1109/MCSE.2007.55",
        entry_type="article",
        which_claim="main:459-460 software stack; every figure in the paper is a matplotlib figure",
        tier=2,
    ),
    dict(
        bibkey="mckinney2010",
        first_author="McKinney, Wes",
        year="2010",
        title="Data Structures for Statistical Computing in Python",
        venue="Proceedings of the 9th Python in Science Conference (SciPy 2010), 56-61",
        doi="10.25080/majora-92bf1922-00a",
        entry_type="inproceedings",
        which_claim="main:459-460 software stack; pandas is the substrate of every per-glacier table",
        tier=2,
        key_note="The widely copied DOI 10.25080/Majora-92bfa921-00a is dead; this one is the live form. Re-checked here.",
    ),
    dict(
        bibkey="seabold2010",
        first_author="Seabold, Skipper",
        year="2010",
        title="Statsmodels: Econometric and Statistical Modeling with Python",
        venue="Proceedings of the 9th Python in Science Conference (SciPy 2010), 92-96",
        doi="10.25080/majora-92bf1922-011",
        entry_type="inproceedings",
        which_claim="main:459-460 software stack; statsmodels supplies the LOWESS smoother behind R^2=0.14 and fdr_bh; SI:320",
        tier=2,
        key_note="The widely copied DOI 10.25080/Majora-92bfa921-011 is dead; this one is the live form. Re-checked here.",
    ),
    dict(
        bibkey="pedregosa2011",
        first_author="Pedregosa, Fabian",
        year="2011",
        title="Scikit-learn: Machine Learning in Python",
        venue="Journal of Machine Learning Research 12, 2825-2830 (NOT VERIFIED by the proposing agent)",
        doi="NONE_FOUND",
        entry_type="article",
        which_claim="main:459-460 software stack; sklearn supplies GaussianMixture (SI:196-199) and mutual_info_regression (SI:322)",
        tier=2,
        bib_search="Scikit-learn: Machine Learning in Python Pedregosa Journal of Machine Learning Research 2011",
    ),
    dict(
        bibkey="cartopy",
        first_author="Met Office (SciTools/Cartopy developers)",
        year="unverified",
        title="Cartopy: a cartographic python library with a Matplotlib interface",
        venue="Software, Met Office, Exeter, UK (NOT VERIFIED)",
        doi="NONE_FOUND",
        entry_type="misc",
        which_claim="main:459-460 software stack; Figs. 1A and 5A Equal-Earth maps",
        tier=2,
        bib_search="Cartopy a cartographic python library with a Matplotlib interface Met Office",
    ),
    dict(
        bibkey="hartigan1985as217",
        first_author="Hartigan, P. M.",
        year="1985",
        title="Algorithm AS 217: Computation of the Dip Statistic to Test for Unimodality",
        venue="Journal of the Royal Statistical Society, Series C (Applied Statistics) 34(3), 320",
        doi="10.2307/2347485",
        entry_type="article",
        which_claim="SI:202, 210, 217 dip test; main:143 — the algorithm the diptest package implements",
        tier=3,
        key_note="Key disambiguated from hartigan1985 (Hartigan & Hartigan, Ann. Statist.), which is a different 1985 paper by an overlapping author set.",
    ),
    dict(
        bibkey="cleveland1988",
        first_author="Cleveland, William S. (with Devlin, Susan J.)",
        year="1988",
        title="Locally Weighted Regression: An Approach to Regression Analysis by Local Fitting",
        venue="Journal of the American Statistical Association 83(403), 596-610",
        doi="10.1080/01621459.1988.10478639",
        entry_type="article",
        which_claim="SI:431 linear, quadratic, cubic and LOESS detrending; SI:320 LOWESS table row",
        tier=3,
    ),
    dict(
        bibkey="dempster1977",
        first_author="Dempster, A. P.",
        year="1977",
        title="Maximum Likelihood from Incomplete Data Via the EM Algorithm",
        venue="Journal of the Royal Statistical Society, Series B 39(1), 1-22",
        doi="10.1111/j.2517-6161.1977.tb01600.x",
        entry_type="article",
        which_claim="SI:196 two-component Gaussian mixtures improve BIC (the estimator sklearn GaussianMixture runs); main:141",
        tier=3,
    ),
    dict(
        bibkey="efron1979",
        first_author="Efron, B.",
        year="1979",
        title="Bootstrap Methods: Another Look at the Jackknife",
        venue="The Annals of Statistics 7(1), 1-26",
        doi="10.1214/aos/1176344552",
        entry_type="article",
        which_claim="main:447-449 nonparametric bootstrap (2,000 resamples); Fig. 2C caption main:517. NOT used in the SI; davison1997 already cited there.",
        tier=3,
    ),
    dict(
        bibkey="phipson2010",
        first_author="Phipson, Belinda",
        year="2010",
        title="Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn",
        venue="Statistical Applications in Genetics and Molecular Biology 9(1), Article 39",
        doi="10.2202/1544-6115.1585",
        entry_type="article",
        which_claim="main:449-451 add-one estimator P=(1+k)/(1+n), never reported as zero; SI:140, 204, 239, 484",
        tier=3,
    ),
    dict(
        bibkey="theiler1992",
        first_author="Theiler, James",
        year="1992",
        title="Testing for nonlinearity in time series: the method of surrogate data",
        venue="Physica D: Nonlinear Phenomena 58(1-4), 77-94",
        doi="10.1016/0167-2789(92)90102-S",
        entry_type="article",
        which_claim="CONDITIONAL. SI:424 pure-noise surrogates; main:256-257. The SI's reported surrogates are PARAMETRIC (iid, AR(1), ARFIMA, TAR), not phase-randomised, so citing Theiler for them would misattribute the method.",
        tier=3,
    ),
    dict(
        bibkey="dixon1960",
        first_author="Dixon, W. J.",
        year="1960",
        title="Simplified Estimation from Censored Normal Samples",
        venue="The Annals of Mathematical Statistics 31(2), 385-391",
        doi="10.1214/aoms/1177705900",
        entry_type="article",
        which_claim="SI:179-181 robust to winsorising (0.0889). No repo code implementing the winsorising step was located, so the variant/trim fraction is unconfirmed.",
        tier=3,
    ),
    dict(
        bibkey="spearman1904",
        first_author="Spearman, C.",
        year="1904",
        title="The Proof and Measurement of Association between Two Things",
        venue="The American Journal of Psychology 15(1), 72",
        doi="10.2307/1412159",
        entry_type="article",
        which_claim="main:447 All correlations are Spearman rank correlations unless labelled Pearson; SI Tables S2, S3, S6, S7",
        tier=3,
    ),
    dict(
        bibkey="tong1990",
        first_author="Tong, H.",
        year="1990",
        title="Non-linear Time Series: A Dynamical System Approach",
        venue="Oxford University Press, Oxford (monograph)",
        doi="10.1093/oso/9780198522249.001.0001",
        entry_type="book",
        which_claim="SI:431-432 threshold-AR surrogate families — secondary to Tong & Lim 1980; the source wp17's header already credits",
        tier=3,
    ),
    dict(
        bibkey="beran2017",
        first_author="Beran, Jan",
        year="2017 reissue (1994 original)",
        title="Statistics for Long-Memory Processes",
        venue="Routledge (2017 reissue); original Chapman & Hall 1994",
        doi="10.1201/9780203738481",
        entry_type="book",
        which_claim="SI:431-432 ARFIMA surrogate families — the autocovariance construction inside the generator (wp17:30 credits the 1994 edition)",
        tier=3,
        key_note="Crossref has NO record of the 1994 Chapman & Hall original. This DOI resolves to the 2017 Routledge reissue. Do not pair the 2017 DOI with a 1994 year.",
    ),
]

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_HTML = re.compile(r"<[^>]+>")
_PAREN = re.compile(r"\([^)]*\)")


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()


def claimed_family(name: str) -> str:
    """Family name of the claimed first author, from the proposal's free text."""
    name = _PAREN.sub("", name).strip()
    if not name:
        return ""
    if "," in name:
        return strip_tex(name.split(",")[0]).strip().lower()
    return strip_tex(name.split()[-1]).strip().lower()


def claimed_year(value: str) -> int | None:
    match = re.search(r"\b(1[6-9]\d{2}|20\d{2})\b", value or "")
    return int(match.group(1)) if match else None


def clean_cr(value: str) -> str:
    """Crossref hygiene: drop HTML tags, decode entities, collapse whitespace.

    Crossref stores literal markup and entities in some records (``<i>EM</i>``
    for Dempster et al. 1977, ``&amp;`` in the Computing in Science &
    Engineering container title) and hard-wraps some titles across lines.
    """
    value = _HTML.sub("", value or "")
    value = htmllib.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def norm_title(value: str) -> str:
    return strip_tex(clean_cr(value)).strip().lower()


def cr_year_of(meta: dict) -> int | None:
    for field in ("published-print", "published-online", "issued", "created"):
        parts = (meta.get(field) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def cr_first_family(meta: dict) -> str:
    authors = meta.get("author") or []
    if not authors:
        return ""
    return strip_tex(authors[0].get("family", "")).strip().lower()


def crossref_bib_query(query: str, rows: int = 5) -> list[dict]:
    """One genuine bibliographic search for a candidate with no known DOI."""
    url = (
        "https://api.crossref.org/works?"
        + urllib.parse.urlencode(
            {"query.bibliographic": query, "rows": rows, "mailto": MAILTO}
        )
    )
    req = urllib.request.Request(url, headers={"User-Agent": f"gap5check ({MAILTO})"})
    try:
        with urllib.request.urlopen(req, timeout=45) as fh:
            return json.load(fh)["message"]["items"]
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError):
        return []


# ---------------------------------------------------------------------------
# unicode -> TeX, so the fragment is safe to paste into a .bib
# ---------------------------------------------------------------------------

_COMBINING = {
    "̀": "`", "́": "'", "̂": "^", "̃": "~",
    "̄": "=", "̆": "u", "̇": ".", "̈": '"',
    "̊": "r", "̋": "H", "̌": "v", "̧": "c",
    "̨": "k", "̣": "d",
}
_SPECIAL = {
    "ø": r"{\o}", "Ø": r"{\O}", "æ": r"{\ae}", "Æ": r"{\AE}",
    "ł": r"{\l}", "Ł": r"{\L}", "ß": r"{\ss}",
    "đ": r"{\dj}", "Đ": r"{\DJ}", "ð": r"{\dh}",
    # Crossref/Wiley emit U+2010 HYPHEN, U+2011 NON-BREAKING HYPHEN and U+00AD
    # SOFT HYPHEN where a plain ASCII hyphen is meant ("LONG-MEMORY",
    # "Xiao-Li", "volume-area scaling").
    "‐": "-", "‑": "-", "­": "-", "−": "-",
    "–": "--", "—": "---", "‘": "`", "’": "'",
    "“": "``", "”": "''", " ": " ", "&": r"\&",
}


def tex_escape(value: str) -> tuple[str, list[str]]:
    """Return TeX-safe text plus a list of characters that could not be mapped."""
    value = clean_cr(value)
    out, unmapped = [], []
    for ch in value:
        if ch in _SPECIAL:
            out.append(_SPECIAL[ch])
            continue
        if ord(ch) < 128:
            out.append(ch)
            continue
        decomposed = unicodedata.normalize("NFD", ch)
        if len(decomposed) == 2 and decomposed[1] in _COMBINING:
            base, mark = decomposed[0], _COMBINING[decomposed[1]]
            out.append("{\\%s%s%s}" % (mark, "" if mark.isalpha() else "", base))
            continue
        unmapped.append(ch)
        out.append(ch)
    return "".join(out), unmapped


#: Proper nouns that must keep their capitalisation under title-lowercasing
#: BibTeX styles. Only names that literally occur in the verified titles.
PROTECT = [
    "NumPy", "SciPy", "Python", "Matplotlib", "Scikit-learn", "Statsmodels",
    "Cartopy", "Equal Earth", "Earth", "Gaussian", "Hurst", "Brownian",
    "EM", "AS 217",
]


def brace_proper_nouns(title: str) -> str:
    for word in PROTECT:
        title = re.sub(
            r"(?<![{\w])" + re.escape(word) + r"(?![}\w])", "{" + word + "}", title
        )
    return title


def bib_authors(meta: dict) -> tuple[str, int]:
    parts = []
    for a in meta.get("author") or []:
        family = (a.get("family") or "").strip()
        given = (a.get("given") or "").strip()
        if family and given:
            parts.append(f"{family}, {given}")
        elif family:
            parts.append(family)
        elif a.get("name"):
            parts.append(a["name"].strip())
    return " and ".join(parts), len(parts)


def shouting(value: str) -> bool:
    """True if a field is stored in ALL CAPITALS (a Wiley/OUP Crossref artifact)."""
    letters = [c for c in value if c.isalpha()]
    return len(letters) >= 8 and all(c.isupper() for c in letters)


def build_entry(rec: dict) -> tuple[str, list[str]]:
    """Build a BibTeX entry from CROSSREF metadata only. Returns (text, warnings)."""
    meta = rec["crossref_raw"]
    warnings: list[str] = []
    author_str, n_auth = bib_authors(meta)
    author_tex, un1 = tex_escape(author_str)
    title_raw = (meta.get("title") or [""])[0]
    title_tex, un2 = tex_escape(title_raw)
    title_tex = brace_proper_nouns(title_tex)
    container = (meta.get("container-title") or [""])
    container = container[0] if container else ""
    container_tex, un3 = tex_escape(container)
    for ch in set(un1 + un2 + un3):
        warnings.append(f"unmapped non-ASCII character {ch!r} left verbatim")

    # Crossref hygiene the authors must eyeball, flagged rather than silently
    # rewritten — recasing a title is a judgement call, not a verified fact.
    if shouting(title_raw):
        warnings.append(
            "Crossref stores this TITLE in ALL CAPITALS (publisher deposit "
            "artifact); recase before use"
        )
    if shouting(author_str.replace(" and ", "")):
        warnings.append(
            "Crossref stores these AUTHOR surnames in ALL CAPITALS (publisher "
            "deposit artifact); recase before use"
        )
    if "Series B: Statistical Methodology" in container:
        warnings.append(
            "Crossref returns the MODERNISED container title; the classical "
            "form for this era is 'Journal of the Royal Statistical Society, "
            "Series B'"
        )
    if container.strip() == "Applied Statistics":
        warnings.append(
            "Crossref's container title is the era-correct 'Applied "
            "Statistics'; today's name is 'Journal of the Royal Statistical "
            "Society, Series C'"
        )
    if n_auth > 25:
        warnings.append(
            f"Crossref lists {n_auth} authors and all are reproduced verbatim; "
            "consider replacing the tail with 'and others' for the submitted bib"
        )

    kind = rec["entry_type"]
    fields: list[tuple[str, str]] = [("author", author_tex), ("title", title_tex)]
    raw_publisher = meta.get("publisher", "") or ""
    # "Oxford University PressOxford" is a real Crossref deposit; "SciPy" is not
    # an artifact. Flag only when splitting on camel boundaries reveals a word
    # repeated inside the string.
    _split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", raw_publisher).lower().split()
    if len(set(_split)) != len(_split):
        warnings.append(
            f"Crossref's publisher string is reproduced verbatim and looks like "
            f"a concatenation artifact: {raw_publisher!r}"
        )
    if kind == "book":
        publisher = tex_escape(raw_publisher)[0]
        if publisher:
            fields.append(("publisher", publisher))
        if container_tex and container_tex != title_tex:
            fields.append(("series", container_tex))
    elif kind == "inproceedings":
        if container_tex:
            fields.append(("booktitle", container_tex))
        publisher = tex_escape(raw_publisher)[0]
        if publisher:
            fields.append(("publisher", publisher))
    else:
        if container_tex:
            fields.append(("journal", container_tex))
        else:
            warnings.append("Crossref returned no container-title; journal omitted")

    if meta.get("volume"):
        fields.append(("volume", str(meta["volume"])))
    if meta.get("issue"):
        fields.append(("number", str(meta["issue"])))
    if meta.get("page"):
        page = str(meta["page"])
        fields.append(("pages", page.replace("-", "--")))
        if "-" not in page:
            warnings.append(
                f"Crossref supplies only the START page ({page}); the end page "
                f"in the proposal ({rec['venue']}) is NOT verified - check the "
                "printed volume before adding a range"
            )
    else:
        warnings.append(
            "Crossref returned NO page field - pages omitted rather than guessed"
        )
    fields.append(("year", str(rec["crossref_year"])))
    # Crossref lower-cases its DOI field. DOIs resolve case-insensitively, so
    # where the two differ only in case keep the publisher's canonical casing
    # as proposed and verified (e.g. 10.1103/PhysRevE.69.066138).
    cr_doi = meta.get("DOI", "") or rec["doi"]
    proposed = rec.get("doi_found_by_search") or rec["doi"]
    doi_out = proposed if proposed.lower() == cr_doi.lower() else cr_doi
    if doi_out != cr_doi:
        rec["doi_casing_note"] = (
            f"crossref returns {cr_doi!r}; canonical casing {doi_out!r} kept "
            "(case-insensitive, same DOI)"
        )
    fields.append(("doi", doi_out))

    width = max(len(k) for k, _ in fields)
    body = "\n".join(
        f"  {k.ljust(width)} = {{{v}}}," for k, v in fields[:-1]
    )
    k, v = fields[-1]
    body += f"\n  {k.ljust(width)} = {{{v}}}"
    return f"@{kind}{{{rec['bibkey']},\n{body}\n}}\n", warnings


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def md5s() -> dict[str, str]:
    out = {}
    for rel in PROTECTED:
        line = sh(["md5sum", rel])
        out[rel] = line.split()[0] if line else "MISSING"
    return out


def main() -> int:
    sha = sh(["git", "rev-parse", "--short", "HEAD"])
    before = md5s()
    for rel, expect in PROTECTED.items():
        if before[rel] != expect:
            print(f"ABORT: {rel} md5 {before[rel]} != expected {expect}")
            return 2

    print(f"GAP {GAP} — verifying {len(CANDIDATES)} proposed references")
    print(f"git sha {sha}; protected md5s OK\n")

    verified: list[dict] = []
    rejected: list[dict] = []
    records: list[dict] = []

    for cand in CANDIDATES:
        rec = dict(cand)
        doi = cand["doi"].strip()
        claim_fam = claimed_family(cand["first_author"])
        claim_yr = claimed_year(cand["year"])
        claim_title = norm_title(cand["title"])
        rec["claimed_family"] = claim_fam
        rec["claimed_year_parsed"] = claim_yr

        if doi.upper() == "NONE_FOUND":
            items = crossref_bib_query(cand["bib_search"])
            time.sleep(0.4)
            rec["bib_search_query"] = cand["bib_search"]
            rec["bib_search_hits"] = [
                {
                    "doi": it.get("DOI"),
                    "title": (it.get("title") or [""])[0],
                    "first_author": cr_first_family(it),
                    "year": cr_year_of(it),
                    "score": it.get("score"),
                }
                for it in items
            ]
            hit = None
            for it in items:
                if (
                    claim_fam
                    and cr_first_family(it) == claim_fam
                    and norm_title((it.get("title") or [""])[0])[:30]
                    == claim_title[:30]
                ):
                    hit = it
                    break
            if hit is None:
                rec["status"] = "REJECT_NO_DOI"
                rec["reason"] = (
                    "no DOI found - full details preserved for manual entry. "
                    "One Crossref bibliographic query returned "
                    f"{len(items)} item(s), none matching the claimed first author "
                    f"({claim_fam!r}) and title."
                )
                print(f"  [REJECT   ] {cand['bibkey']}: {rec['reason']}")
                rejected.append(rec)
                records.append(rec)
                continue
            doi = hit.get("DOI", "")
            rec["doi_found_by_search"] = doi

        meta = crossref(doi)
        time.sleep(0.35)
        if meta is None:
            rec["status"] = "REJECT_UNRESOLVED"
            rec["reason"] = f"DOI {doi} did not resolve through Crossref"
            print(f"  [REJECT   ] {cand['bibkey']}: {rec['reason']}")
            rejected.append(rec)
            records.append(rec)
            continue

        cr_fam = cr_first_family(meta)
        cr_yr = cr_year_of(meta)
        cr_title_raw = (meta.get("title") or [""])[0]
        cr_title = norm_title(cr_title_raw)
        ratio = (
            SequenceMatcher(None, cr_title, claim_title).ratio()
            if cr_title and claim_title
            else 0.0
        )
        contained = bool(
            cr_title
            and claim_title
            and (cr_title.startswith(claim_title) or claim_title.startswith(cr_title))
        )

        rec.update(
            crossref_doi=meta.get("DOI", doi),
            crossref_first_author=cr_fam,
            crossref_all_authors=[
                f"{(a.get('family') or '').strip()}, {(a.get('given') or '').strip()}".strip(", ")
                for a in (meta.get("author") or [])
            ],
            crossref_year=cr_yr,
            crossref_title=cr_title_raw,
            crossref_container=(meta.get("container-title") or [""])[0]
            if (meta.get("container-title") or [""])
            else "",
            crossref_volume=meta.get("volume"),
            crossref_issue=meta.get("issue"),
            crossref_page=meta.get("page"),
            crossref_publisher=meta.get("publisher"),
            crossref_type=meta.get("type"),
            title_similarity=round(ratio, 4),
            title_prefix_containment=contained,
        )

        problems = []
        if cr_fam and claim_fam and cr_fam != claim_fam:
            problems.append(
                f"AUTHOR claimed={claim_fam!r} crossref={cr_fam!r}"
            )
        if not cr_fam:
            problems.append("AUTHOR crossref returned no author list")
        if cr_yr and claim_yr and abs(cr_yr - claim_yr) > 1:
            problems.append(f"YEAR claimed={claim_yr} crossref={cr_yr}")
        if not claim_yr:
            problems.append(f"YEAR claim not a parseable year: {cand['year']!r}")
        if ratio < TITLE_FLOOR and not contained:
            problems.append(
                f"TITLE similarity {ratio:.2f} < {TITLE_FLOOR}: "
                f"crossref={cr_title_raw!r}"
            )

        if problems:
            rec["status"] = "REJECT_MISMATCH"
            rec["reason"] = "; ".join(problems)
            print(f"  [REJECT   ] {cand['bibkey']}: {rec['reason']}")
            rejected.append(rec)
            records.append(rec)
            continue

        rec["crossref_raw"] = meta
        rec["status"] = "OK-SUBTITLE" if (ratio < TITLE_FLOOR and contained) else "OK"
        if rec["status"] == "OK-SUBTITLE":
            rec["reason"] = (
                f"accepted: title similarity {ratio:.2f} below floor only because one "
                "side omits the subtitle (prefix containment holds)"
            )
        print(
            f"  [{rec['status']:<9}] {cand['bibkey']}: {meta.get('DOI')} -> "
            f"{cr_fam} {cr_yr} | {cr_title_raw[:64]}"
        )
        verified.append(rec)
        records.append(rec)

    # ---------------- BibTeX fragment (survivors only) ----------------
    lines = [
        f"% BibTeX candidates for citation gap {GAP}.",
        "% Produced by scripts/stage_a/a4_1_verify_gap5_dois.py.",
        f"% git sha: {sha}",
        "%",
        "% EVERY field below is copied from the Crossref record for the stated DOI,",
        "% not from the proposing agent's text. Fields Crossref does not supply",
        "% (notably page ranges for the Annals of Statistics records) are OMITTED",
        "% rather than guessed; each such omission is flagged in the comment above",
        "% the entry. The authors merge these into paper/references_sciadv.bib;",
        "% this script does not touch that file.",
        "%",
        f"% {len(verified)} of {len(CANDIDATES)} proposed references survived verification.",
        "",
    ]
    for rec in verified:
        if rec.get("already_in_bib"):
            lines.append(
                f"% ---- {rec['bibkey']}: ALREADY PRESENT in paper/references_sciadv.bib."
            )
            lines.append(
                f"%      DOI {rec['crossref_doi']} re-verified -> "
                f"{rec['crossref_first_author']} {rec['crossref_year']}. "
                "No new entry; the fix is a \\cite at " + rec["which_claim"].split(";")[0] + "."
            )
            lines.append("")
            continue
        entry, warns = build_entry(rec)
        rec["bib_warnings"] = warns
        lines.append(f"% ---- supports: {rec['which_claim']}")
        if rec["status"] == "OK-SUBTITLE":
            lines.append(f"%      note: {rec['reason']}")
        for note_key in ("key_note",):
            if rec.get(note_key):
                lines.append(f"%      note: {rec[note_key]}")
        for w in warns:
            lines.append(f"%      caution: {w}")
        lines.append(entry.rstrip())
        lines.append("")

    if rejected:
        lines.append("% " + "=" * 70)
        lines.append("% REJECTED - NOT verified, deliberately NOT written as entries.")
        for rec in rejected:
            lines.append(
                f"%   {rec['bibkey']} ({rec['doi']}): {rec['reason']}"
            )
            lines.append(
                f"%     claimed: {rec['first_author']} ({rec['year']}) "
                f"{rec['title']} — {rec['venue']}"
            )
        lines.append("% " + "=" * 70)
        lines.append("")

    # Comment lines are ignored by BibTeX but keep the whole file 7-bit clean
    # apart from the TeX-escaped entry bodies.
    ascii_lines = []
    for line in lines:
        if line.startswith("%"):
            line = (
                line.replace("—", "--")
                .replace("–", "--")
                .replace("‐", "-")
                .replace("’", "'")
            )
            line = "".join(c if ord(c) < 128 else "?" for c in line)
        ascii_lines.append(line)
    BIB_OUT.parent.mkdir(parents=True, exist_ok=True)
    BIB_OUT.write_text("\n".join(ascii_lines))

    # ---------------- round-trip self-test ----------------
    # Re-read what was just written with the audited parser and re-resolve every
    # DOI, i.e. run exactly the check the authors will run on the merged
    # bibliography. Also assert no key collides with references_sciadv.bib.
    import check_bib_dois as cbd

    written = cbd.parse_bib(BIB_OUT.read_text())
    existing_keys = {e["__key__"] for e in cbd.parse_bib((REPO / "paper" / "references_sciadv.bib").read_text())}
    roundtrip = []
    seen: set[str] = set()
    print("\nround-trip check of the written fragment:")
    for entry in written:
        status, message = cbd.check(entry)
        time.sleep(0.3)
        key = entry["__key__"]
        collision = key in existing_keys
        dup = key in seen
        seen.add(key)
        roundtrip.append(
            {
                "bibkey": key,
                "status": status,
                "message": message,
                "collides_with_references_sciadv": collision,
                "duplicate_within_fragment": dup,
            }
        )
        flag = ""
        if collision:
            flag += "  <-- KEY COLLIDES WITH references_sciadv.bib"
        if dup:
            flag += "  <-- DUPLICATE KEY IN FRAGMENT"
        print(f"  [{status:<10}] {message}{flag}")
    n_bad = sum(
        1
        for r in roundtrip
        if r["status"] not in ("OK",)
        or r["collides_with_references_sciadv"]
        or r["duplicate_within_fragment"]
    )
    print(f"  round-trip entries: {len(written)}; problems: {n_bad}")

    # ---------------- JSON ----------------
    for rec in records:
        rec.pop("crossref_raw", None)
    payload = {
        "gap": GAP,
        "git_sha": sha,
        "generated_by": "scripts/stage_a/a4_1_verify_gap5_dois.py",
        "crossref_api": "https://api.crossref.org/works/",
        "tolerances": {
            "title_similarity_floor": TITLE_FLOOR,
            "year_tolerance": 1,
            "author": "first-author family name, exact after accent stripping",
            "documented_extensions": [
                "HTML tags stripped from Crossref titles before comparison",
                "prefix containment accepted as OK-SUBTITLE",
            ],
        },
        "protected_md5_before": before,
        "protected_md5_after": md5s(),
        "n_candidates": len(CANDIDATES),
        "n_verified": len(verified),
        "n_rejected": len(rejected),
        "bib_fragment": str(BIB_OUT.relative_to(REPO)),
        "roundtrip_check": {
            "description": (
                "the written fragment re-parsed and every DOI re-resolved with "
                "scripts/check_bib_dois.py, unmodified"
            ),
            "n_entries": len(written),
            "n_problems": n_bad,
            "entries": roundtrip,
        },
        "records": records,
    }
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    after = md5s()
    print()
    print(f"protected md5s after: {after}")
    print(f"VERIFIED : {len(verified)}")
    print(f"REJECTED : {len(rejected)}")
    for rec in rejected:
        print(f"   - {rec['bibkey']}: {rec['reason']}")
    print(f"\nbib fragment -> {BIB_OUT}")
    print(f"json         -> {JSON_OUT}")
    return 0 if after == before else 3


if __name__ == "__main__":
    sys.exit(main())
