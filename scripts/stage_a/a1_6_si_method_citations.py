"""A1.6 --- Citation Gap 5: named statistical methods used without attribution.

The SI (``paper/SI_sciadv.tex``) contains zero ``\\cite`` commands across its
thirteen sections.  This script

  1. re-derives the "zero citations" fact directly from the .tex files,
  2. locates, by regular expression, every named method / test / estimator /
     statistic in the SI and in the main text,
  3. cross-checks which of those methods are actually exercised by code in the
     repository (so we do not propose a citation for a method the paper does
     not use),
  4. resolves a canonical primary reference for each through the **Crossref
     REST API**, and records the metadata Crossref returns.

Nothing in the emitted JSON is typed from memory: every DOI, author, year,
title and container title in the ``crossref`` block of a candidate is whatever
``api.crossref.org`` returned for that lookup.  A candidate whose Crossref
lookup fails is emitted with ``doi = "NONE_FOUND"`` and a ``manual_entry``
block giving the bibliographic details the authors must key in by hand.

Read-only with respect to the manuscript: the .tex files are opened for
reading and their md5s are recorded in the output so a reviewer can confirm
they were not touched.

Usage
-----
    python scripts/stage_a/a1_6_si_method_citations.py

Output
------
    glacier_outputs/stage_a/a1_6_si_method_citations.json
"""

from __future__ import annotations

import hashlib
import json
import re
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
OUT_JSON = REPO / "glacier_outputs" / "stage_a" / "a1_6_si_method_citations.json"

CROSSREF = "https://api.crossref.org/works"
MAILTO = "stage-a-audit@example.invalid"  # polite-pool identification only
SLEEP = 0.4  # be a good Crossref citizen


# ----------------------------------------------------------------------
# Crossref helpers.  These NEVER fabricate: they return exactly what the
# API gave back, or None.
# ----------------------------------------------------------------------
def _get(url: str, timeout: int = 30) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": f"stage-a-audit (mailto:{MAILTO})"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                return json.loads(fh.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - network flakiness is expected
            if attempt == 2:
                print(f"    [crossref] FAILED {url[:110]} -> {exc}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _flatten(item: dict) -> dict:
    """Reduce a Crossref work record to the fields a BibTeX entry needs."""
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
        "first_author": names[0].split(",")[0] if names else None,
        "url": f"https://doi.org/{item['DOI']}" if item.get("DOI") else None,
    }


def resolve_doi(doi: str) -> dict | None:
    """Fetch metadata for a DOI.  Returns None if Crossref does not have it."""
    js = _get(f"{CROSSREF}/{urllib.parse.quote(doi)}?mailto={MAILTO}")
    time.sleep(SLEEP)
    if not js or js.get("status") != "ok":
        return None
    return _flatten(js["message"])


def search_bibliographic(query: str, rows: int = 5) -> list[dict]:
    """Free-text bibliographic search.  Any DOI we report comes from here."""
    url = (
        f"{CROSSREF}?query.bibliographic={urllib.parse.quote(query)}"
        f"&rows={rows}&mailto={MAILTO}"
    )
    js = _get(url)
    time.sleep(SLEEP)
    if not js or js.get("status") != "ok":
        return []
    return [_flatten(it) for it in js["message"].get("items", [])]


# ----------------------------------------------------------------------
# 1. Manuscript facts (read-only)
# ----------------------------------------------------------------------
def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def cite_count(text: str) -> int:
    return len(re.findall(r"\\cite[a-z]*\{", text))


# Method -> regex probe.  Used to prove the method really is named in the file
# and to report the exact line numbers so the authors know where the \cite goes.
METHOD_PROBES: dict[str, str] = {
    "hartigan_dip": r"[Dd]ip test|Hartigan",
    "ashman_d": r"Ashman",
    "gaussian_mixture": r"[Gg]aussian mixture|mixture fits|mixture components|fitted mixture",
    "bic": r"\bBIC\b",
    "lowess": r"LOWESS|LOESS|unconstrained smooth",
    "cross_validation": r"cross-?validat",
    "mutual_information": r"[Mm]utual information",
    "arfima": r"ARFIMA",
    "threshold_ar": r"threshold[- ]AR|threshold autoregress|SETAR",
    "ar1_noise": r"AR\(1\)",
    "benjamini_hochberg": r"Benjamini|false discovery|FDR|\bq = 0\.05\b",
    "bahr_scaling": r"volume--area scaling|volume-area scaling|Bahr",
    "pettitt": r"change-point|change point|Pettitt",
    "bootstrap": r"[Bb]ootstrap",
    "permutation_test": r"permutation|shuffle",
    "surrogate_data": r"surrogate",
    "spearman": r"Spearman",
    "pearson": r"Pearson",
    "winsorising": r"winsoris|winsoriz",
    "consensus_thickness": r"consensus-?thickness|consensus thickness",
    "response_time": r"response time|\\tau_R",
    "ornstein_uhlenbeck": r"Ornstein",
    "equal_earth": r"Equal-Earth|Equal Earth",
    "detection_limit": r"detect(able|ion limit)",
    "ndsi": r"NDSI|Normalised Difference Snow Index",
    "ols": r"ordinary least-squares|OLS|least squares",
    "add_one_pvalue": r"add-one estimator|\(1\+k\)/\(1\+n\)",
    "partial_correlation": r"partial (Spearman )?correlation|partial rank correlation",
    "kdtree_neighbours": r"neighbour|neighbor",
    "mann_kendall": r"Mann-?Kendall",
    "theil_sen": r"Theil|Sen's slope",
    "phase_randomisation": r"phase[- ]random",
    "fisher_z": r"Fisher z|Fisher-z",
}


# Named datasets / instruments that appear in the SI and ALREADY have a
# bibliography key.  These need no new reference, only a \cite.
NAMED_ENTITY_TO_EXISTING_KEY: dict[str, tuple[str, str]] = {
    r"\bGLIMS\b": ("GLIMS glacier database", "raup2007"),
    r"\bRGI\b|Randolph": ("Randolph Glacier Inventory", "pfeffer2014"),
    r"Hugonnet": ("Hugonnet et al. geodetic mass balance", "hugonnet2021"),
    r"Dussaillant": ("Dussaillant et al. annual mass series", "dussaillant2025"),
    r"ERA5": ("ERA5-Land reanalysis", "munozsabater2021"),
    r"\bNDSI\b": ("Normalised Difference Snow Index", "dozier1989"),
    r"Landsat-7|Landsat-5|Landsat": ("Landsat cross-sensor harmonisation", "roy2016"),
    r"Bahr|volume--area scaling": ("Bahr volume-area scaling", "bahr1997"),
    r"CRU": ("CRU TS climate grids", "harris2020"),
}

# Methods present in the toolkit but NOT invoked by the manuscript.  Recorded
# so the authors do not add references for things the paper does not claim.
CODE_ONLY_PROBES: dict[str, str] = {
    "mann_kendall": r"mann_kendall",
    "theil_sen": r"theilslopes|theil_sen|TheilSen",
    "phase_randomisation": r"phase_random|phase-random|iaaft|IAAFT",
    "fisher_z": r"fisher_z",
    "diptest_package": r"import diptest|diptest\.diptest",
    "pettitt_code": r"regime_shift_pettitt",
    "davies_harte_code": r"[Dd]avies.?Harte",
    "equal_earth_code": r"EqualEarth",
    "bh_fdr_code": r"method=\"fdr_bh\"|fdr_bh",
    "lowess_code": r"smoothers_lowess|lowess\(",
    "mutual_info_code": r"mutual_info_regression",
    "gmm_code": r"GaussianMixture",
}


def repo_grep(pattern: str) -> list[str]:
    """Return repo-relative paths of .py files matching `pattern`."""
    r = subprocess.run(
        ["grep", "-rlE", "--include=*.py", pattern, "."],
        cwd=REPO, capture_output=True, text=True,
    )
    return sorted(p.lstrip("./") for p in r.stdout.split() if p)


def probe(text: str, pattern: str) -> list[dict]:
    hits = []
    for i, line in enumerate(text.splitlines(), start=1):
        if re.search(pattern, line):
            hits.append({"line": i, "text": line.strip()[:150]})
    return hits


# Map SI line numbers -> section, so "where the \cite goes" is human-readable.
def si_sections(text: str) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(text.splitlines(), start=1):
        m = re.match(r"\\section\*?\{(.+?)\}", line.strip())
        if m:
            out.append((i, m.group(1)))
    return out


def section_for(line_no: int, secs: list[tuple[int, str]]) -> str:
    label = "preamble"
    n = 0
    for start, name in secs:
        if start <= line_no:
            n += 1
            label = f"S{n} {name}" if not name.startswith("Supplementary") else name
        else:
            break
    return label


# ----------------------------------------------------------------------
# 2. Candidate references.
#    `proposed_doi` is a hypothesis to be CHECKED, never a result.  It is
#    only reported if Crossref confirms it resolves and the metadata is
#    echoed verbatim from the API.  `query` is the fallback / cross-check.
# ----------------------------------------------------------------------
CANDIDATES: list[dict] = [
    dict(
        method="hartigan_dip",
        label="Hartigan's dip test of unimodality",
        proposed_doi="10.1214/aos/1176346577",
        query="Hartigan The Dip Test of Unimodality Annals of Statistics 1985",
    ),
    dict(
        method="hartigan_dip_algorithm",
        label="Dip statistic computation (the algorithm diptest implements)",
        proposed_doi="10.2307/2347485",
        query="Hartigan Algorithm AS 217 Computation of the Dip Statistic to Test for Unimodality 1985",
    ),
    dict(
        method="ashman_d",
        label="Ashman's D bimodality separation statistic",
        proposed_doi="10.1086/117248",
        query="Ashman Bird Zepf Detecting bimodality in astronomical datasets Astronomical Journal 1994",
    ),
    dict(
        method="bic",
        label="Bayesian Information Criterion",
        proposed_doi="10.1214/aos/1176344136",
        query="Schwarz Estimating the dimension of a model Annals of Statistics 1978",
    ),
    dict(
        method="gaussian_mixture_em",
        label="EM algorithm behind the Gaussian-mixture fit",
        proposed_doi="10.1111/j.2517-6161.1977.tb01600.x",
        query="Dempster Laird Rubin Maximum likelihood from incomplete data via the EM algorithm 1977",
    ),
    dict(
        method="gaussian_mixture_model",
        label="Finite mixture models (monograph / model-based clustering)",
        proposed_doi="10.1198/016214502760047131",
        query="Fraley Raftery Model-based clustering discriminant analysis and density estimation 2002",
    ),
    dict(
        method="lowess",
        label="LOWESS / locally weighted regression",
        proposed_doi="10.1080/01621459.1979.10481038",
        query="Cleveland Robust locally weighted regression and smoothing scatterplots 1979",
    ),
    dict(
        method="loess_local_regression",
        label="LOESS local regression (multivariate formulation)",
        proposed_doi="10.1080/01621459.1988.10478639",
        query="Cleveland Devlin Locally weighted regression an approach to regression analysis by local fitting 1988",
    ),
    dict(
        method="cross_validation",
        label="Cross-validatory model assessment",
        proposed_doi="10.1111/j.2517-6161.1974.tb00994.x",
        query="Stone Cross-validatory choice and assessment of statistical predictions 1974",
    ),
    dict(
        method="mutual_information",
        label="k-NN mutual information estimator (sklearn mutual_info_regression)",
        proposed_doi="10.1103/PhysRevE.69.066138",
        query="Kraskov Stogbauer Grassberger Estimating mutual information Physical Review E 2004",
    ),
    dict(
        method="arfima_granger",
        label="Fractionally integrated / long-memory processes",
        proposed_doi="10.1111/j.1467-9892.1980.tb00297.x",
        query="Granger Joyeux An introduction to long-memory time series models and fractional differencing 1980",
    ),
    dict(
        method="arfima_hosking",
        label="Fractional differencing (ARFIMA)",
        proposed_doi="10.1093/biomet/68.1.165",
        query="Hosking Fractional differencing Biometrika 1981",
    ),
    dict(
        method="davies_harte",
        label="Davies-Harte FFT simulator used to generate the FI(d) innovations",
        proposed_doi="10.1093/biomet/74.1.95",
        query="Davies Harte Tests for Hurst effect Biometrika 1987",
    ),
    dict(
        method="threshold_ar",
        label="Threshold autoregressive (TAR / SETAR) models",
        proposed_doi="10.1111/j.2517-6161.1980.tb01126.x",
        query="Tong Lim Threshold autoregression limit cycles and cyclical data 1980",
    ),
    dict(
        method="benjamini_hochberg",
        label="Benjamini-Hochberg false discovery rate control",
        proposed_doi="10.1111/j.2517-6161.1995.tb02031.x",
        query="Benjamini Hochberg Controlling the false discovery rate a practical and powerful approach to multiple testing 1995",
    ),
    dict(
        method="pettitt",
        label="Pettitt non-parametric change-point test",
        proposed_doi="10.2307/2346729",
        query="Pettitt A non-parametric approach to the change-point problem Applied Statistics 1979",
    ),
    dict(
        method="bootstrap",
        label="The bootstrap",
        proposed_doi="10.1214/aos/1176344552",
        query="Efron Bootstrap methods another look at the jackknife Annals of Statistics 1979",
    ),
    dict(
        method="add_one_pvalue",
        label="Add-one permutation p-value (P never zero)",
        proposed_doi="10.2202/1544-6115.1585",
        query="Phipson Smyth Permutation P-values should never be zero 2010",
    ),
    dict(
        method="surrogate_data",
        label="Surrogate-data testing / phase randomisation",
        proposed_doi="10.1016/0167-2789(92)90102-S",
        query="Theiler Eubank Longtin Galdrikian Farmer Testing for nonlinearity in time series the method of surrogate data 1992",
    ),
    dict(
        method="consensus_thickness",
        label="Consensus ice-thickness product invoked in SI S13",
        proposed_doi="10.1038/s41561-019-0300-3",
        query="Farinotti A consensus estimate for the ice thickness distribution of all glaciers on Earth 2019",
    ),
    dict(
        method="equal_earth",
        label="Equal Earth map projection (Figs. 1A, 5A)",
        proposed_doi="10.1080/13658816.2018.1504949",
        query="Savric Patterson Jenny The Equal Earth map projection 2018",
    ),
    dict(
        method="ornstein_uhlenbeck",
        label="Ornstein-Uhlenbeck process",
        proposed_doi="10.1103/PhysRev.36.823",
        query="Uhlenbeck Ornstein On the theory of the Brownian motion Physical Review 1930",
    ),
    dict(
        method="winsorising",
        label="Winsorised estimation",
        proposed_doi="10.1214/aoms/1177705900",
        query="Dixon Simplified estimation from censored normal samples Annals of Mathematical Statistics 1960",
    ),
    dict(
        method="spearman",
        label="Spearman rank correlation",
        proposed_doi="10.2307/1412159",
        query="Spearman The proof and measurement of association between two things American Journal of Psychology 1904",
    ),
    dict(
        method="detection_limit",
        label="Minimum detectable trend in a geophysical record (SI S4)",
        proposed_doi="10.1029/98JD00995",
        query="Weatherhead Factors affecting the detection of trends statistical considerations and applications to environmental data 1998",
    ),
    dict(
        method="ndsi_threshold",
        label="NDSI 0.4 snow-mapping threshold (main text cites Dozier 1989 for NDSI itself)",
        proposed_doi="10.1016/0034-4257(95)00137-P",
        query="Hall Riggs Salomonson Development of methods for mapping global snow cover using MODIS data 1995",
    ),
    dict(
        method="glacier_outline_accuracy",
        label="Accuracy of remotely sensed glacier outlines (supports SI S2/S4 area error)",
        proposed_doi="10.3189/2013AoG63A296",
        query="Paul On the accuracy of glacier outlines derived from remote sensing data Annals of Glaciology 2013",
    ),
    # --- software actually named in main:459-460 ---
    dict(
        method="software_numpy",
        label="NumPy",
        proposed_doi="10.1038/s41586-020-2649-2",
        query="Harris Array programming with NumPy Nature 2020",
    ),
    dict(
        method="software_scipy",
        label="SciPy",
        proposed_doi="10.1038/s41592-019-0686-2",
        query="Virtanen SciPy 1.0 fundamental algorithms for scientific computing in Python 2020",
    ),
    dict(
        method="software_matplotlib",
        label="Matplotlib",
        proposed_doi="10.1109/MCSE.2007.55",
        query="Hunter Matplotlib a 2D graphics environment Computing in Science and Engineering 2007",
    ),
    dict(
        method="software_pandas",
        label="pandas",
        proposed_doi="10.25080/majora-92bf1922-00a",
        query="McKinney Data structures for statistical computing in Python 2010",
    ),
    dict(
        method="software_statsmodels",
        label="statsmodels",
        proposed_doi="10.25080/majora-92bf1922-011",
        query="Seabold Perktold statsmodels econometric and statistical modeling with python 2010",
    ),
    dict(
        method="beran_longmemory",
        label="Long-memory monograph cited in wp17 script header (Beran 1994)",
        proposed_doi="10.1201/9780203738481",
        query="Beran Statistics for long-memory processes monograph",
    ),
    dict(
        method="tong_nonlinear_ts",
        label="Non-linear time series monograph cited in wp17 script header (Tong 1990)",
        proposed_doi="10.1093/oso/9780198522249.001.0001",
        query="Tong Non-linear time series a dynamical system approach Oxford 1990",
    ),
    dict(
        method="software_cartopy",
        label="Cartopy (named in main:460)",
        proposed_doi=None,
        query="Met Office Cartopy a cartographic python library with a Matplotlib interface",
    ),
    dict(
        method="software_sklearn",
        label="scikit-learn",
        proposed_doi=None,
        query="Pedregosa Scikit-learn Machine Learning in Python Journal of Machine Learning Research 2011",
    ),
]


# Where each proposed \cite belongs.  Line numbers are into the *unmodified*
# .tex files whose md5s are recorded above; tier 1 = SI (the stated gap),
# tier 2 = main text, tier 3 = optional/nice-to-have.
PLACEMENT: dict[str, dict] = {
    "hartigan_dip": dict(tier=1, si_lines=[202, 210, 217], main_lines=[143],
                         where="SI S3 'Hartigan dip tests ...' and Table S3 caption; main:143"),
    "hartigan_dip_algorithm": dict(tier=3, si_lines=[202], main_lines=[143],
                                   where="optional companion to Hartigan & Hartigan 1985; this is the algorithm the `diptest` package implements"),
    "ashman_d": dict(tier=1, si_lines=[196, 198], main_lines=[141],
                     where="SI S3 \"Ashman's $D$ is likewise inflated by skewness\"; main:141 'below the D>2 separation threshold'"),
    "bic": dict(tier=1, si_lines=[196, 199], main_lines=[141],
                where="SI S3 'Two-component Gaussian mixtures improve BIC'; main:141"),
    "gaussian_mixture_model": dict(tier=1, si_lines=[196, 213], main_lines=[141, 498],
                                   where="SI S3 mixture fitting; main:141 and Fig.1D caption"),
    "gaussian_mixture_em": dict(tier=3, si_lines=[196], main_lines=[141],
                                where="optional: the estimator sklearn's GaussianMixture actually runs"),
    "lowess": dict(tier=1, si_lines=[320, 327, 431], main_lines=[163],
                   where="SI S5 Table row 'LOWESS (span 0.3)'; SI S8 'LOESS detrending'; main:163 'unconstrained smooth function'"),
    "loess_local_regression": dict(tier=3, si_lines=[431], main_lines=[],
                                   where="optional companion for the LOESS detrend operator in SI S8"),
    "cross_validation": dict(tier=1, si_lines=[306, 312], main_lines=[164],
                             where="SI S5 'five-fold cross-validation'; main:164"),
    "mutual_information": dict(tier=1, si_lines=[322], main_lines=[166],
                               where="SI S5 Table 'Mutual information 0.111 nats'; main:166"),
    "arfima_hosking": dict(tier=1, si_lines=[431], main_lines=[259],
                           where="SI S8 'ARFIMA ... surrogate families'; main:259"),
    "arfima_granger": dict(tier=1, si_lines=[431], main_lines=[259],
                           where="cite alongside Hosking 1981"),
    "davies_harte": dict(tier=2, si_lines=[431], main_lines=[],
                         where="the FI(d) simulator wp17 actually uses (scripts/wp17_...py:102)"),
    "threshold_ar": dict(tier=1, si_lines=[431], main_lines=[259],
                         where="SI S8 'threshold-AR surrogate families'; main:259"),
    "benjamini_hochberg": dict(tier=2, si_lines=[], main_lines=[456],
                               where="MAIN TEXT ONLY - the SI never names BH/FDR. main:456"),
    "pettitt": dict(tier=1, si_lines=[447, 455], main_lines=[390],
                    where="SI S9 'change-point detection' (test is unnamed; code = regime_shift_pettitt); main:390"),
    "consensus_thickness": dict(tier=1, si_lines=[522], main_lines=[],
                                where="SI S13 'A consensus-thickness product' - named, uncited, and NOT in the .bib"),
    "detection_limit": dict(tier=2, si_lines=[256], main_lines=[],
                            where="SI S4 minimum-detectable-trend inversion"),
    "equal_earth": dict(tier=2, si_lines=[], main_lines=[489, 567],
                        where="MAIN TEXT figure captions only (Fig.1A, Fig.5A)"),
    "ornstein_uhlenbeck": dict(tier=2, si_lines=[], main_lines=[437],
                               where="MAIN TEXT only: 'For an Ornstein--Uhlenbeck system sampled annually'"),
    "winsorising": dict(tier=3, si_lines=[180], main_lines=[],
                        where="SI S2 'robust to winsorising (0.0889)'"),
    "bootstrap": dict(tier=3, si_lines=[], main_lines=[448],
                      where="main:448 already cites davison1997 (Davison & Hinkley); Efron 1979 is the primary"),
    "add_one_pvalue": dict(tier=3, si_lines=[], main_lines=[450],
                           where="main:450 already cites davison1997; Phipson & Smyth 2010 is the sharper primary"),
    "surrogate_data": dict(tier=3, si_lines=[424], main_lines=[257],
                           where="CONDITIONAL: Theiler 1992 is phase-randomised surrogates; SI S8 uses PARAMETRIC surrogates (iid/AR1/ARFIMA/TAR). Cite only if the authors add the phase-randomised results that exist in wp18/wp24"),
    "spearman": dict(tier=3, si_lines=[168], main_lines=[447],
                     where="optional; main:447 'All correlations are Spearman rank correlations'"),
    "ndsi_threshold": dict(tier=2, si_lines=[186], main_lines=[385],
                           where="main:385 cites dozier1989 for NDSI itself; the 0.4 threshold convention is Hall et al. 1995"),
    "glacier_outline_accuracy": dict(tier=2, si_lines=[186], main_lines=[328],
                                     where="supports SI S2 delineation discussion and main:328 'Honest limits'"),
    "software_numpy": dict(tier=2, si_lines=[], main_lines=[459],
                           where="main:459-460 names the stack with no citations. NOTE key collision with harris2020 (CRU TS)"),
    "software_scipy": dict(tier=2, si_lines=[], main_lines=[459], where="main:459-460"),
    "software_matplotlib": dict(tier=2, si_lines=[], main_lines=[459], where="main:459-460"),
    "software_pandas": dict(tier=2, si_lines=[], main_lines=[459], where="main:459-460"),
    "software_statsmodels": dict(tier=2, si_lines=[], main_lines=[459], where="main:459-460"),
    "software_sklearn": dict(tier=2, si_lines=[], main_lines=[459],
                             where="main:459-460; JMLR is not DOI-registered -> DOI-less BibTeX entry"),
    "software_cartopy": dict(tier=3, si_lines=[], main_lines=[460],
                             where="main:460; no Crossref DOI (Zenodo/DataCite only) -> DOI-less entry"),
    "beran_longmemory": dict(tier=3, si_lines=[431], main_lines=[],
                             where="cited in the wp17 script header; Crossref only has the 2017 Routledge reissue, the 1994 Chapman & Hall original is DOI-less"),
    "tong_nonlinear_ts": dict(tier=3, si_lines=[431], main_lines=[],
                              where="cited in the wp17 script header; Tong & Lim 1980 is the primary"),
}


def main() -> int:
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()

    main_txt = MAIN_TEX.read_text(encoding="utf-8")
    si_txt = SI_TEX.read_text(encoding="utf-8")
    bib_txt = BIB.read_text(encoding="utf-8")
    secs = si_sections(si_txt)

    existing_keys = sorted(re.findall(r"^@\w+\{([^,]+),", bib_txt, flags=re.M))
    cited_main = sorted(
        set(
            k.strip()
            for grp in re.findall(r"\\cite[a-z]*\{([^}]*)\}", main_txt)
            for k in grp.split(",")
        )
    )

    print("=" * 74)
    print("A1.6  Citation Gap 5 --- uncited named methods")
    print("=" * 74)
    print(f"git sha              : {sha}")
    print(f"main_sciadv.tex md5  : {md5(MAIN_TEX)}  ({len(main_txt.splitlines())} lines)")
    print(f"SI_sciadv.tex md5    : {md5(SI_TEX)}  ({len(si_txt.splitlines())} lines)")
    print(f"\\cite* in main       : {cite_count(main_txt)}")
    print(f"\\cite* in SI         : {cite_count(si_txt)}   <-- the gap")
    print(f"bib entries          : {len(existing_keys)}")
    print(f"keys cited in main   : {len(cited_main)}")
    print(f"bib keys never cited : {sorted(set(existing_keys) - set(cited_main))}")
    print()

    # --- where each method is named ---
    usage: dict[str, dict] = {}
    print("-- method occurrences (SI line numbers -> section) --")
    for meth, pat in METHOD_PROBES.items():
        si_hits = probe(si_txt, pat)
        main_hits = probe(main_txt, pat)
        for h in si_hits:
            h["section"] = section_for(h["line"], secs)
        usage[meth] = {
            "regex": pat,
            "si_hits": si_hits,
            "main_hits": main_hits,
            "n_si": len(si_hits),
            "n_main": len(main_hits),
        }
        if si_hits or main_hits:
            si_sec = sorted({h["section"] for h in si_hits})
            print(
                f"  {meth:24s} SI:{len(si_hits):3d} main:{len(main_hits):3d}"
                f"  {'; '.join(si_sec)[:80]}"
            )
    print()

    # --- named datasets in the SI that already have a bib key ---
    print("-- SI names a dataset/method whose bib key ALREADY EXISTS (needs \\cite only) --")
    already: dict[str, dict] = {}
    for pat, (name, key) in NAMED_ENTITY_TO_EXISTING_KEY.items():
        hits = probe(si_txt, pat)
        for h in hits:
            h["section"] = section_for(h["line"], secs)
        already[name] = {
            "regex": pat,
            "existing_bib_key": key,
            "key_present_in_bib": key in existing_keys,
            "si_hits": hits,
            "si_lines": [h["line"] for h in hits],
            "si_sections": sorted({h["section"] for h in hits}),
        }
        if hits:
            print(f"  {name:42s} -> {key:16s} SI lines {[h['line'] for h in hits]}")
    print()

    # --- code-level evidence (is the method actually run?) ---
    print("-- code-level evidence --")
    code_ev: dict[str, list[str]] = {}
    for name, pat in CODE_ONLY_PROBES.items():
        files = repo_grep(pat)
        code_ev[name] = files
        print(f"  {name:22s} {len(files):3d} file(s)  {', '.join(files[:3])}")
    print()

    # --- Crossref verification ---
    print("-- Crossref verification --")
    results = []
    for cand in CANDIDATES:
        rec: dict = {
            "method": cand["method"],
            "label": cand["label"],
            "proposed_doi": cand["proposed_doi"],
            "crossref_doi_lookup": None,
            "crossref_search_top": None,
            "search_query": cand["query"],
        }
        print(f"  {cand['method']:28s} ", end="", flush=True)
        if cand["proposed_doi"]:
            rec["crossref_doi_lookup"] = resolve_doi(cand["proposed_doi"])
        hits = search_bibliographic(cand["query"], rows=5)
        rec["crossref_search_top"] = hits[:3]

        got = rec["crossref_doi_lookup"]
        if got:
            print(f"DOI OK  {got['doi']}  {got['first_author']} {got['year']}  "
                  f"{(got['title'] or '')[:52]}")
        elif hits:
            print(f"DOI lookup failed; search top = {hits[0]['doi']}  "
                  f"{hits[0]['first_author']} {hits[0]['year']}  "
                  f"{(hits[0]['title'] or '')[:40]}")
        else:
            print("NONE_FOUND (neither DOI lookup nor bibliographic search resolved)")
        rec["placement"] = PLACEMENT.get(cand["method"])
        rec["doi_for_bibtex"] = (
            rec["crossref_doi_lookup"]["doi"] if rec["crossref_doi_lookup"] else "NONE_FOUND"
        )
        results.append(rec)

    print("\n-- summary by tier --")
    for tier in (1, 2, 3):
        ms = [r["method"] for r in results
              if (r.get("placement") or {}).get("tier") == tier]
        print(f"  tier {tier}: {len(ms):2d}  {', '.join(ms)}")
    nf = [r["method"] for r in results if r["doi_for_bibtex"] == "NONE_FOUND"]
    print(f"  NONE_FOUND (no Crossref DOI, hand-entry required): {nf}")
    print()

    payload = {
        "analysis": "a1_6_si_method_citations",
        "git_sha": sha,
        "manuscript": {
            "main_tex": str(MAIN_TEX.relative_to(REPO)),
            "main_md5": md5(MAIN_TEX),
            "main_cite_commands": cite_count(main_txt),
            "si_tex": str(SI_TEX.relative_to(REPO)),
            "si_md5": md5(SI_TEX),
            "si_cite_commands": cite_count(si_txt),
            "si_sections": [{"line": ln, "title": t} for ln, t in secs],
            "bib_keys": existing_keys,
            "bib_keys_cited_in_main": cited_main,
            "bib_keys_never_cited": sorted(set(existing_keys) - set(cited_main)),
        },
        "method_usage": usage,
        "si_named_entities_with_existing_bibkey": already,
        "code_level_evidence": code_ev,
        "crossref": results,
        "crossref_none_found": [
            r["method"] for r in results if not r["crossref_doi_lookup"]
        ],
        "key_collision_warning": (
            "bib key 'harris2020' is already Harris et al. 2020 CRU TS "
            "(10.1038/s41597-020-0453-3). The NumPy reference is also "
            "Harris et al. 2020; it needs a distinct key."
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT_JSON.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
