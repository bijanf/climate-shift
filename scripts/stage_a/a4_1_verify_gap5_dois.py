"""Stage A / A4.1 — verify every DOI proposed for citation gap GAP5_si_methods.

An upstream agent proposed 37 references to close the "the Supplementary
Materials cite nothing at all" gap.  Nothing in that proposal is trusted here.
For every candidate carrying a DOI this script re-resolves the DOI through the
Crossref REST API and compares the returned first-author family name, year and
title against the claim, using the *same* comparison and the *same* tolerances
as ``scripts/check_bib_dois.py`` — that module is imported, never modified:

    AUTHOR  first-author family name, exact after TeX/accent folding
    YEAR    within 1 (print/online lag)
    TITLE   difflib SequenceMatcher ratio >= 0.75  (TITLE_FLOOR)

Anything that fails any of the three, or whose DOI does not resolve, is
REJECTED.  There is no subtitle/containment escape hatch: a reference that
cannot clear the audit's own tolerance is reported as rejected with the exact
Crossref string, so a human can decide.  Candidates submitted without a DOI get
exactly ONE Crossref bibliographic query before being rejected with their
bibliographic detail preserved verbatim for manual entry.

Two documented normalisations are applied before comparison and are recorded per
record:
  * HTML tags and entities are stripped from Crossref titles/containers
    (Crossref stores ``<i>EM</i>`` for Dempster et al. 1977 and ``&amp;`` in the
    "Computing in Science & Engineering" container title);
  * whitespace is collapsed (Crossref hard-wraps some titles).

Survivors are written as a BibTeX fragment.  Every field in that fragment comes
from the Crossref payload.  Where Crossref supplies no page range, NO page range
is written — the conventional end pages quoted in the literature are not
verified and are therefore not asserted.  Two cosmetic Crossref deposit
artifacts are corrected and flagged in-line: ALL-CAPS surnames (OUP deposits
"HOSKING", "DAVIES") and an ALL-CAPS title (Wiley's Granger & Joyeux record);
the raw Crossref strings are kept in the JSON so the change is reversible.

paper/references_sciadv.bib, paper/main_sciadv.tex and paper/SI_sciadv.tex are
never written to; the md5s of the two protected .tex files are asserted before
and after.  Requires network access to api.crossref.org.

Usage:
    python scripts/stage_a/a4_1_verify_gap5_dois.py

Outputs:
    glacier_outputs/stage_a/a4_1_verify_gap5_dois.json
    paper/review/bib_candidates_GAP5_si_methods.bib
"""

from __future__ import annotations

import hashlib
import html as htmllib
import importlib.util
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
JSON_OUT = REPO / "glacier_outputs" / "stage_a" / "a4_1_verify_gap5_dois.json"
BIB_OUT = REPO / "paper" / "review" / "bib_candidates_GAP5_si_methods.bib"
EXISTING_BIB = REPO / "paper" / "references_sciadv.bib"
SIBLING_FRAGMENTS = [
    REPO / "paper" / "review" / "bib_candidates_GAP1_GAP3_premise_and_observable.bib",
    REPO / "paper" / "review" / "bib_candidates_GAP2_proxy_literature.bib",
]
GAP = "GAP5_si_methods"

#: Files this script must never touch. md5 asserted before and after.
PROTECTED = {
    "paper/main_sciadv.tex": "2675fedeb824bf95b363b0a5791f05d0",
    "paper/SI_sciadv.tex": "49faf7751fdc893651dc124d806fc9af",
}

# --- reuse scripts/check_bib_dois.py, unmodified ---------------------------
_spec = importlib.util.spec_from_file_location(
    "check_bib_dois", REPO / "scripts" / "check_bib_dois.py"
)
cbd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cbd)
TITLE_FLOOR = cbd.TITLE_FLOOR      # 0.75
YEAR_SLACK = 1                     # the tolerance inside cbd.check()
MAILTO = cbd.MAILTO

#: Crossref lists 112 authors for SciPy and 26 for NumPy. references_sciadv.bib
#: and the sibling fragments carry full lists up to 20 (paul2013), so lists
#: longer than this are truncated to "and others" and the truncation is flagged.
AUTHOR_LIST_LIMIT = 20


# ---------------------------------------------------------------------------
# The proposal under audit. Every field here is a CLAIM being tested. Nothing
# is treated as true until Crossref agrees. `bibkey` follows the style of
# references_sciadv.bib (lowercase surname + year), collisions resolved
# explicitly and noted.
# ---------------------------------------------------------------------------
CANDIDATES: list[dict] = [
    dict(
        bibkey="hartigan1985", kind="article", tier=1,
        claim_author="Hartigan, J. A. (with Hartigan, P. M.)", claim_year="1985",
        claim_title="The Dip Test of Unimodality",
        claim_venue="The Annals of Statistics 13(1), 70-84",
        doi="10.1214/aos/1176346577",
        which_claim="SI:202 'Hartigan dip tests ... reject strict unimodality in three of "
                    "fourteen testable regions ... and globally (d = 0.0052, P = 4e-4)'; "
                    "SI:210; SI Table S3 caption (SI:217); main:143",
        caveat="Crossref returns NO page range for this Annals of Statistics record. "
               "70--84 is the conventional citation and is NOT verified here, so no "
               "pages field is written.",
    ),
    dict(
        bibkey="ashman1994", kind="article", tier=1,
        claim_author="Ashman, Keith A.", claim_year="1994",
        claim_title="Detecting bimodality in astronomical datasets",
        claim_venue="The Astronomical Journal 108, 2348",
        doi="10.1086/117248",
        which_claim="SI:196-198 \"Ashman's D is likewise inflated by skewness ... globally "
                    "D = 1.995\"; main:141-142 'below the D > 2 separation threshold'",
        caveat="Crossref supplies only the START page (2348); no end page is asserted.",
    ),
    dict(
        bibkey="schwarz1978", kind="article", tier=1,
        claim_author="Schwarz, Gideon", claim_year="1978",
        claim_title="Estimating the Dimension of a Model",
        claim_venue="The Annals of Statistics 6(2), 461-464",
        doi="10.1214/aos/1176344136",
        which_claim="SI:196 'Two-component Gaussian mixtures improve BIC'; SI:199 "
                    "'Delta BIC = -9469 on n = 22,088 glaciers'; main:141",
        caveat="Crossref returns NO page range; 461--464 is conventional and NOT verified, "
               "so no pages field is written.",
    ),
    dict(
        bibkey="fraley2002", kind="article", tier=1,
        claim_author="Fraley, Chris", claim_year="2002",
        claim_title="Model-Based Clustering, Discriminant Analysis, and Density Estimation",
        claim_venue="Journal of the American Statistical Association 97(458), 611-631",
        doi="10.1198/016214502760047131",
        which_claim="SI:196 'Two-component Gaussian mixtures improve BIC'; SI:213; "
                    "main:141; Fig. 1D caption main:497-498",
        caveat="The alternative the upstream agent floated (McLachlan & Peel 2000) was "
               "never DOI-checked by anyone and is deliberately absent from this fragment.",
    ),
    dict(
        bibkey="cleveland1979", kind="article", tier=1,
        claim_author="Cleveland, William S.", claim_year="1979",
        claim_title="Robust Locally Weighted Regression and Smoothing Scatterplots",
        claim_venue="Journal of the American Statistical Association 74(368), 829-836",
        doi="10.1080/01621459.1979.10481038",
        which_claim="SI:320 Table S5 row 'LOWESS (span 0.3, unconstrained smooth) 0.1439'; "
                    "SI:327; SI:431 LOESS detrending; main:163-166 'raises the explained "
                    "variance only to R^2 = 0.144'; abstract main:50-51",
    ),
    dict(
        bibkey="stone1974", kind="article", tier=1,
        claim_author="Stone, M.", claim_year="1974",
        claim_title="Cross-Validatory Choice and Assessment of Statistical Predictions",
        claim_venue="Journal of the Royal Statistical Society, Series B 36(2), 111-133",
        doi="10.1111/j.2517-6161.1974.tb00994.x",
        which_claim="SI:305-306 'score each by five-fold cross-validation, so that added "
                    "flexibility cannot buy apparent fit'; SI:312 Table S5 caption; main:164",
        caveat="Crossref returns the MODERNISED container title; the era-correct form is "
               "'Journal of the Royal Statistical Society, Series B'. Often cited as "
               "111--147 including the printed discussion; Crossref gives 111-133.",
    ),
    dict(
        bibkey="kraskov2004", kind="article", tier=1,
        claim_author="Kraskov, Alexander", claim_year="2004",
        claim_title="Estimating mutual information",
        claim_venue="Physical Review E 69(6), 066138",
        doi="10.1103/PhysRevE.69.066138",
        which_claim="SI:322 Table S5 row 'Mutual information 0.111 nats'; main:166 "
                    "'mutual information 0.11 nats'",
    ),
    dict(
        bibkey="hosking1981", kind="article", tier=1,
        claim_author="Hosking, J. R. M.", claim_year="1981",
        claim_title="Fractional differencing",
        claim_venue="Biometrika 68(1), 165-176",
        doi="10.1093/biomet/68.1.165",
        which_claim="SI:431-432 'ARFIMA and threshold-AR surrogate families reproduce the "
                    "same floor'; main:258-259",
    ),
    dict(
        bibkey="granger1980", kind="article", tier=1,
        claim_author="Granger, C. W. J.", claim_year="1980",
        claim_title="An Introduction to Long-Memory Time Series Models and Fractional Differencing",
        claim_venue="Journal of Time Series Analysis 1(1), 15-29",
        doi="10.1111/j.1467-9892.1980.tb00297.x",
        which_claim="SI:431-432 ARFIMA surrogate families; main:258-259",
    ),
    dict(
        bibkey="tong1980", kind="article", tier=1,
        claim_author="Tong, H. (with Lim, K. S.)", claim_year="1980",
        claim_title="Threshold Autoregression, Limit Cycles and Cyclical Data",
        claim_venue="Journal of the Royal Statistical Society, Series B 42(3), 245-268",
        doi="10.1111/j.2517-6161.1980.tb01126.x",
        which_claim="SI:431-432 'threshold-AR surrogate families'; main:259",
        caveat="Often cited as 245--292 including the printed discussion; Crossref gives "
               "245-268. Container title is Crossref's modernised form.",
    ),
    dict(
        bibkey="pettitt1979", kind="article", tier=1,
        claim_author="Pettitt, A. N.", claim_year="1979",
        claim_title="A Non-Parametric Approach to the Change-Point Problem",
        claim_venue="Journal of the Royal Statistical Society, Series C (Applied Statistics) 28(2), 126-135",
        doi="10.2307/2346729",
        which_claim="SI:447-448 'We re-ran the change-point detection on each glacier's "
                    "series truncated to years <=2010'; SI:455-456; main:390. NOTE: the SI "
                    "never NAMES the test — it needs the name as well as the \\cite.",
        caveat="Crossref supplies only the START page (126); no end page is asserted. "
               "Container title is the era-correct 'Applied Statistics'.",
    ),
    dict(
        bibkey="farinotti2019", kind="article", tier=1,
        claim_author="Farinotti, Daniel", claim_year="2019",
        claim_title="A consensus estimate for the ice thickness distribution of all glaciers on Earth",
        claim_venue="Nature Geoscience 12(3), 168-173",
        doi="10.1038/s41561-019-0300-3",
        which_claim="SI:522-523 'A consensus-thickness product differing from volume--area "
                    "scaling by a factor of two ... moves tau_R by the same factor'",
    ),
    dict(
        bibkey="bahr1997", kind="article", tier=1,
        claim_author="Bahr, David B.", claim_year="1997",
        claim_title="The physical basis of glacier volume-area scaling",
        claim_venue="Journal of Geophysical Research: Solid Earth 102(B9)",
        doi="10.1029/97JB01696",
        which_claim="SI:516-517 'We use Bahr volume--area scaling for $\\bar H$'; SI:522",
        already_in_bib="bahr1997",
        caveat="ALREADY IN paper/references_sciadv.bib under this exact key, and already "
               "cited at main:433. NO NEW ENTRY IS NEEDED — the fix is a \\cite in the SI. "
               "The entry is emitted COMMENTED OUT so a merge cannot create a duplicate key.",
    ),
    dict(
        bibkey="benjamini1995", kind="article", tier=2,
        claim_author="Benjamini, Yoav", claim_year="1995",
        claim_title="Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing",
        claim_venue="Journal of the Royal Statistical Society, Series B 57(1), 289-300",
        doi="10.1111/j.2517-6161.1995.tb02031.x",
        which_claim="main:456 'Regional hypothesis families are Benjamini--Hochberg "
                    "corrected at q = 0.05 within family'. ZERO occurrences in the SI: "
                    "this is a MAIN-TEXT gap, not an SI gap.",
    ),
    dict(
        bibkey="davies1987", kind="article", tier=2,
        claim_author="Davies, R. B.", claim_year="1987",
        claim_title="Tests for Hurst effect",
        claim_venue="Biometrika 74(1), 95-101",
        doi="10.1093/biomet/74.1.95",
        which_claim="SI:431-432 ARFIMA surrogate families — the Davies-Harte FFT simulator "
                    "that realises them (wp17:102,128). The how, not the what.",
    ),
    dict(
        bibkey="savric2019", kind="article", tier=2,
        claim_author="Savric, Bojan", claim_year="2019",
        claim_title="The Equal Earth map projection",
        claim_venue="International Journal of Geographical Information Science 33(3), 454-465",
        doi="10.1080/13658816.2018.1504949",
        which_claim="main:489 Fig. 1A caption 'Equal-Earth map of 24,104 glaciers'; "
                    "main:567 Fig. 5A caption",
        caveat="Crossref gives the first author as 'Savric' with a caron on the S and on "
               "the c; encoded here as TeX accent macros.",
    ),
    dict(
        bibkey="uhlenbeck1930", kind="article", tier=2,
        claim_author="Uhlenbeck, G. E.", claim_year="1930",
        claim_title="On the Theory of the Brownian Motion",
        claim_venue="Physical Review 36(5), 823-841",
        doi="10.1103/PhysRev.36.823",
        which_claim="main:437-439 'For an Ornstein--Uhlenbeck system sampled annually, the "
                    "rolling lag-1 autocorrelation over a window w estimates the recovery "
                    "rate only when w/tau_R >~ 1' — the paper's self-declared transferable "
                    "contribution (main:316)",
    ),
    dict(
        bibkey="weatherhead1998", kind="article", tier=2,
        claim_author="Weatherhead, Elizabeth C.", claim_year="1998",
        claim_title="Factors affecting the detection of trends: Statistical considerations and applications to environmental data",
        claim_venue="Journal of Geophysical Research: Atmospheres 103(D14), 17149-17161",
        doi="10.1029/98JD00995",
        which_claim="SI:256-259 'we invert the reported trend significance ... the two-sided "
                    "95% detectable rate is |r|t_0.975/|t_obs|'; SI Table S4; upstream of "
                    "the R5 blind fraction (25.2%)",
        caveat="Supporting rather than defining: the manuscript's construction is its own, "
               "this situates it. Flagged as such by the proposing agent too.",
    ),
    dict(
        bibkey="hall1995", kind="article", tier=2,
        claim_author="Hall, Dorothy K.", claim_year="1995",
        claim_title="Development of methods for mapping global snow cover using moderate resolution imaging spectroradiometer data",
        claim_venue="Remote Sensing of Environment 54(2), 127-140",
        doi="10.1016/0034-4257(95)00137-P",
        which_claim="main:385-386 'a Normalised Difference Snow Index threshold of 0.4' "
                    "(dozier1989 covers the index, not the 0.4 threshold); SI:186",
    ),
    dict(
        bibkey="paul2013", kind="article", tier=2,
        claim_author="Paul, F.", claim_year="2013",
        claim_title="On the accuracy of glacier outlines derived from remote-sensing data",
        claim_venue="Annals of Glaciology 54(63), 171-182",
        doi="10.3189/2013AoG63A296",
        which_claim="SI:183-188 'RGI subdivides GLIMS ice bodies ... producing fractional "
                    "rates as extreme as -1209%/yr'; main:328-329 'debris-covered tongues "
                    "are systematically under-detected'",
    ),
    dict(
        bibkey="harris2020numpy", kind="article", tier=2,
        claim_author="Harris, Charles R.", claim_year="2020",
        claim_title="Array programming with NumPy",
        claim_venue="Nature 585(7825), 357-362",
        doi="10.1038/s41586-020-2649-2",
        which_claim="main:459-460 'Analyses use Python 3.13 (NumPy, pandas, SciPy, "
                    "scikit-learn, statsmodels, Cartopy, Matplotlib)'",
        caveat="KEY COLLISION AVOIDED: references_sciadv.bib already uses 'harris2020' for "
               "Harris, Osborn, Jones & Lister (2020), CRU TS v4, cited at main:414. This "
               "entry is deliberately keyed harris2020numpy. Using harris2020 would "
               "silently break the CRU citation.",
    ),
    dict(
        bibkey="virtanen2020", kind="article", tier=2,
        claim_author="Virtanen, Pauli", claim_year="2020",
        claim_title="SciPy 1.0: fundamental algorithms for scientific computing in Python",
        claim_venue="Nature Methods 17(3), 261-272",
        doi="10.1038/s41592-019-0686-2",
        which_claim="main:459-460 software stack; SciPy supplies pearsonr/spearmanr, the "
                    "t-quantiles behind the SI S4 detection limit and the cKDTree behind "
                    "the neighbour-concordance analysis",
    ),
    dict(
        bibkey="hunter2007", kind="article", tier=2,
        claim_author="Hunter, John D.", claim_year="2007",
        claim_title="Matplotlib: A 2D Graphics Environment",
        claim_venue="Computing in Science & Engineering 9(3), 90-95",
        doi="10.1109/MCSE.2007.55",
        which_claim="main:459-460 software stack; every figure in the paper is a matplotlib "
                    "figure",
    ),
    dict(
        bibkey="mckinney2010", kind="inproceedings", tier=2,
        claim_author="McKinney, Wes", claim_year="2010",
        claim_title="Data Structures for Statistical Computing in Python",
        claim_venue="Proceedings of the 9th Python in Science Conference (SciPy 2010), 56-61",
        doi="10.25080/majora-92bf1922-00a",
        which_claim="main:459-460 software stack; pandas is the substrate of every "
                    "per-glacier table",
        also_check_dead="10.25080/Majora-92bfa921-00a",
    ),
    dict(
        bibkey="seabold2010", kind="inproceedings", tier=2,
        claim_author="Seabold, Skipper", claim_year="2010",
        claim_title="Statsmodels: Econometric and Statistical Modeling with Python",
        claim_venue="Proceedings of the 9th Python in Science Conference (SciPy 2010), 92-96",
        doi="10.25080/majora-92bf1922-011",
        which_claim="main:459-460 software stack; statsmodels supplies the LOWESS smoother "
                    "behind the abstract's R^2 = 0.14 (SI:320) and the fdr_bh correction "
                    "(main:456) — two load-bearing methods, not a plotting convenience",
        also_check_dead="10.25080/Majora-92bfa921-011",
    ),
    dict(
        bibkey="pedregosa2011", kind="article", tier=2,
        claim_author="Pedregosa, Fabian", claim_year="2011",
        claim_title="Scikit-learn: Machine Learning in Python",
        claim_venue="Journal of Machine Learning Research, volume 12, pages 2825-2830 "
                    "(these details were NOT verified by the proposing agent either)",
        doi="",
        bibliographic_query="Scikit-learn: Machine Learning in Python Pedregosa Journal of "
                            "Machine Learning Research 2011",
        which_claim="main:459-460 software stack; sklearn supplies GaussianMixture "
                    "(SI:196-199, the BIC and Ashman's D) and mutual_info_regression "
                    "(SI:322, the 0.111 nats)",
    ),
    dict(
        bibkey="cartopy", kind="misc", tier=3,
        claim_author="Met Office (SciTools/Cartopy developers)", claim_year="",
        claim_title="Cartopy: a cartographic python library with a Matplotlib interface",
        claim_venue="Software, Met Office, Exeter, UK (NOT VERIFIED; no year, no version)",
        doi="",
        bibliographic_query="Cartopy a cartographic python library with a Matplotlib "
                            "interface Met Office",
        which_claim="main:459-460 software stack; draws both Equal-Earth maps (Figs. 1A, 5A)",
    ),
    dict(
        bibkey="hartigan1985b", kind="article", tier=3,
        claim_author="Hartigan, P. M.", claim_year="1985",
        claim_title="Algorithm AS 217: Computation of the Dip Statistic to Test for Unimodality",
        claim_venue="Journal of the Royal Statistical Society, Series C (Applied Statistics) 34(3), start page 320",
        doi="10.2307/2347485",
        which_claim="SI:202, 210, 217 dip test; main:143 — the algorithm the diptest "
                    "package (v0.11) actually implements. Optional companion to hartigan1985.",
        caveat="Crossref supplies only the START page (320); no end page is asserted. Keyed "
               "hartigan1985b to avoid colliding with Hartigan & Hartigan (1985).",
    ),
    dict(
        bibkey="cleveland1988", kind="article", tier=3,
        claim_author="Cleveland, William S. (with Devlin, Susan J.)", claim_year="1988",
        claim_title="Locally Weighted Regression: An Approach to Regression Analysis by Local Fitting",
        claim_venue="Journal of the American Statistical Association 83(403), 596-610",
        doi="10.1080/01621459.1988.10478639",
        which_claim="SI:431 'linear, quadratic, cubic and LOESS detrending'; SI:320 LOWESS "
                    "table row. Optional companion to cleveland1979.",
    ),
    dict(
        bibkey="dempster1977", kind="article", tier=3,
        claim_author="Dempster, A. P.", claim_year="1977",
        claim_title="Maximum Likelihood from Incomplete Data Via the EM Algorithm",
        claim_venue="Journal of the Royal Statistical Society, Series B 39(1), 1-22",
        doi="10.1111/j.2517-6161.1977.tb01600.x",
        which_claim="SI:196 'Two-component Gaussian mixtures improve BIC'; main:141. "
                    "Optional — the estimator sklearn's GaussianMixture runs.",
        caveat="Crossref's stored title carries embedded HTML italics around 'EM' and hard "
               "line breaks; both are stripped here.",
    ),
    dict(
        bibkey="efron1979", kind="article", tier=3,
        claim_author="Efron, B.", claim_year="1979",
        claim_title="Bootstrap Methods: Another Look at the Jackknife",
        claim_venue="The Annals of Statistics 7(1), 1-26",
        doi="10.1214/aos/1176344552",
        which_claim="main:447-449 'confidence intervals are nonparametric bootstrap (2,000 "
                    "resamples)'; Fig. 2C caption main:517. ZERO occurrences in the SI and "
                    "davison1997 is ALREADY cited at main:448 — optional, not a gap.",
        caveat="Crossref returns NO page range; 1--26 is conventional and NOT verified, so "
               "no pages field is written.",
    ),
    dict(
        bibkey="phipson2010", kind="article", tier=3,
        claim_author="Phipson, Belinda", claim_year="2010",
        claim_title="Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn",
        claim_venue="Statistical Applications in Genetics and Molecular Biology 9(1), Article 39",
        doi="10.2202/1544-6115.1585",
        which_claim="main:449-451 'the add-one estimator P = (1+k)/(1+n) ... never reported "
                    "as zero'; P = 5e-4 and 4e-4 at SI:140, 204, 239, 484. Optional — "
                    "davison1997 is already cited there.",
        caveat="Crossref returns NO page or article number; 'Article 39' is not verified, so "
               "no pages field is written.",
    ),
    dict(
        bibkey="theiler1992", kind="article", tier=3,
        claim_author="Theiler, James", claim_year="1992",
        claim_title="Testing for nonlinearity in time series: the method of surrogate data",
        claim_venue="Physica D: Nonlinear Phenomena 58(1-4), 77-94",
        doi="10.1016/0167-2789(92)90102-S",
        which_claim="SI:424 'calibrated on pure-noise surrogates'; main:256-257",
        caveat="CONDITIONAL — DO NOT ADD UNCRITICALLY. The surrogates the SI actually "
               "reports (SI:424-432) are PARAMETRIC model-based nulls (iid Gaussian, AR(1) "
               "over phi in [0,0.8], ARFIMA(1,d,0), threshold-AR(1)), NOT phase-randomised "
               "Fourier surrogates. Citing Theiler for those would misattribute the method. "
               "Phase randomisation exists in the repo (wp18:236, wp24:222) but backs no "
               "reported result. Cite only if those results are surfaced.",
    ),
    dict(
        bibkey="dixon1960", kind="article", tier=3,
        claim_author="Dixon, W. J.", claim_year="1960",
        claim_title="Simplified Estimation from Censored Normal Samples",
        claim_venue="The Annals of Mathematical Statistics 31(2), 385-391",
        doi="10.1214/aoms/1177705900",
        which_claim="SI:179-181 'robust to winsorising (0.0889)'",
        caveat="OPEN ITEM: no repo code implementing the winsorising step was located, so "
               "the variant and trim fraction behind 0.0889 are unconfirmed. Dixon (1960) "
               "is the generic primary for Winsorised estimation, not a proof of what was "
               "run.",
    ),
    dict(
        bibkey="spearman1904", kind="article", tier=3,
        claim_author="Spearman, C.", claim_year="1904",
        claim_title="The Proof and Measurement of Association between Two Things",
        claim_venue="The American Journal of Psychology 15(1), start page 72",
        doi="10.2307/1412159",
        which_claim="main:447 'All correlations are Spearman rank correlations unless "
                    "labelled Pearson'; SI Tables S2, S3, S6, S7. Lowest priority — most "
                    "journals treat this as common knowledge.",
        caveat="Crossref supplies only the START page (72); no end page is asserted.",
    ),
    dict(
        bibkey="tong1990", kind="book", tier=3,
        claim_author="Tong, H.", claim_year="1990",
        claim_title="Non-linear Time Series: A Dynamical System Approach",
        claim_venue="Oxford University Press, Oxford (monograph)",
        doi="10.1093/oso/9780198522249.001.0001",
        which_claim="SI:431-432 threshold-AR surrogate families — the monograph the wp17 "
                    "script header already credits. Secondary to tong1980.",
    ),
    dict(
        bibkey="beran2017", kind="book", tier=3,
        claim_author="Beran, Jan", claim_year="2017",
        claim_title="Statistics for Long-Memory Processes",
        claim_venue="Routledge, 2017 reissue. Original: Chapman & Hall, New York, 1994, "
                    "Monographs on Statistics and Applied Probability 61",
        doi="10.1201/9780203738481",
        which_claim="SI:431-432 ARFIMA surrogate families — the autocovariance construction "
                    "inside the generator (wp17:30 credits the 1994 edition)",
        caveat="Crossref has NO record of the 1994 Chapman & Hall original. This DOI "
               "resolves to the 2017 Routledge reissue and the entry is dated 2017 "
               "accordingly. DO NOT pair this DOI with a 1994 year. To cite the 1994 "
               "edition the authors need a DOI-less entry.",
    ),
]


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------
_HTML = re.compile(r"<[^>]+>")
_PAREN = re.compile(r"\([^)]*\)")


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()


def clean_cr(value: str) -> str:
    """Crossref hygiene: strip HTML tags, decode entities, collapse whitespace."""
    value = _HTML.sub("", value or "")
    value = htmllib.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def norm(value: str) -> str:
    """Comparison form: cbd.strip_tex over cleaned text, lowercased."""
    return cbd.strip_tex(clean_cr(value)).strip().lower()


def claimed_family(name: str) -> str:
    name = _PAREN.sub("", name or "").strip().rstrip(",")
    if not name:
        return ""
    if "," in name:
        return cbd.strip_tex(name.split(",")[0]).strip().lower()
    return cbd.strip_tex(name.split()[-1]).strip().lower()


def claimed_year(value: str) -> int | None:
    m = re.search(r"\b(1[6-9]\d{2}|20\d{2})\b", value or "")
    return int(m.group(1)) if m else None


def cr_year_of(meta: dict) -> int | None:
    for field in ("published-print", "published-online", "issued", "created"):
        parts = (meta.get(field) or {}).get("date-parts") or []
        if parts and parts[0] and parts[0][0]:
            return int(parts[0][0])
    return None


def cr_first_family(meta: dict) -> str:
    authors = meta.get("author") or []
    return cbd.strip_tex(authors[0].get("family", "")).strip().lower() if authors else ""


def crossref_bib_query(query: str, rows: int = 5) -> list[dict]:
    """One genuine bibliographic search for a candidate submitted with no DOI."""
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"query.bibliographic": query, "rows": rows, "mailto": MAILTO}
    )
    req = urllib.request.Request(url, headers={"User-Agent": f"gap5check ({MAILTO})"})
    try:
        with urllib.request.urlopen(req, timeout=45) as fh:
            return json.load(fh)["message"]["items"]
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError,
            json.JSONDecodeError):
        return []


# ---------------------------------------------------------------------------
# unicode -> TeX, matching the encoding style of references_sciadv.bib
# ---------------------------------------------------------------------------
_COMBINING = {
    "̀": "`", "́": "'", "̂": "^", "̃": "~", "̄": "=",
    "̆": "u", "̇": ".", "̈": '"', "̊": "r", "̋": "H",
    "̌": "v", "̧": "c", "̨": "k", "̣": "d",
}
_SPECIAL = {
    "ø": r"{\o}", "Ø": r"{\O}", "æ": r"{\ae}", "Æ": r"{\AE}",
    "ł": r"{\l}", "Ł": r"{\L}", "ß": r"{\ss}",
    "đ": r"{\dj}", "Đ": r"{\DJ}", "ð": r"{\dh}",
    "‐": "-", "‑": "-", "­": "-", "−": "-",
    "–": "--", "—": "---",
    "‘": "`", "’": "'", "“": "``", "”": "''",
    " ": " ", "&": r"\&",
}


def tex_escape(value: str) -> tuple[str, list[str]]:
    value = clean_cr(value)
    out, unmapped = [], []
    for ch in value:
        if ch in _SPECIAL:
            out.append(_SPECIAL[ch])
            continue
        if ord(ch) < 128:
            out.append(ch)
            continue
        decomp = unicodedata.normalize("NFD", ch)
        if len(decomp) == 2 and decomp[1] in _COMBINING:
            mark, base = _COMBINING[decomp[1]], decomp[0]
            out.append("{\\%s%s%s}" % (mark, " " if mark.isalpha() else "", base))
            continue
        unmapped.append(ch)
        out.append(ch)
    return "".join(out), unmapped


#: proper nouns that must survive title-lowercasing BibTeX styles. Only names
#: that literally occur in the verified titles.
PROTECT = [
    "NumPy", "SciPy", "Python", "Matplotlib", "Statsmodels", "Scikit-learn",
    "Equal Earth", "Earth", "Gaussian", "Hurst", "Brownian", "EM", "AS 217",
]


def brace_proper_nouns(title: str) -> str:
    for word in PROTECT:
        title = re.sub(r"(?<![{\w-])" + re.escape(word) + r"(?![}\w-])",
                       "{" + word + "}", title)
    return title


def is_shouting(value: str) -> bool:
    letters = [c for c in value if c.isalpha()]
    return len(letters) >= 6 and all(c.isupper() for c in letters)


# ---------------------------------------------------------------------------
def build_entry(cand: dict, meta: dict, cmpres: dict) -> tuple[str, list[str]]:
    """Render one BibTeX entry from CROSSREF metadata. Returns (text, notes)."""
    notes: list[str] = []

    # --- authors -----------------------------------------------------------
    raw_authors = meta.get("author") or []
    names: list[str] = []
    recased: list[str] = []
    for a in raw_authors:
        family = (a.get("family") or "").strip()
        given = (a.get("given") or "").strip()
        if is_shouting(family):
            recased.append(family)
            family = family.title()
        if family and given:
            names.append(f"{family}, {given}")
        elif family:
            names.append(family)
        elif a.get("name"):
            names.append(a["name"].strip())
    if recased:
        notes.append(
            "Crossref stores the surname(s) " + ", ".join(repr(r) for r in recased)
            + " in ALL CAPITALS (publisher deposit artifact); recased here. The raw "
              "Crossref strings are in the JSON record.")
    n_auth = len(names)
    truncated = False
    if n_auth > AUTHOR_LIST_LIMIT:
        names = names[:10] + ["others"]
        truncated = True
        notes.append(
            f"Crossref lists {n_auth} authors; truncated to the first 10 plus "
            f"'and others' (BibTeX renders this as 'et al.'). The complete list is in "
            f"the JSON record.")
    author_tex, un_a = tex_escape(" and ".join(names))

    # --- title -------------------------------------------------------------
    raw_title = (meta.get("title") or [""])[0]
    title_use = clean_cr(raw_title)
    if is_shouting(title_use):
        notes.append(
            f"Crossref stores this TITLE in ALL CAPITALS (publisher deposit artifact): "
            f"{title_use!r}. The candidate's cased form is used instead; it already "
            f"cleared the {TITLE_FLOOR} similarity check "
            f"(ratio {cmpres['title_ratio']:.3f}).")
        title_use = cand["claim_title"]
    title_tex, un_t = tex_escape(title_use)
    title_tex = brace_proper_nouns(title_tex)

    # --- container ---------------------------------------------------------
    containers = [c for c in (meta.get("container-title") or []) if c]
    container = max(containers, key=len) if containers else ""
    if len(containers) > 1:
        notes.append(f"Crossref returns {len(containers)} container titles "
                     f"{containers!r}; the most specific is used.")
    container_tex, un_c = tex_escape(container)

    for ch in sorted(set(un_a + un_t + un_c)):
        notes.append(f"non-ASCII character {ch!r} could not be mapped to TeX and is "
                     f"left verbatim - CHECK BY HAND")

    kind = cand["kind"]
    fields: list[tuple[str, str]] = [("author", author_tex), ("title", title_tex)]
    publisher = clean_cr(meta.get("publisher") or "")
    if kind == "book":
        if publisher:
            fields.append(("publisher", tex_escape(publisher)[0]))
    elif kind == "inproceedings":
        if container_tex:
            fields.append(("booktitle", container_tex))
        if publisher:
            fields.append(("publisher", tex_escape(publisher)[0]))
    else:
        if container_tex:
            fields.append(("journal", container_tex))
        else:
            notes.append("Crossref returned no container-title; journal field omitted")

    # Crossref deposit artifacts such as "Oxford University PressOxford"
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", publisher).lower().split()
    if publisher and len(set(split)) != len(split):
        notes.append(f"Crossref's publisher string looks like a concatenation artifact "
                     f"and is reproduced verbatim: {publisher!r}")

    if meta.get("volume"):
        fields.append(("volume", str(meta["volume"])))
    if meta.get("issue"):
        fields.append(("number", str(meta["issue"])))

    page = str(meta.get("page") or "").strip()
    if page:
        fields.append(("pages", page.replace("-", "--")))
        if "-" not in page:
            notes.append(
                f"Crossref supplies only the START page ({page}); the end page implied by "
                f"the proposal ({cand['claim_venue']}) is NOT verified and is NOT written.")
    elif meta.get("article-number"):
        fields.append(("pages", str(meta["article-number"])))
        notes.append(f"no page range in Crossref; the article number "
                     f"{meta['article-number']} is used as 'pages'.")
    else:
        notes.append("Crossref returned NO page field and NO article number; pages omitted "
                     "rather than guessed.")

    fields.append(("year", str(cmpres["cr_year"])))

    # DOIs resolve case-insensitively; Crossref lower-cases its DOI field, so keep
    # the publisher's canonical casing as proposed and verified.
    cr_doi = meta.get("DOI", "") or cand["doi"]
    doi_out = cand["doi"] if cand["doi"].lower() == cr_doi.lower() else cr_doi
    fields.append(("doi", doi_out))

    width = max(len(k) for k, _ in fields)
    body = ",\n".join(f"  {k.ljust(width)} = {{{v}}}" for k, v in fields)
    return f"@{kind}{{{cand['bibkey']},\n{body}\n}}", notes


def wrap(text: str, prefix: str = "%     ", width: int = 88) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cur and len(prefix) + len(trial) > width:
            lines.append(prefix + cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(prefix + cur)
    return lines


def ascii_only(line: str) -> str:
    """Comment lines: 7-bit clean and free of at-signs.

    A leading per-cent sign does NOT hide text from BibTeX: BibTeX scans a .bib
    for at-signs wherever they occur and tries to read an entry type after each
    one. An at-sign inside prose would therefore raise "I was expecting an entry
    type" on every build, so at-signs are spelled out in comments.
    """
    line = (line.replace("—", "--").replace("–", "--")
                .replace("‐", "-").replace("’", "'")
                .replace("“", '"').replace("”", '"')
                .replace("@", "(at)"))
    return "".join(c if ord(c) < 128 else "?" for c in line)


# ---------------------------------------------------------------------------
def md5s() -> dict[str, str]:
    return {rel: hashlib.md5((REPO / rel).read_bytes()).hexdigest() for rel in PROTECTED}


def main() -> int:
    sha = sh(["git", "rev-parse", "--short", "HEAD"])
    before = md5s()
    for rel, expect in PROTECTED.items():
        if before[rel] != expect:
            print(f"ABORT: {rel} md5 {before[rel]} != expected {expect}")
            return 2

    existing_keys = {e["__key__"] for e in cbd.parse_bib(EXISTING_BIB.read_text())}
    sibling_keys: dict[str, list[str]] = {}
    for frag in SIBLING_FRAGMENTS:
        if frag.exists():
            for e in cbd.parse_bib(frag.read_text()):
                sibling_keys.setdefault(e["__key__"], []).append(frag.name)

    print("=" * 90)
    print(f"GAP {GAP}: verifying {len(CANDIDATES)} proposed references")
    print(f"git sha {sha}; protected .tex md5s asserted OK")
    print(f"comparison imported from scripts/check_bib_dois.py "
          f"(TITLE_FLOOR={TITLE_FLOOR}, year within {YEAR_SLACK}, "
          f"first-author family exact)")
    print("=" * 90)

    records, verified, rejected = [], [], []

    for cand in CANDIDATES:
        rec = dict(bibkey=cand["bibkey"], kind=cand["kind"], tier=cand["tier"],
                   doi_claimed=cand["doi"], claim_author=cand["claim_author"],
                   claim_year=cand["claim_year"], claim_title=cand["claim_title"],
                   claim_venue=cand["claim_venue"], which_claim=cand["which_claim"],
                   caveat=cand.get("caveat", ""),
                   already_in_bib=cand.get("already_in_bib", ""),
                   key_collision_references_sciadv=cand["bibkey"] in existing_keys,
                   key_also_in_sibling_fragment=sibling_keys.get(cand["bibkey"], []))
        claim_fam = claimed_family(cand["claim_author"])
        claim_yr = claimed_year(cand["claim_year"])
        claim_title_n = norm(cand["claim_title"])
        rec["claimed_family_parsed"] = claim_fam
        rec["claimed_year_parsed"] = claim_yr

        print(f"\n[{cand['bibkey']}]")

        # counter-check the dead DOIs the proposal warned about
        if cand.get("also_check_dead"):
            dead = cand["also_check_dead"]
            got = cbd.crossref(dead)
            time.sleep(0.25)
            rec["dead_doi_counter_check"] = {
                "doi": dead, "resolves": got is not None,
                "note": "the widely circulated form of this citation's DOI"}
            print(f"    counter-check {dead}: "
                  f"{'RESOLVES (!)' if got else 'does not resolve - confirmed dead'}")

        # ---- candidates submitted with no DOI -----------------------------
        if not cand["doi"]:
            print("    submitted with NO DOI; one Crossref bibliographic query")
            items = crossref_bib_query(cand["bibliographic_query"])
            time.sleep(0.4)
            rec["bibliographic_query"] = cand["bibliographic_query"]
            rec["bibliographic_hits"] = [
                {"doi": it.get("DOI"), "title": clean_cr((it.get("title") or [""])[0]),
                 "first_author": cr_first_family(it), "year": cr_year_of(it),
                 "score": it.get("score")} for it in items]
            for h in rec["bibliographic_hits"]:
                print(f"      hit {h['doi']}  {h['first_author']!r} {h['year']}  "
                      f"{h['title'][:62]!r}")
            hit = None
            for it in items:
                ratio = SequenceMatcher(None, norm((it.get("title") or [""])[0]),
                                        claim_title_n).ratio()
                if ratio >= TITLE_FLOOR and cr_first_family(it) == claim_fam:
                    hit = (it, ratio)
                    break
            rec["status"] = "REJECTED"
            if hit is None:
                rec["reason"] = (
                    "no DOI found - full details preserved for manual entry "
                    f"(one Crossref bibliographic query returned {len(items)} item(s), "
                    f"none matching the claimed first author {claim_fam!r} and title at "
                    f"the {TITLE_FLOOR} title floor)")
            else:
                rec["reason"] = (
                    "no DOI found - full details preserved for manual entry (a "
                    f"bibliographic hit {hit[0].get('DOI')} matched at ratio "
                    f"{hit[1]:.2f}, but a DOI discovered by search is not the DOI that "
                    "was proposed and is not entered on this script's authority)")
            print(f"    -> REJECTED: {rec['reason']}")
            rejected.append(rec)
            records.append(rec)
            continue

        # ---- resolve ------------------------------------------------------
        meta = cbd.crossref(cand["doi"])
        time.sleep(0.3)
        if meta is None:
            rec["status"] = "REJECTED"
            rec["reason"] = f"DOI {cand['doi']} did not resolve through Crossref"
            print(f"    -> REJECTED: {rec['reason']}")
            rejected.append(rec)
            records.append(rec)
            continue

        cr_fam = cr_first_family(meta)
        cr_yr = cr_year_of(meta)
        cr_title_raw = (meta.get("title") or [""])[0]
        cr_title = clean_cr(cr_title_raw)
        ratio = (SequenceMatcher(None, norm(cr_title_raw), claim_title_n).ratio()
                 if cr_title and claim_title_n else 0.0)
        prefix_containment = bool(
            cr_title and claim_title_n
            and (norm(cr_title_raw).startswith(claim_title_n)
                 or claim_title_n.startswith(norm(cr_title_raw))))

        rec.update(
            crossref_doi=meta.get("DOI", cand["doi"]),
            crossref_type=meta.get("type"),
            crossref_first_author=cr_fam,
            crossref_all_authors=[
                (f"{(a.get('family') or '').strip()}, {(a.get('given') or '').strip()}"
                 ).strip(", ") for a in (meta.get("author") or [])],
            crossref_n_authors=len(meta.get("author") or []),
            crossref_year=cr_yr,
            crossref_title_raw=cr_title_raw,
            crossref_title_clean=cr_title,
            crossref_container=[clean_cr(c) for c in (meta.get("container-title") or [])],
            crossref_volume=meta.get("volume"),
            crossref_issue=meta.get("issue"),
            crossref_page=meta.get("page"),
            crossref_article_number=meta.get("article-number"),
            crossref_publisher=meta.get("publisher"),
            title_similarity=round(ratio, 4),
            title_prefix_containment=prefix_containment,
        )

        print(f"    doi      {cand['doi']}")
        print(f"    claim    {claim_fam!r} | {claim_yr} | {cand['claim_title'][:62]!r}")
        print(f"    crossref {cr_fam!r} | {cr_yr} | {cr_title[:62]!r}")
        print(f"    title similarity {ratio:.3f} (floor {TITLE_FLOOR})")

        problems = []
        if not cr_fam:
            problems.append("AUTHOR Crossref returned no author list - first author "
                            "cannot be verified")
        elif claim_fam and cr_fam != claim_fam:
            problems.append(f"AUTHOR claimed={claim_fam!r} crossref={cr_fam!r}")
        if claim_yr is None:
            problems.append(f"YEAR claim is not a parseable year: {cand['claim_year']!r}")
        elif cr_yr is None:
            problems.append("YEAR Crossref returned no date")
        elif abs(cr_yr - claim_yr) > YEAR_SLACK:
            problems.append(f"YEAR claimed={claim_yr} crossref={cr_yr}")
        if ratio < TITLE_FLOOR:
            extra = (" (the claimed title is an extension of Crossref's - looks like a "
                     "missing subtitle in the Crossref record, not a misattribution, but "
                     "it fails this audit's tolerance and is not entered)"
                     if prefix_containment else "")
            problems.append(f"TITLE similarity {ratio:.2f} < {TITLE_FLOOR}: "
                            f"crossref={cr_title!r}{extra}")

        if problems:
            rec["status"] = "REJECTED"
            rec["reason"] = "; ".join(problems)
            print(f"    -> REJECTED: {rec['reason']}")
            rejected.append(rec)
            records.append(rec)
            continue

        entry, notes = build_entry(cand, meta, {"cr_year": cr_yr, "title_ratio": ratio})
        rec["status"] = "VERIFIED"
        rec["bib_entry"] = entry
        rec["bib_notes"] = notes
        print("    -> VERIFIED" + (f"  ({len(notes)} note(s))" if notes else ""))
        for n in notes:
            print(f"       ! {n}")
        verified.append(rec)
        records.append(rec)

    # ---------------- BibTeX fragment: survivors only ----------------------
    n_entered = sum(1 for r in verified if not r["already_in_bib"])
    lines = [
        "% " + "=" * 86,
        f"% BibTeX candidates for citation gap {GAP}",
        "% (paper/SI_sciadv.tex contains ZERO \\cite commands across 13 sections).",
        "%",
        "% Produced by scripts/stage_a/a4_1_verify_gap5_dois.py",
        f"% git sha: {sha}",
        "% machine-readable record: glacier_outputs/stage_a/a4_1_verify_gap5_dois.json",
        "%",
        f"% {len(CANDIDATES)} references were proposed; {len(verified)} survived DOI "
        f"verification; {len(rejected)} were rejected.",
        f"% {n_entered} are written as usable entries below. bahr1997 is already in "
        "references_sciadv.bib,",
        "% so its verified metadata is shown as an inert comment with the leading at-sign "
        "removed,",
        "% not as an entry. Rejected candidates are listed, unentered, at the foot.",
        "%",
        "% Verification: each DOI was re-resolved through api.crossref.org and the returned",
        "% first-author family name, year and title compared against the claim using the",
        "% comparison and tolerances of scripts/check_bib_dois.py, imported unmodified",
        f"% (title similarity floor {TITLE_FLOOR}, year within {YEAR_SLACK}, first-author "
        "family exact).",
        "%",
        "% Author lists, journals, volumes, issues, pages and years below are CROSSREF's.",
        "% Where Crossref supplies no page range, NO page range is written: the conventional",
        "% end pages quoted in the literature were not verified and are not asserted here.",
        "% Every departure from the raw Crossref payload is flagged in a 'note:' comment.",
        "%",
        "% paper/references_sciadv.bib is NOT modified by this script. The authors merge.",
        "% Read the KEY COLLISION and DUPLICATE notes before pasting.",
        "% " + "=" * 86,
        "",
    ]
    for rec in verified:
        lines.append("% " + "-" * 86)
        lines.append(f"% [tier {rec['tier']}] supports:")
        lines.extend(wrap(rec["which_claim"]))
        lines.append(f"%   crossref check: first author {rec['crossref_first_author']!r}, "
                     f"year {rec['crossref_year']}, title similarity "
                     f"{rec['title_similarity']}")
        if rec["caveat"]:
            lines.append("%   CAVEAT:")
            lines.extend(wrap(rec["caveat"]))
        if rec["key_collision_references_sciadv"] and not rec["already_in_bib"]:
            lines.extend(wrap(f"KEY COLLISION: '{rec['bibkey']}' already exists in "
                              f"paper/references_sciadv.bib.", "%   "))
        if rec["key_also_in_sibling_fragment"]:
            lines.extend(wrap(
                f"DUPLICATE ACROSS FRAGMENTS: key '{rec['bibkey']}' also appears in "
                f"{', '.join(rec['key_also_in_sibling_fragment'])}. Merge it once.",
                "%   "))
        for n in rec["bib_notes"]:
            lines.extend(wrap(f"note: {n}", "%   "))
        if rec["already_in_bib"]:
            lines.append("%   ENTRY DELIBERATELY NOT EMITTED - see CAVEAT above. The")
            lines.append("%   verified metadata is reproduced below with its leading")
            lines.append("%   at-sign REMOVED: BibTeX scans for at-signs anywhere in a .bib")
            lines.append("%   file and a leading per-cent sign does NOT hide an entry from")
            lines.append("%   it, so leaving the at-sign in place would still raise a")
            lines.append("%   duplicate-key error on merge.")
            lines.extend("% " + ln.lstrip("@") if ln.startswith("@") else "% " + ln
                         for ln in rec["bib_entry"].splitlines())
        else:
            lines.append(rec["bib_entry"])
        lines.append("")

    if rejected:
        lines.append("% " + "=" * 86)
        lines.append("% REJECTED - NOT verified, deliberately NOT written as entries.")
        lines.append("% Every bibliographic detail the proposal supplied is preserved here")
        lines.append("% verbatim so the authors can enter it by hand after checking it.")
        lines.append("% " + "=" * 86)
        for rec in rejected:
            lines.append("%")
            lines.append(f"% REJECTED  {rec['bibkey']}  "
                         f"[proposed DOI: {rec['doi_claimed'] or 'none'}]")
            lines.extend(wrap(f"reason: {rec['reason']}"))
            lines.extend(wrap(f"claimed first author: {rec['claim_author']}"))
            lines.extend(wrap(f"claimed year: {rec['claim_year'] or '(none given)'}"))
            lines.extend(wrap(f"claimed title: {rec['claim_title']}"))
            lines.extend(wrap(f"claimed venue: {rec['claim_venue']}"))
            lines.extend(wrap(f"would support: {rec['which_claim']}"))
        lines.append("")

    out_lines = [ascii_only(ln) if ln.lstrip().startswith("%") else ln for ln in lines]
    BIB_OUT.parent.mkdir(parents=True, exist_ok=True)
    BIB_OUT.write_text("\n".join(out_lines))

    # ---- guard: every at-sign in the file must start a real entry ---------
    stray_at = [(i + 1, ln) for i, ln in enumerate(BIB_OUT.read_text().splitlines())
                if "@" in ln and not ln.startswith("@")]
    if stray_at:
        print("\nFATAL: at-sign outside an entry start - BibTeX would try to parse it:")
        for i, ln in stray_at:
            print(f"  line {i}: {ln}")
        return 4
    print("\nguard: no at-sign outside an entry start (BibTeX-safe)")

    # ---------------- round-trip: run the authors' own checker on it -------
    written = cbd.parse_bib(BIB_OUT.read_text())
    roundtrip, seen = [], set()
    print("\n" + "-" * 90)
    print("round-trip: re-parsing the written fragment and re-resolving every DOI with "
          "scripts/check_bib_dois.py")
    for entry in written:
        status, message = cbd.check(entry)
        time.sleep(0.3)
        key = entry["__key__"]
        row = dict(bibkey=key, status=status, message=message,
                   collides_with_references_sciadv=key in existing_keys,
                   duplicate_within_fragment=key in seen,
                   also_in_sibling_fragment=sibling_keys.get(key, []))
        seen.add(key)
        roundtrip.append(row)
        flags = ""
        if row["collides_with_references_sciadv"]:
            flags += "  <-- COLLIDES WITH references_sciadv.bib"
        if row["duplicate_within_fragment"]:
            flags += "  <-- DUPLICATE IN FRAGMENT"
        if row["also_in_sibling_fragment"]:
            flags += f"  <-- also in {','.join(row['also_in_sibling_fragment'])}"
        print(f"  [{status:<10}] {message}{flags}")
    n_bad = sum(1 for r in roundtrip
                if r["status"] != "OK" or r["collides_with_references_sciadv"]
                or r["duplicate_within_fragment"])
    print(f"  round-trip entries: {len(written)}; problems: {n_bad}")

    after = md5s()
    payload = dict(
        gap=GAP, git_sha=sha,
        generated_by="scripts/stage_a/a4_1_verify_gap5_dois.py",
        crossref_api=cbd.CROSSREF,
        verification_logic="scripts/check_bib_dois.py, imported unmodified",
        tolerances=dict(title_similarity_floor=TITLE_FLOOR, year_tolerance=YEAR_SLACK,
                        author="first-author family name, exact after accent stripping",
                        normalisations=["HTML tags and entities stripped from Crossref "
                                        "titles", "whitespace collapsed"],
                        no_subtitle_escape_hatch=True),
        protected_md5_before=before, protected_md5_after=after,
        protected_md5_unchanged=(before == after),
        n_candidates=len(CANDIDATES), n_verified=len(verified), n_rejected=len(rejected),
        n_entries_written=n_entered,
        bib_fragment=str(BIB_OUT.relative_to(REPO)),
        roundtrip_check=dict(
            description="the written fragment re-parsed and every DOI re-resolved with "
                        "scripts/check_bib_dois.py, unmodified",
            n_entries=len(written), n_problems=n_bad, entries=roundtrip),
        records=records,
    )
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print("\n" + "=" * 90)
    print(f"PROPOSED {len(CANDIDATES)}    VERIFIED {len(verified)}    "
          f"REJECTED {len(rejected)}")
    print("=" * 90)
    print("VERIFIED:")
    for r in verified:
        tag = ""
        if r["already_in_bib"]:
            tag = "   [already in references_sciadv.bib - emitted commented out]"
        elif r["key_also_in_sibling_fragment"]:
            tag = f"   [dup key in {','.join(r['key_also_in_sibling_fragment'])}]"
        print(f"  {r['bibkey']:<18} {r['crossref_doi']:<42} "
              f"{r['crossref_first_author']} {r['crossref_year']}{tag}")
    print("REJECTED:")
    for r in rejected:
        print(f"  {r['bibkey']:<18} {r['doi_claimed'] or '(no doi)'}")
        print(f"      {r['reason']}")
    print(f"\nprotected .tex md5s unchanged: {before == after}")
    for rel, h in after.items():
        print(f"  {rel}: {h}")
    print(f"\nbib fragment -> {BIB_OUT}")
    print(f"json         -> {JSON_OUT}")
    return 0 if before == after else 3


if __name__ == "__main__":
    sys.exit(main())
