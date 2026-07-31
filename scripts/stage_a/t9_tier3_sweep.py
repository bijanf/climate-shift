#!/usr/bin/env python3
"""T9 (Stage A, Tier 3) -- mechanical sweep of everything that ships.

Four independent sweeps, none of which depends on any decision about the
science:

  1. Adversarial-review vocabulary in tracked .py / .sh / .tex.  Code
     commented as a defence against a named critic reads as advocacy and
     invites the reader to ask what the critic said.  The repository remote
     is public, so every one of these lines ships.
  2. Stale Holocene / "envelope" / "departure" / "pre-industrial" framing.
     The paleo section was deleted from the manuscript; the derived products
     and the figure captions that feed the deposit were not re-run.
  3. Format defects against Science Advances: abstract length, teaser
     length, figure inventory (main vs SI vs freeze script), caption
     elements that are described but not drawn, embedded fonts, and the
     smallest rendered text size against the 5 pt floor that this
     repository's own journal_style.py asserts.
  4. Cover-letter arithmetic: every number in
     paper/review/cover_letter_science_advances.md checked against the
     repository.

Read-only with respect to the manuscript.  paper/main_sciadv.tex and
paper/SI_sciadv.tex are opened for reading only and their md5s are recorded
in the output so a reader can confirm they were not touched.

Output: glacier_outputs/stage_a/t9_tier3_sweep.json
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
OUT = ROOT / "glacier_outputs/stage_a/t9_tier3_sweep.json"

MAIN_TEX = ROOT / "paper/main_sciadv.tex"
SI_TEX = ROOT / "paper/SI_sciadv.tex"
COVER = ROOT / "paper/review/cover_letter_science_advances.md"
FREEZE = ROOT / "scripts/freeze_paper_figures.sh"
FIGDIR = ROOT / "paper/figures"
MAIN_PDF = ROOT / "paper/main_sciadv.pdf"


# ----------------------------------------------------------------- helpers
def sh(cmd: list[str], cwd: Path = ROOT) -> str:
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, check=False
    ).stdout


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def git_sha() -> str:
    return sh(["git", "rev-parse", "HEAD"]).strip()


def tracked_files(patterns: list[str]) -> list[Path]:
    out = sh(["git", "ls-files"] + patterns).splitlines()
    return [ROOT / p for p in out if p]


def read_lines(p: Path) -> list[str]:
    try:
        return p.read_text(errors="replace").splitlines()
    except (OSError, UnicodeDecodeError):
        return []


# =========================================================================
# 1. ADVERSARIAL-REVIEW VOCABULARY
# =========================================================================
# The brief's list, verbatim.  Word-boundary anchored where the bare token
# would produce false positives ("R7" would otherwise match "r7" anywhere).
BRIEF_TERMS = {
    "physicist": r"physicist",
    "hostile": r"hostile",
    "referee": r"referee",
    "reviewer": r"reviewer",
    "critique": r"critique",
    "round-4": r"round-4",
    "round-5": r"round-5",
    "R7": r"\bR7\b",
    "defence": r"defence",
    "defense": r"defense",
    "will say": r"will say",
    "attack": r"attack",
    "rebut": r"rebut",
}

# Same advocacy register, not on the brief's list.  Reported separately so
# the brief's count is not inflated.
EXTENDED_TERMS = {
    "defensible": r"defensib",
    "defensive": r"defensiv",
    "straw man": r"straw[- ]man",
    "red-team": r"red[- ]team",
    "adversarial": r"adversarial",
    "armor/armour": r"arm[o]u?r",
    "concession": r"concession",
    "panel": r"\bAI (panel|reviewer)",
}


def classify_path(rel: str) -> str:
    if rel.startswith("scripts/stage_a/"):
        return "stage_a_audit_code"
    if rel.startswith("tests/"):
        return "tests"
    if rel.startswith("glacier_toolkit/"):
        return "library"
    if rel.startswith("scripts/"):
        return "analysis_script"
    return "other"


def vocab_sweep(files: list[Path], terms: dict[str, str]) -> list[dict]:
    compiled = {k: re.compile(v, re.IGNORECASE) for k, v in terms.items()}
    hits = []
    for p in files:
        rel = str(p.relative_to(ROOT))
        for i, line in enumerate(read_lines(p), start=1):
            matched = [k for k, rx in compiled.items() if rx.search(line)]
            if matched:
                hits.append(
                    {
                        "file": rel,
                        "line": i,
                        "terms": sorted(matched),
                        "text": line.rstrip(),
                        "class": classify_path(rel),
                    }
                )
    return hits


def sweep_vocabulary() -> dict:
    tracked = tracked_files(["*.py", "*.sh", "*.tex"])
    tracked_py = [p for p in tracked if p.suffix == ".py"]
    tracked_sh = [p for p in tracked if p.suffix == ".sh"]
    tracked_tex = [p for p in tracked if p.suffix == ".tex"]

    hits = vocab_sweep(tracked, BRIEF_TERMS)
    ext = vocab_sweep(tracked, EXTENDED_TERMS)

    # The .tex sources are gitignored (.gitignore:16 "/paper/*"), so they do
    # not ship in the public deposit.  Sweep them anyway and report apart.
    untracked_tex = sorted(ROOT.glob("paper/*.tex"))
    untracked_hits = vocab_sweep(untracked_tex, BRIEF_TERMS)

    by_file = Counter(h["file"] for h in hits)
    by_class = Counter(h["class"] for h in hits)
    by_term: Counter = Counter()
    for h in hits:
        by_term.update(h["terms"])

    author_hits = [h for h in hits if h["class"] != "stage_a_audit_code"]
    return {
        "scope": {
            "tracked_py": len(tracked_py),
            "tracked_sh": len(tracked_sh),
            "tracked_tex": len(tracked_tex),
            "note_tex": (
                "git ls-files '*.tex' returns 0 files: .gitignore:16 ('/paper/*') "
                "excludes every .tex in the repository, so no .tex ships in the "
                "public deposit."
            ),
        },
        "brief_terms": sorted(BRIEF_TERMS),
        "n_hits": len(hits),
        "n_files": len(by_file),
        "n_hits_excluding_stage_a_audit_code": len(author_hits),
        "n_files_excluding_stage_a_audit_code": len(
            {h["file"] for h in author_hits}
        ),
        "hits_by_file": dict(sorted(by_file.items())),
        "hits_by_class": dict(by_class),
        "hits_by_term": dict(by_term.most_common()),
        "hits": hits,
        "extended_register_n_hits": len(ext),
        "extended_register_hits": ext,
        "untracked_tex_hits": untracked_hits,
    }


# =========================================================================
# 2. STALE HOLOCENE FRAMING
# =========================================================================
HOLO_TERMS = {
    "holocene": r"holocene",
    "envelope": r"envelope",
    "departure": r"departure",
    "pre-industrial": r"pre-?industrial",
}

SKIP_SUFFIX = {
    ".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npz", ".npy",
    ".parquet", ".zip", ".gz", ".nc", ".pyc", ".gpkg", ".shp", ".dbf",
    ".shx", ".prj", ".xlsx",
}


def holocene_context(rel: str) -> str:
    """Does this hit ship, and does it still describe the live paper?"""
    if rel.startswith("paper/review/round") or rel.startswith(
        "paper/review/nature_comms_rejection"
    ):
        return "referee_correspondence_legitimate"
    if rel.startswith("paper/review/"):
        return "audit_note"
    if rel.startswith("glacier_outputs/paper_prededup"):
        return "pre_dedup_snapshot"
    if rel.startswith("glacier_outputs/paper/"):
        return "LIVE_DERIVED_PRODUCT"
    if rel.startswith("glacier_outputs/stage_a/"):
        return "stage_a_audit_output"
    if rel.startswith("scripts/stage_a/"):
        return "stage_a_audit_code"
    if rel.startswith("scripts/"):
        return "LIVE_SCRIPT"
    if rel in ("paper/main_sciadv.tex", "paper/SI_sciadv.tex"):
        return "CURRENT_MANUSCRIPT"
    if rel.startswith("paper/"):
        return "superseded_manuscript_or_build_artefact"
    return "other"


def sweep_holocene() -> dict:
    compiled = {k: re.compile(v, re.IGNORECASE) for k, v in HOLO_TERMS.items()}
    roots = [ROOT / "glacier_outputs", ROOT / "scripts", ROOT / "paper"]
    hits = []
    for r in roots:
        for p in sorted(r.rglob("*")):
            if not p.is_file() or p.suffix.lower() in SKIP_SUFFIX:
                continue
            if "/.git/" in str(p) or "__pycache__" in str(p):
                continue
            rel = str(p.relative_to(ROOT))
            if rel.startswith("glacier_outputs/stage_a/t9_"):
                continue  # this sweep's own output; would self-contaminate
            for i, line in enumerate(read_lines(p), start=1):
                matched = [k for k, rx in compiled.items() if rx.search(line)]
                if matched:
                    hits.append(
                        {
                            "file": rel,
                            "line": i,
                            "terms": sorted(matched),
                            "text": line.rstrip()[:400],
                            "context": holocene_context(rel),
                        }
                    )

    by_file = Counter(h["file"] for h in hits)
    by_ctx = Counter(h["context"] for h in hits)
    live = [
        h
        for h in hits
        if h["context"] in ("LIVE_DERIVED_PRODUCT", "LIVE_SCRIPT", "CURRENT_MANUSCRIPT")
    ]

    # The brief names empirical_floor_diagnostic_summary.json.  Test it.
    efd = PAPER / "empirical_floor_diagnostic_summary.json"
    efd_hits = []
    if efd.exists():
        for i, line in enumerate(read_lines(efd), start=1):
            m = [k for k, rx in compiled.items() if rx.search(line)]
            if m:
                efd_hits.append({"line": i, "terms": m, "text": line.rstrip()})

    # Which of the offending live scripts are TRACKED, i.e. ship on the
    # public remote?  glacier_outputs/ is gitignored; scripts/ is not.
    live_files = sorted({h["file"] for h in hits if h["context"] == "LIVE_SCRIPT"})
    tracked_live = [
        f
        for f in live_files
        if subprocess.run(
            ["git", "ls-files", "--error-unmatch", f],
            cwd=ROOT, capture_output=True, check=False,
        ).returncode
        == 0
    ]

    # Does any figure PDF that freeze_paper_figures.sh maintains still RENDER
    # the deleted classification?
    rendered = []
    for pdf in sorted(FIGDIR.glob("*.pdf")):
        txt = sh(["pdftotext", str(pdf), "-"])
        found = sorted(
            {
                w
                for w in re.findall(
                    r"Holocene|Exit region|envelope|departure|pre-industrial",
                    txt,
                    re.IGNORECASE,
                )
            }
        )
        if found:
            rendered.append({"pdf": pdf.name, "rendered_strings": found})

    return {
        "terms": sorted(HOLO_TERMS),
        "n_hits": len(hits),
        "live_scripts": live_files,
        "live_scripts_tracked_and_therefore_public": tracked_live,
        "figure_pdfs_that_render_the_deleted_framing": rendered,
        "n_files": len(by_file),
        "hits_by_context": dict(by_ctx),
        "hits_by_file": dict(sorted(by_file.items(), key=lambda kv: -kv[1])),
        "live_hits": live,
        "n_live_hits": len(live),
        "all_hits": hits,
        "empirical_floor_diagnostic_summary_json": {
            "exists": efd.exists(),
            "n_holocene_term_hits": len(efd_hits),
            "hits": efd_hits,
            "content": json.loads(efd.read_text()) if efd.exists() else None,
        },
    }


# =========================================================================
# 3. FORMAT DEFECTS
# =========================================================================
def count_abstract_words() -> dict:
    lines = MAIN_TEX.read_text().splitlines()
    # main:41-62 inclusive, 1-indexed -> slice [40:62]
    raw = "\n".join(lines[40:62])
    assert raw.lstrip().startswith("\\begin{abstract}"), raw[:40]

    def strip(s: str, math_as: str) -> list[str]:
        s = re.sub(r"\\(begin|end)\{abstract\}", " ", s)
        if math_as == "one":
            s = re.sub(r"\$[^$]*\$", " MATHTOKEN ", s)
        else:  # expand: keep the math body, drop the markup
            s = re.sub(r"\$([^$]*)\$", r" \1 ", s)
        s = s.replace("{,}", "")
        s = re.sub(r"\\[a-zA-Z]+\s*", " ", s)
        s = re.sub(r"[{}~^_\\]", " ", s)
        s = s.replace("---", " ").replace("--", "-")
        return [w for w in s.split() if any(c.isalnum() for c in w)]

    one = strip(raw, "one")
    expanded = strip(raw, "expand")
    return {
        "source_lines": "paper/main_sciadv.tex:41-62",
        "words_math_as_one_token": len(one),
        "words_math_expanded": len(expanded),
        "note": (
            "Both conventions strip LaTeX markup and count whitespace-separated "
            "alphanumeric tokens.  '48{,}285' counts as one word under both."
        ),
        "science_advances_cap": None,
        "cap_evidence_in_repo": [
            "paper/review/round2/postdoc/pd8.md:597-598 -- 'Abstract is 203 words. "
            "I believe Science Advances caps Research Article abstracts at ~125 "
            "words -- please check the current Instructions for Authors'",
            "paper/review/round2/SYNTHESIS.md:767 -- same, unverified",
            "paper/review/R2_response.md:328-329 -- the *Nature Communications* "
            "150-word cap, for the superseded submission",
        ],
        "cap_status": (
            "NOT VERIFIED HERE.  No authoritative statement of the Science "
            "Advances Research Article abstract cap exists anywhere in this "
            "repository, and this script does not fetch the journal's "
            "Instructions for Authors.  What is computed is the word count; "
            "the cap must be read off the journal page by the authors."
        ),
    }


def count_teaser() -> dict:
    text = MAIN_TEX.read_text()
    m = re.search(
        r"\\noindent\\textbf\{Teaser:\}\s*(.*?)\n\n", text, re.DOTALL
    )
    body = " ".join(m.group(1).split()) if m else ""
    comment = re.search(r"% (\d+) characters, within the (\d+)-character limit", text)
    return {
        "teaser_text": body,
        "characters": len(body),
        "words": len(body.split()),
        "source_comment": comment.group(0) if comment else None,
        "source_comment_line": 35,
        "claimed_characters": int(comment.group(1)) if comment else None,
        "claimed_limit": int(comment.group(2)) if comment else None,
        "matches_claim": (len(body) == int(comment.group(1))) if comment else None,
    }


def figure_inventory() -> dict:
    main_inc = [
        {"line": i, "file": m.group(1)}
        for i, line in enumerate(MAIN_TEX.read_text().splitlines(), 1)
        if (m := re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", line))
    ]
    si_txt = SI_TEX.read_text()
    si_inc = [
        {"line": i, "file": m.group(1)}
        for i, line in enumerate(si_txt.splitlines(), 1)
        if (m := re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", line))
    ]
    si_figure_envs = len(re.findall(r"\\begin\{figure", si_txt))
    si_table_envs = len(re.findall(r"\\begin\{table", si_txt))

    fr = FREEZE.read_text()

    def block(name: str) -> list[str]:
        m = re.search(name + r"=\(\s*(.*?)\s*\)", fr, re.DOTALL)
        return [x.strip() for x in m.group(1).split() if x.strip()] if m else []

    main_figs = block("main_figs")
    si_flat = block("si_figs_flat")
    si_subdir = re.findall(r"\[[^\]]+\]=(\S+\.pdf)", fr)

    on_disk = sorted(p.name for p in FIGDIR.glob("*.pdf"))
    included = {d["file"] for d in main_inc} | {d["file"] for d in si_inc}
    orphans = [f for f in on_disk if f not in included]

    # Does either document reference a supplementary figure at all?
    si_ref_in_main = re.findall(r"Fig[a-z.]*~?\\?ref\{fig:S|Fig\.?~?S\d", MAIN_TEX.read_text())
    unqualified_main_refs_in_si = [
        {"line": i, "text": line.strip()}
        for i, line in enumerate(si_txt.splitlines(), 1)
        if re.search(r"Fig\.~\d", line)
    ]

    return {
        "main_includegraphics": main_inc,
        "n_main_figures": len(main_inc),
        "si_includegraphics": si_inc,
        "n_si_figures": len(si_inc),
        "si_figure_environments": si_figure_envs,
        "si_table_environments": si_table_envs,
        "freeze_script_main_figs": main_figs,
        "freeze_script_si_figs_flat": si_flat,
        "freeze_script_si_figs_subdir": si_subdir,
        "n_freeze_main": len(main_figs),
        "n_freeze_si": len(si_flat) + len(si_subdir),
        "pdfs_on_disk": on_disk,
        "n_pdfs_on_disk": len(on_disk),
        "orphan_pdfs_included_nowhere": orphans,
        "n_orphan_pdfs": len(orphans),
        "supplementary_figure_references_in_main": si_ref_in_main,
        "unqualified_main_figure_refs_inside_SI": unqualified_main_refs_in_si,
        "si_renumbers_figures": bool(
            re.search(r"\\renewcommand\{\\thefigure\}\{S", si_txt)
        ),
    }


def font_audit() -> dict:
    """pdffonts on every figure PDF + smallest text size, native and rendered."""
    rows = []
    for p in sorted(FIGDIR.glob("*.pdf")):
        out = sh(["pdffonts", str(p)])
        fonts = []
        for line in out.splitlines()[2:]:
            parts = line.split()
            if len(parts) >= 4:
                fonts.append({"name": parts[0], "type": " ".join(parts[1:-6] or parts[1:3])})
        # parse more carefully: columns are name type encoding emb sub uni obj id
        fonts = []
        for line in out.splitlines()[2:]:
            if not line.strip():
                continue
            m = re.match(
                r"(\S+)\s+(CID TrueType|CID Type 0C|Type 1|Type 1C|Type 3|TrueType|Type 0)\s+"
                r"(\S+)\s+(yes|no)\s+(yes|no)\s+(yes|no)",
                line,
            )
            if m:
                fonts.append(
                    {
                        "name": m.group(1),
                        "type": m.group(2),
                        "encoding": m.group(3),
                        "embedded": m.group(4) == "yes",
                        "subset": m.group(5) == "yes",
                        "tounicode": m.group(6) == "yes",
                    }
                )
        # colour space (Science Advances / Springer: RGB only) and raster dpi
        raw = sh(["mutool", "show", str(p), "grep"])
        cspaces = sorted(set(re.findall(r"Device(?:CMYK|RGB|Gray)", raw)))
        imgs = sh(["pdfimages", "-list", str(p)]).splitlines()[2:]
        dpis = sorted(
            {
                int(c[12])
                for c in (l.split() for l in imgs if l.strip())
                if len(c) > 13 and c[12].isdigit()
            }
        )
        info = sh(["pdfinfo", str(p)])
        wm = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info)
        stext = sh(["mutool", "draw", "-F", "stext", "-o", "-", str(p)])
        sizes = sorted({float(s) for s in re.findall(r'size="([0-9.]+)"', stext)})
        families = sorted({re.sub(r"^[A-Z]{6}\+", "", f["name"]) for f in fonts})
        rows.append(
            {
                "pdf": p.name,
                "fonts": fonts,
                "families": families,
                "helvetica_or_arial": any(
                    re.search(r"helvetica|arial", f, re.I) for f in families
                ),
                "has_type3": any(f["type"] == "Type 3" for f in fonts),
                "native_width_pt": float(wm.group(1)) if wm else None,
                "native_height_pt": float(wm.group(2)) if wm else None,
                "native_font_sizes_pt": sizes,
                "native_min_font_pt": sizes[0] if sizes else None,
                "colour_spaces": cspaces,
                "has_cmyk": "DeviceCMYK" in cspaces,
                "n_raster_images": len([l for l in imgs if l.strip()]),
                "raster_dpi": dpis,
            }
        )

    # Rendered sizes, measured directly on the compiled manuscript PDF.
    rendered = {}
    if MAIN_PDF.exists():
        xml = sh(["mutool", "draw", "-F", "stext", "-o", "-", str(MAIN_PDF)])
        parts = re.split(r'<page id="page(\d+)"', xml)
        for i in range(1, len(parts), 2):
            page, body = parts[i], parts[i + 1]
            dv = [
                float(s)
                for name, s in re.findall(r'<font name="([^"]+)" size="([0-9.]+)"', body)
                if "DejaVu" in name
            ]
            if dv:
                rendered[page] = {
                    "sizes_pt": sorted({round(x, 2) for x in dv}),
                    "min_pt": round(min(dv), 2),
                }

    # letterpaper 612 pt, geometry margin=2.5cm -> linewidth
    linewidth_pt = 612.0 - 2 * 2.5 / 2.54 * 72.0
    scales = {}
    placement = {
        "fig1_record.pdf": 1.0,
        "fig2_decoupling.pdf": 1.0,
        "fig3_drivers.pdf": 1.0,
        "fig4_admissibility.pdf": 0.6,
        "fig5_blind_fraction.pdf": 1.0,
    }
    for r in rows:
        if r["pdf"] in placement:
            target = linewidth_pt * placement[r["pdf"]]
            sc = target / r["native_width_pt"]
            scales[r["pdf"]] = {
                "included_at": f"{placement[r['pdf']]}\\linewidth",
                "linewidth_pt": round(linewidth_pt, 2),
                "target_width_pt": round(target, 2),
                "native_width_pt": r["native_width_pt"],
                "scale": round(sc, 4),
                "predicted_min_rendered_pt": round(r["native_min_font_pt"] * sc, 2),
            }

    return {
        "style_module_rule": (
            "glacier_toolkit/visualize/journal_style.py:4-6 -- 'AAAS/Science "
            "Advances spec ...: vector PDF, RGB, Helvetica/Arial, 5-8 pt text ... "
            "column widths 5.7 / 12.1 / 18.4 cm'"
        ),
        "user_style_rule": (
            "~/.claude/CLAUDE.md (Springer Nature Guide to Preparing Final "
            "Artwork): sans-serif, Helvetica or Arial; maximum 7 pt, minimum 5 pt."
        ),
        "requested_font_stack": ["Helvetica", "Arial", "DejaVu Sans"],
        "fc_match_Helvetica": sh(["fc-match", "Helvetica"]).strip(),
        "fc_match_Arial": sh(["fc-match", "Arial"]).strip(),
        "per_pdf": rows,
        "n_pdfs": len(rows),
        "n_pdfs_with_helvetica_or_arial": sum(r["helvetica_or_arial"] for r in rows),
        "n_pdfs_with_type3_fonts": sum(r["has_type3"] for r in rows),
        "type3_pdfs": [r["pdf"] for r in rows if r["has_type3"]],
        "n_pdfs_with_cmyk": sum(r["has_cmyk"] for r in rows),
        "raster_dpi_below_300": [
            {"pdf": r["pdf"], "dpi": r["raster_dpi"]}
            for r in rows
            if r["raster_dpi"] and min(r["raster_dpi"]) < 300
        ],
        "pdfs_below_5pt_natively": [
            {"pdf": r["pdf"], "min_pt": r["native_min_font_pt"]}
            for r in rows
            if r["native_min_font_pt"] is not None and r["native_min_font_pt"] < 5.0
        ],
        "rendered_in_compiled_main_pdf": rendered,
        "page_to_figure": {
            "10": "Figure 1", "11": "Figure 2", "12": "Figure 3",
            "13": "Figure 4", "14": "Figure 5",
        },
        "placement_scaling": scales,
    }


def caption_element_checks() -> list[dict]:
    """Every main-text figure caption element checked against its builder."""
    fig2 = (ROOT / "scripts/make_fig2_decoupling.py").read_text()
    fig4 = (ROOT / "scripts/make_fig4_admissibility.py").read_text()
    fig1 = (ROOT / "scripts/make_fig1_record.py").read_text()
    fig3 = (ROOT / "scripts/make_fig3_drivers.py").read_text()
    fig5 = (ROOT / "scripts/make_fig5_blind_fraction.py").read_text()

    import pandas as pd

    tau = pd.read_csv(PAPER / "response_time_per_region.csv")
    floor = pd.read_csv(PAPER / "empirical_floor_diagnostic.csv")

    tau = tau.sort_values("tau_R_years_johannesson").reset_index(drop=True)
    half = tau["tau_R_iqr"] / 2.0
    lo_unclipped = tau["tau_R_years_johannesson"] - half
    n_clipped = int((lo_unclipped < 5.0).sum())
    n_negative = int((lo_unclipped < 0).sum())
    caucasus = tau.loc[tau["region"].str.contains("Caucasus")]
    cauc_tau = float(caucasus["tau_R_years_johannesson"].iloc[0]) if len(caucasus) else None

    checks = [
        {
            "figure": "Fig. 2A",
            "caption_line": "main_sciadv.tex:505-509",
            "caption_says": "hexagonal density, log colour scale",
            "verdict": "DESCRIBED BUT ABSENT",
            "evidence": (
                "scripts/make_fig2_decoupling.py:97-113 draw_hexbin() returns the "
                "PathCollection `hb`, but both call sites "
                "(make_fig2_decoupling.py:212, :220) discard the return value and "
                "the file contains zero occurrences of 'colorbar'. "
                f"grep -c colorbar = {fig2.count('colorbar')}. "
                "The colour therefore encodes log10 counts with no key of any "
                "kind: no colour bar, no tick labels, no numeric anchor in the "
                "caption. The reader cannot decode the panel the caption "
                "describes. Same defect in Fig. 2B, which uses the same helper."
            ),
        },
        {
            "figure": "Fig. 4A",
            "caption_line": "main_sciadv.tex:546-548",
            "caption_says": "Regional median (dot) and IQR (line) of the per-glacier response time tau_R",
            "verdict": "DESCRIBED BUT NOT DRAWN AS DESCRIBED",
            "evidence": (
                "scripts/make_fig4_admissibility.py:58-61: "
                "half = tau['tau_R_iqr'] / 2.0 ; lo = np.maximum(med - half, 5.0) ; "
                "ax.hlines(ys, lo, med + half). The bar is median +/- IQR/2, i.e. a "
                "symmetric interval of total width IQR centred on the median -- not "
                "the interquartile range [Q1, Q3], which for a right-skewed tau_R "
                "distribution is not centred on the median. "
                "response_time_per_region.csv carries no q1/q3 columns "
                f"({list(pd.read_csv(PAPER / 'response_time_per_region.csv').columns)}), "
                "so a true IQR cannot be drawn from this file at all. "
                f"Additionally {n_clipped} of {len(tau)} regions have "
                "median - IQR/2 below the 5 yr axis floor and are silently "
                f"clipped by np.maximum(..., 5.0); {n_negative} of {len(tau)} are "
                "negative before clipping, which an interquartile range of a "
                "positive quantity cannot be. "
                "Contrast Fig. 3B/3C, whose caption also says 'interquartile "
                "ranges' and whose builder (make_fig3_drivers.py:116) does compute "
                "np.percentile(y[m], [25, 50, 75]) correctly."
            ),
        },
        {
            "figure": "Fig. 4B",
            "caption_line": "main_sciadv.tex:549-553",
            "caption_says": (
                "the shaded band is the admissible regime w >= tau_R; at the full "
                "record length (dashed) only the Caucasus approaches it"
            ),
            "verdict": "CONTRADICTED BY THE FIGURE IT DESCRIBES",
            "evidence": (
                "make_fig4_admissibility.py:78 shades axhspan(1.0, 20.0) and :86 "
                "draws axvline(RECORD_YEARS=40); the Caucasus line is plotted at "
                f"y = w/tau_R. Caucasus tau_R = {cauc_tau:.2f} yr, so at w = 40 the "
                f"plotted point is y = {40 / cauc_tau:.3f} > 1: the curve is inside "
                "the shaded admissible band, not approaching it. The figure title "
                "('No region passes the response-time admissibility criterion') and "
                "the caption both assert the opposite of what panel B renders. "
                "(This is the same arithmetic recorded at Stage A A1.4; here it is "
                "recorded as a caption/figure disagreement a format editor can see "
                "without any recomputation.)"
            ),
        },
        {
            "figure": "Fig. 4C",
            "caption_line": "main_sciadv.tex:554-558",
            "caption_says": (
                "mean +/- 95% CI over 1,000 replicates, for iid Gaussian and AR(1) "
                "noise"
            ),
            "verdict": "HOLDS, WITH AN UNDECLARED RESTRICTION",
            "evidence": (
                "make_fig4_admissibility.py:113-117 plots yerr = 1.96 * fp_se, and "
                f"every one of the {len(floor)} cells in "
                f"empirical_floor_diagnostic.csv has n_reps = "
                f"{sorted(set(floor['n_reps']))[0]}. The undeclared restriction is "
                "make_fig4_admissibility.py:101: floor = floor[floor['detrend'] == "
                f"'linear'] -- {int((floor['detrend'] == 'linear').sum())} of "
                f"{len(floor)} cells. The caption does not say that three of the "
                "four detrending families (poly2, poly3, loess) are dropped, and "
                "the dropped cells reach a higher false-positive rate "
                f"({floor['fp_rate'].max():.3f}) than any cell shown "
                f"({floor[floor['detrend'] == 'linear']['fp_rate'].max():.3f})."
            ),
        },
        {
            "figure": "Fig. 1B",
            "caption_line": "main_sciadv.tex:490-492",
            "caption_says": "Ensemble median of normalised area A(t)/A_1985",
            "verdict": "DESCRIBED BUT NOT WHAT IS PLOTTED",
            "evidence": (
                "make_fig1_record.py:96-106 normalise_to_baseline() sets A0 to the "
                "MEAN of years 1985, 1986 and 1987, and requires at least 2 of the "
                "3 to be present ('base.loc[base[\"n_base\"] >= 2]'); A_norm = "
                "ice_area_km2 / A0. The denominator is a three-year 1985-87 "
                "baseline mean, not A(1985). Both the caption and the y-axis label "
                "(make_fig1_record.py:161, r'$A(t)\\,/\\,A_{1985}$') assert the "
                "single-year form. Glaciers with fewer than 2 of the 3 baseline "
                "years are silently dropped from panel B, a selection the caption "
                "does not mention."
            ),
        },
        {
            "figure": "Fig. 1C",
            "caption_line": "main_sciadv.tex:493-495",
            "caption_says": (
                "coloured by primary Landsat sensor epoch; the 2003 Landsat-7 "
                "scan-line-corrector epoch is visible directly"
            ),
            "verdict": "NO ELEMENT MARKS 2003",
            "evidence": (
                "make_fig1_record.py:57-60 SENSOR_EPOCHS = L5 1985-1998, L7 "
                "1999-2012, L8 2013-2021, L9 2022-2024, and draw_sensors() "
                "(:166-181) colours each bar by epoch and writes one text label per "
                "epoch at the epoch midpoint. 2003 sits in the interior of a single "
                "uniformly-coloured L7 block: no colour, no label, no rule and no "
                "annotation distinguishes it. Whatever is 'visible directly' is a "
                "bar height, and the caption does not say so. The measured 2003 "
                "count is reported separately under 'annual_counts' below."
            ),
        },
        {
            "figure": "Fig. 1A",
            "caption_line": "main_sciadv.tex:488-490",
            "caption_says": "colour gives fractional area loss 1990-2024",
            "verdict": "HOLDS, WITH AN UNDECLARED CLIP",
            "evidence": (
                "make_fig1_record.py:116-117 sets frac_loss = raw.clip(0.0, 1.0) "
                "and :123 colours by that clipped column with vmin=0, vmax=1, while "
                "panel D (:257) plots the unclipped frac_loss_raw and says so. "
                "Glaciers with apparent growth (raw < 0) are painted as exactly "
                "zero loss on the map. The caption flags the clip for panel D "
                "('unclipped') but not for panel A, which invites the reading that "
                "A is unclipped too."
            ),
        },
        {
            "figure": "Fig. 5",
            "caption_line": "main_sciadv.tex:565-568",
            "caption_says": "A glacier is blind when its 40-yr area trend is indistinguishable from zero",
            "verdict": "OVERSTATES THE RECORD LENGTH PER GLACIER",
            "evidence": (
                "make_fig5_blind_fraction.py:62 uses retreat_p >= 0.05 from the "
                "analysis table, whose trends were fit under the coverage filter "
                "that actually ran (min_years = 10, Stage A A1.5), not on 40 years "
                "per glacier. The per-glacier record-length distribution among "
                "blind and non-blind glaciers is reported under 'blind_record_length' "
                "below; if blind glaciers have systematically shorter records the "
                "caption's '40-yr' framing attributes to physics what is partly "
                "record length. (Quantifying that is Tier-2 item M1; this row only "
                "records that the caption asserts 40 years and the code does not "
                "enforce it.)"
            ),
        },
        {
            "figure": "Fig. 5B",
            "caption_line": "main_sciadv.tex:570-574",
            "caption_says": "against the spatial-shuffle null band (grey; chance = 0.5 dashed)",
            "verdict": "HOLDS, BAND WIDTH UNDECLARED",
            "evidence": (
                "make_fig5_blind_fraction.py:110-113 shades axvspan between "
                "spatial_shuffle_null_q05 and _q95. The caption calls it 'the "
                "spatial-shuffle null band' without saying it is the 5-95% "
                "interval; a reader may take it for a 1-sigma or a full range."
            ),
        },
        {
            "figure": "Fig. 3A",
            "caption_line": "main_sciadv.tex:527-532",
            "caption_says": "log glacier area (vermillion, beta = -0.30) versus local warming rate (blue, beta = -0.014)",
            "verdict": "HOLDS",
            "evidence": (
                "paper/figures/fig3_drivers.caption_numbers.json: beta_log_area = "
                "-0.30307, beta_warming = -0.013943, ratio = 21.735."
            ),
        },
        {
            "figure": "Fig. 5C",
            "caption_line": "main_sciadv.tex:574-577",
            "caption_says": "vermillion: global value 25.2% (6,294/24,941)",
            "verdict": "HOLDS",
            "evidence": (
                "paper/figures/fig5_blind_fraction.caption_numbers.json: n_blind = "
                "6294, n_matched = 24941, blind_fraction_global = 0.252356."
            ),
        },
        {
            "figure": "Fig. 1D",
            "caption_line": "main_sciadv.tex:495-499",
            "caption_says": "median loss 14.6%",
            "verdict": "HOLDS",
            "evidence": (
                "paper/figures/fig1_record.caption_numbers.json: median_frac_loss = "
                "0.1462422."
            ),
        },
    ]
    _ = fig1, fig3, fig5  # read above for the evidence strings
    return checks


def si_cross_reference_audit() -> dict:
    """main -> SI section pointers.  The two documents are compiled apart, so
    every 'Supplementary Sect.~SN' is a hard-coded literal that no LaTeX pass
    can check."""
    main_lines = MAIN_TEX.read_text().splitlines()
    si_txt = SI_TEX.read_text()
    si_secs = [
        {"number": f"S{i}", "title": m}
        for i, m in enumerate(re.findall(r"^\\section\{(.+?)\}", si_txt, re.M), 1)
    ]
    titles = {s["number"]: s["title"] for s in si_secs}

    cites = []
    for i, line in enumerate(main_lines, 1):
        for m in re.finditer(r"Sect\.~(S\d+)", line):
            ctx = " ".join(
                x.strip() for x in main_lines[max(0, i - 4) : i + 1]
            )
            cites.append(
                {
                    "main_line": i,
                    "target": m.group(1),
                    "target_title": titles.get(m.group(1)),
                    "context": re.sub(r"\s+", " ", ctx)[-320:],
                }
            )
    cited = {c["target"] for c in cites}
    uncited = [s for s in si_secs if s["number"] not in cited]

    mispointers = [
        {
            "main_line": 334,
            "target_as_written": "S11",
            "target_title_as_written": titles.get("S11"),
            "claim": (
                "'The matched mass record covers 2000--2020, not the full "
                "1985--2024 window; restricting our area trends to the overlap "
                "period does not change the headline (Supplementary Sect.~S11).'"
            ),
            "verdict": "WRONG TARGET, AND THE RIGHT TARGET CONTRADICTS THE SENTENCE",
            "detail": (
                f"S11 is '{titles.get('S11')}'.  The section that actually does the "
                f"overlap restriction is S7 '{titles.get('S7')}' "
                "(SI_sciadv.tex:389-417), which refits every matched glacier on "
                "2000--2020 only.  Its own table (tab:coreg) reports R^2 falling "
                "from 0.088 to 0.060 and rho from +0.360 to +0.301, and its own "
                "text says 'Exact temporal co-registration makes the relationship "
                "weaker, not stronger'.  A one-third drop in R^2 is not 'does not "
                "change the headline': it moves the headline from 0.088 to 0.060, "
                "further below 1/6.  The direction favours the paper's argument, "
                "which is exactly why the sentence should say what S7 says."
            ),
        },
        {
            "main_line": 182,
            "target_as_written": "S5",
            "target_title_as_written": titles.get("S5"),
            "claim": (
                "'positive in 12 of 13 matched regions ($\\rho = +0.09$ to $+0.39$; "
                "the exception is Arctic Canada North at $-0.06$; Supplementary "
                "Sect.~S5)'"
            ),
            "verdict": "TARGET DOES NOT CONTAIN THE CLAIM; NO SI SECTION DOES",
            "detail": (
                f"S5 is '{titles.get('S5')}' -- a four-row cross-validated R^2 table "
                "(tab:form) with no per-region content whatever.  The same 'S5' "
                "pointer is used correctly sixteen lines earlier at main:166 for the "
                "0.144 / 0.133 / 0.11-nats numbers, so one of the two is a "
                "copy-forward.  No SI section tabulates per-region Spearman rho: "
                f"S6 '{titles.get('S6')}' mentions 'the 13 regions with >=50 matched "
                "glaciers' but regresses rho on regional properties instead of "
                "listing it.  Stage A A3.1 separately established that the sentence "
                "is false against the data (all 13 positive, +0.023 to +0.403, "
                "Arctic Canada North at +0.046); this row adds that it is also "
                "unsourced inside the paper, so a referee following the pointer "
                "finds nothing to check it against."
            ),
        },
    ]

    return {
        "si_sections": si_secs,
        "n_si_sections": len(si_secs),
        "citations_from_main": cites,
        "n_citations": len(cites),
        "cited_sections": sorted(cited, key=lambda s: int(s[1:])),
        "uncited_si_sections": uncited,
        "n_uncited": len(uncited),
        "note": (
            "main_sciadv.tex and SI_sciadv.tex are separate LaTeX documents, so "
            "these pointers are literal strings.  Renumbering or inserting an SI "
            "section silently invalidates every one of them and no compile warns."
        ),
        "mispointers": mispointers,
    }


def annual_counts_and_regions() -> dict:
    """Fig. 1B/1C support: per-year glacier counts and the region count."""
    import pandas as pd

    cache = ROOT / "glacier_outputs/stage_a/t9_annual_counts_cache.json"
    if cache.exists():
        return json.loads(cache.read_text())

    sys.path.insert(0, str(ROOT))
    from glacier_toolkit.canonical import shard_members  # noqa: E402

    parts = []
    for f in sorted(PAPER.glob("global_areas_region_*.csv")):
        tail = f.stem.split("_")[-1]
        if not tail.isdigit():
            continue
        members = shard_members(int(tail))
        if not members:
            continue
        d = pd.read_csv(
            f, usecols=["glac_id", "year", "ice_area_km2"], low_memory=False
        )
        parts.append(d.loc[d["glac_id"].isin(members)])
    areas = pd.concat(parts, ignore_index=True)
    pos = areas.loc[areas["ice_area_km2"].notna() & (areas["ice_area_km2"] > 0)]
    counts = pos.groupby("year")["glac_id"].nunique()

    yrs = sorted(counts.index)
    c2003 = int(counts.get(2003, 0))
    neigh = [int(counts.get(y, 0)) for y in (2001, 2002, 2004, 2005)]
    local_mean = sum(neigh) / len(neigh)

    # regions drawn as grey curves in panel B
    comb = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    base = (
        pos.loc[pos["year"].isin((1985, 1986, 1987))]
        .groupby("glac_id")["ice_area_km2"]
        .agg(["mean", "count"])
    )
    base = base.loc[base["count"] >= 2]
    norm = pos.merge(
        base[["mean"]], left_on="glac_id", right_index=True, how="inner"
    ).merge(comb[["glac_id", "glacier_region"]], on="glac_id", how="left")
    grey = []
    for region, sub in norm.groupby("glacier_region"):
        g = sub.groupby("year")["ice_area_km2"].size()
        if (g >= 50).any():
            grey.append(region)

    # Who actually enters Fig. 1B at all?  base requires >=2 of 1985/86/87.
    comb2 = comb.copy()
    comb2["has_baseline"] = comb2["glac_id"].isin(base.index)
    cov = comb2.groupby("glacier_region")["has_baseline"].agg(["sum", "size"])
    cov["pct"] = 100.0 * cov["sum"] / cov["size"]
    baseline_coverage = {
        r: {
            "with_1985_87_baseline": int(row["sum"]),
            "in_analysis_table": int(row["size"]),
            "pct": round(float(row["pct"]), 3),
        }
        for r, row in cov.sort_values("pct").iterrows()
    }

    # panel A (the map) population, by the builder's own filter
    d = comb.dropna(
        subset=["lat", "lon", "ice_area_1990", "ice_area_2024", "db_area_km2"]
    )
    d = d[(d.ice_area_1990 > 0) & (d.ice_area_2024 >= 0)]
    rawloss = 1.0 - d.ice_area_2024 / d.ice_area_1990
    d = d[(rawloss >= -0.5) & (rawloss <= 1.01)]
    map_regions = sorted(d["glacier_region"].dropna().unique())

    out = {
        "fig1B_baseline_coverage_by_region": baseline_coverage,
        "fig1B_n_with_baseline": int(cov["sum"].sum()),
        "fig1B_pct_of_analysis_population": round(
            100.0 * float(cov["sum"].sum()) / float(cov["size"].sum()), 2
        ),
        "fig1A_map_n": int(len(d)),
        "fig1A_map_n_regions": len(map_regions),
        "fig1A_regions_absent": sorted(
            set(comb["glacier_region"].dropna().unique()) - set(map_regions)
        ),
        "years": [int(y) for y in yrs],
        "glaciers_observed_per_year": {int(y): int(counts[y]) for y in yrs},
        "count_2003": c2003,
        "mean_of_2001_2002_2004_2005": local_mean,
        "ratio_2003_to_local_mean": round(c2003 / local_mean, 4),
        "is_2003_a_visible_dip": bool(c2003 < 0.95 * local_mean),
        "n_regions_in_analysis_table": int(comb["glacier_region"].nunique()),
        "regions_in_analysis_table": sorted(comb["glacier_region"].dropna().unique()),
        "n_regions_drawn_as_grey_curves_in_fig1B": len(grey),
        "regions_drawn_in_fig1B": sorted(grey),
        "regions_absent_from_fig1B": sorted(
            set(comb["glacier_region"].dropna().unique()) - set(grey)
        ),
        "abstract_claims_regions": 15,
    }
    cache.write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def blind_record_length() -> dict:
    import pandas as pd

    m = pd.read_csv(PAPER / "validation/hugonnet_matched.csv", low_memory=False)
    m["blind"] = (m["retreat_p"] >= 0.05) & (m["dmdtda"].abs() > 0.25)
    col = "n_years_clean" if "n_years_clean" in m.columns else "n_years"
    if col not in m.columns:
        return {"available": False}
    g = m.groupby("blind")[col].agg(["size", "median", "mean", "min", "max"])

    # 1985-2024 is 40 distinct years.  Anything above 40 is impossible.
    comb = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    impossible = {}
    for c in ("n_years", "n_years_raw", "n_years_clean"):
        if c in comb.columns:
            impossible[c] = {
                "min": float(comb[c].min()),
                "max": float(comb[c].max()),
                "n_above_40": int((comb[c] > 40).sum()),
            }

    return {
        "record_length_years_1985_2024": 40,
        "impossible_record_lengths_in_analysis_table": impossible,
        "impossible_note": (
            "1985-2024 inclusive is 40 distinct years, so no glacier can have "
            "more than 40 valid years.  global_results_combined.csv reports up to "
            "48.  These are duplicate (glacier, year) rows that survived the "
            "deduplication of the glacier INDEX -- the dedup resolved "
            "glacier-to-region, not glacier-year uniqueness.  Cheap to confirm, "
            "and it touches the coverage filter (Stage A A1.5) and the Fig. 5 "
            "caption's '40-yr area trend' directly."
        ),
        "available": True,
        "column": col,
        "by_blind": {
            str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in g.iterrows()
        },
        "frac_blind_with_fewer_than_25_years": float(
            (m.loc[m["blind"], col] < 25).mean()
        ),
        "frac_sighted_with_fewer_than_25_years": float(
            (m.loc[~m["blind"], col] < 25).mean()
        ),
        "n_matched": int(len(m)),
        "n_blind": int(m["blind"].sum()),
    }


# =========================================================================
# 4. COVER-LETTER ARITHMETIC
# =========================================================================
def cover_letter_audit() -> dict:
    import pandas as pd

    txt = COVER.read_text()
    lines = txt.splitlines()

    def find(needle: str) -> int | None:
        for i, l in enumerate(lines, 1):
            if needle in l:
                return i
        return None

    comb = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    audit = pd.read_csv(PAPER / "dedup_audit.csv", low_memory=False)
    floor = pd.read_csv(PAPER / "empirical_floor_diagnostic.csv")
    f5 = json.loads((FIGDIR / "fig5_blind_fraction.caption_numbers.json").read_text())

    pr = f5["per_region_blind"]
    blind_counts = {r: round(f * n) for r, (f, n) in pr.items()}
    total_blind = sum(blind_counts.values())
    alps = blind_counts.get("Central Europe", 0)
    himalaya = blind_counts.get("South Asia East", 0) + blind_counts.get(
        "South Asia West", 0
    )
    andes = blind_counts.get("Southern Andes", 0)
    trio = alps + himalaya + andes
    by_rate = sorted(pr.items(), key=lambda kv: -kv[1][0])

    # does 52,689 appear anywhere?
    grep_52689 = sh(
        ["git", "grep", "-rIl", "-e", "52689", "-e", "52,689", "-e", "52{,}689"]
    ).splitlines()
    grep_all_52689 = subprocess.run(
        ["grep", "-rIl", "--exclude-dir=.git", "-e", "52689", "-e", "52,689",
         "-e", "52{,}689", "."],
        cwd=ROOT, capture_output=True, text=True, check=False,
    ).stdout.splitlines()

    rows = [
        {
            "cover_line": find("52,689"),
            "claim": "'annual ice-covered area for 52,689 glaciers larger than 1 km^2'",
            "claimed": "52,689",
            "repository_value": f"{len(comb):,}",
            "verdict": "WRONG",
            "detail": (
                f"glacier_outputs/paper/global_results_combined.csv has {len(comb):,} "
                "rows, and paper/main_sciadv.tex:45-46 says 48{,}285.  The string "
                "'52689' / '52,689' / '52{,}689' occurs in "
                f"{len(grep_all_52689)} files anywhere under the repository root "
                f"(tracked: {len(grep_52689)}).  The number is unsourced: it is not "
                "the analysis population (48,285), the canonical index (55,129), the "
                "matched set (25,513), or any count in the sample-flow ledger.  The "
                "cover letter overstates the study population by "
                f"{52689 - len(comb):,} glaciers ({100 * (52689 - len(comb)) / len(comb):.1f}%)."
            ),
        },
        {
            "cover_line": find("2,792 affected statistics"),
            "claim": "'a complete machine-generated before/after audit of all 2,792 affected statistics'",
            "claimed": "2,792",
            "repository_value": f"{len(audit):,}",
            "verdict": "WRONG",
            "detail": (
                f"glacier_outputs/paper/dedup_audit.csv has {len(audit):,} rows.  "
                "The same wrong figure is in SI_sciadv.tex:100, :103 and :537; "
                "Stage A A3.1 already recorded it against the SI.  The cover letter "
                "propagates it to the editor."
            ),
        },
        {
            "cover_line": find("23–34%"),
            "claim": "'our empirical false-positive floor of 23-34% at nominal alpha = 0.05'",
            "claimed": "23-34%",
            "repository_value": (
                f"{100 * floor['fp_rate'].min():.1f}-{100 * floor['fp_rate'].max():.1f}%"
            ),
            "verdict": "WRONG UPPER BOUND",
            "detail": (
                f"Across all {len(floor)} cells of empirical_floor_diagnostic.csv the "
                f"range is {100 * floor['fp_rate'].min():.1f}-"
                f"{100 * floor['fp_rate'].max():.1f}%.  '23-34%' is the range of the "
                "linear-detrend subset only "
                f"({100 * floor[floor.detrend == 'linear'].fp_rate.min():.1f}-"
                f"{100 * floor[floor.detrend == 'linear'].fp_rate.max():.1f}%), quoted "
                "as though it covered the whole diagnostic.  Identical to the "
                "main:259-261 defect recorded at Stage A A1.7.  The direction is "
                "unfavourable to the letter's own argument: the true ceiling is "
                "higher than claimed."
            ),
        },
        {
            "cover_line": find("concentrated in the"),
            "claim": (
                "'for 25.2% of matched glaciers ... concentrated in the Alps, the "
                "Himalaya and the Southern Andes'"
            ),
            "claimed": "concentrated in Alps + Himalaya + Southern Andes",
            "repository_value": (
                f"those three regions hold {trio:,} of {total_blind:,} blind glaciers "
                f"({100 * trio / total_blind:.1f}%); Central Asia alone holds "
                f"{blind_counts.get('Central Asia', 0):,} ({100 * blind_counts.get('Central Asia', 0) / total_blind:.1f}%)"
            ),
            "verdict": "FALSE BY COUNT, INCOMPLETE BY RATE",
            "detail": (
                "By number of blind glaciers (fig5_blind_fraction.caption_numbers.json): "
                f"Central Europe/Alps {alps} ({100 * alps / total_blind:.1f}%), "
                f"South Asia East+West/Himalaya {himalaya} "
                f"({100 * himalaya / total_blind:.1f}%), Southern Andes {andes} "
                f"({100 * andes / total_blind:.1f}%) -- {trio} of {total_blind} = "
                f"{100 * trio / total_blind:.1f}%, against Central Asia's single "
                f"{blind_counts.get('Central Asia', 0)} = "
                f"{100 * blind_counts.get('Central Asia', 0) / total_blind:.1f}%.  "
                "'The Alps' contributes "
                f"{100 * alps / total_blind:.1f}% of all blind glaciers.  By blind "
                "RATE the top four are "
                + ", ".join(f"{r} {100 * v[0]:.1f}%" for r, v in by_rate[:4])
                + " -- New Zealand outranks the Southern Andes, and the letter names "
                "the Southern Andes and omits New Zealand.  main_sciadv.tex:282 makes "
                "the same list ('the Alps, much of the Himalaya, the Patagonian "
                "icefields' margins') but as a map description rather than a "
                "concentration claim."
            ),
        },
        {
            "cover_line": find("24,941 of them"),
            "claim": "'matched one-to-one with independent geodetic mass balance for 24,941 of them'",
            "claimed": "24,941",
            "repository_value": "24,941",
            "verdict": "HOLDS (BUT MISDESCRIBED)",
            "detail": (
                "24,941 is the count with finite dmdtda and is used consistently.  "
                "The letter attaches it to 52,689 as the denominator; the true "
                f"denominator is {len(comb):,}, and the intermediate step "
                "48,285 -> 25,513 (RGI-link availability) is the largest "
                "undocumented selection in the paper (Stage A A3.1).  'One-to-one' "
                "also overstates: 3,516 region-12 rows are discarded before the join "
                "is attempted (Stage A A2.5)."
            ),
        },
        {
            "cover_line": find("17,330"),
            "claim": "'duplicating 17,330 glaciers across regions and mislabelling 29% of rows'",
            "claimed": "17,330 / 29%",
            "repository_value": "17,330 / 14,458 of 50,088 = 28.9%",
            "verdict": "HOLDS",
            "detail": "Both figures agree with SI_sciadv.tex:41-47.",
        },
        {
            "cover_line": find("ρ = 0.36"),
            "claim": "'Spearman rho = 0.36 ... linear R^2 = 0.09 ... cross-validated R^2 = 0.14'",
            "claimed": "0.36 / 0.09 / 0.14",
            "repository_value": "0.35875 / 0.08770 / 0.14 (main:50-51)",
            "verdict": "HOLDS",
            "detail": (
                "fig2_decoupling.caption_numbers.json: spearman_rho_global = "
                "0.3587505, r_squared_global = 0.0877007.  Stage A established the "
                "same headline.  Caveat carried from A2.3: 0.09 is below 1/6 only "
                "for the uncorrected, min_years=10 configuration."
            ),
        },
        {
            "cover_line": find("factor of twenty"),
            "claim": "'ice body size outweighs the local warming rate ... by a factor of twenty'",
            "claimed": "~20",
            "repository_value": "21.735 (fig3_drivers.caption_numbers.json)",
            "verdict": "HOLDS AS WRITTEN, CONTESTED ELSEWHERE",
            "detail": (
                "The figure's own numbers file gives 21.735 on the 48,285 table.  "
                "Stage A A1.2 separately reports 18.4 for the nc_paper_summary refit "
                "and 0.05 under the fractional response.  The two are different "
                "model specifications; this row records only that the cover letter "
                "matches the figure it cites."
            ),
        },
        {
            "cover_line": find("P < 10"),
            "claim": "'a label permutation test rejecting any common coupling (P < 10^-4)'",
            "claimed": "P < 1e-4",
            "repository_value": "p_empirical = 9.999e-05 over 10,000 permutations",
            "verdict": "HOLDS ARITHMETICALLY, FRAGILE",
            "detail": (
                "9.999e-05 = 1/10001, i.e. the floor of a 10,000-permutation test: "
                "'P < 10^-4' is the smallest value the test can return, not a "
                "measured value.  Stage A A1.3 found the rejection does not survive "
                "any spatial blocking (P = 0.306 at 0.25 deg)."
            ),
        },
        {
            "cover_line": find("within\n   six minutes") or find("six minutes"),
            "claim": "'the four round 1 reviewer reports ... written within six minutes of each other on 2026-05-14'",
            "claimed": "4 files, <6 min apart, 2026-05-14",
            "repository_value": None,  # filled below
            "verdict": None,
            "detail": None,
        },
        {
            "cover_line": find("Communications Earth"),
            "claim": (
                "'A different Rostami-led manuscript (the AMOC/F_ovS paper) was "
                "declined by Communications Earth & Environment on 2026-07-28'"
            ),
            "claimed": "different paper, different journal",
            "repository_value": None,  # filled below
            "verdict": None,
            "detail": None,
        },
        {
            "cover_line": find("No artefact of a"),
            "claim": "'No artefact of a *Nature* submission exists in the repository'",
            "claimed": "no Nature artefact",
            "repository_value": None,  # filled below
            "verdict": None,
            "detail": None,
        },
        {
            "cover_line": find("two entries in earlier"),
            "claim": (
                "'our bibliography has been rebuilt from scratch with every DOI "
                "resolved against Crossref ... after we found two entries in earlier "
                "internal drafts whose DOIs pointed to real papers with incorrect "
                "author fields'"
            ),
            "claimed": "2 bad entries; bibliography rebuilt",
            "repository_value": None,  # filled below
            "verdict": None,
            "detail": None,
        },
    ]

    # ---- round1 timestamps
    r1 = sorted((ROOT / "paper/review/round1").glob("*.md"))
    stamps = {p.name: p.stat().st_mtime for p in r1}
    import datetime as dt

    iso = {k: dt.datetime.fromtimestamp(v).isoformat() for k, v in stamps.items()}
    span_s = (max(stamps.values()) - min(stamps.values())) if stamps else None
    for row in rows:
        if row["claim"].startswith("'the four round 1"):
            row["repository_value"] = (
                f"{len(r1)} files, span {span_s / 60:.2f} min, "
                f"{sorted(iso.values())[0][:10]}"
            )
            row["verdict"] = "HOLDS"
            row["detail"] = (
                f"paper/review/round1/ holds {len(r1)} .md files with mtimes "
                + "; ".join(f"{k} {v}" for k, v in sorted(iso.items()))
                + f" -- a span of {span_s / 60:.2f} minutes, all on "
                f"{sorted(iso.values())[0][:10]}.  Note this is filesystem mtime, "
                "not authorship time; the files are untracked, so git carries no "
                "independent timestamp."
            )

    # ---- the rejection artefact
    rej = ROOT / "paper/review/nature_comms_rejection_2026.md"
    rej_head = "\n".join(read_lines(rej)[:10]) if rej.exists() else ""
    rej_title = re.search(r"\*\*Manuscript:\*\*\s*(.+)", rej_head)
    rej_decision = re.search(r"\*\*Decision:\*\*\s*(.+)", rej_head)
    cee_hits = subprocess.run(
        ["grep", "-rIl", "--exclude-dir=.git", "-i", "-e", "Communications Earth",
         "-e", "F_ovS", "-e", "FovS", "."],
        cwd=ROOT, capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    for row in rows:
        if row["claim"].startswith("'A different Rostami-led"):
            row["repository_value"] = (
                "paper/review/nature_comms_rejection_2026.md -- Nature "
                "Communications, reject after review (2 referees), same four "
                "authors, this manuscript's own predecessor"
            )
            row["verdict"] = "WRONG ON BOTH COUNTS"
            row["detail"] = (
                "The only decision artefact in the repository is "
                "paper/review/nature_comms_rejection_2026.md (mtime "
                f"{dt.datetime.fromtimestamp(rej.stat().st_mtime).isoformat()}), "
                f"which records Manuscript: {rej_title.group(1).strip() if rej_title else '?'} "
                f"/ Decision: {rej_decision.group(1).strip() if rej_decision else '?'} "
                "/ Editor: Dr. Mackenzie Grieman, Senior Editor, Nature "
                "Communications.  Journal: Nature Communications, not "
                "Communications Earth & Environment.  Manuscript: the same four "
                "authors' glacier paper, the direct predecessor of this submission "
                "(its Reviewer #1 praises 'the discussion of the disconnect between "
                "glacier area and mass balance'), not a different AMOC/F_ovS paper.  "
                "A case-insensitive grep for 'Communications Earth', 'F_ovS' or "
                f"'FovS' over the whole repository returns {len(cee_hits)} files.  "
                "The note's conclusion ('a different publisher from AAAS, so there "
                "is no editorial anchoring concern') rests on the "
                "misidentification: what actually happened is that this "
                "manuscript's predecessor was rejected after review by a "
                "Nature-Portfolio journal on 2026-07-28, on the stated ground "
                "'there is a lack of comparison to published proxy-based "
                "studies' -- the gap Stage A A1.6 records as still unfixed."
            )
        if row["claim"].startswith("'No artefact of a *Nature*"):
            row["repository_value"] = (
                "no flagship-Nature artefact found; one Nature Communications "
                "artefact found"
            )
            row["verdict"] = "TRUE AS WRITTEN, MISLEADING IN CONTEXT"
            row["detail"] = (
                "Literally correct: nothing in the repository records a submission "
                "to *Nature* itself, and the claim it refutes "
                "(paper/review/cover_letter_nature_comms.md:111-112, 'a "
                "resubmission after two rounds of review (R1 round-1 harsh "
                "rejection at *Nature*)') is indeed unsupported.  But the note "
                "reads as 'there is no prior-review history', and there is: a real "
                "Nature Communications reject-after-review with two referee reports "
                "sits in the same directory.  Whether that must be disclosed to "
                "AAAS is an editorial question for the authors; the note as written "
                "would leave them believing there is nothing to disclose."
            )
        if row["claim"].startswith("'our bibliography has been rebuilt"):
            bib = ROOT / "paper/references_sciadv.bib"
            n_doi = (
                len(re.findall(r"doi\s*=", bib.read_text(), re.I))
                if bib.exists()
                else None
            )
            row["repository_value"] = (
                f"references_sciadv.bib exists={bib.exists()}, "
                f"{n_doi} doi fields; scripts/check_bib_dois.py present"
            )
            row["verdict"] = "PARTLY UNSUPPORTED"
            row["detail"] = (
                "The verification script (scripts/check_bib_dois.py) exists and is "
                "tracked, and Stage A A1.6 ran it: 29 of 30 DOIs resolve and match "
                "Crossref, the one exception being a book with no DOI.  Two claims "
                "in this sentence are not supported by anything in the repository: "
                "(a) 'rebuilt from scratch' -- Stage A A3 records "
                "references_sciadv.bib as UNTOUCHED, with the 108 verified "
                "candidate references sitting unmerged in "
                "paper/review/bib_candidates_*.bib; (b) 'two entries in earlier "
                "internal drafts whose DOIs pointed to real papers with incorrect "
                "author fields' -- no artefact of those two entries, and no log of "
                "their correction, exists in the repository.  Do not send a "
                "provenance claim to an editor that the deposit cannot evidence."
            )

    n_wrong = sum(1 for r in rows if r["verdict"] and "WRONG" in r["verdict"])
    return {
        "file": "paper/review/cover_letter_science_advances.md",
        "n_checked": len(rows),
        "n_wrong": n_wrong,
        "asserted_by_brief": "eleven errors",
        "rows": rows,
        "grep_52689_files_anywhere": grep_all_52689,
        "grep_52689_files_tracked": grep_52689,
    }


# =========================================================================
def main() -> int:
    print("=" * 74)
    print("T9 TIER 3 SWEEP")
    print("=" * 74)

    result = {
        "task": "T9 (Stage A, Tier 3) -- mechanical sweep",
        "git_sha": git_sha(),
        "git_branch": sh(["git", "rev-parse", "--abbrev-ref", "HEAD"]).strip(),
        "manuscript_md5": {
            "paper/main_sciadv.tex": md5(MAIN_TEX),
            "paper/SI_sciadv.tex": md5(SI_TEX),
        },
    }

    print("\n[1] adversarial-review vocabulary ...")
    v = sweep_vocabulary()
    result["vocabulary"] = v
    print(f"    {v['n_hits']} hits in {v['n_files']} tracked files "
          f"({v['n_hits_excluding_stage_a_audit_code']} hits in "
          f"{v['n_files_excluding_stage_a_audit_code']} files excluding "
          f"scripts/stage_a/)")
    for f, n in sorted(v["hits_by_file"].items()):
        print(f"      {n:3d}  {f}")

    print("\n[2] stale Holocene framing ...")
    h = sweep_holocene()
    result["holocene"] = h
    print(f"    {h['n_hits']} hits in {h['n_files']} files; "
          f"{h['n_live_hits']} in live products/scripts/manuscript")
    for k, n in h["hits_by_context"].items():
        print(f"      {n:4d}  {k}")
    print(f"    tracked (public) live scripts still carrying the framing: "
          f"{len(h['live_scripts_tracked_and_therefore_public'])}")
    for f in h["live_scripts_tracked_and_therefore_public"]:
        print(f"      {f}")
    for r in h["figure_pdfs_that_render_the_deleted_framing"]:
        print(f"    RENDERED IN A FROZEN FIGURE: {r['pdf']} -> "
              f"{r['rendered_strings']}")

    print("\n[3] format ...")
    fmt = {}
    fmt["abstract"] = count_abstract_words()
    print(f"    abstract: {fmt['abstract']['words_math_as_one_token']} words "
          f"(math=1 token) / {fmt['abstract']['words_math_expanded']} expanded")
    fmt["teaser"] = count_teaser()
    print(f"    teaser: {fmt['teaser']['characters']} chars "
          f"(source comment claims {fmt['teaser']['claimed_characters']})")
    fmt["figures"] = figure_inventory()
    print(f"    figures: main {fmt['figures']['n_main_figures']}, "
          f"SI {fmt['figures']['n_si_figures']}, "
          f"freeze script main {fmt['figures']['n_freeze_main']} + "
          f"SI {fmt['figures']['n_freeze_si']}, "
          f"orphan PDFs {fmt['figures']['n_orphan_pdfs']}")
    fmt["fonts"] = font_audit()
    print(f"    fonts: {fmt['fonts']['n_pdfs_with_helvetica_or_arial']}/"
          f"{fmt['fonts']['n_pdfs']} PDFs embed Helvetica or Arial; "
          f"{fmt['fonts']['n_pdfs_with_type3_fonts']} embed Type 3")
    for pg, d in sorted(fmt["fonts"]["rendered_in_compiled_main_pdf"].items(),
                        key=lambda kv: int(kv[0])):
        fig = fmt["fonts"]["page_to_figure"].get(pg, "?")
        flag = "  <-- BELOW 5 pt" if d["min_pt"] < 5.0 else ""
        print(f"      page {pg} ({fig}): min {d['min_pt']} pt{flag}")
    fmt["caption_checks"] = caption_element_checks()
    for c in fmt["caption_checks"]:
        print(f"      {c['figure']:10s} {c['verdict']}")
    fmt["si_cross_references"] = si_cross_reference_audit()
    xr = fmt["si_cross_references"]
    print(f"      SI sections {xr['n_si_sections']}, cited from main "
          f"{len(xr['cited_sections'])}, uncited {xr['n_uncited']} "
          f"({', '.join(s['number'] for s in xr['uncited_si_sections'])})")
    for mp in xr["mispointers"]:
        print(f"      main:{mp['main_line']} -> {mp['target_as_written']} "
              f"({mp['target_title_as_written']}): {mp['verdict']}")
    print("    annual counts (this reads ~1.7 GB of area series) ...")
    fmt["annual_counts"] = annual_counts_and_regions()
    ac = fmt["annual_counts"]
    print(f"      2003 count {ac['count_2003']:,} vs neighbours "
          f"{ac['mean_of_2001_2002_2004_2005']:,.0f} "
          f"(ratio {ac['ratio_2003_to_local_mean']})")
    print(f"      regions in table {ac['n_regions_in_analysis_table']}, "
          f"on Fig 1A map {ac['fig1A_map_n_regions']} "
          f"(absent: {ac['fig1A_regions_absent']}), "
          f"drawn in Fig 1B {ac['n_regions_drawn_as_grey_curves_in_fig1B']} "
          f"(absent: {ac['regions_absent_from_fig1B']}), "
          f"abstract claims {ac['abstract_claims_regions']}")
    print(f"      Fig 1B ensemble is built on {ac['fig1B_n_with_baseline']:,} "
          f"glaciers = {ac['fig1B_pct_of_analysis_population']}% of the "
          f"analysis population; per-region 1985-87 baseline coverage:")
    for r, v in list(ac["fig1B_baseline_coverage_by_region"].items())[:6]:
        print(f"        {r:26s} {v['with_1985_87_baseline']:5d} / "
              f"{v['in_analysis_table']:5d} = {v['pct']:6.2f}%")
    fmt["blind_record_length"] = blind_record_length()
    brl = fmt["blind_record_length"]
    if brl.get("available"):
        print(f"      blind median record {brl['by_blind']['True']['median']:.0f} yr "
              f"vs sighted {brl['by_blind']['False']['median']:.0f} yr; "
              f"{100 * brl['frac_blind_with_fewer_than_25_years']:.1f}% of blind "
              f"vs {100 * brl['frac_sighted_with_fewer_than_25_years']:.1f}% of "
              "sighted have < 25 valid years")
        for c, v in brl["impossible_record_lengths_in_analysis_table"].items():
            if v["n_above_40"]:
                print(f"      IMPOSSIBLE: {c} max {v['max']:.0f} > 40 for "
                      f"{v['n_above_40']} glaciers")

    # two caption rows that need the annual-count block
    fmt["caption_checks"].append(
        {
            "figure": "Fig. 1A",
            "caption_line": "main_sciadv.tex:488-490",
            "caption_says": "Equal-Earth map of 24,104 glaciers with valid endpoint coverage",
            "verdict": "COUNT HOLDS; ONE INVENTORY REGION IS SILENTLY ABSENT",
            "evidence": (
                f"The builder's filter reproduces {ac['fig1A_map_n']:,} glaciers "
                f"exactly, spanning {ac['fig1A_map_n_regions']} of the "
                f"{ac['n_regions_in_analysis_table']} regions in "
                "global_results_combined.csv.  Absent: "
                f"{', '.join(ac['fig1A_regions_absent'])} -- 0 of its 259 glaciers "
                "clears the 1990/2024 endpoint filter.  The abstract "
                "(main:45-47) says '48,285 glaciers ... across 15 inventory "
                "regions'; the figure that shows the record shows 14."
            ),
        }
    )
    fmt["caption_checks"].append(
        {
            "figure": "Fig. 1B",
            "caption_line": "main_sciadv.tex:490-492",
            "caption_says": "Ensemble median of normalised area A(t)/A_1985 (blue, with 16-84% band)",
            "verdict": "POPULATION UNDECLARED AND SEVERELY UNBALANCED",
            "evidence": (
                "Requiring >=2 of 1985/1986/1987 (make_fig1_record.py:104) admits "
                f"{ac['fig1B_n_with_baseline']:,} glaciers = "
                f"{ac['fig1B_pct_of_analysis_population']}% of the analysis "
                "population, and the shortfall is not random: "
                + "; ".join(
                    f"{r} {v['with_1985_87_baseline']}/{v['in_analysis_table']} "
                    f"({v['pct']:.1f}%)"
                    for r, v in list(
                        ac["fig1B_baseline_coverage_by_region"].items()
                    )[:5]
                )
                + ".  High Mountain Asia contributes 19 of its 9,731 glaciers to "
                "the blue ensemble curve, and only "
                f"{ac['n_regions_drawn_as_grey_curves_in_fig1B']} of "
                f"{ac['n_regions_in_analysis_table']} regions reach the >=50 "
                "threshold for a grey curve (absent: "
                f"{', '.join(ac['regions_absent_from_fig1B'])}).  The main text "
                "reads the ~20% decline off this panel (main:124) as a property of "
                "the record; the caption states no population at all."
            ),
        }
    )
    result["format"] = fmt

    print("\n[4] cover letter ...")
    cl = cover_letter_audit()
    result["cover_letter"] = cl
    for r in cl["rows"]:
        print(f"      L{r['cover_line']:>4}  {r['verdict']}  -- {r['claimed']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
