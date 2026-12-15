"""Tier 3 E2E Checks: LaTeX/BibTeX/PDF Integrity, Legacy-Myth Quarantine, and Cross-Artifact Consistency."""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tests_e2e_unified.common import (
    CheckResult,
    find_corrupted_tab_escapes,
    make_missing_result,
    require_paths,
    run_subprocess_check,
    strip_latex_comments,
)

LOG_FAIL_PATTERNS = [
    (re.compile(r"^! ", re.MULTILINE), "LaTeX error line ('! ')"),
    (re.compile(r"Fatal error occurred"), "Fatal error occurred"),
    (re.compile(r"Emergency stop"), "Emergency stop"),
    (re.compile(r"LaTeX Error:"), "LaTeX Error"),
    (re.compile(r"Undefined control sequence"), "Undefined control sequence"),
    (re.compile(r"File .* not found"), "Missing file in LaTeX log"),
    (re.compile(r"LaTeX Warning: Citation .* undefined"), "Undefined citation"),
    (re.compile(r"LaTeX Warning: Reference .* undefined"), "Undefined reference"),
    (re.compile(r"LaTeX Warning: There were undefined references"), "Undefined references summary"),
    (re.compile(r"LaTeX Warning: There were multiply-defined labels"), "Multiply-defined labels"),
    (re.compile(r"LaTeX Warning: Label\(s\) may have changed"), "Labels may have changed (needs rerun)"),
    (re.compile(r"Package natbib Warning: Citation .* undefined"), "Undefined natbib citation"),
    (re.compile(r"Runaway argument"), "Runaway argument"),
]

BLG_FAIL_PATTERNS = [
    (re.compile(r"Warning--I didn't find a database entry"), "Missing BibTeX database entry"),
    (re.compile(r"I found no \\bibdata"), "Missing \\bibdata in .blg"),
    (re.compile(r"I found no \\bibstyle"), "Missing \\bibstyle in .blg"),
    (re.compile(r"error message\(s\)"), "BibTeX error messages"),
    (re.compile(r"There were \d+ error"), "BibTeX errors"),
]

SECONDARY_NARRATIVES = (
    "COAUTHOR_REVIEW_SUMMARY.md",
    "REPOSITORY_MASTER_INDEX_AND_ARGON_AUDIT.md",
    "THE_COMPLETE_STORY_OF_GEOTARGET_RNA.md",
)

QUARANTINE_KEYWORDS = re.compile(
    r"\b(quarantine[ds]?|legacy|invalidat\w*|discard\w*|reject\w*|replac\w*|deprecat\w*|retir\w*|"
    r"discrepanc\w*|supersed\w*|bug|bugs|myth|myths|debunked|fabricated|erroneous|retracted|"
    r"hardcoded|dead\s+code|never\s+(?:executed|used)|do\s+not\s+use|excluded|removed|"
    r"not\s+phylop|never\s+phylop)\b",
    re.IGNORECASE,
)

QUARANTINE_HEADING_RE = re.compile(
    r"(?:quarantin\w*|discrepanc\w*|limitation\w*|critique\w*|legacy|retir\w*|invalidat\w*|"
    r"pitfall\w*|audit\w*|retract\w*|erroneous|historical)",
    re.IGNORECASE,
)

TABLE_EXCLUDE_CAPTION_RE = re.compile(
    r"\b(discrepanc\w*|quarantin\w*|legacy|audit\w*|invalidat\w*|retir\w*|myth\w*|limitation\w*)\b",
    re.IGNORECASE,
)

NON_RESULT_TABLE_CAPTION_RE = re.compile(
    r"\b(discrepanc\w*|quarantin\w*|legacy|audit\w*|hyperparameter\w*|architecture\w*|"
    r"notation|config\w*|training\s+setup|implementation\s+details|literature\s+inventory)\b",
    re.IGNORECASE,
)

NON_METRIC_ROW_LABEL_RE = re.compile(
    r"\b(p-value\s+threshold|significance\s+threshold|alpha\s+level|bootstrap\s+b|"
    r"bootstrap\s+resamples?|learning\s+rate|batch\s+size|epochs?|dropout|weight\s+decay|"
    r"hidden\s+dim|random\s+seed|tost\s+margin)\b",
    re.IGNORECASE,
)

LEGACY_MYTH_PATTERNS = [
    ("0.9985", re.compile(r"\b0\.9985\b")),
    ("0.9979", re.compile(r"\b0\.9979\b")),
    ("0.9485", re.compile(r"\b0\.9485\b")),
    ("0.8458", re.compile(r"\b0\.8458\b")),
    ("0.7672", re.compile(r"\b0\.7672\b")),
    (
        "p22[:, 20:22] = PhyloP",
        re.compile(
            r"(?:p22\s*\[\s*:\s*,\s*20\s*:\s*22\s*\]|channels?\s*20\s*[:\-]\s*22).{0,80}(?:phylop|conservation)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "28-row unseen-miRNA validation gate",
        re.compile(
            r"\b28\b.{0,80}(?:unseen[- ]mirna|val_unseen_mir).{0,80}(?:gate|selection|checkpoint)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    ("27D Teacher active claim", re.compile(r"\b27\s*-?\s*D\s+Teacher\b", re.IGNORECASE)),
]

RNA_FM_ACTIVE_CLAIM_RE = re.compile(
    r"(?:"
    r"\bRNA-FM\b[^.\n]{0,80}\b(?:teacher|distill\w*|27\s*-?\s*D|30\s*-?\s*D|backbone|input\s+features?|"
    r"(?:features?|embeddings?|representations?)\s+(?:used\s+)?(?:in|by|for)\s+(?:our|geotarget|stage\s*[12]|teacher|training))\b"
    r"|"
    r"\b(?:teacher|distill\w*|27\s*-?\s*D|30\s*-?\s*D|our\s+(?:model|pipeline|stage\s*[12]|method|architecture|backbone)|we\s+(?:use|employ|adopt|extract|distill))\b[^.\n]{0,80}\bRNA-FM\b"
    r"|"
    r"\b(?:GeoTarget(?:[- ]?(?:RNA|3UTR))?|Stage\s*[12]|our\s+(?:model|pipeline|method|architecture|backbone|approach))\b[^.\n]{0,60}\b(?:uses?|employs?|adopts?|incorporates?|distills?|extracts?|relies\s+on)\b[^.\n]{0,60}\bRNA-FM\b"
    r")",
    re.IGNORECASE,
)

KNOWN_FIG_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".eps"}


def _collect_tex_recursive(tex_path: Path, seen: set[Path] | None = None) -> str:
    if seen is None:
        seen = set()
    resolved = tex_path.resolve()
    if resolved in seen or not resolved.exists():
        return ""
    seen.add(resolved)
    raw = resolved.read_text(encoding="utf-8", errors="replace")
    clean = strip_latex_comments(raw)
    chunks = [clean]
    base_dir = resolved.parent
    for m in re.finditer(r"\\(?:input|include)\{([^}]+)\}", clean):
        rel = m.group(1).strip()
        cand = base_dir / rel
        if not cand.exists() and not rel.endswith(".tex"):
            cand = base_dir / f"{rel}.tex"
        chunks.append(_collect_tex_recursive(cand, seen))
    return "\n".join(chunks)


def _read_pdf_literal_string(text: str, start_idx: int) -> tuple[str, int]:
    """Parse a PDF literal string starting at '(' with balanced parens and backslash escapes."""
    n = len(text)
    i = start_idx + 1
    depth = 1
    out: list[str] = []
    while i < n and depth > 0:
        ch = text[i]
        if ch == "\\":
            if i + 1 < n:
                nxt = text[i + 1]
                if nxt in ("(", ")", "\\"):
                    out.append(nxt)
                    i += 2
                    continue
                if nxt in ("n", "r", "t", "b", "f"):
                    out.append(" ")
                    i += 2
                    continue
                if nxt in ("\r", "\n"):
                    i += 2
                    if nxt == "\r" and i < n and text[i] == "\n":
                        i += 1
                    continue
                # Octal escape \ddd
                m_oct = re.match(r"[0-7]{1,3}", text[i + 1 : i + 4])
                if m_oct:
                    out.append(chr(int(m_oct.group(0), 8)))
                    i += 1 + len(m_oct.group(0))
                    continue
                out.append(nxt)
                i += 2
                continue
            i += 1
        elif ch == "(":
            depth += 1
            out.append(ch)
            i += 1
        elif ch == ")":
            depth -= 1
            if depth > 0:
                out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out), i


def _extract_pdf_bt_text_tokens(txt: str) -> list[str]:
    """Extract logical text strings inside BT..ET blocks while ignoring BT/ET inside (...) literals."""
    tokens: list[str] = []
    n = len(txt)
    i = 0
    in_bt = False
    while i < n:
        ch = txt[i]
        if ch == "(":
            s, i = _read_pdf_literal_string(txt, i)
            if in_bt:
                tokens.append(s)
        elif ch == "%":
            nl = txt.find("\n", i)
            i = n if nl == -1 else nl + 1
        elif ch == "[" and in_bt:
            i += 1
            arr_parts: list[str] = []
            while i < n and txt[i] != "]":
                if txt[i] == "(":
                    s, i = _read_pdf_literal_string(txt, i)
                    arr_parts.append(s)
                else:
                    i += 1
            if i < n and txt[i] == "]":
                i += 1
            if arr_parts:
                tokens.append("".join(arr_parts))
        elif ch.isalpha():
            j = i + 1
            while j < n and txt[j].isalnum():
                j += 1
            word = txt[i:j]
            prev_ok = i == 0 or (not txt[i - 1].isalnum() and txt[i - 1] != "/")
            if prev_ok:
                if word == "BT":
                    in_bt = True
                elif word == "ET":
                    in_bt = False
            i = j
        else:
            i += 1
    return tokens


def _inspect_pdf_pure_python(pdf_bytes: bytes) -> tuple[int, bool, list[str]]:
    """Validate %PDF- header, %%EOF trailer, decompress FlateDecode streams, count /Type /Page, check (??)."""
    issues: list[str] = []
    if not pdf_bytes.startswith(b"%PDF-1."):
        issues.append("PDF missing '%PDF-1.' header")
    if b"%%EOF" not in pdf_bytes[-1024:]:
        issues.append("PDF missing '%%EOF' trailer")

    stream_re = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
    non_stream_parts: list[bytes] = []
    last_end = 0
    decompressed_texts: list[str] = []
    for m in stream_re.finditer(pdf_bytes):
        non_stream_parts.append(pdf_bytes[last_end : m.start()])
        last_end = m.end()
        raw_stream = m.group(1)
        try:
            dec = zlib.decompress(raw_stream)
            decompressed_texts.append(dec.decode("latin-1", errors="replace"))
        except zlib.error:
            decompressed_texts.append(raw_stream.decode("latin-1", errors="replace"))
    non_stream_parts.append(pdf_bytes[last_end:])
    non_stream_text = b"".join(non_stream_parts).decode("latin-1", errors="replace")

    page_pat = re.compile(r"/Type\s*/Page(?![A-Za-z])")
    page_count = len(page_pat.findall(non_stream_text))
    for dec_txt in decompressed_texts:
        page_count += len(page_pat.findall(dec_txt))

    has_unresolved_qq = False
    for txt in [*decompressed_texts, non_stream_text]:
        for tok in _extract_pdf_bt_text_tokens(txt):
            if "??" in tok:
                has_unresolved_qq = True
                break
        if has_unresolved_qq:
            break

    return page_count, has_unresolved_qq, issues


def _validate_single_latex_doc(
    root: Path,
    doc_rel: str,
    *,
    strict: bool = False,
    recompile: bool = False,
) -> tuple[list[str], list[str], str]:
    missing: list[str] = []
    issues: list[str] = []
    req = [
        f"{doc_rel}/main.tex",
        f"{doc_rel}/main.pdf",
        f"{doc_rel}/main.log",
        f"{doc_rel}/main.aux",
    ]
    if strict:
        req.extend([f"{doc_rel}/main.bbl", f"{doc_rel}/main.blg"])

    ok, m_list = require_paths(root, req)
    if not ok:
        missing.extend(m_list)

    doc_dir = root / doc_rel
    bib_files = list(doc_dir.glob("*.bib")) if doc_dir.exists() else []
    if doc_dir.exists() and not bib_files:
        missing.append(f"{doc_rel}/*.bib")

    if missing:
        return missing, issues, ""

    log_text = (doc_dir / "main.log").read_text(encoding="utf-8", errors="replace")
    for pat, desc in LOG_FAIL_PATTERNS:
        if pat.search(log_text):
            issues.append(f"{doc_rel}/main.log: {desc}")

    pdf_path = doc_dir / "main.pdf"
    pdf_bytes = pdf_path.read_bytes()
    actual_size = len(pdf_bytes)

    m_out = re.search(r"Output written on .*main\.pdf \((\d+) pages?, (\d+) bytes\)", log_text)
    if not m_out:
        issues.append(f"{doc_rel}/main.log missing 'Output written on ...main.pdf (<P> pages, <B> bytes)'")
        log_pages = -1
    else:
        log_pages = int(m_out.group(1))
        log_bytes = int(m_out.group(2))
        if log_bytes != actual_size:
            issues.append(
                f"{doc_rel}/main.pdf size mismatch: main.log reports {log_bytes} bytes, disk has {actual_size} bytes"
            )

    blg_path = doc_dir / "main.blg"
    if blg_path.exists() and blg_path.stat().st_size > 0:
        blg_text = blg_path.read_text(encoding="utf-8", errors="replace")
        for pat, desc in BLG_FAIL_PATTERNS:
            if pat.search(blg_text):
                issues.append(f"{doc_rel}/main.blg: {desc}")

    aux_text = (doc_dir / "main.aux").read_text(encoding="utf-8", errors="replace")
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\citation\{([^}]*)\}", aux_text):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited_keys.add(ks)

    bibcites = set(re.findall(r"\\bibcite\{([^}]+)\}", aux_text))
    missing_bibcites = sorted(cited_keys - bibcites)
    if missing_bibcites:
        issues.append(f"{doc_rel}/main.aux: citations missing \\bibcite: {', '.join(missing_bibcites[:5])}")

    bbl_path = doc_dir / "main.bbl"
    if bbl_path.exists() and bbl_path.stat().st_size > 0:
        bbl_text = bbl_path.read_text(encoding="utf-8", errors="replace")
        bibitems = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", bbl_text))
        missing_bibitems = sorted(cited_keys - bibitems)
        if missing_bibitems:
            issues.append(f"{doc_rel}/main.bbl: citations missing \\bibitem: {', '.join(missing_bibitems[:5])}")

    full_tex = _collect_tex_recursive(doc_dir / "main.tex")
    newlabels = set(re.findall(r"\\newlabel\{([^}]+)\}", aux_text))
    ref_keys: set[str] = set()
    for m in re.finditer(r"\\(?:ref|Cref|cref|eqref|autoref)\{([^}]+)\}", full_tex):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                ref_keys.add(ks)
    unresolved_refs = sorted(ref_keys - newlabels)
    if unresolved_refs:
        issues.append(f"{doc_rel}/main.tex: unresolved labels not in .aux: {', '.join(unresolved_refs[:5])}")

    # Check \includegraphics targets (supporting \graphicspath and dotted stems without extension)
    gpaths = [doc_dir]
    for gm in re.finditer(r"\\graphicspath\{((?:\{[^}]+\})+)\}", full_tex):
        for gdir in re.findall(r"\{([^}]+)\}", gm.group(1)):
            gpaths.append(doc_dir / gdir.strip())
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full_tex):
        fig_ref = m.group(1).strip()
        cand_paths: list[Path] = []
        for base in gpaths:
            cand_paths.append(base / fig_ref)
            if Path(fig_ref).suffix.lower() not in KNOWN_FIG_EXTS:
                cand_paths.extend(base / f"{fig_ref}{ext}" for ext in (".pdf", ".png", ".jpg", ".jpeg", ".eps"))
        found = next((p for p in cand_paths if p.exists() and p.is_file() and p.stat().st_size > 0), None)
        if found is None:
            issues.append(f"{doc_rel}/main.tex: missing \\includegraphics asset '{fig_ref}'")
        elif found.suffix.lower() == ".pdf" and not found.read_bytes()[:8].startswith(b"%PDF-"):
            issues.append(f"{doc_rel}/main.tex: invalid PDF header in figure '{fig_ref}'")

    # Pure-Python PDF check
    pdf_pages, has_qq, pdf_issues = _inspect_pdf_pure_python(pdf_bytes)
    issues.extend(f"{doc_rel}/main.pdf: {pi}" for pi in pdf_issues)
    if log_pages > 0 and pdf_pages != log_pages:
        issues.append(
            f"{doc_rel}/main.pdf: page count mismatch (main.log={log_pages}, PDF /Type /Page={pdf_pages})"
        )
    if has_qq:
        issues.append(f"{doc_rel}/main.pdf: found '(??)' unresolved reference token in PDF stream")

    # Corrupted tab escapes across all .tex files under doc_dir
    for tex_p in doc_dir.rglob("*.tex"):
        t_content = tex_p.read_text(encoding="utf-8", errors="replace")
        bad_tabs = find_corrupted_tab_escapes(t_content)
        if bad_tabs:
            issues.append(f"{tex_p.relative_to(root).as_posix()}: corrupted tab escapes {bad_tabs}")

    # Optional --recompile
    if recompile and shutil.which("pdflatex") and shutil.which("bibtex"):
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_doc = Path(tmp_str) / "doc"
            shutil.copytree(doc_dir, tmp_doc)
            for sibling in ("figures", "tables", "audit"):
                sib_src = root / "deliverables_unified" / sibling
                if sib_src.exists():
                    shutil.copytree(sib_src, Path(tmp_str) / sibling)
            for cmd in (
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                ["bibtex", "main"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
            ):
                rc, _, err, _ = run_subprocess_check(cmd, cwd=tmp_doc, timeout=120)
                if rc != 0:
                    issues.append(f"{doc_rel}: recompile '{' '.join(cmd)}' failed (exit={rc}): {err[:200]}")
                    break

    summary = f"{doc_rel}/main.pdf ({log_pages} pages, {actual_size} bytes)"
    return [], issues, summary


def check_t3_1_latex_and_pdf_integrity(
    root: Path, strict: bool = False, recompile: bool = False
) -> CheckResult:
    """T3.1: Validate LaTeX logs, BibTeX, cross-refs, graphics, and PDF integrity for paper & thesis."""
    t0 = time.monotonic()
    check_id = "T3.1_latex_and_pdf_integrity"

    all_missing: list[str] = []
    all_issues: list[str] = []
    summaries: list[str] = []
    for doc_rel in ("deliverables_unified/paper", "deliverables_unified/thesis"):
        m, iss, summ = _validate_single_latex_doc(root, doc_rel, strict=strict, recompile=recompile)
        all_missing.extend(m)
        all_issues.extend(iss)
        if summ:
            summaries.append(summ)

    if all_missing:
        return make_missing_result(
            check_id,
            3,
            all_missing,
            elapsed_sec=time.monotonic() - t0,
            extra_details=all_issues,
        )

    for glob_pat in ("deliverables_unified/tables/*.tex", "deliverables_unified/audit/*.md", "deliverables_unified/blueprint/*.md"):
        for p in root.glob(glob_pat):
            bad_tabs = find_corrupted_tab_escapes(p.read_text(encoding="utf-8", errors="replace"))
            if bad_tabs:
                all_issues.append(f"{p.relative_to(root).as_posix()}: corrupted tab escapes {bad_tabs}")

    elapsed = time.monotonic() - t0
    if all_issues:
        return CheckResult(
            check_id=check_id,
            tier=3,
            status="FAIL",
            summary=f"LaTeX/PDF integrity failed ({len(all_issues)} issue(s))",
            details=all_issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=3,
        status="PASS",
        summary="LaTeX, BibTeX, cross-refs, figures, and PDF integrity verified: " + "; ".join(summaries),
        elapsed_sec=elapsed,
    )


def _enclosing_heading_is_quarantine(text: str, pos: int) -> bool:
    before = text[:pos]
    headings: list[tuple[int, str]] = []
    for m in re.finditer(r"\\(?:chapter|section|subsection|subsubsection|paragraph)\*?\{([^}]+)\}", before):
        headings.append((m.start(), m.group(1)))
    for m in re.finditer(r"^#{1,4}\s+(.+)$", before, re.MULTILINE):
        headings.append((m.start(), m.group(1)))
    if not headings:
        return False
    headings.sort(key=lambda x: x[0])
    _, last_title = headings[-1]
    return bool(QUARANTINE_HEADING_RE.search(last_title))


def _table_env_non_tabular_context(text: str, tab_start: int, tab_end: int) -> str:
    """Extract caption/context around a tabular, including bottom captions inside \\begin{table}...\\end{table}."""
    before = text[:tab_start]
    tbl_open = before.rfind("\\begin{table")
    tbl_close_before = before.rfind("\\end{table")
    if tbl_open > tbl_close_before:
        after_end = text.find("\\end{table}", tab_end)
        if after_end != -1:
            return text[tbl_open:tab_start] + "\n" + text[tab_end : after_end + len("\\end{table}")]
    return text[max(0, tab_start - 400) : tab_start] + "\n" + text[tab_end : min(len(text), tab_end + 400)]


def _is_in_quarantine_context(text: str, start: int, end: int) -> bool:
    win_start = max(0, start - 350)
    win_end = min(len(text), end + 350)
    window = text[win_start:win_end]
    if QUARANTINE_KEYWORDS.search(window):
        return True
    if _enclosing_heading_is_quarantine(text, start):
        return True
    return False


def _in_abstract_or_results_table(text: str, pos: int) -> bool:
    before = text[:pos]
    abs_open = before.rfind("\\begin{abstract}")
    abs_close = before.rfind("\\end{abstract}")
    if abs_open > abs_close:
        return True
    tab_open = before.rfind("\\begin{tabular")
    tab_close = before.rfind("\\end{tabular")
    if tab_open > tab_close:
        end_m = re.search(r"\\end\{tabular[x*]?\}", text[pos:])
        tab_end = pos + end_m.end() if end_m else min(len(text), pos + 400)
        ctx = _table_env_non_tabular_context(text, tab_open, tab_end)
        if not TABLE_EXCLUDE_CAPTION_RE.search(ctx):
            return True
    return False


def check_t3_2_legacy_myth_quarantine(root: Path, strict: bool = False) -> CheckResult:
    """T3.2: Context-aware legacy-myth check across blueprint, paper, thesis, and tables."""
    t0 = time.monotonic()
    check_id = "T3.2_legacy_myth_quarantine"

    req = [
        "deliverables_unified/blueprint/PAPER_BLUEPRINT.md",
        "deliverables_unified/paper/main.tex",
        "deliverables_unified/thesis/main.tex",
    ]
    ok, missing = require_paths(root, req)
    if not ok:
        return make_missing_result(check_id, 3, missing, elapsed_sec=time.monotonic() - t0)

    target_files: list[Path] = []
    for sub in ("blueprint", "paper", "thesis", "tables"):
        sub_dir = root / "deliverables_unified" / sub
        if sub_dir.exists():
            for ext in ("*.md", "*.tex"):
                target_files.extend(sorted(sub_dir.rglob(ext)))

    violations: list[str] = []
    for fpath in target_files:
        rel = fpath.relative_to(root).as_posix()
        raw = fpath.read_text(encoding="utf-8", errors="replace")
        text = strip_latex_comments(raw) if fpath.suffix == ".tex" else raw
        for label, pat in [*LEGACY_MYTH_PATTERNS, ("RNA-FM active claim", RNA_FM_ACTIVE_CLAIM_RE)]:
            for m in pat.finditer(text):
                if label == "RNA-FM active claim":
                    # Exempt ONLY when contrastive/negating phrase directly modifies RNA-FM itself
                    sent_start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start()), 0)
                    rna_m = re.search(r"\bRNA-FM\b", text[m.start() : m.end()], re.IGNORECASE)
                    abs_rna_pos = m.start() + (rna_m.start() if rna_m else 0)
                    pre_rna = text[max(sent_start, abs_rna_pos - 40) : abs_rna_pos].lower()
                    if re.search(
                        r"\b(?:unlike|in\s+contrast\s+to|contrast\s+(?:to|with)|compared\s+(?:to|with)|rather\s+than|instead\s+of|without|not|never)\s+(?:the\s+|a\s+|an\s+)?$",
                        pre_rna,
                    ):
                        continue
                in_quarantine = _is_in_quarantine_context(text, m.start(), m.end())
                in_protected_zone = _in_abstract_or_results_table(text, m.start())
                if not in_quarantine or in_protected_zone:
                    line_no = text[: m.start()].count("\n") + 1
                    reason = "inside Abstract/Results table" if in_protected_zone else "outside quarantine/discrepancy context"
                    violations.append(f"{rel}:{line_no}: unquarantined legacy myth '{label}' ({reason})")

    elapsed = time.monotonic() - t0
    if violations:
        return CheckResult(
            check_id=check_id,
            tier=3,
            status="FAIL",
            summary=f"Legacy myth quarantine check failed ({len(violations)} violation(s))",
            details=violations,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=3,
        status="PASS",
        summary=f"Legacy myth quarantine verified across {len(target_files)} deliverable files",
        elapsed_sec=elapsed,
    )


def _resolve_json_key(data: Any, dot_path: str) -> Any:
    """Resolve dot-separated path into JSON, supporting dict keys that themselves contain dots."""

    def _walk(cur: Any, rem: str) -> tuple[bool, Any]:
        if rem == "":
            return True, cur
        if isinstance(cur, dict):
            if rem in cur:
                return True, cur[rem]
            dot_positions = [i for i, ch in enumerate(rem) if ch == "."]
            for pos in reversed(dot_positions):
                head, tail = rem[:pos], rem[pos + 1 :]
                if head in cur:
                    ok, val = _walk(cur[head], tail)
                    if ok:
                        return True, val
            return False, None
        if isinstance(cur, list):
            parts = rem.split(".", 1)
            idx_str = parts[0]
            tail = parts[1] if len(parts) > 1 else ""
            if idx_str.isdigit() and int(idx_str) < len(cur):
                return _walk(cur[int(idx_str)], tail)
            return False, None
        return False, None

    ok, val = _walk(data, dot_path)
    if not ok:
        raise KeyError(f"Key path '{dot_path}' not found in JSON")
    return val


def _resolve_tabular_key(df: pd.DataFrame, query: str) -> float:
    if "=" not in query and query in df.columns:
        if len(df) == 0:
            raise ValueError(f"Empty dataframe for column query '{query}'")
        val = float(df[query].iloc[0])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite tabular value {val} for query '{query}'")
        return val

    parts = dict(item.split("=", 1) for item in query.split(";") if "=" in item)
    sub = df
    if "filter" in parts and parts["filter"]:
        for cond in parts["filter"].split(","):
            col, val_str = cond.split("==", 1)
            col = col.strip()
            val_str = val_str.strip()
            sub = sub[sub[col].astype(str) == val_str]
    if len(sub) == 0:
        raise ValueError(f"Tabular query '{query}' matched 0 rows")

    if "row" in parts:
        sub = sub.iloc[[int(parts["row"])]]
    agg = parts.get("agg", "first").lower()
    col = parts.get("column", "")
    if agg == "count":
        res = float(len(sub))
    elif agg == "first":
        res = float(sub[col].iloc[0])
    elif agg == "mean":
        res = float(sub[col].astype(float).mean())
    elif agg == "sum":
        res = float(sub[col].astype(float).sum())
    elif agg == "roc_auc":
        res = float(roc_auc_score(sub["label"].astype(int), sub[col].astype(float)))
    elif agg == "aps":
        res = float(average_precision_score(sub["label"].astype(int), sub[col].astype(float)))
    else:
        raise ValueError(f"Unsupported tabular aggregation '{agg}' in '{query}'")

    if not math.isfinite(res):
        raise ValueError(f"Non-finite tabular result ({res}) for query '{query}'")
    return res


def _resolve_provenance_value(root: Path, source_rel: str, source_key: str) -> float:
    src_path = root / source_rel
    if not src_path.exists():
        raise FileNotFoundError(f"Missing source_artifact: {source_rel}")
    suf = src_path.suffix.lower()
    if suf == ".json":
        data = json.loads(src_path.read_text(encoding="utf-8"))
        raw = _resolve_json_key(data, source_key)
        if isinstance(raw, bool):
            raise ValueError(f"Boolean JSON value {raw!r} at '{source_key}' is not numeric")
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite JSON value {raw!r} at '{source_key}'")
        return val
    if suf == ".parquet":
        df = pd.read_parquet(src_path)
        return _resolve_tabular_key(df, source_key)
    if suf in (".csv", ".tsv"):
        sep = "\t" if suf == ".tsv" else ","
        df = pd.read_csv(src_path, sep=sep)
        return _resolve_tabular_key(df, source_key)
    raise ValueError(f"Unsupported source_artifact format '{suf}' for {source_rel}")


def _clean_latex_cell(cell: str) -> str:
    s = cell.strip()
    for _ in range(10):
        new_s = re.sub(r"\\(?:textbf|mathbf|texttt|emph|text|mathrm|num)\{([^{}]*)\}", r"\1", s)
        if new_s == s:
            break
        s = new_s
    s = re.sub(r"\\(?:cite|citep|citet|citeauthor|citeyear|ref|Cref|cref|eqref|autoref|label)\{[^}]*\}", "", s)
    s = s.replace("{,}", "")
    s = re.sub(r"\$\^\{[^}]*\}\$", "", s)
    s = s.replace("$", "")
    return s.strip()


def _extract_table_numbers(tex_text: str, *, strict: bool = False) -> list[tuple[str, float, int]]:
    """Extract numeric tokens (raw_str, float_val, decimal_places) from empirical results LaTeX tabulars."""
    clean = strip_latex_comments(tex_text)
    nums: list[tuple[str, float, int]] = []
    for m_tab in re.finditer(r"\\begin\{tabular[x*]?\}.*?\\end\{tabular[x*]?\}", clean, re.DOTALL):
        block = m_tab.group(0)
        ctx = _table_env_non_tabular_context(clean, m_tab.start(), m_tab.end())
        if NON_RESULT_TABLE_CAPTION_RE.search(ctx):
            continue
        for row in block.split("\\\\"):
            row_clean = _clean_latex_cell(row)
            if NON_METRIC_ROW_LABEL_RE.search(row_clean):
                continue
            for cell in row.split("&"):
                c = _clean_latex_cell(cell)
                # Strip p-value thresholds (e.g., p < 0.001, \le 0.001) and B = 2,000 annotations
                c_filtered = re.sub(
                    r"(?:(?:p\s*)?(?:<=|>=|<|>|\\leq?|\\geq?)\s*0\.0+[15]\b|\bB\s*=\s*\d+(?:,\d{3})*\b|\bB\s*=\s*\d+\b)",
                    " ",
                    c,
                    flags=re.IGNORECASE,
                )
                for nm in re.finditer(
                    r"(?<![A-Za-z0-9_.])([+-]?\d+(?:,\d{3})+|[+-]?\d+\.\d+|[+-]?\d{4,})(?![A-Za-z0-9_.])",
                    c_filtered,
                ):
                    raw_tok = nm.group(1)
                    norm_tok = raw_tok.replace(",", "")
                    val = float(norm_tok)
                    dp = len(norm_tok.split(".")[1]) if "." in norm_tok else 0
                    if dp == 0 and "," not in raw_tok and 1950 <= val <= 2035:
                        prefix_slice = c_filtered[max(0, nm.start() - 48) : nm.start()]
                        if not strict or re.search(
                            r"(?:Manakov|Klimentova|Agarwal|McGeary|TargetScan|Hejret|Helwak|Bartel|miRBind2?|miRBench|miRAW|DeepMirTar|miTAR|year)(?:\s+v?\d+(?:\.\d+)?)?(?:\s+et\s+al\.?,?)?\s*\(?\s*$",
                            prefix_slice,
                            re.IGNORECASE,
                        ):
                            continue
                    nums.append((raw_tok, val, dp))
    return nums


def check_t3_3_cross_artifact_consistency(root: Path, strict: bool = False) -> CheckResult:
    """T3.3: Verify EVIDENCE_PROVENANCE_MATRIX.csv against raw outputs and LaTeX tables."""
    t0 = time.monotonic()
    check_id = "T3.3_cross_artifact_numerical_consistency"

    req = [
        "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv",
        "deliverables_unified/blueprint/PAPER_BLUEPRINT.md",
        "deliverables_unified/paper/main.tex",
        "deliverables_unified/thesis/main.tex",
    ]
    ok, missing = require_paths(root, req)
    if not ok:
        return make_missing_result(check_id, 3, missing, elapsed_sec=time.monotonic() - t0)

    prov_path = root / "deliverables_unified/blueprint/EVIDENCE_PROVENANCE_MATRIX.csv"
    issues: list[str] = []
    provenance_values_by_deliv: dict[str, list[tuple[str, float, int]]] = {
        "blueprint": [],
        "paper": [],
        "thesis": [],
    }

    try:
        with prov_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as exc:
        return CheckResult(
            check_id=check_id,
            tier=3,
            status="FAIL",
            summary=f"Cannot parse EVIDENCE_PROVENANCE_MATRIX.csv: {exc}",
            elapsed_sec=time.monotonic() - t0,
        )

    if not rows:
        issues.append("EVIDENCE_PROVENANCE_MATRIX.csv has 0 rows")

    for row in rows:
        cid = row.get("claim_id", "<unknown>")
        src_art = (row.get("source_artifact") or "").strip()
        src_key = (row.get("source_key") or "").strip()
        rep_str = (row.get("reported_value") or "").strip()
        dp_str = (row.get("precision_dp") or "4").strip()
        deliv_str = (row.get("deliverable") or "").lower()

        if any(sec in src_art for sec in SECONDARY_NARRATIVES):
            issues.append(f"{cid}: source_artifact '{src_art}' relies on forbidden secondary summary narrative")
            continue

        try:
            rep_val = float(rep_str.replace(",", ""))
            dp = int(dp_str)
            if not math.isfinite(rep_val):
                raise ValueError("reported_value is non-finite")
            tol = max(1e-5, 0.5 * (10.0 ** (-dp))) if dp > 0 else 0.5
        except ValueError as exc:
            issues.append(f"{cid}: invalid numeric reported_value='{rep_str}' or precision_dp='{dp_str}': {exc}")
            continue

        try:
            raw_val = _resolve_provenance_value(root, src_art, src_key)
            if not (math.isfinite(rep_val) and math.isfinite(raw_val)):
                issues.append(f"{cid}: non-finite comparison (reported={rep_val}, raw={raw_val})")
            else:
                diff = abs(rep_val - raw_val)
                if diff > tol:
                    issues.append(
                        f"{cid}: reported={rep_val} != raw({src_art} :: {src_key})={raw_val} (diff={diff:.2e} > tol={tol:.2e})"
                    )
        except Exception as exc:
            issues.append(f"{cid}: failed to resolve {src_art} :: {src_key}: {exc}")

        for dname in ("blueprint", "paper", "thesis"):
            if dname in deliv_str or not deliv_str:
                provenance_values_by_deliv[dname].append((cid, rep_val, dp))

    doc_texts = {
        "paper": _collect_tex_recursive(root / "deliverables_unified/paper/main.tex"),
        "thesis": _collect_tex_recursive(root / "deliverables_unified/thesis/main.tex"),
        "blueprint": (root / "deliverables_unified/blueprint/PAPER_BLUEPRINT.md").read_text(
            encoding="utf-8", errors="replace"
        ),
    }

    for dname, claims in provenance_values_by_deliv.items():
        txt = _clean_latex_cell(doc_texts[dname])
        for cid, val, dp in claims:
            if dp == 0:
                iv = int(round(val))
                tok_plain = str(iv)
                tok_comma = f"{iv:,}"
                if tok_plain not in txt and tok_comma not in txt:
                    issues.append(f"{cid}: integer value {tok_comma} not found in {dname}")
            else:
                tok = f"{val:.{dp}f}"
                if tok not in txt:
                    issues.append(f"{cid}: formatted value {tok} not found in {dname}")

    all_prov_vals = [
        (val, dp)
        for claims in provenance_values_by_deliv.values()
        for (_, val, dp) in claims
    ]
    tables_dir = root / "deliverables_unified/tables"
    tex_table_sources: list[tuple[str, str]] = [
        ("paper/main.tex", doc_texts["paper"]),
        ("thesis/main.tex", doc_texts["thesis"]),
    ]
    if tables_dir.exists():
        for tp in sorted(tables_dir.glob("*.tex")):
            tex_table_sources.append((f"tables/{tp.name}", tp.read_text(encoding="utf-8", errors="replace")))

    if all_prov_vals:
        for src_label, ttext in tex_table_sources:
            extracted = _extract_table_numbers(ttext, strict=strict)
            for raw_tok, val, dp in extracted:
                if dp >= 3 or (dp == 0 and abs(val) >= 1000):
                    tol = max(1e-5, 0.5 * (10.0 ** (-dp))) if dp > 0 else 0.0
                    matched = any(abs(val - pv) <= tol for (pv, _) in all_prov_vals)
                    if not matched:
                        issues.append(
                            f"{src_label}: table number '{raw_tok}' has no matching entry (within {tol}) in EVIDENCE_PROVENANCE_MATRIX.csv"
                        )

    elapsed = time.monotonic() - t0
    if issues:
        return CheckResult(
            check_id=check_id,
            tier=3,
            status="FAIL",
            summary=f"Cross-artifact numerical consistency failed ({len(issues)} issue(s))",
            details=issues,
            elapsed_sec=elapsed,
        )
    return CheckResult(
        check_id=check_id,
        tier=3,
        status="PASS",
        summary=f"Verified {len(rows)} provenance claims against raw artifacts and LaTeX tables",
        elapsed_sec=elapsed,
    )


def run_tier3(root: Path, strict: bool = False, recompile: bool = False) -> list[CheckResult]:
    return [
        check_t3_1_latex_and_pdf_integrity(root, strict=strict, recompile=recompile),
        check_t3_2_legacy_myth_quarantine(root, strict=strict),
        check_t3_3_cross_artifact_consistency(root, strict=strict),
    ]
