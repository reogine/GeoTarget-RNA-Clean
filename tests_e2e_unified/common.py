"""Shared utilities, CheckResult schema, reporters, and parsers for tests_e2e_unified."""
from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


@dataclass
class CheckResult:
    """Structured result emitted by every Tier 1-4 verification check."""

    check_id: str
    tier: int
    status: str  # "PASS" | "FAIL"
    summary: str
    missing_target: bool = False
    details: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def make_missing_result(
    check_id: str,
    tier: int,
    missing_relpaths: Sequence[str],
    elapsed_sec: float = 0.0,
    extra_details: Sequence[str] = (),
) -> CheckResult:
    """Create a graceful FAIL result when required workspace targets are absent."""
    first = missing_relpaths[0]
    suffix = f" (+{len(missing_relpaths) - 1} more)" if len(missing_relpaths) > 1 else ""
    details = [f"Missing target: {p}" for p in missing_relpaths]
    details.extend(extra_details)
    return CheckResult(
        check_id=check_id,
        tier=tier,
        status="FAIL",
        summary=f"FAIL: missing target ({first}){suffix}",
        missing_target=True,
        details=details,
        elapsed_sec=elapsed_sec,
    )


def require_paths(
    root: Path,
    relpaths: Sequence[str],
    *,
    non_empty_files: bool = True,
) -> tuple[bool, list[str]]:
    """Verify that every relative path exists (and non-empty if file)."""
    missing: list[str] = []
    for rel in relpaths:
        p = root / rel
        if not p.exists():
            missing.append(rel)
        elif non_empty_files and p.is_file() and p.stat().st_size == 0:
            missing.append(f"{rel} (empty 0 bytes)")
    return (len(missing) == 0, missing)


def run_subprocess_check(
    cmd: list[str],
    cwd: Path,
    timeout: int = 120,
) -> tuple[int, str, str, float]:
    """Execute a subprocess and capture exit code, stdout, stderr, and elapsed seconds."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out, f"TIMEOUT after {timeout}s\n{err}", time.monotonic() - t0
    except OSError as exc:
        return 127, "", f"OSError: {exc}", time.monotonic() - t0


def normalize_rna(seq: object) -> str:
    """Normalize nucleic acid sequence: collapse all whitespace, uppercase, T->U."""
    if seq is None:
        return ""
    return re.sub(r"\s+", "", str(seq)).upper().replace("T", "U")


_MIRBASE_ID_RE = re.compile(
    r"^(?:[a-z]{3,4}-)?(?:mir|let)-[a-z0-9-]+(?:\*(?:-(?:5p|3p))?)?(?:\.\d+|\*)*$",
    re.IGNORECASE,
)
_NUC_SEQ_RE = re.compile(r"^[ACGTUN]+$")


def is_mirbase_id(val: object) -> bool:
    """Return True if val looks like a miRBase identifier (e.g. hsa-miR-21-5p, let-7a)."""
    if val is None:
        return False
    s = re.sub(r"\s+", "", str(val))
    if not s:
        return False
    return bool(_MIRBASE_ID_RE.match(s))


def canonicalize_mirna_id(val: object) -> str:
    """Canonicalize a miRNA identifier or raw sequence for overlap/leakage detection.

    For miRBase IDs (e.g. 'hsa-miR-21-5p', 'miR-21', 'hsa-let-7a*', 'hsa-miR-124-3p.1'),
    preserve letters without T->U corruption ('let' stays 'let'), strip optional
    species prefix (e.g. 'hsa-'), trailing '*' / '.N' sub-variant markers, and '-5p'/'-3p' arm suffix.
    For raw nucleotide sequences, collapse whitespace, uppercase, and T->U.
    """
    if val is None:
        return ""
    raw = re.sub(r"\s+", "", str(val))
    if not raw:
        return ""
    if _MIRBASE_ID_RE.match(raw):
        low = raw.lower()
        low = re.sub(r"^[a-z]{3,4}-(?=(?:mir|let)-)", "", low)
        low = re.sub(r"(?:\.\d+|\*)+$", "", low)
        low = re.sub(r"-(?:5p|3p)$", "", low)
        low = re.sub(r"(?:\.\d+|\*)+$", "", low)
        return low
    return raw.upper().replace("T", "U")


def extract_7mer_m8_seed(val: object) -> str | None:
    """Extract 7mer-m8 seed (positions 2..8, i.e. [1:8]) ONLY for raw nucleotide sequences."""
    if val is None:
        return None
    raw = re.sub(r"\s+", "", str(val)).upper()
    if len(raw) >= 8 and _NUC_SEQ_RE.match(raw):
        return raw.replace("T", "U")[1:8]
    return None


def normalize_refseq(ref: object) -> str:
    """Normalize RefSeq accession by uppercasing, stripping whitespace, and dropping .version suffix."""
    if ref is None:
        return ""
    s = re.sub(r"\s+", "", str(ref)).upper()
    return re.sub(r"\.\d+$", "", s)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin uniform Expected Calibration Error matching cleanroom_thesis_pipeline."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob_arr >= bins[i]) & (y_prob_arr <= bins[i + 1])
        else:
            mask = (y_prob_arr >= bins[i]) & (y_prob_arr < bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_true_arr[mask])) - float(np.mean(y_prob_arr[mask])))
    return float(ece)


def strip_latex_comments(text: str) -> str:
    """Strip unescaped % comments line-by-line while preserving escaped \\%."""
    out_lines: list[str] = []
    for line in text.splitlines():
        m = re.search(r"(?<!\\)%", line)
        if m:
            out_lines.append(line[: m.start()])
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def find_corrupted_tab_escapes(text: str) -> list[str]:
    """Detect literal tab characters caused by unescaped \\t in LaTeX strings."""
    hits: list[str] = []
    patterns = [
        ("\text{", "literal <TAB>ext{"),
        ("\textit{", "literal <TAB>extit{"),
        ("\textsc{", "literal <TAB>extsc{"),
        ("\textrm{", "literal <TAB>extrm{"),
        ("\textbf{", "literal <TAB>extbf{"),
        ("\texttt{", "literal <TAB>exttt{"),
        ("\tau", "literal <TAB>au"),
        ("\theta", "literal <TAB>heta"),
        ("\times", "literal <TAB>imes"),
    ]
    for pat, label in patterns:
        if pat in text:
            hits.append(label)
    return hits


def parse_bibtex_entries(bib_text: str) -> list[dict[str, str]]:
    """Parse BibTeX entries into dicts with _type, _key, and lowercased field values."""
    entries: list[dict[str, str]] = []
    idx = 0
    n = len(bib_text)
    while idx < n:
        at = bib_text.find("@", idx)
        if at == -1:
            break
        m_head = re.match(r"@([A-Za-z]+)\s*([({])\s*([^,\s(){}]+)\s*,", bib_text[at:])
        if not m_head:
            idx = at + 1
            continue
        entry_type = m_head.group(1).lower()
        open_ch = m_head.group(2)
        close_ch = ")" if open_ch == "(" else "}"
        entry_key = m_head.group(3).strip()
        if entry_type in {"comment", "preamble", "string"}:
            idx = at + m_head.end()
            continue

        pos = at + m_head.end()
        depth = 1
        body_start = pos
        while pos < n and depth > 0:
            ch = bib_text[pos]
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
            pos += 1
        body = bib_text[body_start : pos - 1]
        idx = pos

        fields: dict[str, str] = {"_type": entry_type, "_key": entry_key}
        f_idx = 0
        m_len = len(body)
        while f_idx < m_len:
            m_field = re.search(r"([A-Za-z0-9_-]+)\s*=\s*", body[f_idx:])
            if not m_field:
                break
            fname = m_field.group(1).lower()
            v_start = f_idx + m_field.end()
            while v_start < m_len and body[v_start].isspace():
                v_start += 1
            if v_start >= m_len:
                break
            ch = body[v_start]
            if ch == "{":
                bdepth = 1
                p = v_start + 1
                while p < m_len and bdepth > 0:
                    if body[p] == "{":
                        bdepth += 1
                    elif body[p] == "}":
                        bdepth -= 1
                    p += 1
                val = body[v_start + 1 : p - 1].strip()
                f_idx = p
            elif ch == '"':
                p = v_start + 1
                while p < m_len:
                    if body[p] == '"' and body[p - 1] != "\\":
                        break
                    p += 1
                val = body[v_start + 1 : p].strip()
                f_idx = p + 1
            else:
                comma = body.find(",", v_start)
                if comma == -1:
                    val = body[v_start:].strip()
                    f_idx = m_len
                else:
                    val = body[v_start:comma].strip()
                    f_idx = comma + 1
            fields[fname] = re.sub(r"\s+", " ", val)
        entries.append(fields)
    return entries


def build_summary(results: Iterable[CheckResult]) -> dict[str, int]:
    res_list = list(results)
    passed = sum(1 for r in res_list if r.status == "PASS")
    failed = sum(1 for r in res_list if r.status != "PASS")
    missing_targets = sum(1 for r in res_list if r.missing_target)
    return {
        "total": len(res_list),
        "passed": passed,
        "failed": failed,
        "missing_targets": missing_targets,
    }


def format_json_report(results: list[CheckResult], root: Path, strict: bool) -> str:
    payload = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": str(root),
        "strict": strict,
        "summary": build_summary(results),
        "results": [r.to_dict() for r in results],
    }
    return json.dumps(payload, indent=2)


def format_text_report(results: list[CheckResult], root: Path, strict: bool) -> str:
    summary = build_summary(results)
    lines = [
        "=" * 80,
        f"E2E VERIFICATION SUITE REPORT (root={root}, strict={strict})",
        "=" * 80,
    ]
    for r in results:
        lines.append(f"[{r.status}] Tier {r.tier} | {r.check_id}: {r.summary} ({r.elapsed_sec:.2f}s)")
        for d in r.details[:12]:
            lines.append(f"    - {d}")
        if len(r.details) > 12:
            lines.append(f"    - ... (+{len(r.details) - 12} more)")
    lines.append("-" * 80)
    lines.append(
        f"SUMMARY: {summary['passed']}/{summary['total']} PASS, "
        f"{summary['failed']} FAIL (missing_targets={summary['missing_targets']})"
    )
    lines.append("=" * 80)
    return "\n".join(lines)
