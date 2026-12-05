"""HIPAA / DISHA PHI detection and redaction (rule-based, deterministic, no network).

Covers the identifiers we can detect reliably with patterns. Free-text names are only caught when
introduced by a cue ("patient John Smith", "Mr. X"); a production deployment should add Azure AI
Language PII / Presidio as a second layer (see docs/SECURITY.md).
"""
from __future__ import annotations

import re

_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")),
    ("ABHA", re.compile(r"\b\d{2}-\d{4}-\d{4}-\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s-])?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{5}[\s-]?\d{5})(?!\w)")),
    ("MRN", re.compile(r"\b(?:MRN|Medical Record(?: Number| No\.?)?|UHID)\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I)),
    ("DOB", re.compile(r"\b(?:DOB|date of birth|born(?: on)?)\s*[:\-]?\s*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", re.I)),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("NAME", re.compile(rf"\b(?:[Pp]atient|[Mm]r\.?|[Mm]rs\.?|[Mm]s\.?|[Ss]mt\.?|[Ss]hri)\s+({_NAME})")),
]
_DOB_VALUE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def detect_phi(text: str) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    for label, pat in PATTERNS:
        for m in pat.finditer(text):
            hits.append((label, m.group(0)))
    return hits


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return (redacted_text, counts_by_type)."""
    counts: dict[str, int] = {}
    for label, pat in PATTERNS:
        def _sub(m: re.Match, label=label) -> str:
            counts[label] = counts.get(label, 0) + 1
            if label == "NAME":
                return m.group(0).replace(m.group(1), f"[REDACTED:{label}]")
            return f"[REDACTED:{label}]"
        text = pat.sub(_sub, text)
    return text, counts


def contains_phi(text: str) -> bool:
    return bool(detect_phi(text))
