"""Step 1a: format loaders (PDF, DOCX, Markdown/TXT, FHIR/JSON) -> normalised text."""
from __future__ import annotations

import io
import json
from pathlib import PurePosixPath

from ..models import Document


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)


def _docx(data: bytes) -> str:
    import docx
    d = docx.Document(io.BytesIO(data))
    out: list[str] = []
    for p in d.paragraphs:
        if not p.text.strip():
            continue
        style = (p.style.name or "").lower()
        out.append(f"# {p.text}" if style.startswith("heading") or style == "title" else p.text)
    for t in d.tables:
        for row in t.rows:
            out.append("| " + " | ".join(c.text.strip() for c in row.cells))
    return "\n".join(out)


def fhir_to_narrative(obj: dict) -> str:
    """Flatten FHIR MedicationKnowledge resources into declarative sentences (same extractor path)."""
    lines: list[str] = []

    def walk(res: dict) -> None:
        if res.get("resourceType") == "Bundle":
            for e in res.get("entry", []):
                walk(e.get("resource", {}))
            return
        if res.get("resourceType") != "MedicationKnowledge":
            return
        coding = (res.get("code", {}).get("coding") or [{}])[0]
        name = coding.get("display", "")
        lines.append(f"# FHIR MedicationKnowledge {res.get('id', '')}")
        for c in res.get("contraindication", []):
            if name and c.get("display"):
                lines.append(f"{name} is contraindicated with {c['display']}.")
        for g in res.get("indicationGuideline", []):
            if g.get("text"):
                lines.append(g["text"])
        for r in res.get("relatedMedicationKnowledge", []):
            t = (r.get("type", {}).get("text") or "").lower()
            if t == "inhibits" and name and r.get("reference"):
                lines.append(f"{name} inhibits {r['reference']}.")
    walk(obj)
    return "\n".join(lines)


def load_document(name: str, data: bytes, tenant: str) -> Document:
    ext = PurePosixPath(name).suffix.lower()
    if ext == ".pdf":
        text = _pdf(data)
    elif ext == ".docx":
        text = _docx(data)
    elif ext == ".json":
        text = fhir_to_narrative(json.loads(data.decode("utf-8")))
    elif ext in {".md", ".txt", ".csv"}:
        text = data.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported document type: {name}")
    doc_id = PurePosixPath(name).stem
    return Document(doc_id=doc_id, tenant=tenant, text=text, source=name)
