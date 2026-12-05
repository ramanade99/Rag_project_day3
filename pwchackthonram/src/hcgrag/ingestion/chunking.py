"""Step 2: entity-aware semantic chunking (500-token segments, 50-token overlap).

* Sections are split on Markdown headers; the header is repeated in every chunk of its section.
* Sentences are never cut; markdown tables and WARNING boxes are atomic blocks (keeps dosage tables
  together with their contraindication footnotes).
* Overlap is carried as whole trailing sentences (>= overlap tokens when available).
* Each chunk keeps pointers to the canonical entity ids it mentions (chunk -> entity); the graph build
  fills the reverse pointers (entity -> chunk).
"""
from __future__ import annotations

import re

from ..models import Chunk, Document
from ..tokenization import count_tokens, truncate_to_tokens
from .entities import EntityResolver

HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _blocks(lines: list[str]) -> list[str]:
    """Group a section body into atomic blocks: tables, warning paragraphs, sentences."""
    blocks: list[str] = []
    buf: list[str] = []
    for line in lines:
        if line.startswith("|"):
            buf.append(line)
            continue
        if buf:
            blocks.append("\n".join(buf))
            buf = []
        if not line.strip():
            continue
        if line.upper().startswith(("WARNING", "CAUTION", "TABLE FOOTNOTE")):
            blocks.append(line.strip())
        else:
            blocks.extend(s for s in SENT_SPLIT.split(line.strip()) if s)
    if buf:
        blocks.append("\n".join(buf))
    # attach a footnote/warning directly after a table to that table (never split them)
    merged: list[str] = []
    for b in blocks:
        if merged and merged[-1].startswith("|") and b.lower().startswith(("table footnote", "note")):
            merged[-1] += "\n" + b
        else:
            merged.append(b)
    return merged


def _sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    title, body = "", []
    for line in text.splitlines():
        m = HEADER_RE.match(line)
        if m:
            if body or title:
                sections.append((title, body))
            title, body = m.group(2).strip(), []
        else:
            body.append(line)
    sections.append((title, body))
    return [(t, b) for t, b in sections if t or any(x.strip() for x in b)]


def chunk_document(doc: Document, resolver: EntityResolver, size: int = 500, overlap: int = 50) -> list[Chunk]:
    chunks: list[Chunk] = []
    pos = 0
    for title, body in _sections(doc.text):
        header = f"# {title}\n" if title else ""
        budget = max(32, size - count_tokens(header))
        blocks = _blocks(body)
        cur: list[str] = []
        cur_tokens = 0

        def flush(carry_overlap: bool) -> list[str]:
            nonlocal pos
            if not cur:
                return []
            text = header + "\n".join(cur)
            ents = sorted({m.entity_id for m in resolver.find_mentions(text)})
            chunks.append(Chunk(f"{doc.doc_id}#c{pos:03d}", doc.doc_id, doc.tenant, title, text,
                                count_tokens(text), ents, pos))
            pos += 1
            if not carry_overlap or overlap <= 0:
                return []
            tail: list[str] = []
            n = 0
            for b in reversed(cur):
                if n >= overlap:
                    break
                tail.insert(0, b)
                n += count_tokens(b)
            return tail if n <= budget // 2 else tail[-1:]

        for b in blocks:
            bt = count_tokens(b)
            if bt > budget:  # oversized atomic block (huge table): hard-split by tokens as last resort
                if cur:
                    cur = flush(False)
                    cur_tokens = 0
                rest = b
                while rest:
                    piece = truncate_to_tokens(rest, budget)
                    cur = [piece]
                    flush(False)
                    cur = []
                    rest = rest[len(piece):].lstrip()
                cur_tokens = 0
                continue
            if cur_tokens + bt > budget and cur:
                cur = flush(True)
                cur_tokens = sum(count_tokens(x) for x in cur)
            cur.append(b)
            cur_tokens += bt
        flush(False)
    return chunks
