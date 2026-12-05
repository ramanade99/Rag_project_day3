"""Step 1b: entity-relation triple extraction -> {head, relation, tail, provenance}.

Deterministic rule engine (cue lexicon over canonically-resolved mentions; runs offline at T=0) with an
optional LLM pass (temperature = settings.extraction_temperature, default 0.1) that is validated against
the same schema and entity resolver before anything is accepted.
"""
from __future__ import annotations

import json
import logging
import re

from ..models import Chunk, Triple
from .entities import EntityResolver, Mention

log = logging.getLogger(__name__)

# (cue regex, relation, prior weight). Head = nearest mention before the cue; tails = mentions after it.
CUES: list[tuple[re.Pattern, str, float]] = [(re.compile(p, re.I), r, w) for p, r, w in [
    (r"\bis contraindicated in patients with\b", "CONTRAINDICATED_IN", 1.0),
    (r"\bis contraindicated (?:with|in combination with)\b", "CONTRAINDICATED_WITH", 1.0),
    (r"\b(?:has a )?clinically significant interaction with\b|\binteracts with\b", "INTERACTS_WITH", 0.9),
    (r"\bincreases the exposure of\b|\braises the concentration of\b", "INCREASES_EXPOSURE_OF", 0.9),
    (r"\bincreases the risk of\b", "INCREASES_RISK_OF", 0.8),
    (r"\bis (?:a (?:strong|moderate) )?inhibitor of\b|\binhibits\b", "INHIBITS", 0.85),
    (r"\bis (?:primarily )?metaboli[sz]ed by\b", "METABOLIZED_BY", 0.8),
    (r"\brequires dose adjustment in patients with\b", "REQUIRES_DOSE_ADJUSTMENT_IN", 0.9),
    (r"\bis indicated for\b", "INDICATED_FOR", 0.6),
    (r"\brequires prior authorization under\b", "REQUIRES_PRIOR_AUTH", 0.95),
    (r"\brequires step therapy with\b", "REQUIRES_STEP_THERAPY", 0.9),
    (r"\bwaives step therapy for patients with\b", "WAIVES_STEP_THERAPY_FOR", 0.9),
    (r"\brequires a diagnosis of\b", "REQUIRES_DIAGNOSIS", 0.85),
    (r"\brequires monitoring with\b", "MONITORED_BY", 0.7),
    (r"\bis the preferred alternative to\b", "PREFERRED_ALTERNATIVE_TO", 0.7),
    (r"\bis governed by\b", "GOVERNED_BY", 0.6),
    (r"\brequires patient authorization under\b", "REQUIRES_AUTHORIZATION_UNDER", 0.8),
    (r"\brequires notification under\b", "REQUIRES_NOTIFICATION_UNDER", 0.8),
]]
CLAUSE_END = re.compile(r";|\.(?=\s|$)|\b(?:which|thereby|because|but)\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
TABLE_ALIAS = {"drug": "drug", "tier": "tier", "prior authorization": "pa"}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def extract_from_sentence(sent: str, resolver: EntityResolver, chunk: Chunk) -> list[Triple]:
    mentions = resolver.find_mentions(sent)
    if len(mentions) < 2:
        return []
    triples: list[Triple] = []
    for cue, rel, w in CUES:
        for m in cue.finditer(sent):
            before = [x for x in mentions if x.end <= m.start()]
            if not before:
                continue
            head = before[-1]
            rest = sent[m.end():]
            end = CLAUSE_END.search(rest)
            limit = m.end() + (end.start() if end else len(rest))
            tails = [x for x in mentions if x.start >= m.end() and x.end <= limit]
            for t in tails:
                if t.entity_id != head.entity_id:
                    triples.append(Triple(head.entity_id, rel, t.entity_id, chunk.chunk_id,
                                          chunk.doc_id, sent, w, chunk.tenant))
    return triples


def extract_from_table_row(cells: list[str], header: list[str], resolver: EntityResolver, chunk: Chunk) -> list[Triple]:
    cols = {TABLE_ALIAS.get(h.lower()): i for i, h in enumerate(header) if h.lower() in TABLE_ALIAS}
    if "drug" not in cols or len(cells) <= max(cols.values()):
        return []
    drug = resolver.resolve(cells[cols["drug"]])
    if not drug:
        return []
    dname = resolver.entities[drug].name
    out: list[Triple] = []
    if "tier" in cols:
        tier = resolver.resolve(cells[cols["tier"]])
        if tier:
            ev = f"{dname} is placed on {resolver.entities[tier].name} (formulary table)."
            out.append(Triple(drug, "IN_TIER", tier, chunk.chunk_id, chunk.doc_id, ev, 0.5, chunk.tenant))
    if "pa" in cols:
        pa = cells[cols["pa"]].strip()
        m = re.fullmatch(r"(?:PA|POL)-[A-Z0-9-]+", pa)
        if m:
            ev = f"{dname} requires prior authorization under {pa} (formulary table)."
            out.append(Triple(drug, "REQUIRES_PRIOR_AUTH", f"POLICY:{pa}", chunk.chunk_id, chunk.doc_id, ev, 0.95, chunk.tenant))
    return out


def extract_triples(chunk: Chunk, resolver: EntityResolver) -> list[Triple]:
    triples: list[Triple] = []
    header: list[str] | None = None
    for line in chunk.text.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("| ").split("|")]
            if header is None:
                header = cells
            else:
                triples.extend(extract_from_table_row(cells, header, resolver, chunk))
            continue
        header = None
        if line.startswith("#"):
            continue
        for sent in _sentences(line):
            triples.extend(extract_from_sentence(sent, resolver, chunk))
    # ensure endpoints exist (policy / CPT nodes are created tenant-locally)
    return triples


def llm_extract(chunk: Chunk, resolver: EntityResolver, llm, temperature: float) -> list[Triple]:
    """Optional LLM triple extraction. Output is JSON-validated and entity-resolved; invalid items are dropped."""
    from langchain_core.messages import HumanMessage, SystemMessage
    allowed = sorted({c[1] for c in CUES} | {"IN_TIER"})
    sys = ("Extract healthcare knowledge-graph triples from the text. Respond ONLY with JSON: "
           '[{"head":str,"relation":str,"tail":str,"evidence":str}]. '
           f"relation must be one of {allowed}. Use only facts explicitly stated.")
    try:
        msg = llm.invoke([SystemMessage(content=sys), HumanMessage(content=chunk.text)], temperature=temperature)
        items = json.loads(re.search(r"\[.*\]", msg.content, re.S).group(0))
    except Exception as exc:
        log.warning("LLM extraction failed for %s: %s", chunk.chunk_id, exc)
        return []
    out = []
    for it in items:
        h, t = resolver.resolve(str(it.get("head", ""))), resolver.resolve(str(it.get("tail", "")))
        if h and t and it.get("relation") in allowed and it.get("evidence", "") in chunk.text:
            out.append(Triple(h, it["relation"], t, chunk.chunk_id, chunk.doc_id, it["evidence"], 0.8, chunk.tenant))
    return out
