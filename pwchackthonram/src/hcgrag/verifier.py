"""Groundedness verification: every claim must cite evidence that exists in the retrieved subgraph and be
lexically/numerically supported by it. This is a deterministic *proxy* for NLI-based faithfulness (see README)."""
from __future__ import annotations

import re

CITE = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")
STOP = set("a an the of in on to for with by and or is are be as at from that this it its under per".split())
NOTE_PREFIXES = ("note:", "**evidence", "evidence-grounded", "insufficient", "#", "summary:")


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9./-]*", s.lower()) if t not in STOP}


def split_claims(answer: str) -> list[str]:
    out = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip()
        if not line or line.lower().startswith(NOTE_PREFIXES) or line.startswith("**") or line.endswith(":"):
            continue
        out.append(line)
    return out


def verify_claim(claim: str, edges: list[dict], min_overlap: float = 0.6) -> dict:
    cites = CITE.findall(claim)
    by_id = {e["edge_id"]: e for e in edges}
    chunk_ids = {c for e in edges for c in e.get("chunk_ids", [])}
    if not cites:
        return {"claim": claim, "cited": False, "supported": False, "reason": "no citation"}
    vocab: set[str] = set()
    for doc, node in cites:
        if node in by_id:
            e = by_id[node]
            vocab |= _tokens(e["evidence"]) | _tokens(e["head_name"]) | _tokens(e["tail_name"]) | _tokens(e["relation"].replace("_", " "))
        elif node not in chunk_ids and not node.startswith(("comm", "hospital")):
            return {"claim": claim, "cited": True, "supported": False, "reason": f"citation {node} not in retrieved evidence"}
        else:
            vocab |= {t for e in edges for t in _tokens(e["evidence"])}
    body = CITE.sub("", claim)
    ct = _tokens(body)
    nums = {t for t in ct if any(ch.isdigit() for ch in t)}
    if nums and not nums <= vocab:
        return {"claim": claim, "cited": True, "supported": False, "reason": f"unsupported numbers {sorted(nums - vocab)}"}
    overlap = len(ct & vocab) / len(ct) if ct else 1.0
    ok = overlap >= min_overlap
    return {"claim": claim, "cited": True, "supported": ok, "overlap": round(overlap, 2),
            "reason": "" if ok else f"low evidence overlap {overlap:.2f}"}


def verify_answer(answer: str, edges: list[dict]) -> dict:
    claims = split_claims(answer)
    if not claims:
        return {"faithfulness": 1.0, "citation_coverage": 1.0, "claims": [], "unsupported": []}
    res = [verify_claim(c, edges) for c in claims]
    return {"faithfulness": sum(r["supported"] for r in res) / len(res),
            "citation_coverage": sum(r["cited"] for r in res) / len(res),
            "claims": res, "unsupported": [r for r in res if not r["supported"]]}
