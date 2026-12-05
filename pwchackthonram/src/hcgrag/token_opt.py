"""Token Optimisation Engine: context rendering with pruning/dedup, and exact token-reduction accounting.

Mechanisms: (1) subgraph pruning + top-K edge filtering + duplicate-evidence removal (here),
(2) Redis semantic + subgraph caching (storage/cache.py), (3) AST code-graph index (scripts/codegraph.py).
Reduction % = 1 - injected_tokens / baseline_tokens, where baseline = what a naive GraphRAG would put in the
prompt: every raw edge within the hop radius (unpruned) plus the full text of every parent chunk.
"""
from __future__ import annotations

from .tokenization import count_tokens


def render_context(sub: dict, max_edges: int = 15, max_chunk_fallback: int = 2) -> tuple[str, list[dict]]:
    """Compact, de-duplicated evidence block. Returns (text, used_edges). Falls back to chunk text only
    if the graph produced nothing."""
    used, seen = [], set()
    for e in sub["edges"]:
        key = e["evidence"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        used.append(e)
        if len(used) >= max_edges:
            break
    lines = [f"[Source: {e['doc_id']} | {e['edge_id']}] {e['evidence']}" for e in used]
    if not lines and sub.get("chunks"):
        for c in sub["chunks"][:max_chunk_fallback]:
            lines.append(f"[Source: {c['doc_id']} | {c['chunk_id']}] {c['text']}")
    if not lines and sub.get("community"):
        lines.append(f"[Source: community | {sub['community']['id']}] {sub['community']['summary']}")
    return "\n".join(lines), used


def accounting(sub: dict, context_text: str, system_prompt_tokens: int = 0, cache_hit: bool = False) -> dict:
    base = sub["stats"]["baseline_tokens"]
    injected = count_tokens(context_text)
    reduction = (1 - injected / base) if base else 0.0
    return {"baseline_context_tokens": base, "injected_context_tokens": 0 if cache_hit else injected,
            "pruning_reduction": round(max(0.0, reduction), 4),
            "effective_reduction": 1.0 if cache_hit else round(max(0.0, reduction), 4),
            "prompt_tokens": 0 if cache_hit else injected + system_prompt_tokens,
            "raw_edges": sub["stats"]["raw_edges"], "kept_edges": sub["stats"]["kept_edges"]}
