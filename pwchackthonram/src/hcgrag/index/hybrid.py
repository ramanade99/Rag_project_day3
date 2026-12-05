"""Hybrid retrieval: dense entry points + canonical mentions -> RRF with graph centrality -> 1-3 hop traversal
-> per-seed top-K pruning -> evidence assembly. Relation-aware scoring boosts edges that match query intent."""
from __future__ import annotations

import re

import numpy as np

from ..tokenization import count_tokens
from .graph import Edge
from .knowledge_index import TenantIndex

INTENTS: list[tuple[re.Pattern, set[str]]] = [(re.compile(p, re.I), r) for p, r in [
    (r"prior auth|\bPA\b|authori[sz]ation|step therapy|approval|approve|exempt|waive",
     {"REQUIRES_PRIOR_AUTH", "REQUIRES_STEP_THERAPY", "WAIVES_STEP_THERAPY_FOR", "REQUIRES_DIAGNOSIS"}),
    (r"interact|co-?prescrib|together|combin|concomitant|with|both|alongside",
     {"INTERACTS_WITH", "CONTRAINDICATED_WITH", "INHIBITS", "METABOLIZED_BY", "INCREASES_EXPOSURE_OF", "INCREASES_RISK_OF"}),
    (r"dose|dosing|renal|kidney|ckd|egfr", {"REQUIRES_DOSE_ADJUSTMENT_IN", "CONTRAINDICATED_IN", "INCREASES_RISK_OF"}),
    (r"tier|formulary|cover", {"IN_TIER", "REQUIRES_PRIOR_AUTH"}),
    (r"bill|cpt|code|reimburs|claim|diagnosis", {"REQUIRES_DIAGNOSIS", "GOVERNED_BY", "MONITORED_BY"}),
    (r"hipaa|phi\b|disclos|breach|privacy|disha|notif|authoriz",
     {"REQUIRES_AUTHORIZATION_UNDER", "REQUIRES_NOTIFICATION_UNDER", "GOVERNED_BY"}),
    (r"indicat|used for|treat", {"INDICATED_FOR"}),
    (r"monitor|lab|test", {"MONITORED_BY"}),
    (r"alternative|instead|substitut|prefer", {"PREFERRED_ALTERNATIVE_TO"}),
]]


def intent_relations(query: str) -> set[str]:
    out: set[str] = set()
    for rx, rels in INTENTS:
        if rx.search(query):
            out |= rels
    return out


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def edge_dict(e: Edge, idx: TenantIndex, score: float = 0.0) -> dict:
    g = idx.graph
    cid, doc, ev = e.provenance[0] if e.provenance else ("", "unknown", "")
    return {"edge_id": e.edge_id, "head": e.head, "head_name": g.nodes[e.head].name, "relation": e.relation,
            "tail": e.tail, "tail_name": g.nodes[e.tail].name, "weight": round(e.weight, 3),
            "score": round(score, 4), "doc_id": doc, "chunk_id": cid, "evidence": ev,
            "chunk_ids": [p[0] for p in e.provenance]}


def retrieve(idx: TenantIndex, query: str, resolver, embedder, *, max_hops: int, top_k_edges: int,
             rrf_k: int, qvec: np.ndarray | None = None, forced_seeds: list[str] | None = None) -> dict:
    g = idx.graph
    qvec = embedder.embed_query(query) if qvec is None else qvec
    found = forced_seeds if forced_seeds is not None else [m.entity_id for m in resolver.find_mentions(query)]
    mentions = [m for m in found if m in g.nodes]
    mentions = list(dict.fromkeys(mentions))

    # entry points: dense entity search fused (RRF) with graph centrality rank
    dense = idx.entity_index.search(qvec, k=8)
    dense_rank = [i for i, s in dense]
    cent_rank = sorted(dense_rank, key=lambda i: -g.centrality.get(i, 0.0))
    fused = rrf_fuse([dense_rank, cent_rank], rrf_k)
    dense_top = [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])]
    extra = 1 if len(mentions) >= 2 else 3
    # Grounding rule: dense similarity alone is NOT trusted to pick seeds (an out-of-domain question can score
    # 0.74 against a real node). Dense matches only widen the search around entities the question names;
    # with no canonical mention the retriever returns no graph evidence and the answer abstains.
    sim = dict(dense)
    seeds = list(dict.fromkeys(mentions + [i for i in dense_top if sim.get(i, 0) >= 0.2][:extra]))[:6] if mentions else []

    rels = intent_relations(query)
    edges, st = g.traverse(seeds, max_hops, top_k_edges, prune=True)
    # bridge search looks one hop beyond the traversal radius (capped at 3) so 3-hop chains between named entities are found
    paths = g.paths_between(mentions, min(3, max_hops + 1)) if len(mentions) >= 2 else []
    path_ids = {e.edge_id for p in paths for e in p}
    HUBS = {"Condition", "Enzyme", "Outcome", "Concept"}
    reach = st["reach"]
    scored: dict[str, tuple[float, Edge]] = {}
    for e in edges:
        hop = min(h for _, h in reach[e.edge_id])
        s = e.weight * (0.6 ** (hop - 1)) * (1.5 if e.relation in rels else 1.0)
        s *= 1.0 + 0.5 * (e.head in mentions) + 0.5 * (e.tail in mentions)
        # hub seeds (conditions, enzymes...) fan out to unrelated drugs; keep only their path edges when
        # the question names several entities
        if len(mentions) >= 2 and e.edge_id not in path_ids and \
                all(g.nodes[sd].type in HUBS for sd, _ in reach[e.edge_id]):
            s *= 0.25
        scored[e.edge_id] = (s, e)
    for e in (x for p in paths for x in p):
        s = e.weight * 2.0
        if e.edge_id not in scored or scored[e.edge_id][0] < s:
            scored[e.edge_id] = (s, e)
    top = max((s for s, _ in scored.values()), default=0.0)
    # relative cutoff prunes off-intent noise only; edges whose relation matches the query intent always survive
    ordered = sorted((v for v in scored.values() if v[0] >= 0.4 * top or v[1].relation in rels), key=lambda x: (-x[0], x[1].edge_id))
    edge_dicts = [edge_dict(e, idx, s) for s, e in ordered]

    # chunk evidence: dense chunk rank fused with edge-support rank
    support: dict[str, float] = {}
    for d in edge_dicts[:top_k_edges]:
        for cid in d["chunk_ids"]:
            support[cid] = support.get(cid, 0.0) + d["score"]
    support_rank = [c for c, _ in sorted(support.items(), key=lambda x: -x[1])]
    chunk_dense = [c for c, s in idx.chunk_index.search(qvec, k=5)]
    cf = rrf_fuse([support_rank, chunk_dense], rrf_k)
    chunk_ids = [c for c, _ in sorted(cf.items(), key=lambda x: -x[1])][:4]
    chunks = [{"chunk_id": c, "doc_id": idx.chunks[c].doc_id, "section": idx.chunks[c].section,
               "text": idx.chunks[c].text} for c in chunk_ids if c in idx.chunks]

    community = None  # ungrounded community summaries are not citable evidence, so they are never injected

    # baseline for token accounting: naive GraphRAG sends every raw edge in the hop radius + full parent chunks
    raw = st.get("raw_edge_objs", [])
    raw_chunk_ids = {cid for e in raw for cid, _, _ in e.provenance}
    baseline_text = "\n".join(idx.chunks[c].text for c in raw_chunk_ids if c in idx.chunks) + "\n" + \
        "\n".join(f"{e.head} {e.relation} {e.tail} {p[2]}" for e in raw for p in e.provenance)
    return {"seeds": seeds, "seed_names": [g.nodes[s].name for s in seeds], "mentions": mentions,
            "edges": edge_dicts, "path_edge_ids": sorted(path_ids), "chunks": chunks, "community": community,
            "stats": {"raw_edges": st["raw_edges"], "unique_raw_edges": st["unique_raw_edges"],
                      "kept_edges": len(edge_dicts), "hops": max_hops,
                      "baseline_tokens": count_tokens(baseline_text) if raw else 0}}
