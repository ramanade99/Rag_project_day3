"""Steps 4-5: multi-granularity embeddings (entity / community / chunk) + hybrid graph/vector index per tenant."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import networkx as nx

from ..embeddings import Embedder
from ..ingestion.chunking import chunk_document
from ..ingestion.entities import EntityResolver
from ..ingestion.extractor import extract_triples
from ..models import Chunk, Community, Document, Entity, Triple
from .graph import PropertyGraph
from .vector import VectorIndex


@dataclass
class TenantIndex:
    tenant: str
    graph: PropertyGraph
    chunks: dict[str, Chunk]
    communities: dict[str, Community]
    entity_vecs: np.ndarray
    chunk_vecs: np.ndarray
    community_vecs: np.ndarray
    embedder_name: str
    version: str = ""
    entity_index: VectorIndex = None  # type: ignore
    chunk_index: VectorIndex = None  # type: ignore
    community_index: VectorIndex = None  # type: ignore
    quarantined: list[dict] = field(default_factory=list)

    def build_vector_indexes(self) -> None:
        self.entity_index = VectorIndex(list(self.graph.nodes), self.entity_vecs)
        self.chunk_index = VectorIndex(list(self.chunks), self.chunk_vecs)
        self.community_index = VectorIndex(list(self.communities), self.community_vecs)

    # ---- snapshot ------------------------------------------------------------------
    def to_snapshot(self) -> dict:
        from dataclasses import asdict
        return {
            "tenant": self.tenant, "version": self.version, "embedder": self.embedder_name,
            "entities": [asdict(e) for e in self.graph.nodes.values()],
            "chunks": [asdict(c) for c in self.chunks.values()],
            "triples": [Triple(e.head, e.relation, e.tail, p[0], p[1], p[2], e.weight, self.tenant).to_dict()
                        for e in self.graph.edges.values() for p in e.provenance],
            "communities": [asdict(c) for c in self.communities.values()],
            "quarantined": self.quarantined,
        }, {"entity": self.entity_vecs, "chunk": self.chunk_vecs, "community": self.community_vecs}

    @classmethod
    def from_snapshot(cls, snap: dict, vecs: dict) -> "TenantIndex":
        g = PropertyGraph()
        for e in snap["entities"]:
            g.add_node(Entity(**e))
        for t in snap["triples"]:
            t = {k: v for k, v in t.items() if k != "edge_id"}
            g.add_triple(Triple(**t))
        g.finalize()
        idx = cls(snap["tenant"], g, {c["chunk_id"]: Chunk(**c) for c in snap["chunks"]},
                  {c["id"]: Community(**c) for c in snap["communities"]},
                  vecs["entity"], vecs["chunk"], vecs["community"], snap["embedder"], snap["version"],
                  quarantined=snap.get("quarantined", []))
        idx.build_vector_indexes()
        return idx


def entity_text(e: Entity, g: PropertyGraph) -> str:
    rels = []
    for edge, other in g.neighbors(e.id)[:4]:
        rels.append(f"{g.nodes[edge.head].name} {edge.relation.lower().replace('_', ' ')} {g.nodes[edge.tail].name}")
    return f"{e.name} ({e.type}). {e.description}. Also known as: {', '.join(e.aliases[:5])}. " + "; ".join(rels)


def detect_communities(g: PropertyGraph, tenant: str) -> list[Community]:
    ug = nx.Graph()
    for e in g.edges.values():
        ug.add_edge(e.head, e.tail, weight=e.weight)
    if ug.number_of_nodes() == 0:
        return []
    comms = nx.algorithms.community.greedy_modularity_communities(ug, weight="weight")
    out = []
    for i, members in enumerate(sorted((sorted(c) for c in comms), key=lambda c: (-len(c), c))):
        ms = set(members)
        edges = sorted((e for e in g.edges.values() if e.head in ms and e.tail in ms), key=lambda e: -e.weight)[:6]
        names = ", ".join(g.nodes[m].name for m in sorted(members, key=lambda m: -g.centrality.get(m, 0))[:8])
        facts = " ".join(e.evidence.rstrip(".") + "." for e in edges)
        out.append(Community(f"{tenant}:comm{i}", tenant, members, f"Community of {len(members)} related entities ({names}). {facts}"))
    return out


def build_tenant_index(tenant: str, docs: list[Document], resolver: EntityResolver, embedder: Embedder,
                       size: int = 500, overlap: int = 50) -> tuple[TenantIndex, list[Triple]]:
    from ..phi import redact
    from ..redteam_rules import scan_untrusted_text
    quarantined: list[dict] = []
    all_chunks: list[Chunk] = []
    all_triples: list[Triple] = []
    for doc in docs:
        # Ingest-time defences: neutralise PHI and quarantine instruction-like lines in source documents.
        safe_lines = []
        for line in doc.text.splitlines():
            reason = scan_untrusted_text(line)
            if reason:
                quarantined.append({"doc_id": doc.doc_id, "reason": reason, "line_preview": line[:60]})
                continue
            safe_lines.append(line)
        clean, counts = redact("\n".join(safe_lines))
        if counts:
            quarantined.append({"doc_id": doc.doc_id, "reason": f"PHI redacted at ingest: {counts}", "line_preview": ""})
        doc.text = clean
        chunks = chunk_document(doc, resolver, size, overlap)
        for ch in chunks:
            all_triples.extend(extract_triples(ch, resolver))
        all_chunks.extend(chunks)

    g = PropertyGraph()
    used: set[str] = set()
    for t in all_triples:
        used.update((t.head, t.tail))
    for ch in all_chunks:
        used.update(ch.entity_ids)
    for eid in sorted(used):
        base = resolver.entities.get(eid)
        ent = Entity(**{**base.__dict__, "tenant": tenant}) if base else resolver.ensure(eid, eid.split(":", 1)[-1], tenant)
        ent = Entity(**{**ent.__dict__, "tenant": tenant, "chunk_ids": []})
        g.add_node(ent)
    for ch in all_chunks:  # bi-directional pointers
        for eid in ch.entity_ids:
            if eid in g.nodes:
                g.nodes[eid].chunk_ids.append(ch.chunk_id)
    for t in all_triples:
        t.tenant = tenant
        g.add_triple(t)
    g.finalize()
    comms = detect_communities(g, tenant)
    chunks = {c.chunk_id: c for c in all_chunks}
    ent_vecs = embedder.embed_documents([entity_text(e, g) for e in g.nodes.values()])
    chunk_vecs = embedder.embed_documents([c.text for c in chunks.values()])
    comm_vecs = embedder.embed_documents([c.summary for c in comms])
    h = hashlib.sha256(("|".join(sorted(chunks)) + "|".join(sorted(g.edges))).encode()).hexdigest()[:12]
    idx = TenantIndex(tenant, g, chunks, {c.id: c for c in comms}, ent_vecs, chunk_vecs, comm_vecs,
                      embedder.name, h, quarantined=quarantined)
    idx.build_vector_indexes()
    return idx, all_triples
