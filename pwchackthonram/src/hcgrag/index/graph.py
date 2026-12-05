"""Step 5a: adjacency property graph (Entity -> typed Edge -> Entity) with 1-3 hop traversal and pruning."""
from __future__ import annotations

import heapq
from itertools import islice
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx

from ..models import Entity, Triple


@dataclass
class Edge:
    head: str
    relation: str
    tail: str
    weight: float
    provenance: list[tuple[str, str, str]] = field(default_factory=list)  # (chunk_id, doc_id, evidence)

    @property
    def edge_id(self) -> str:
        return f"E:{self.head}|{self.relation}|{self.tail}"

    def cite(self) -> str:
        doc = self.provenance[0][1] if self.provenance else "unknown"
        return f"[Source: {doc} | {self.edge_id}]"

    @property
    def evidence(self) -> str:
        return self.provenance[0][2] if self.provenance else ""


def _pagerank(g: "PropertyGraph", alpha: float = 0.85, iters: int = 100, tol: float = 1e-9) -> dict[str, float]:
    """Weighted PageRank by power iteration (numpy only; avoids a scipy dependency)."""
    import numpy as np
    ids = list(g.nodes)
    if not ids:
        return {}
    ix = {n: i for i, n in enumerate(ids)}
    n = len(ids)
    A = np.zeros((n, n))
    for e in g.edges.values():
        A[ix[e.head], ix[e.tail]] += e.weight
        A[ix[e.tail], ix[e.head]] += e.weight
    out = A.sum(axis=1)
    P = np.divide(A, out[:, None], out=np.full_like(A, 1.0 / n), where=out[:, None] > 0)
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        nr = alpha * (r @ P) + (1 - alpha) / n
        if np.abs(nr - r).sum() < tol:
            r = nr
            break
        r = nr
    return {nid: float(r[i]) for nid, i in ix.items()}


class PropertyGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Entity] = {}
        self.edges: dict[str, Edge] = {}
        self.adj: dict[str, list[str]] = defaultdict(list)  # node -> edge ids (both directions)
        self.centrality: dict[str, float] = {}

    # ---- build ---------------------------------------------------------------------
    def add_node(self, e: Entity) -> None:
        self.nodes.setdefault(e.id, e)

    def add_triple(self, t: Triple) -> None:
        eid = t.edge_id
        edge = self.edges.get(eid)
        if edge is None:
            edge = self.edges[eid] = Edge(t.head, t.relation, t.tail, t.weight)
            self.adj[t.head].append(eid)
            self.adj[t.tail].append(eid)
        if not any(p[0] == t.provenance for p in edge.provenance):
            edge.provenance.append((t.provenance, t.doc_id, t.evidence))
            # corroboration from independent chunks raises confidence (saturating)
            edge.weight = min(1.5, t.weight * (1 + 0.15 * (len(edge.provenance) - 1)))

    def finalize(self) -> None:
        self.centrality = _pagerank(self)

    # ---- queries -------------------------------------------------------------------
    def neighbors(self, node: str) -> list[tuple[Edge, str]]:
        out = []
        for eid in self.adj.get(node, ()):
            e = self.edges[eid]
            out.append((e, e.tail if e.head == node else e.head))
        return out

    def traverse(self, seeds: list[str], max_hops: int, top_k_per_seed: int = 15,
                 prune: bool = True) -> tuple[list[Edge], dict]:
        """BFS up to max_hops from each seed. With prune=True keep the top-k highest-scoring edges *per seed*
        (score = weight * 0.6**(hop-1)); duplicates (same edge via several seeds) are merged.
        Returns (edges, stats{raw_edges, kept_edges})."""
        seeds = [s for s in dict.fromkeys(seeds) if s in self.nodes]
        kept: dict[str, tuple[float, Edge]] = {}
        raw_total = 0
        raw_all: dict[str, Edge] = {}
        reach: dict[str, list[tuple[str, int]]] = {}
        for seed in seeds:
            seen_nodes = {seed}
            frontier = [seed]
            scored: dict[str, tuple[float, Edge]] = {}
            hop_of: dict[str, int] = {}
            for hop in range(1, max_hops + 1):
                nxt: list[str] = []
                for n in frontier:
                    for e, other in self.neighbors(n):
                        s = e.weight * (0.7 ** (hop - 1))
                        if e.edge_id not in scored or scored[e.edge_id][0] < s:
                            scored[e.edge_id] = (s, e)
                            hop_of[e.edge_id] = hop
                        if other not in seen_nodes:
                            seen_nodes.add(other)
                            nxt.append(other)
                frontier = nxt
            raw_total += len(scored)
            for eid, (_, e) in scored.items():
                raw_all[eid] = e
                reach.setdefault(eid, []).append((seed, hop_of[eid]))
            items = scored.values()
            chosen = heapq.nlargest(top_k_per_seed, items, key=lambda x: (x[0], x[1].edge_id)) if prune else list(items)
            for s, e in chosen:
                if e.edge_id not in kept or kept[e.edge_id][0] < s:
                    kept[e.edge_id] = (s, e)
        # bridge boost: edges lying on paths connecting two seeds are re-ranked first
        edges = [e for _, e in sorted(kept.values(), key=lambda x: (-x[0], x[1].edge_id))]
        return edges, {"raw_edges": raw_total, "unique_raw_edges": len(raw_all), "kept_edges": len(edges),
                       "raw_edge_objs": list(raw_all.values()), "reach": reach}

    def paths_between(self, seeds: list[str], max_hops: int) -> list[list[Edge]]:
        """Simple paths (<= max_hops edges) connecting pairs of seeds; used to surface multi-hop chains."""
        g = nx.Graph()
        for e in self.edges.values():
            g.add_edge(e.head, e.tail, eid=e.edge_id)
        out: list[list[Edge]] = []
        seeds = [s for s in dict.fromkeys(seeds) if s in g]
        for i, a in enumerate(seeds):
            for b in seeds[i + 1:]:
                for p in islice(nx.all_simple_paths(g, a, b, cutoff=max_hops), 12):  # bounded cost
                    out.append([self.edges[g[u][v]["eid"]] for u, v in zip(p, p[1:])])
        return out

    # ---- (de)serialisation ----------------------------------------------------------
    def stats(self) -> dict:
        return {"nodes": len(self.nodes), "edges": len(self.edges)}
