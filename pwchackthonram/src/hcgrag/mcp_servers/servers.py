"""The three MCP servers required by the case study, built with the official MCP Python SDK (MCPServer).

  mcp-clinical-terminology : ICD-10 / RxNorm / CPT code lookup and canonical entity resolution
  mcp-azure-cosmos-graph   : tenant-scoped subgraph traversal + a read-only Cypher/Gremlin-lite query tool
  mcp-telemetry-store      : incident and metric querying

Each can run standalone over stdio (`python -m hcgrag.mcp_servers <name>`) for any MCP client, and is also
mounted in-process through an MCP client session by the LangGraph agent (see mcp_hub.py).
Security: tools are READ-ONLY; `tenant` is injected by the hub from the authenticated request, never by the LLM.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from mcp.server.mcpserver import MCPServer

from ..index.hybrid import edge_dict

if TYPE_CHECKING:  # pragma: no cover
    from ..runtime import Runtime

WRITE_WORDS = re.compile(r"\b(create|merge|set|delete|remove|drop|detach|call|load|addv|adde|property)\b", re.I)
CYPHER_RE = re.compile(
    r"^\s*MATCH\s*\(\s*(?P<a>\w*)\s*\)\s*-\s*\[\s*(?P<r>\w*)\s*(?::\s*(?P<rel>[A-Z_]+))?\s*\]\s*-\s*>?\s*\(\s*(?P<b>\w*)\s*\)"
    r"(?:\s+WHERE\s+(?P<var>\w+)\.(?P<prop>id|name)\s*=\s*['\"](?P<val>[^'\"]+)['\"])?"
    r"\s+RETURN\s+[\w\s,.*]+?(?:\s+LIMIT\s+(?P<lim>\d+))?\s*;?\s*$", re.I)
GREMLIN_RE = re.compile(r"^\s*g\.V\(\s*['\"](?P<val>[^'\"]+)['\"]\s*\)\.(?P<dir>out|in|both)E?\(\s*(?:['\"](?P<rel>[A-Z_]+)['\"])?\s*\)(?:\.limit\((?P<lim>\d+)\))?\s*$")


def build_terminology_server(rt: "Runtime") -> MCPServer:
    srv = MCPServer("mcp-clinical-terminology")

    @srv.tool()
    def lookup_code(term_or_code: str) -> dict:
        """Resolve a brand/generic drug name, ICD-10, RxNorm or CPT code to the canonical entity."""
        eid = rt.resolver.resolve(term_or_code)
        if not eid:
            ms = rt.resolver.find_mentions(term_or_code)
            eid = ms[0].entity_id if ms else None
        if not eid or eid not in rt.resolver.entities:
            return {"found": False, "query": term_or_code}
        e = rt.resolver.entities[eid]
        return {"found": True, "id": e.id, "name": e.name, "type": e.type, "codes": e.codes, "aliases": e.aliases}

    @srv.tool()
    def resolve_entities(text: str) -> dict:
        """Find and canonicalise every medical entity mentioned in free text."""
        out, seen = [], set()
        for m in rt.resolver.find_mentions(text):
            if m.entity_id in seen:
                continue
            seen.add(m.entity_id)
            e = rt.resolver.entities.get(m.entity_id)
            out.append({"surface": m.surface, "id": m.entity_id, "name": e.name if e else m.surface,
                        "type": e.type if e else "Concept"})
        return {"entities": out}

    return srv


def build_graph_server(rt: "Runtime") -> MCPServer:
    srv = MCPServer("mcp-azure-cosmos-graph")

    @srv.tool()
    def traverse_subgraph(tenant: str, seeds: list[str], max_hops: int = 2, top_k_edges: int = 15,
                          query: str = "") -> dict:
        """Tenant-scoped 1-3 hop traversal with top-K pruning. Seeds are canonical entity ids or names."""
        return rt.traverse(tenant, seeds, max_hops, top_k_edges, query)

    @srv.tool()
    def graph_query(tenant: str, query: str) -> dict:
        """Read-only Cypher-lite (MATCH (a)-[r:REL]->(b) WHERE a.name='X' RETURN a,r,b LIMIT n) or Gremlin-lite
        (g.V('id').both('REL').limit(n)) neighbourhood query. Any mutating keyword is rejected."""
        if WRITE_WORDS.search(query):
            return {"error": "read-only endpoint: mutating clauses are not permitted"}
        idx = rt.index(tenant)
        g = idx.graph
        rel = lim = val = None
        direction = "both"
        prop = "id"
        m = CYPHER_RE.match(query)
        if m:
            rel, val, prop, lim = m.group("rel"), m.group("val"), m.group("prop"), m.group("lim")
            direction = "out"
        else:
            m = GREMLIN_RE.match(query)
            if not m:
                return {"error": "unsupported query; see tool description"}
            rel, val, lim, direction = m.group("rel"), m.group("val"), m.group("lim"), m.group("dir")
        lim = min(int(lim or 25), 50)
        seed = val if prop == "id" and val in g.nodes else rt.resolver.resolve(val or "")
        edges = []
        for e, other in g.neighbors(seed) if seed in g.nodes else []:
            if rel and e.relation != rel:
                continue
            if m and direction == "out" and e.head != seed:
                continue
            if direction == "in" and e.tail != seed:
                continue
            edges.append(edge_dict(e, idx, e.weight))
        edges.sort(key=lambda d: -d["weight"])
        return {"seed": seed, "edges": edges[:lim], "ru_charge_estimate": round(0.5 + 0.1 * len(edges), 2)}

    return srv


def build_telemetry_server(rt: "Runtime") -> MCPServer:
    srv = MCPServer("mcp-telemetry-store")

    @srv.tool()
    def query_metrics(window_seconds: int = 300) -> dict:
        """Rolling KPIs (latency percentiles, cache hit ratio, faithfulness, token reduction) + SRE state."""
        return {"kpis": rt.observability.summary(), "sre": rt.sre.status(), "cache": rt.cache.stats()}

    @srv.tool()
    def list_incidents(limit: int = 20) -> dict:
        """Most recent SRE incidents/alerts."""
        return {"incidents": list(rt.telemetry.incidents)[-min(limit, 100):]}

    @srv.tool()
    def get_traces(limit: int = 20, only_errors: bool = False, only_slow_ms: int = 0) -> dict:
        """Recent request traces (redacted queries only)."""
        tr = rt.telemetry.recent(min(limit * 5, 500))
        if only_errors:
            tr = [t for t in tr if t.get("error")]
        if only_slow_ms:
            tr = [t for t in tr if t.get("latency_ms", 0) >= only_slow_ms]
        return {"traces": tr[-min(limit, 100):]}

    @srv.tool()
    def latest_rca() -> dict:
        """Latest automated Root Cause Analysis report."""
        r = rt.telemetry.rca_reports[-1] if rt.telemetry.rca_reports else None
        return {"report": r["report"] if r else None, "path": r["path"] if r else None}

    return srv


BUILDERS = {"clinical-terminology": build_terminology_server, "azure-cosmos-graph": build_graph_server,
            "telemetry-store": build_telemetry_server}
