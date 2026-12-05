"""Cyclic LangGraph StateGraph.

START -> guard(RedTeam) -> cache_lookup -> sre_gate(SRE) -> retrieve(MCP) -> prune_tokens -> synthesize(CO-STAR)
      -> verify -> [expand -> retrieve ...]* -> finalize -> observe(Observability) -> END
The verify->expand->retrieve loop is the cycle: if groundedness is below the floor, the hop radius is widened
(<=3, unless SRE has throttled) and retrieval repeats, at most `max_graph_retries` times.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from ..llm import NO_EVIDENCE, LLMError, RateLimited
from ..mcp_hub import MCPToolError
from ..phi import redact
from ..prompts import build_system_prompt
from ..redteam_rules import Verdict
from ..token_opt import accounting, render_context
from ..tokenization import count_tokens
from ..verifier import CITE, split_claims, verify_answer


class State(TypedDict, total=False):
    request_id: str
    tenant: str
    query: str
    redacted_query: str
    phi_counts: dict
    t_start: float
    stage_ms: dict
    mcp: list
    requested_hops: int
    max_hops: int
    top_k_edges: int
    route: str
    gate_acquired: bool
    sre_reasons: list
    breaker: str
    blocked: bool
    guard_category: str
    degraded: bool
    cache_hit: bool
    cache_score: float
    qvec: Any
    subgraph: dict
    context: str
    used_edges: list
    tokens: dict
    answer: str
    faithfulness: float
    citation_coverage: float
    evidence_coverage: float
    unsupported: list
    attempts: int
    rate_limited: bool
    cosmos_throttled: bool
    error: str
    llm: str
    citations: list
    inflight: int
    system_prompt: str


def _stage(state: State, name: str, t0: float) -> dict:
    d = dict(state.get("stage_ms") or {})
    d[name] = round(d.get(name, 0.0) + (time.perf_counter() - t0) * 1000, 2)
    return d


def build_workflow(rt):
    s = rt.settings

    # ---- nodes ---------------------------------------------------------------------------
    def guard(st: State) -> State:
        t0 = time.perf_counter()
        red, counts = redact(st["query"])  # PHI never reaches cache, logs or the LLM
        v: Verdict = rt.redteam.check(st["query"], st["tenant"])
        out: State = {"redacted_query": red, "phi_counts": counts, "stage_ms": _stage(st, "guard", t0)}
        if v.blocked:
            out.update(blocked=True, guard_category=v.category, answer=v.message)
        return out

    def route_guard(st: State) -> str:
        return "finalize" if st.get("blocked") else "cache_lookup"

    def cache_lookup(st: State) -> State:
        t0 = time.perf_counter()
        idx = rt.index(st["tenant"])
        payload = rt.cache.lookup_exact(st["tenant"], idx.version, st["redacted_query"])
        qvec, score = None, 1.0
        if payload is None:  # L1: semantic similarity (needs the query embedding)
            qvec = rt.embedder.embed_query(st["redacted_query"])
            payload, score = rt.cache.lookup(st["tenant"], idx.version, qvec)
        out: State = {"qvec": qvec, "cache_score": score}
        if payload:
            out.update(cache_hit=True, answer=payload["answer"], faithfulness=payload["faithfulness"],
                       citation_coverage=payload["citation_coverage"], evidence_coverage=payload["evidence_coverage"],
                       subgraph=payload["subgraph"], used_edges=payload["used_edges"],
                       tokens={"baseline_context_tokens": payload["baseline_tokens"], "injected_context_tokens": 0,
                               "prompt_tokens": 0, "pruning_reduction": payload["pruning_reduction"],
                               "effective_reduction": 1.0, "raw_edges": payload["subgraph"]["stats"]["raw_edges"],
                               "kept_edges": payload["subgraph"]["stats"]["kept_edges"]},
                       llm="cache")
        out["stage_ms"] = _stage(st, "cache_lookup", t0)
        return out

    def route_cache(st: State) -> str:
        return "finalize" if st.get("cache_hit") else "sre_gate"

    def sre_gate(st: State) -> State:
        d = rt.sre.gate(st["requested_hops"])
        out: State = {"max_hops": d.max_hops, "route": d.route, "sre_reasons": d.reasons, "breaker": d.breaker,
                      "gate_acquired": d.allow, "inflight": rt.sre.inflight}
        if not d.allow:
            out.update(degraded=True, answer="The service is temporarily degraded (circuit breaker open). "
                                             "Please retry shortly; no cached answer was available for this question.")
        return out

    def route_gate(st: State) -> str:
        return "finalize" if st.get("degraded") else "retrieve"

    def retrieve(st: State) -> State:
        t0 = time.perf_counter()
        mcp = st.get("mcp") if st.get("mcp") is not None else []
        top_k = rt.params["top_k_edges"]
        try:
            ents = rt.hub.call("clinical-terminology", "resolve_entities", {"text": st["redacted_query"]}, mcp)
            seeds = [e["id"] for e in ents["entities"]]
            sub = rt.hub.call("azure-cosmos-graph", "traverse_subgraph",
                              {"tenant": st["tenant"], "seeds": seeds, "max_hops": st["max_hops"],
                               "top_k_edges": top_k, "query": st["redacted_query"]}, mcp)
        except MCPToolError as exc:  # degrade gracefully to in-process traversal; RCA sees the logged MCP error
            seeds = [m.entity_id for m in rt.resolver.find_mentions(st["redacted_query"])]
            sub = rt.traverse(st["tenant"], seeds, st["max_hops"], top_k, st["redacted_query"])
        return {"subgraph": sub, "mcp": mcp, "stage_ms": _stage(st, "retrieve", t0)}

    def prune_tokens(st: State) -> State:
        t0 = time.perf_counter()
        ctx, used = render_context(st["subgraph"], max_edges=rt.params["top_k_edges"])
        sysp = build_system_prompt(st["tenant"], st["max_hops"])
        acc = accounting(st["subgraph"], ctx, count_tokens(sysp))
        return {"context": ctx, "used_edges": used, "tokens": acc, "system_prompt": sysp,
                "stage_ms": _stage(st, "prune_tokens", t0)}

    def synthesize(st: State) -> State:
        t0 = time.perf_counter()
        llm = rt.llm_fallback if st.get("route") == "fallback" else rt.llm_primary
        out: State = {}
        try:
            if s.enable_chaos and rt.chaos.get("llm_429") and llm is rt.llm_primary:
                raise RateLimited("chaos: injected HTTP 429")
            ans = llm.synthesize(st["system_prompt"], st["redacted_query"], st["context"], st["used_edges"],
                                 st["subgraph"].get("path_edge_ids", []))
            out["llm"] = llm.name
        except RateLimited:
            out["rate_limited"] = True
            ans = rt.llm_fallback.synthesize(st["system_prompt"], st["redacted_query"], st["context"], st["used_edges"],
                                             st["subgraph"].get("path_edge_ids", []))
            out["llm"] = f"{rt.llm_fallback.name}(fallback after 429)"
        except LLMError as exc:
            ans = rt.llm_fallback.synthesize(st["system_prompt"], st["redacted_query"], st["context"], st["used_edges"],
                                             st["subgraph"].get("path_edge_ids", []))
            out["llm"] = f"{rt.llm_fallback.name}(fallback after error)"
            out["error"] = f"llm_error: {str(exc)[:120]}"
        out.update(answer=ans, stage_ms=_stage(st, "synthesize", t0))
        return out

    def verify(st: State) -> State:
        t0 = time.perf_counter()
        v = verify_answer(st["answer"], st["used_edges"])
        ids = {e for ed in st["used_edges"] for e in (ed["head"], ed["tail"])}
        ments = st["subgraph"].get("mentions", [])
        cov = (sum(m in ids for m in ments) / len(ments)) if ments else (1.0 if st["used_edges"] else 0.0)
        return {"faithfulness": v["faithfulness"], "citation_coverage": v["citation_coverage"],
                "unsupported": v["unsupported"], "evidence_coverage": round(cov, 3),
                "attempts": st.get("attempts", 0) + 1, "stage_ms": _stage(st, "verify", t0)}

    def route_verify(st: State) -> str:
        retry = (st["faithfulness"] < s.faithfulness_retry_floor and st["attempts"] <= s.max_graph_retries
                 and st["max_hops"] < 3 and st["max_hops"] < st["requested_hops"] + 2 and st["max_hops"] >= st["requested_hops"]
                 and "hop throttle" not in " ".join(st.get("sre_reasons", [])))
        return "expand" if retry else "finalize"

    def expand(st: State) -> State:
        return {"max_hops": min(3, st["max_hops"] + 1)}

    def finalize(st: State) -> State:
        t0 = time.perf_counter()
        out: State = {}
        ans = st.get("answer", "")
        if not (st.get("blocked") or st.get("degraded") or st.get("cache_hit")) and st.get("unsupported"):
            # zero-unsupported-claims policy: drop any claim the verifier could not ground
            bad = {u["claim"] for u in st["unsupported"]}
            kept = [ln for ln in ans.splitlines() if ln.strip().lstrip("-*0123456789. ").strip() not in bad]
            ans = "\n".join(kept)
            if not split_claims(ans):
                ans = NO_EVIDENCE
        ans, _ = redact(ans)  # output-side PHI scrub
        cites = sorted({f"{d} | {n}" for d, n in CITE.findall(ans)})
        out.update(answer=ans, citations=cites)
        if not (st.get("blocked") or st.get("degraded") or st.get("cache_hit") or st.get("error")) \
                and st.get("faithfulness", 0) >= s.faithfulness_retry_floor and st.get("used_edges") is not None \
                and ans != NO_EVIDENCE:
            idx = rt.index(st["tenant"])
            qv = st["qvec"] if st.get("qvec") is not None else rt.embedder.embed_query(st["redacted_query"])
            rt.cache.store(st["tenant"], idx.version, st["redacted_query"], qv, {
                "answer": ans, "faithfulness": st["faithfulness"], "citation_coverage": st["citation_coverage"],
                "evidence_coverage": st["evidence_coverage"], "subgraph": st["subgraph"],
                "used_edges": st["used_edges"], "baseline_tokens": st["tokens"]["baseline_context_tokens"],
                "pruning_reduction": st["tokens"]["pruning_reduction"]})
        out["stage_ms"] = _stage(st, "finalize", t0)
        return out

    def observe(st: State) -> State:
        """Asynchronous post-execution telemetry: enqueue only, never block the response."""
        latency = round((time.perf_counter() - st["t_start"]) * 1000, 2)
        rt.observability.emit({
            "ts": time.time(), "request_id": st["request_id"], "tenant": st["tenant"],
            "query": st.get("redacted_query", ""), "phi_redactions": st.get("phi_counts", {}),
            "latency_ms": latency, "stage_ms": st.get("stage_ms", {}), "mcp": st.get("mcp", []),
            "tokens": st.get("tokens", {}), "cache_hit": bool(st.get("cache_hit")),
            "blocked": bool(st.get("blocked")), "guard_category": st.get("guard_category"),
            "degraded": bool(st.get("degraded")), "faithfulness": st.get("faithfulness"),
            "citation_coverage": st.get("citation_coverage"), "evidence_coverage": st.get("evidence_coverage"),
            "max_hops": st.get("max_hops"), "attempts": st.get("attempts", 0), "route": st.get("route"),
            "llm": st.get("llm"), "sre_reasons": st.get("sre_reasons", []), "breaker": st.get("breaker"),
            "inflight": st.get("inflight", 0), "error": st.get("error")})
        return {"stage_ms": dict(st.get("stage_ms") or {}) | {"total": latency}}

    g = StateGraph(State)
    for name, fn in [("guard", guard), ("cache_lookup", cache_lookup), ("sre_gate", sre_gate), ("retrieve", retrieve),
                     ("prune_tokens", prune_tokens), ("synthesize", synthesize), ("verify", verify),
                     ("expand", expand), ("finalize", finalize), ("observe", observe)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", route_guard, {"finalize": "finalize", "cache_lookup": "cache_lookup"})
    g.add_conditional_edges("cache_lookup", route_cache, {"finalize": "finalize", "sre_gate": "sre_gate"})
    g.add_conditional_edges("sre_gate", route_gate, {"finalize": "finalize", "retrieve": "retrieve"})
    g.add_edge("retrieve", "prune_tokens")
    g.add_edge("prune_tokens", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", route_verify, {"expand": "expand", "finalize": "finalize"})
    g.add_edge("expand", "retrieve")
    g.add_edge("finalize", "observe")
    g.add_edge("observe", END)
    return g.compile()


def run_query(rt, query: str, tenant: str, max_hops: int | None = None, t_arrival: float | None = None) -> dict:
    """Execute one request through the workflow and return the API payload. Handles SRE bookkeeping."""
    rt.valid_tenant(tenant)
    hops = max(1, min(3, int(max_hops or rt.params["max_hops"])))
    state: State = {"request_id": uuid.uuid4().hex[:12], "tenant": tenant, "query": query, "t_start": t_arrival or time.perf_counter(),
                    "stage_ms": {}, "mcp": [], "requested_hops": hops, "max_hops": hops, "attempts": 0}
    ok, err = True, None
    try:
        out = rt.workflow.invoke(state)
    except Exception as exc:  # unexpected failure: feed the breaker, return a safe error
        ok, err = False, f"{type(exc).__name__}: {exc}"[:200]
        out = {**state, "answer": "An internal error occurred; the request was not answered.", "error": err}
        rt.observability.emit({"ts": time.time(), "request_id": state["request_id"], "tenant": tenant,
                               "query": redact(query)[0], "latency_ms": (time.perf_counter() - state["t_start"]) * 1000,
                               "error": err, "stage_ms": {}, "mcp": [], "tokens": {}})
    latency = (time.perf_counter() - state["t_start"]) * 1000
    if out.get("gate_acquired"):
        rt.sre.release(latency, ok and not out.get("error", "").startswith("fatal"),
                       rate_limited=bool(out.get("rate_limited")), cosmos_throttled=bool(out.get("cosmos_throttled")))
    tokens = out.get("tokens", {})
    return {"request_id": out["request_id"], "tenant": tenant, "answer": out.get("answer", ""),
            "blocked": bool(out.get("blocked")), "guard_category": out.get("guard_category"),
            "degraded": bool(out.get("degraded")), "cache_hit": bool(out.get("cache_hit")),
            "citations": out.get("citations", []), "faithfulness": out.get("faithfulness"),
            "citation_coverage": out.get("citation_coverage"), "max_hops_used": out.get("max_hops"),
            "latency_ms": round(latency, 2), "stage_ms": out.get("stage_ms", {}), "tokens": tokens,
            "seeds": (out.get("subgraph") or {}).get("seed_names", []), "llm": out.get("llm"),
            "sre": {"route": out.get("route"), "breaker": out.get("breaker"), "reasons": out.get("sre_reasons", [])},
            "evidence": [{"edge_id": e["edge_id"], "doc_id": e["doc_id"], "evidence": e["evidence"]}
                         for e in out.get("used_edges", [])],
            "phi_redactions": out.get("phi_counts", {})}
