"""Agent 3 - RCA: event-driven LangGraph diagnostic subgraph triggered by SRE alerts.

collect (telemetry + SRE snapshot) -> correlate (rule-based hypotheses with quantified evidence) ->
draft (markdown report with ranked causes + remediation) -> persist. Deterministic and offline; an LLM can
optionally polish the narrative but is never needed for the evidence section.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from statistics import mean
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from ..telemetry import TelemetryStore, pctl

log = logging.getLogger(__name__)

REMEDIATION = {
    "llm_rate_limit": ["Raise the Azure OpenAI / provider TPM quota or add a second deployment for load-balanced routing.",
                       "Keep the fallback model route enabled; verify fallback quality with the eval set.",
                       "Increase the semantic-cache TTL for stable policy questions to cut LLM calls."],
    "cosmos_throttling": ["Scale Cosmos DB autoscale max RU/s or enable burst capacity.",
                          "Ensure queries are single-partition (hospital_tenant_id) and project only needed fields.",
                          "Cache 2-hop subgraphs in Redis (already supported) and warm hot seeds."],
    "graph_traversal_slow": ["Lower default max_hops to 1-2 and keep top_k_edges <= 15.",
                             "Precompute 2-hop neighbourhoods for high-degree hub nodes (conditions, enzymes)."],
    "mcp_tool_failure": ["Inspect the failing MCP server health/timeouts; raise per-call timeout only after root cause.",
                         "Add retries with jitter for idempotent MCP reads; keep the circuit breaker on."],
    "llm_synthesis_slow": ["Reduce prompt size (lower top_k_edges); enable streaming; use a smaller model for synthesis.",
                           "Scale out Container Apps replicas (HTTP concurrency rule)."],
    "capacity_saturation": ["Increase Container Apps min/max replicas and lower the HTTP concurrent-request scale threshold.",
                            "Check the CPU-bound embedding step; move embedding to a dedicated endpoint."],
    "low_cache_efficiency": ["Review cache threshold (0.94) vs. query paraphrase rate; pre-warm with top FAQs.",
                             "Verify Redis connectivity and that corpus version did not change (namespace invalidation)."],
    "low_faithfulness": ["Inspect the failing queries' evidence; check for missing triples (extraction recall) or stale index.",
                         "Allow one more graph-expansion retry (max_hops 3) for these query types."],
    "breaker_open": ["Identify the first failing dependency in the timeline; fix it, then let the half-open probe close the breaker."],
}


class RCAState(TypedDict, total=False):
    alert: dict
    traces: list
    sre: dict
    findings: list
    report: str
    path: str


class RCAAgent:
    def __init__(self, store: TelemetryStore, out_dir: Path, sre_status: Callable[[], dict] | None = None,
                 faithfulness_floor: float = 0.95, p95_target: float = 2500.0, debounce_s: float = 10.0):
        self.store = store
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.sre_status = sre_status or (lambda: {})
        self.floor = faithfulness_floor
        self.p95_target = p95_target
        self.debounce_s = debounce_s
        self._last = 0.0
        self._lock = threading.Lock()
        self.graph = self._build()
        self.latest: dict | None = None

    # ---- graph ----------------------------------------------------------------------
    def _build(self):
        g = StateGraph(RCAState)
        g.add_node("collect", self._collect)
        g.add_node("correlate", self._correlate)
        g.add_node("draft", self._draft)
        g.add_node("persist", self._persist)
        g.add_edge(START, "collect")
        g.add_edge("collect", "correlate")
        g.add_edge("correlate", "draft")
        g.add_edge("draft", "persist")
        g.add_edge("persist", END)
        return g.compile()

    def _collect(self, st: RCAState) -> RCAState:
        return {"traces": self.store.recent(400), "sre": self.sre_status()}

    def _correlate(self, st: RCAState) -> RCAState:
        tr, f = st["traces"], []
        ok = [t for t in tr if not t.get("blocked")]
        if not ok:
            return {"findings": []}
        lats = [t["latency_ms"] for t in ok if not t.get("cache_hit")]
        p95 = pctl(lats, 95)
        slow = [t for t in ok if t["latency_ms"] > min(self.p95_target * 0.5, max(pctl(lats, 75), 1))]
        fast = [t for t in ok if t not in slow]
        # dominant stage on slow requests relative to the fast baseline
        stages = {s for t in ok for s in (t.get("stage_ms") or {})}
        deltas = {}
        for s in stages:
            a = mean([t["stage_ms"].get(s, 0) for t in slow]) if slow else 0
            b = mean([t["stage_ms"].get(s, 0) for t in fast]) if fast else 0
            deltas[s] = (a, b, a - b)
        if deltas:
            s, (a, b, d) = max(deltas.items(), key=lambda kv: kv[1][2])
            if d > 0:
                kind = {"retrieve": "graph_traversal_slow", "synthesize": "llm_synthesis_slow"}.get(s)
                if kind and slow:
                    base = f"{b:.0f} ms baseline" if fast else "no fast baseline (all requests slow)"
                    f.append({"id": kind, "confidence": min(0.95, 0.5 + d / max(a, 1) * 0.5),
                              "evidence": f"stage '{s}' averages {a:.0f} ms on slow requests vs {base} "
                                          f"(+{d:.0f} ms; {len(slow)}/{len(ok)} requests slow)."})
        errs = [t for t in tr if t.get("error")]
        mcp_err = [c for t in tr for c in t.get("mcp", []) if c.get("error")]
        if mcp_err:
            by = {}
            for c in mcp_err:
                by[f"{c['server']}.{c['tool']}"] = by.get(f"{c['server']}.{c['tool']}", 0) + 1
            slow_with_mcp = sum(1 for t in slow if any(c.get("error") for c in t.get("mcp", [])))
            share = slow_with_mcp / len(slow) if slow else 0.0
            f.append({"id": "mcp_tool_failure", "confidence": 0.97 if share >= 0.5 else 0.85,
                      "evidence": f"{len(mcp_err)} MCP call failures/timeouts: {by}; "
                                  f"{share:.0%} of slow requests contain a failed MCP call."})
            if share >= 0.5:  # slow retrieve stage is a symptom of the MCP failures, not an independent cause
                for h in f:
                    if h["id"] in ("graph_traversal_slow", "llm_synthesis_slow"):
                        h["confidence"] = min(h["confidence"], 0.45)
                        h["evidence"] += " (likely a symptom of the MCP failures below)"
        c = (st.get("sre") or {}).get("counters", {})
        if c.get("llm_429"):
            f.append({"id": "llm_rate_limit", "confidence": 0.9, "evidence": f"{c['llm_429']} HTTP 429 from LLM provider; fallback routing used {c.get('fallback_routes', 0)} times."})
        if c.get("cosmos_throttles"):
            f.append({"id": "cosmos_throttling", "confidence": 0.9, "evidence": f"{c['cosmos_throttles']} Cosmos DB RU throttling events."})
        inflight_hi = [t for t in ok if t.get("inflight", 0) > 0.75 * 64]
        if inflight_hi and mean([t["latency_ms"] for t in inflight_hi]) > 1.3 * mean(lats or [1]):
            f.append({"id": "capacity_saturation", "confidence": 0.7,
                      "evidence": f"{len(inflight_hi)} requests ran at high concurrency; their mean latency "
                                  f"{mean([t['latency_ms'] for t in inflight_hi]):.0f} ms exceeds the overall mean {mean(lats):.0f} ms."})
        hit = [1 if t.get("cache_hit") else 0 for t in ok]
        if len(ok) >= 20 and mean(hit) < 0.05:
            f.append({"id": "low_cache_efficiency", "confidence": 0.5, "evidence": f"cache hit ratio {mean(hit):.1%} over {len(ok)} requests."})
        lowf = [t for t in ok if t.get("faithfulness") is not None and t["faithfulness"] < self.floor]
        if lowf:
            f.append({"id": "low_faithfulness", "confidence": 0.8,
                      "evidence": f"{len(lowf)} responses below faithfulness floor {self.floor}: "
                                  f"e.g. '{lowf[-1].get('query', '')[:80]}' (score {lowf[-1]['faithfulness']:.2f})."})
        if (st.get("alert") or {}).get("kind") == "breaker_open" or errs:
            f.append({"id": "breaker_open", "confidence": 0.8 if errs else 0.5,
                      "evidence": f"{len(errs)} failed requests; first error: {errs[0].get('error') if errs else 'n/a'}."})
        f.sort(key=lambda x: -x["confidence"])
        return {"findings": f}

    def _draft(self, st: RCAState) -> RCAState:
        a = st["alert"]
        tr = st["traces"]
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(a.get("ts", time.time())))
        ok = [t for t in tr if not t.get("blocked")]
        lats = [t["latency_ms"] for t in ok if not t.get("cache_hit")]
        lines = [f"# Root Cause Analysis - {a['kind']}", "",
                 f"- **Triggered:** {ts}", f"- **Severity:** {a['severity']}",
                 f"- **Alert:** {a['message']}", f"- **Alert context:** `{a.get('context', {})}`", "",
                 "## Impact window", "",
                 f"- Requests analysed: {len(tr)} ({len(ok)} served, {len(tr) - len(ok)} blocked by guard)",
                 f"- P50 / P95 latency (cache misses): {pctl(lats, 50):.0f} ms / {pctl(lats, 95):.0f} ms (target P95 < {self.p95_target:.0f} ms)",
                 f"- Errors: {sum(1 for t in tr if t.get('error'))}",
                 f"- SRE state: breaker=`{(st.get('sre') or {}).get('breaker')}`, counters=`{(st.get('sre') or {}).get('counters')}`", "",
                 "## Ranked hypotheses", ""]
        if not st["findings"]:
            lines.append("_No correlated cause found in the telemetry window; widen the window or inspect dependency logs._")
        for i, h in enumerate(st["findings"], 1):
            lines += [f"{i}. **{h['id']}** (confidence {h['confidence']:.2f}) - {h['evidence']}"]
        lines += ["", "## Remediation", ""]
        seen = set()
        for h in st["findings"]:
            for step in REMEDIATION.get(h["id"], []):
                if step not in seen:
                    seen.add(step)
                    lines.append(f"- [{h['id']}] {step}")
        if not seen:
            lines.append("- Continue monitoring; no automated remediation identified.")
        lines += ["", "## Automated mitigations already applied by the SRE agent", ""]
        c = (st.get("sre") or {}).get("counters", {})
        lines.append(f"- max_hops throttled to 1: {c.get('hop_throttles', 0)} requests; fallback model routes: {c.get('fallback_routes', 0)}; "
                     f"requests shed by breaker: {c.get('shed_requests', 0)}; breaker trips: {c.get('breaker_trips', 0)}.")
        lines += ["", "_Generated automatically by the RCA agent (LangGraph subgraph). Evidence is derived from stored traces only._"]
        return {"report": "\n".join(lines)}

    def _persist(self, st: RCAState) -> RCAState:
        name = f"RCA-{int(st['alert'].get('ts', time.time()))}-{st['alert']['kind']}.md"
        path = self.out_dir / name
        path.write_text(st["report"])
        rec = {"ts": time.time(), "alert": st["alert"], "path": str(path), "findings": st["findings"], "report": st["report"]}
        self.store.add_rca(rec)
        self.latest = rec
        return {"path": str(path)}

    # ---- triggers ---------------------------------------------------------------------
    def analyze(self, alert: dict) -> dict:
        self.graph.invoke({"alert": alert})
        return self.latest or {}

    def on_alert(self, alert: dict) -> None:
        """SRE subscriber: run asynchronously, debounced, never on the request path."""
        self.store.add_incident(alert)
        now = time.time()
        with self._lock:
            if now - self._last < self.debounce_s:
                return
            self._last = now
        threading.Thread(target=self._safe, args=(alert,), daemon=True, name="rca").start()

    def _safe(self, alert: dict) -> None:
        try:
            self.analyze(alert)
        except Exception:  # pragma: no cover
            log.exception("RCA failed")
