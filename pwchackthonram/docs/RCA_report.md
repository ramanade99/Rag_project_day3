> **Provenance:** generated automatically by the RCA agent from a *local fault-injection drill*, not a production incident.
> Drill: 120 uncached multi-hop queries (max_hops=3) against a single-process server with injected LLM HTTP 429s
> (`llm_429=true`) and a 4 s MCP latency fault (`mcp_delay_ms=4000`, hub timeout 3 s). Reproduce with
> `HCG_ENABLE_CHAOS=true` and `POST /v1/admin/chaos` (see README, "Fault drill").

# Root Cause Analysis - manual_request

- **Triggered:** 2026-12-05 09:50:36 UTC
- **Severity:** info
- **Alert:** RCA requested by operator
- **Alert context:** `{}`

## Impact window

- Requests analysed: 120 (120 served, 0 blocked by guard)
- P50 / P95 latency (cache misses): 3507 ms / 6865 ms (target P95 < 2500 ms)
- Errors: 0
- SRE state: breaker=`closed`, counters=`{'hop_throttles': 77, 'fallback_routes': 35, 'breaker_trips': 0, 'shed_requests': 0, 'llm_429': 48, 'cosmos_throttles': 0}`

## Ranked hypotheses

1. **mcp_tool_failure** (confidence 0.97) - 83 MCP call failures/timeouts: {'mcp-clinical-terminology.resolve_entities': 83}; 69% of slow requests contain a failed MCP call.
2. **llm_rate_limit** (confidence 0.90) - 48 HTTP 429 from LLM provider; fallback routing used 35 times.
3. **graph_traversal_slow** (confidence 0.45) - stage 'retrieve' averages 2097 ms on slow requests vs no fast baseline (all requests slow) (+2097 ms; 120/120 requests slow). (likely a symptom of the MCP failures below)

## Remediation

- [mcp_tool_failure] Inspect the failing MCP server health/timeouts; raise per-call timeout only after root cause.
- [mcp_tool_failure] Add retries with jitter for idempotent MCP reads; keep the circuit breaker on.
- [llm_rate_limit] Raise the Azure OpenAI / provider TPM quota or add a second deployment for load-balanced routing.
- [llm_rate_limit] Keep the fallback model route enabled; verify fallback quality with the eval set.
- [llm_rate_limit] Increase the semantic-cache TTL for stable policy questions to cut LLM calls.
- [graph_traversal_slow] Lower default max_hops to 1-2 and keep top_k_edges <= 15.
- [graph_traversal_slow] Precompute 2-hop neighbourhoods for high-degree hub nodes (conditions, enzymes).

## Automated mitigations already applied by the SRE agent

- max_hops throttled to 1: 77 requests; fallback model routes: 35; requests shed by breaker: 0; breaker trips: 0.

_Generated automatically by the RCA agent (LangGraph subgraph). Evidence is derived from stored traces only._
