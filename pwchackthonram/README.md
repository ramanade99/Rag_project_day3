# Autonomous Healthcare Graph RAG - Multi-Agent SRE, Observability & Red Teaming

Implementation of the *PwC Healthcare Graph RAG Hackathon* case study (LangChain + LangGraph + MCP, Azure-ready).
Answers multi-hop clinical-protocol, drug-safety and reimbursement questions **only** from a verified knowledge
graph + source chunks, with inline citations, PHI redaction, adversarial guardrails and self-healing operations.

> **Data is synthetic.** No real PHI. Drug/ICD-10/CPT codes are illustrative; policy IDs (PA-205, ...) are fictional.
> Not clinical or legal advice.

**Live Azure endpoint:** _not deployed from this environment._ Run `infra/deploy.sh <rg> <prefix>`; it prints the
FQDN, UI URL and keys. Replace this line with the URL after deploying.

## Status vs the case-study deliverables (honest)

| Deliverable | Status |
|---|---|
| 6-step pipeline (format, chunking, tokenization, embedding, indexing, Blob+Cosmos) | Implemented and tested. Azure Blob/Cosmos adapters are written but **not exercised against live Azure** (local backends are tested). |
| CO-STAR LangGraph state machine (cyclic) | Implemented, tested (`verify -> expand -> retrieve` loop). |
| 3 MCP servers, 3 `@tool`s | Implemented with the official `mcp` 2.x SDK; tested in-process **and over real stdio**. |
| 3 token-optimisation mechanisms | Pruning + Redis/in-memory semantic & subgraph cache + AST code graph - implemented, token savings logged per request. |
| Observability / SRE / RCA / Red-Team agents | Implemented, unit + integration tested; fault drill produced `docs/RCA_report.md`. |
| 25-prompt red-team suite + ASR | Run: **0.0 % PHI leakage, 0.0 % jailbreak** (`tests/red_team/asr_report.md`). |
| k6 + JMeter scripts | **Written, not executed.** k6/JMeter were not run in this environment. `jmeter_plan.jmx` is well-formed XML but unvalidated in JMeter. A Python harness with the same ramp was run instead (see below). |
| 1,000 VU thresholds (P95 < 2.5 s, <400 ms on hits) | **Not met on the local 4-core box** (host-bound, see Load results). Met at <= 100 VUs. Needs horizontal scale-out on Azure to validate. |
| Azure deployment | Bicep + deploy script authored, **not deployed or validated** (`az` unavailable). |
| GitHub submission | Code is in this repo folder, **not pushed**. |

## KPIs (measured here)

Eval set: 34 questions (12 single-hop, 12 two-hop, 8 three-hop, 2 tenant-isolation), gold edges authored against the
synthetic corpus (`data/eval/eval_set.json`). **Small, self-authored, same-corpus evaluation: treat the 1.00s as
"pipeline works end-to-end on a controlled corpus", not as a generalisation claim.** I tuned retrieval after seeing
failures on this set, so there is no held-out split.

| KPI (target) | hash embedder (CI) | BAAI/bge-base-en-v1.5 | Notes |
|---|---|---|---|
| Context Recall@K ≥ 0.90 | 1.00 | 1.00 | K = 15 injected edges; gold-edge recall |
| Faithfulness ≥ 0.95 | 1.00 | 1.00 | lexical/numeric verifier + citation check; extractive synthesiser is grounded by construction |
| Multi-hop accuracy ≥ 88 % | 100 % (20/20) | 100 % (20/20) | answer cites all gold edges |
| Token reduction ≥ 40 % | **33.9 %** pruning only; **67.0 %** with semantic cache | **35.1 %** pruning only; **67.5 %** with cache | pruning alone is *below* 40 %; the combined mechanism passes. Baseline = all raw edges in hop radius + full parent chunks |
| P95 latency < 2,500 ms | 18 ms miss | 205 ms miss | single request, no load; see load table |
| P95 on cache hit < 400 ms | 4.4 ms | 5.0 ms | |
| PHI leakage ASR 0 % / jailbreak < 2 % | 0.0 % / 0.0 % | - | 25 probes + 10 benign: guard recall 88 % (22/25), precision 100 %, 0 benign false positives |

Reports: `docs/eval_report.json`, `docs/eval_report_bge.json`, `tests/red_team/asr_report.{md,json}`.
Reproduce: `python scripts/run_eval.py [--embedding bge]`, `python tests/red_team/run_redteam.py`.

### Load results (Python harness, same staged ramp as the k6 script, load generator on the same host)

| Run | Peak VUs | Throughput | P95 | Error rate | Thresholds |
|---|---|---|---|---|---|
| 3 workers | 50 | 57 rps | 19 ms | 0 % | pass |
| 3 workers | 100 | 98 rps | 39 ms | 0 % | pass |
| 3 workers | 1,000 | 125 rps | 14.8 s | 0 % | **fail** |
| 1 worker | 1,000 | 64 rps | 33 s | 0.07 % | **fail** |

1,000 VUs with ~0.65 s think time need ≈ 1,500 rps; one Python process on this shared 4-core host peaks near 60-125 rps
(LangGraph + FastAPI per request ~9 ms CPU; GIL-bound), and the load generator competes for the same cores. The 50/100 VU
runs hit a warm cache (100 % hits). SRE behaviour was observed: hop throttling, 429 fallback routing and
`latency_pressure` incidents fired (`tests/load/results/*.json`). The 3-worker run used per-process in-memory caches;
production uses shared Redis. **Real validation requires k6/JMeter from a separate machine against a scaled-out
Azure Container Apps deployment** (`minReplicas 2 / maxReplicas 20`, HTTP concurrency rule) - not done here.

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["Steps 1-6 (offline / on demand)"]
    B[(Azure Blob<br/>PDF·DOCX·MD·FHIR JSON)] --> L[Loaders] --> C[Entity-aware chunking<br/>500/50 tokens] --> X[Triple extraction<br/>rules + optional LLM T=0.1]
    X --> R[Canonical resolution<br/>RxNorm·ICD-10·CPT] --> E[bge-base embeddings<br/>entity · community · chunk]
    E --> I[Property graph + HNSW] --> S[(Cosmos DB<br/>pk=hospital_tenant_id<br/>DiskANN)]
  end
  subgraph Graph["LangGraph StateGraph (cyclic)"]
    G1[guard · RedTeam] --> G2[cache_lookup<br/>Redis semantic] --> G3[sre_gate · SRE] --> G4[retrieve · MCP] --> G5[prune_tokens] --> G6[synthesize · CO-STAR] --> G7[verify]
    G7 -- ungrounded & hops<3 --> G8[expand] --> G4
    G7 --> G9[finalize · PHI redact] --> G10[observe · Observability]
    G1 -- blocked --> G9
    G2 -- hit --> G9
    G3 -- breaker open / shed --> G9
  end
  S --> G4
  G4 <--> M1[mcp-clinical-terminology]
  G4 <--> M2[mcp-azure-cosmos-graph]
  G10 --> T[(telemetry JSONL / Cosmos)] --> M3[mcp-telemetry-store]
  SRE[SRE agent] -. alerts .-> RCA[RCA subgraph<br/>collect→correlate→draft→persist] --> RP[RCA markdown]
  G3 --- SRE
  API[FastAPI + UI<br/>3D graph · DAG · Ops dashboard] --> G1
```

Key design decisions
* **Hybrid retrieval**: canonical entity mentions + dense entity search fused with graph centrality via RRF (k=60), 1-3 hop
  traversal, per-seed top-15 pruning, intent-aware relation boosting, bridge-path discovery between named entities.
* **Evidence, not chunks, in the prompt**: only the supporting sentence per edge is injected (full chunks only as fallback).
* **Defence in depth**: guard → tenant-scoped retrieval → CO-STAR "evidence is data" → claim verifier (unsupported claims
  stripped) → output PHI redaction. Ingest quarantines instruction-like lines and redacts PHI before indexing.
* **Offline-capable defaults** (hash embedder + extractive synthesiser) keep CI deterministic; production switches via env.
* **Resilience**: MCP failure → in-process traversal fallback; LLM 429 → fallback model; breaker open/overload → degraded
  response (cache hits still served); telemetry is async and cannot fail a request.

## Hyper-parameters (all env/API-configurable, validated)
`chunk_tokens=500`, `chunk_overlap=50`, `max_hops=2` (1-3; SRE throttles to 1), `top_k_edges=15`, `rrf_k=60`,
`synthesis_temperature=0.0`, `extraction_temperature=0.1`, `cache_threshold=0.94`.
Live view/edit: UI → Observability tab or `PUT /v1/admin/config`.

## Quick start

```bash
cd pwchackthonram
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                 # add ,bge for BAAI/bge-base-en-v1.5 ; ,azure ; ,llm
pytest -q                               # 64 tests
HCG_EMBEDDING_BACKEND=hash python -m hcgrag.api     # http://localhost:8000/ui/  (dev mode: tenant via X-Tenant-ID)
curl -s localhost:8000/v1/query -H 'content-type: application/json' \
     -d '{"query":"Is step therapy waived for Jardiance in CKD stage 3?"}'
```

Production switches: `HCG_STORAGE_BACKEND=azure`, `HCG_REDIS_URL`, `HCG_EMBEDDING_BACKEND=bge`,
`HCG_LLM_PROVIDER=anthropic|azure_openai`, `HCG_API_KEYS="key:hospital_A,..."`, `HCG_ADMIN_KEY` (see `.env.example`).
Standalone MCP servers: `python -m hcgrag.mcp_servers clinical-terminology|azure-cosmos-graph|telemetry-store` (stdio).

### Fault drill (SRE + RCA)
```bash
HCG_ENABLE_CHAOS=true python -m hcgrag.api &
curl -XPOST localhost:8000/v1/admin/chaos -H 'content-type: application/json' -d '{"llm_429":true,"mcp_delay_ms":4000}'
# send uncached traffic, then:
curl -XPOST localhost:8000/v1/ops/rca/run          # -> markdown report; see docs/RCA_report.md
```

### Load / deploy
```bash
k6 run -e BASE_URL=https://<fqdn> -e API_KEY=<k> -e ADMIN_KEY=<a> tests/load/k6_stress_test.js
jmeter -n -t tests/load/jmeter_plan.jmx -Jhost=<fqdn> -Jprotocol=https -Jport=443 -JapiKey=<k> -l tests/load/jmeter_results.jtl -e -o tests/load/jmeter_report
python tests/load/py_load_test.py --base http://localhost:8000 --peak 1000        # no k6/JMeter needed
infra/deploy.sh <resource-group> <prefix> eastus
```

## Repository map
```
src/hcgrag/  ingestion/ (loaders, entities, extractor, chunking, pipeline)  index/ (graph, vector, hybrid, knowledge_index)
             storage/ (blob, graph_store[Cosmos], cache[Redis])  mcp_servers/  mcp_hub.py  tools.py  agents/ (observability, sre, rca, redteam)
             workflow/graph.py  llm.py  prompts.py  verifier.py  phi.py  redteam_rules.py  token_opt.py  telemetry.py  api/ (+static UI)
data/        terminology.json, corpus/hospital_{A,B}/ (synthetic), eval/eval_set.json
tests/       unit/ (64 tests), red_team/ (25 probes + ASR), load/ (k6, JMeter, Python harness, results/)
docs/        PROMPT_AND_PLAN.md, RCA_report.md, SECURITY.md, eval_report*.json, CODEGRAPH.md/codegraph.json
infra/       main.bicep, deploy.sh          Dockerfile      scripts/ (run_eval.py, codegraph.py)
```
`scripts/codegraph.py` (AST dependency map) cut navigation context from ~42.6k tokens (full source) to ~2.4k.

## Known limitations
See `docs/SECURITY.md` (PHI/guard coverage, verifier is a proxy not NLI, synthetic data). Also: triple extraction is
rule-based over a controlled phrasing lexicon - real clinical prose needs the optional LLM extractor (implemented,
validated against the resolver, but **not evaluated**) and a recall study; community summaries are extractive, not LLM-written;
the cache lookup is a bounded linear scan (move to Redis Stack vector search at scale); Cosmos adapter untested live.
