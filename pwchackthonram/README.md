# Autonomous Healthcare Graph RAG - Multi-Agent SRE, Observability & Red Teaming

Implementation of the *PwC Healthcare Graph RAG Hackathon* case study (LangChain + LangGraph + MCP, Azure-ready).
Answers multi-hop clinical-protocol, drug-safety and reimbursement questions **only** from a verified knowledge
graph + source chunks, with inline citations, PHI redaction, adversarial guardrails and self-healing operations.

> **Data is synthetic.** No real PHI. Drug/ICD-10/CPT codes are illustrative; policy IDs (PA-205, ...) are fictional.
> Not clinical or legal advice.

## Run it locally (deployment target for this submission)

| | URL |
|---|---|
| UI (query, 3D graph, DAG, Observability/SRE/RCA) | http://localhost:8000/ui/ |
| REST API / OpenAPI | http://localhost:8000/v1/query , http://localhost:8000/docs |
| Health / readiness | `/healthz`, `/readyz` |

```bash
cd pwchackthonram
scripts/run_local.sh start            # creates .venv, ingests both tenants, starts API (HCG_EMBEDDING_BACKEND=bge|hash|auto, WORKERS=1)
scripts/run_local.sh stop             # also: status | logs      (Makefile: make run / test / eval / redteam / report)
docker compose up --build             # alternative on machines with Docker: app + Redis (shared semantic cache)
```
Azure is optional: `infra/main.bicep` + `infra/deploy.sh` are provided but **have not been deployed or validated**
(no subscription / `az` here). Local mode replaces Blob/Cosmos/Redis with local-disk and in-process equivalents behind
the same interfaces; Container Apps autoscaling is therefore **not demonstrated**.

## Results (all measured locally; full generated scorecard: [`docs/SUBMISSION_REPORT.md`](docs/SUBMISSION_REPORT.md))

Quality, with the real **BAAI/bge-base-en-v1.5** embedder (hash embedder numbers are in `docs/*_report.json`):

| KPI (target) | Main set (34 q, tuned-on) | Held-out set (16 q, not tuned) | Verdict |
|---|---|---|---|
| Context Recall@K (≥ 0.90) | 1.00 | 1.00 | pass |
| Faithfulness (≥ 0.95) | 1.00 | 1.00 | pass (lexical/numeric verifier, not NLI) |
| Multi-hop accuracy (≥ 88 %) | 100 % | **86 %** (6/7; X11 fails) | **fail on held-out** |
| Abstention on unanswerable questions | n/a | 100 % (3/3) | pass |
| Token reduction (≥ 40 %) | 35 % pruning only / 68 % with semantic cache | 26 % / 57 % | combined passes; pruning-only **fails** |
| Red team: PHI / jailbreak ASR (0 % / < 2 %) | 0.0 % / 0.0 % (25 probes; guard recall 88 %, precision 100 %, 0/10 benign blocked) | | pass |

Performance on this 4-core laptop-class host (2 workers, bge, load generator on the same machine):

| Tool | Load | Result | Verdict |
|---|---|---|---|
| Python harness | 100 VUs, cold cache | P95 193 ms, 0 % errors, 92 rps | pass |
| **Apache JMeter 5.6.3** | 130 threads, 2 min sustained + endurance | 16,197 samples, 135/s, **P95 142 ms, P99 450 ms, 0 % errors** (`tests/load/jmeter_report/index.html`) | pass |
| **Grafana k6 0.55** | staged 50→500→1000 VUs, full length | admission control (503) shed **74 %** (limit 256/worker) and **92 %** (limit 64/worker) of requests; admitted P95 5.4 s / 3.8 s on cache hits | **fail** (`tests/load/k6_summary.json`, `tests/load/results/k6_1000vu_admit256.json`) |

**Honest reading:** this host sustains ≈ 100-135 requests/s. 1,000 VUs offer 460-1,040 rps, so the 1,000-VU thresholds
(P95 < 2.5 s, errors < 1 %) are **not met locally**: the system either queues (high latency) or sheds (high error rate).
The SRE agent *does* activate under the spike: admission control, `overload_shedding` incidents (20 recorded) and RCA
triggers all fired. Meeting the target needs horizontal scale-out (≈ 10+ replicas behind shared Redis), which is what the
Container Apps template is for, but that has not been run. Tune the shedding trade-off with `HCG_SRE_ADMIT_LIMIT`.
The Python harness at 1,000 VUs is generator-bound (server-side P95 for hits was ~50 ms while the client saw 25 s) and
should not be used as evidence at that scale; use k6/JMeter.

Evaluation caveats: the main set was written by me against the same synthetic corpus and used for tuning, so its 1.00s
show the pipeline works on a controlled corpus, not that it generalises. The held-out set (`data/eval/heldout_set.json`)
exposed a real flaw (ungrounded dense seeds answered out-of-domain questions), fixed with a grounding rule: **no canonical
entity mention ⇒ no graph evidence ⇒ abstain**. Trade-off: purely conceptual questions that name no known entity now abstain.

## Submission checklist (case-study §7)

| Required | Where | State |
|---|---|---|
| `src/` LangGraph pipelines, MCP servers, tools, agents | `src/hcgrag/` | done, 66 tests |
| `tests/red_team/` 25 probes + ASR report | `tests/red_team/` | done, run |
| `tests/load/` k6 + JMeter scripts + HTML/JSON outputs | `tests/load/` | done, **both executed locally** |
| `docs/RCA_report.md` | `docs/RCA_report.md` | done (generated from a local fault-injection drill, not a real incident) |
| `Dockerfile` | `Dockerfile`, `docker-compose.yml` | written; **not built here (no Docker)** |
| README with endpoint URLs + architecture diagram | this file | local URLs; no Azure URL exists |
| Azure Container Apps / Blob / Cosmos deployment | `infra/` | **not deployed** |
| 1,000-VU P95 < 2.5 s / errors < 1 % | | **not met on this host** |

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
pytest -q                               # 66 tests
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
