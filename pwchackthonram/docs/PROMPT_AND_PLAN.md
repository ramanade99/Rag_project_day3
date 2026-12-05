# Enhanced Prompt (Role · Context · Format) and Implementation Plan

## Enhanced prompt

**Role** – You are a senior AI-solutions / data engineer at an enterprise consultancy. You own the
ingestion → indexing → retrieval → agent → deployment lifecycle of a regulated-industry RAG platform
and you apply production practice: typed config, tenant isolation, PHI protection, observability,
tests, reproducible builds, IaC.

**Context** – Implement the *PwC Healthcare Graph RAG Hackathon* case study
(source: `SalurSP/PWC-Hackathon`, "PwC Healthcare Graph RAG Hackathon Case Study.pdf"):
a LangChain + LangGraph + MCP Graph RAG platform for multi-hop clinical-protocol, drug-safety and
reimbursement questions, with 6 pipeline steps, 6 hyper-parameters, 6 KPIs, 3 MCP servers,
3 custom tools, 3 token-optimisation mechanisms, 4 autonomous agents (Observability, SRE, RCA, Red Team),
k6 + JMeter load tests, Azure Container Apps / Blob / Cosmos DB / Redis deployment, GitHub deliverables.
Constraints: no real PHI (synthetic corpus only), no live Azure/LLM credentials assumed — every cloud
dependency sits behind an interface with a local, testable implementation.

**Format** – Deliver, inside `pwchackthonram/`: `src/` (pipelines, MCP servers, tools, agents),
`tests/{unit,red_team,load}`, `docs/RCA_report.md`, `Dockerfile`, `infra/` (Bicep + deploy script),
`README.md` (architecture diagram, KPI table with *measured* values and honest gaps, how to run).
Report measured results only; mark anything not executed (Azure deploy, k6/JMeter at 1,000 VU) as such.

## Plan (maps to the hackathon rubric)

| Phase | Work | Weight |
|---|---|---|
| 1 Pipeline (Steps 1-6) | loaders (PDF/DOCX/TXT/FHIR-JSON), triple extraction (rules + optional LLM @T=0.1), entity-aware 500/50 token chunking with bi-directional pointers, canonical entity resolution (RxNorm/ICD-10), bge-base multi-granularity embeddings, property graph + HNSW, Blob + Cosmos adapters partitioned by `hospital_tenant_id` | 25% |
| 2 LangGraph / MCP / tools / tokens | cyclic StateGraph with CO-STAR prompt, 3 MCP servers, 3 `@tool`s, subgraph pruning, Redis semantic + subgraph cache, AST code-graph index | 25% |
| 3 Agents | Observability (async JSON traces), SRE (P95 / 429 / RU throttling → hop throttle, fallback model, circuit breaker), RCA (event-driven subgraph → markdown), Red Team (guard node + 25-probe harness) | 20% |
| 4 Deploy + load | FastAPI + UI (3D graph, DAG, ops dashboard), Dockerfile, Bicep, k6 + JMeter scripts, local load harness | 20% |
| 5 Audit | KPI evaluation, red-team ASR report, RCA report, README | 10% |

Design decisions: offline-capable defaults (hash embedder / extractive synthesiser) so CI is deterministic;
production switches (`HCG_*` env vars) select bge-base, Azure Blob/Cosmos, Redis, and an LLM.
