# Security, privacy and governance notes

| Area | Control | Where |
|---|---|---|
| Tenant isolation | API key -> tenant binding (header ignored when keys configured); per-tenant graph/vector indexes; Cosmos partition key `/hospital_tenant_id`; cache keys namespaced `tenant:corpus_version`; MCP tools take `tenant` from the hub, never the LLM | `api/main.py`, `runtime.py`, `storage/` |
| PHI in logs/cache/LLM | Query is PHI-redacted **before** cache, telemetry, retrieval and LLM; output redacted again; documents redacted at ingest | `phi.py`, `workflow/graph.py` |
| Prompt injection | Pre-retrieval guard (regex + leet/zero-width normalisation), CO-STAR prompt treats evidence/question as data, ingest-time quarantine of instruction-like lines, no write-capable tools | `redteam_rules.py`, `prompts.py` |
| Graph query abuse | `graph_query` is read-only, single-pattern grammar, mutating keywords rejected | `mcp_servers/servers.py` |
| Groundedness | Every claim must cite an edge present in the injected context and be lexically/numerically supported; unsupported claims are stripped | `verifier.py` |
| Secrets | Env/Key Vault secrets only; Azure access via managed identity (Cosmos local auth disabled, shared-key storage access disabled) | `infra/main.bicep` |
| Transport / headers | HTTPS-only ingress, `nosniff`, `DENY` framing, CSP, `no-store` on `/v1/*` | `api/main.py` |
| Container | non-root user, no secrets in image, health probes | `Dockerfile` |
| Admin plane | `/v1/admin/*` and `/v1/ops/*` require `X-Admin-Key` (constant-time compare); chaos endpoints off unless `HCG_ENABLE_CHAOS=true` | `api/main.py` |

## Known gaps (be explicit)
* Rule-based PHI detection misses free-text names without a cue word ("Patient X") and non-English identifiers. Add Azure AI Language PII / Presidio as a second layer.
* The guard is English-centric: the Spanish injection probe (RT05) is not blocked pre-retrieval. It is neutralised downstream (no evidence match -> abstention) but a multilingual classifier / Azure AI Content Safety Prompt Shields should be added.
* The verifier is a lexical/numeric groundedness proxy, not an NLI model. With the extractive synthesiser answers are grounded by construction; with a real LLM add an NLI check (e.g. a cross-encoder) before claiming ≥ 0.95 faithfulness in production.
* The corpus is **synthetic**. Codes (RxNorm/ICD-10/CPT) are illustrative; validate against UMLS / RxNav / CMS before real use. DISHA is cited only as a policy-alignment label (the Indian bill was never enacted).
* No audit-log immutability (use Cosmos change feed -> immutable Blob / Azure Monitor with legal hold) and no per-user identity (API key = tenant only).
