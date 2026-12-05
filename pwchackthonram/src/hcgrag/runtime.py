"""Composition root: wires settings, stores, embedder, cache, agents, MCP hub and the LangGraph workflow."""
from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path

from .agents.observability import ObservabilityAgent
from .agents.rca import RCAAgent
from .agents.redteam import RedTeamGuard
from .agents.sre import SREAgent
from .config import Settings, get_settings
from .embeddings import get_embedder
from .index.hybrid import intent_relations, retrieve
from .index.knowledge_index import TenantIndex
from .ingestion.entities import EntityResolver
from .ingestion.pipeline import ingest_tenant, seed_blobs_from_corpus
from .llm import get_llm
from .storage.blob import AzureBlobStore, LocalBlobStore
from .storage.cache import SemanticCache, make_redis
from .storage.graph_store import CosmosGraphStore, LocalGraphStore
from .telemetry import TelemetryStore

log = logging.getLogger(__name__)
TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class UnknownTenant(Exception):
    pass


class Runtime:
    def __init__(self, settings: Settings | None = None, embedder=None, redis_client=None, start_hub: bool = False):
        s = self.settings = settings or get_settings()
        self.params = s.hyperparameters()  # live-tunable copy of the 6 hyper-parameters
        self.embedder = embedder or get_embedder(s.embedding_backend, s.embedding_model)
        self.resolver = EntityResolver.from_file(s.terminology_path)
        s.data_dir.mkdir(parents=True, exist_ok=True)
        if s.storage_backend == "azure":  # pragma: no cover
            self.blob = AzureBlobStore(s.azure_storage_connection_string, s.azure_storage_account_url)
            self.store = CosmosGraphStore(s.cosmos_endpoint, s.cosmos_key, s.cosmos_database)
        else:
            self.blob = LocalBlobStore(s.data_dir / "blob")
            self.store = LocalGraphStore(s.data_dir)
        try:
            r = redis_client if redis_client is not None else make_redis(s.redis_url)
        except Exception as exc:
            log.warning("Redis unavailable (%s); using in-process cache", exc)
            r = None
        self.cache = SemanticCache(r, s.cache_threshold, s.cache_ttl_s)
        self.telemetry = TelemetryStore(s.data_dir / "telemetry")
        self.observability = ObservabilityAgent(self.telemetry)
        self.sre = SREAgent(s)
        self.rca = RCAAgent(self.telemetry, s.data_dir / "rca", self.sre.status, s.faithfulness_retry_floor,
                            s.target_p95_ms)
        self.sre.subscribe(self.rca.on_alert)
        self.redteam = RedTeamGuard(s.max_query_chars)
        self.llm_primary = get_llm(s.llm_provider, s)
        self.llm_fallback = get_llm(s.fallback_llm_provider, s)
        self.chaos: dict = {}
        self._tenants: dict[str, TenantIndex] = {}
        self._lock = threading.RLock()
        self.hub = None
        self.workflow = None
        if start_hub:
            self.start()

    # ---- lifecycle ---------------------------------------------------------------------
    def start(self) -> "Runtime":
        from .mcp_hub import MCPHub
        from .workflow.graph import build_workflow
        if self.hub is None:
            self.hub = MCPHub(self)
        if self.workflow is None:
            self.workflow = build_workflow(self)
        return self

    def close(self) -> None:
        if self.hub:
            self.hub.close()

    # ---- tenants / indexes ---------------------------------------------------------------
    def valid_tenant(self, tenant: str) -> str:
        if not TENANT_RE.match(tenant or ""):
            raise UnknownTenant("invalid tenant id")
        return tenant

    def index(self, tenant: str) -> TenantIndex:
        self.valid_tenant(tenant)
        with self._lock:
            idx = self._tenants.get(tenant)
            if idx is not None:
                return idx
            loaded = self.store.load(tenant)
            if loaded is not None:
                idx = TenantIndex.from_snapshot(*loaded)
            elif self.blob.list(f"raw/{tenant}/") or seed_blobs_from_corpus(self.blob, self.settings.corpus_dir, tenant):
                idx, _ = self.ingest(tenant)
            else:
                raise UnknownTenant(f"unknown tenant {tenant}")
            self._tenants[tenant] = idx
            return idx

    def ingest(self, tenant: str) -> tuple[TenantIndex, dict]:
        self.valid_tenant(tenant)
        idx, report = ingest_tenant(tenant, self.blob, self.store, self.resolver, self.embedder,
                                    self.params["chunk_tokens"], self.params["chunk_overlap"])
        with self._lock:
            self._tenants[tenant] = idx
        return idx, report

    def tenants(self) -> list[str]:
        return sorted(set(self.store.tenants()) | set(self._tenants))

    # ---- hyper-parameters ------------------------------------------------------------------
    def update_params(self, **kw) -> dict:
        merged = {**self.params, **{k: v for k, v in kw.items() if k in self.params and v is not None}}
        validated = Settings(**{**self.settings.model_dump(), **merged}).hyperparameters()  # range checks
        self.params = validated
        self.cache.threshold = validated["cache_threshold"]
        return self.params

    # ---- retrieval used by the graph MCP server --------------------------------------------
    def traverse(self, tenant: str, seeds: list[str], max_hops: int, top_k_edges: int, query: str = "") -> dict:
        idx = self.index(tenant)
        max_hops = max(1, min(3, int(max_hops)))
        ids = []
        for s_ in seeds:
            e = s_ if s_ in idx.graph.nodes else self.resolver.resolve(s_)
            if e:
                ids.append(e)
        key_src = f"{sorted(ids)}|{max_hops}|{top_k_edges}|{sorted(intent_relations(query))}|{'' if ids else query}"
        key = hashlib.sha1(key_src.encode()).hexdigest()[:20]
        hit = self.cache.get_subgraph(tenant, idx.version, key)
        if hit is not None:
            hit["cache"] = "subgraph_hit"
            return hit
        sub = retrieve(idx, query or " ".join(ids), self.resolver, self.embedder, max_hops=max_hops,
                       top_k_edges=top_k_edges, rrf_k=self.params["rrf_k"], forced_seeds=ids)
        sub["cache"] = "miss"
        self.cache.put_subgraph(tenant, idx.version, key, sub)
        return sub
