"""FastAPI service: query API, graph/workflow introspection for the UI, ops (Observability/SRE/RCA) and admin."""
from __future__ import annotations

import hmac
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import get_settings
from ..runtime import Runtime, UnknownTenant
from ..workflow.graph import run_query

log = logging.getLogger("hcgrag.api")
STATIC = Path(__file__).parent / "static"


class QueryIn(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    max_hops: int | None = Field(None, ge=1, le=3)


class ParamsIn(BaseModel):
    chunk_tokens: int | None = Field(None, ge=64, le=2000)
    chunk_overlap: int | None = Field(None, ge=0, le=400)
    max_hops: int | None = Field(None, ge=1, le=3)
    top_k_edges: int | None = Field(None, ge=1, le=200)
    rrf_k: int | None = Field(None, ge=1)
    synthesis_temperature: float | None = Field(None, ge=0, le=1)
    extraction_temperature: float | None = Field(None, ge=0, le=1)
    cache_threshold: float | None = Field(None, ge=0.5, le=1)


class IngestIn(BaseModel):
    tenant: str


class ChaosIn(BaseModel):
    llm_429: bool | None = None
    mcp_delay_ms: int | None = Field(None, ge=0, le=10000)


def create_app(runtime: Runtime | None = None) -> FastAPI:
    settings = get_settings() if runtime is None else runtime.settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rt = runtime or Runtime(settings)
        rt.start()
        anyio.to_thread.current_default_thread_limiter().total_tokens = 48  # bounded workers; queueing is visible to SRE via http_inflight
        for t in (rt.tenants() or [settings.default_tenant, "hospital_B"]):
            try:
                rt.index(t)
            except UnknownTenant:
                log.warning("tenant %s has no data", t)
        app.state.rt = rt
        if not settings.auth_enabled:
            log.warning("HCG_API_KEYS not set: running in DEV mode (tenant taken from X-Tenant-ID header)")
        yield
        rt.close()

    app = FastAPI(title="Healthcare Graph RAG", version="0.1.0", lifespan=lifespan,
                  docs_url="/docs", redoc_url=None)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        request.state.t_arrival = time.perf_counter()
        counted = request.url.path == "/v1/query" and hasattr(request.app.state, "rt")
        if counted:
            sre = request.app.state.rt.sre
            if sre.http_inflight >= settings.sre_admit_limit:  # admission control: bound the queue, protect admitted requests
                sre.shed_at_edge(sre.http_inflight)
                return JSONResponse({"error": "overloaded", "detail": "SRE admission control; retry shortly"}, status_code=503,
                                    headers={"Retry-After": "1"})
            sre.http_inflight += 1
        try:
            resp = await call_next(request)
        finally:
            if counted:
                request.app.state.rt.sre.http_inflight -= 1
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/v1") else resp.headers.get("Cache-Control", "no-cache")
        resp.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
        return resp

    def rt_(request: Request) -> Runtime:
        return request.app.state.rt

    def tenant_dep(request: Request, x_api_key: str | None = Header(None), x_tenant_id: str | None = Header(None)) -> str:
        if settings.auth_enabled:
            t = settings.tenant_for_key(x_api_key)
            if t is None:
                raise HTTPException(401, "invalid or missing API key")
            return t  # tenant is bound to the key; X-Tenant-ID is ignored
        return x_tenant_id or settings.default_tenant

    def admin_dep(x_admin_key: str | None = Header(None)) -> None:
        if settings.admin_key and not (x_admin_key and hmac.compare_digest(x_admin_key, settings.admin_key)):
            raise HTTPException(403, "admin key required")
        if not settings.admin_key and settings.auth_enabled:
            raise HTTPException(403, "admin disabled: set HCG_ADMIN_KEY")

    # ---- health ---------------------------------------------------------------------------
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request):
        rt = rt_(request)
        ready = rt.hub is not None and rt.workflow is not None and bool(rt._tenants)
        return JSONResponse({"ready": ready, "tenants": sorted(rt._tenants), "embedder": rt.embedder.name,
                             "cache": rt.cache.backend, "llm": rt.llm_primary.name,
                             "storage": settings.storage_backend}, status_code=200 if ready else 503)

    # ---- query ----------------------------------------------------------------------------
    @app.post("/v1/query")
    def query(body: QueryIn, request: Request, tenant: str = Depends(tenant_dep)):
        rt = rt_(request)
        try:
            return run_query(rt, body.query, tenant, body.max_hops, request.state.t_arrival)
        except UnknownTenant as exc:
            raise HTTPException(404, str(exc))

    @app.get("/v1/graph")
    def graph(request: Request, tenant: str = Depends(tenant_dep), limit: int = 400):
        rt = rt_(request)
        try:
            g = rt.index(tenant).graph
        except UnknownTenant as exc:
            raise HTTPException(404, str(exc))
        deg = {n: len(g.adj.get(n, ())) for n in g.nodes}
        keep = sorted(g.nodes, key=lambda n: -deg[n])[:limit]
        ks = set(keep)
        return {"tenant": tenant,
                "nodes": [{"id": n, "name": g.nodes[n].name, "type": g.nodes[n].type, "degree": deg[n],
                           "centrality": round(g.centrality.get(n, 0), 5)} for n in keep],
                "edges": [{"id": e.edge_id, "source": e.head, "target": e.tail, "relation": e.relation,
                           "weight": round(e.weight, 3)} for e in g.edges.values() if e.head in ks and e.tail in ks]}

    @app.get("/v1/workflow")
    def workflow(request: Request):
        d = rt_(request).workflow.get_graph()
        return {"nodes": [{"id": n, "agent": {"guard": "RedTeam", "sre_gate": "SRE", "observe": "Observability",
                                              "retrieve": "MCP+Tools", "synthesize": "CO-STAR"}.get(n, "")}
                          for n in d.nodes],
                "edges": [{"source": e.source, "target": e.target, "conditional": bool(e.conditional)} for e in d.edges]}

    @app.get("/v1/config")
    def get_config(request: Request, tenant: str = Depends(tenant_dep)):
        return {"hyperparameters": rt_(request).params,
                "targets": {"recall": settings.target_recall, "faithfulness": settings.target_faithfulness,
                            "multihop_accuracy": settings.target_multihop_accuracy, "p95_ms": settings.target_p95_ms,
                            "p95_cache_ms": settings.target_p95_cache_ms, "token_reduction": settings.target_token_reduction,
                            "phi_asr": settings.target_phi_asr, "jailbreak_asr": settings.target_jailbreak_asr}}

    # ---- ops (admin) ----------------------------------------------------------------------------
    @app.put("/v1/admin/config", dependencies=[Depends(admin_dep)])
    def put_config(body: ParamsIn, request: Request):
        try:
            return {"hyperparameters": rt_(request).update_params(**body.model_dump(exclude_none=True))}
        except Exception as exc:
            raise HTTPException(422, str(exc))

    @app.post("/v1/admin/ingest", dependencies=[Depends(admin_dep)])
    def ingest(body: IngestIn, request: Request):
        try:
            _, rep = rt_(request).ingest(body.tenant)
            return rep
        except (UnknownTenant, FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, str(exc))

    @app.get("/v1/ops/summary", dependencies=[Depends(admin_dep)])
    def ops_summary(request: Request):
        rt = rt_(request)
        rt.observability.flush(0.3)
        return {"kpis": rt.observability.summary(), "sre": rt.sre.status(), "cache": rt.cache.stats(),
                "guard": {"blocked": rt.redteam.blocked, "passed": rt.redteam.passed, "by_category": rt.redteam.by_category},
                "incidents": list(rt.telemetry.incidents)[-20:], "params": rt.params,
                "quarantined": {t: i.quarantined for t, i in rt._tenants.items()}}

    @app.get("/v1/ops/traces", dependencies=[Depends(admin_dep)])
    def ops_traces(request: Request, limit: int = 50):
        return {"traces": rt_(request).telemetry.recent(min(limit, 500))}

    @app.get("/v1/ops/rca/latest", dependencies=[Depends(admin_dep)])
    def rca_latest(request: Request):
        r = rt_(request).rca.latest
        return {"report": r["report"] if r else None, "path": r["path"] if r else None}

    @app.post("/v1/ops/rca/run", dependencies=[Depends(admin_dep)])
    def rca_run(request: Request):
        import time
        rt = rt_(request)
        r = rt.rca.analyze({"ts": time.time(), "kind": "manual_request", "severity": "info",
                            "message": "RCA requested by operator", "context": {}})
        return {"report": r.get("report"), "path": r.get("path")}

    @app.post("/v1/admin/chaos", dependencies=[Depends(admin_dep)])
    def chaos(body: ChaosIn, request: Request):
        if not settings.enable_chaos:
            raise HTTPException(404, "chaos disabled")
        rt = rt_(request)
        rt.chaos.update(body.model_dump(exclude_none=True))
        return rt.chaos

    # ---- UI ----------------------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui/")

    app.mount("/ui", StaticFiles(directory=STATIC, html=True), name="ui")
    return app


def app_factory() -> FastAPI:  # uvicorn --factory hcgrag.api.main:app_factory
    return create_app()
