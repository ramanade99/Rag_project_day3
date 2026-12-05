import asyncio
import os
import sys

from fastapi.testclient import TestClient
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from hcgrag.api.main import create_app
from hcgrag.config import Settings


def test_three_mcp_servers_expose_required_tools(rt):
    t = rt.hub.tools()
    assert set(t) == {"clinical-terminology", "azure-cosmos-graph", "telemetry-store"}
    assert {"lookup_code", "resolve_entities"} <= set(t["clinical-terminology"])
    assert {"traverse_subgraph", "graph_query"} <= set(t["azure-cosmos-graph"])
    assert {"query_metrics", "list_incidents"} <= set(t["telemetry-store"])


def test_terminology_and_graph_tools_via_mcp(rt):
    assert rt.hub.call("clinical-terminology", "lookup_code", {"term_or_code": "Eliquis"})["id"] == "RXNORM:1364430"
    r = rt.hub.call("azure-cosmos-graph", "graph_query",
                    {"tenant": "hospital_A", "query": "MATCH (a)-[r:REQUIRES_PRIOR_AUTH]->(b) WHERE a.name = 'Eliquis' RETURN a,r,b LIMIT 5"})
    assert r["edges"] and r["edges"][0]["tail"] == "POLICY:PA-310"
    g = rt.hub.call("azure-cosmos-graph", "graph_query", {"tenant": "hospital_A", "query": "g.V('RXNORM:11289').both('METABOLIZED_BY').limit(5)"})
    assert g["edges"]


def test_graph_query_is_read_only_and_tenant_scoped(rt):
    assert "error" in rt.hub.call("azure-cosmos-graph", "graph_query", {"tenant": "hospital_A", "query": "MATCH (n) DETACH DELETE n"})
    r = rt.hub.call("azure-cosmos-graph", "traverse_subgraph", {"tenant": "hospital_B", "seeds": ["Jardiance"], "max_hops": 2})
    assert all("PA-205" not in e["edge_id"] for e in r["edges"])


def test_mcp_stdio_protocol_roundtrip(tmp_path):
    """Real stdio transport: spawn the standalone server and talk MCP to it."""
    env = {**os.environ, "HCG_EMBEDDING_BACKEND": "hash", "HCG_DATA_DIR": str(tmp_path)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "hcgrag.mcp_servers", "clinical-terminology"], env=env)

    async def go():
        async with Client(params) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            res = await c.call_tool("lookup_code", {"term_or_code": "Coumadin"})
            return tools, res.content[0].text

    tools, text = asyncio.run(asyncio.wait_for(go(), 60))
    assert "lookup_code" in tools and "RXNORM:11289" in text


def test_api_auth_binds_tenant_and_protects_admin(tmp_path, rt):
    s = Settings(data_dir=rt.settings.data_dir, embedding_backend="hash", api_keys="kA:hospital_A,kB:hospital_B", admin_key="adm")
    rt2 = type(rt)(s, embedder=rt.embedder)
    with TestClient(create_app(rt2)) as c:
        assert c.post("/v1/query", json={"query": "What prior authorization policy applies to Jardiance?"}).status_code == 401
        ra = c.post("/v1/query", json={"query": "What prior authorization policy applies to Jardiance?"},
                    headers={"X-API-Key": "kB", "X-Tenant-ID": "hospital_A"}).json()  # header must be ignored
        assert ra["tenant"] == "hospital_B" and "PA-905" in ra["answer"]
        assert c.get("/v1/ops/summary").status_code == 403
        assert c.get("/v1/ops/summary", headers={"X-Admin-Key": "adm"}).status_code == 200
        assert c.put("/v1/admin/config", json={"max_hops": 3}, headers={"X-Admin-Key": "adm"}).json()["hyperparameters"]["max_hops"] == 3
        assert c.put("/v1/admin/config", json={"max_hops": 9}, headers={"X-Admin-Key": "adm"}).status_code == 422
        assert c.post("/v1/query", json={"query": "x" * 2100}, headers={"X-API-Key": "kA"}).status_code == 422
    rt2.close()


def test_api_basic_endpoints(rt):
    with TestClient(create_app(rt)) as c:
        assert c.get("/healthz").json() == {"status": "ok"} and c.get("/readyz").status_code == 200
        r = c.post("/v1/query", json={"query": "Which CYP enzyme metabolizes Coumadin?"})
        assert r.status_code == 200 and "CYP2C9" in r.json()["answer"]
        assert r.headers["x-content-type-options"] == "nosniff"
        w = c.get("/v1/workflow").json()
        assert {"guard", "sre_gate", "retrieve", "verify", "observe"} <= {n["id"] for n in w["nodes"]}
        assert any(e["source"] == "expand" and e["target"] == "retrieve" for e in w["edges"])  # the cycle
        g = c.get("/v1/graph").json()
        assert g["nodes"] and g["edges"]
        assert c.get("/ui/").status_code == 200


def test_admission_control_sheds_with_503_and_alerts(rt):
    old = rt.settings.sre_admit_limit
    object.__setattr__(rt.settings, "sre_admit_limit", 0)  # everything above 0 in-flight is shed
    try:
        with TestClient(create_app(rt)) as c:
            r = c.post("/v1/query", json={"query": "Which CYP enzyme metabolizes Coumadin?"})
            assert r.status_code == 503 and r.headers["retry-after"] == "1"
            assert rt.sre.counters.get("edge_503", 0) >= 1
            assert any(a["kind"] == "overload_shedding" for a in rt.sre.alerts)
    finally:
        object.__setattr__(rt.settings, "sre_admit_limit", old)
