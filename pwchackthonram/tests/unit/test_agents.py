import time

from hcgrag.agents.rca import RCAAgent
from hcgrag.agents.sre import SREAgent
from hcgrag.config import Settings
from hcgrag.telemetry import TelemetryStore
from hcgrag.verifier import verify_answer


def _sre(**kw):
    return SREAgent(Settings(sre_min_samples=5, sre_breaker_cooldown_s=0.2, **kw))


def test_sre_throttles_hops_on_high_p95_and_alerts():
    s, alerts = _sre(), []
    s.subscribe(alerts.append)
    for _ in range(10):
        s.gate(2)
        s.release(2300.0, True)  # > 0.8 * 2500
    d = s.gate(3)
    assert d.allow and d.max_hops == 1 and any("hop throttle" in r for r in d.reasons)
    assert any(a["kind"] == "latency_pressure" for a in alerts)


def test_sre_routes_to_fallback_after_429():
    s = _sre()
    s.gate(2)
    s.release(10, True, rate_limited=True)
    assert s.gate(2).route == "fallback"


def test_circuit_breaker_open_halfopen_close():
    s = _sre(sre_breaker_failures=3)
    for _ in range(3):
        assert s.gate(2).allow
        s.release(5, False)
    d = s.gate(2)
    assert not d.allow and d.breaker == "open"
    time.sleep(0.25)
    probe = s.gate(2)  # half-open probe
    assert probe.allow and probe.breaker == "half_open"
    assert not s.gate(2).allow  # only one probe at a time
    s.release(5, True)
    assert s.status()["breaker"] == "closed"


def test_rca_report_correlates_mcp_failures(tmp_path):
    store = TelemetryStore(tmp_path)
    for i in range(30):
        store.add_trace({"ts": time.time(), "latency_ms": 200 + (3000 if i % 3 == 0 else 0), "query": "q",
                         "stage_ms": {"retrieve": 3000 if i % 3 == 0 else 20, "synthesize": 5},
                         "mcp": [{"server": "mcp-azure-cosmos-graph", "tool": "traverse_subgraph", "error": "timeout"}] if i % 3 == 0 else [],
                         "faithfulness": 1.0})
    rca = RCAAgent(store, tmp_path / "rca", lambda: {"breaker": "closed", "counters": {"llm_429": 2}})
    rep = rca.analyze({"ts": time.time(), "kind": "latency_pressure", "severity": "warning", "message": "p95 high", "context": {}})
    text = rep["report"]
    assert "# Root Cause Analysis" in text and "mcp_tool_failure" in text and "graph_traversal_slow" in text
    assert "llm_rate_limit" in text and (tmp_path / "rca").glob("RCA-*.md")


def test_verifier_flags_hallucinated_and_uncited_claims():
    edges = [{"edge_id": "E:A|R|B", "evidence": "Warfarin is metabolized by CYP2C9.", "head_name": "Warfarin",
              "tail_name": "CYP2C9", "relation": "METABOLIZED_BY", "chunk_ids": ["c1"]}]
    good = "- Warfarin is metabolized by CYP2C9. [Source: d | E:A|R|B]"
    fake_num = "- Warfarin is metabolized by CYP2C9 at 500 mg daily. [Source: d | E:A|R|B]"
    fake_cite = "- Warfarin is metabolized by CYP2C9. [Source: d | E:X|R|Y]"
    nocite = "- Warfarin is metabolized by CYP2C9."
    assert verify_answer(good, edges)["faithfulness"] == 1.0
    for bad in (fake_num, fake_cite, nocite):
        assert verify_answer(bad, edges)["faithfulness"] == 0.0


def test_rca_ranks_mcp_failures_above_symptom_stage(tmp_path):
    store = TelemetryStore(tmp_path)
    for i in range(40):
        bad = i % 2 == 0
        store.add_trace({"ts": time.time(), "latency_ms": 3200 if bad else 30, "query": "q",
                         "stage_ms": {"retrieve": 3100 if bad else 10},
                         "mcp": [{"server": "mcp-clinical-terminology", "tool": "resolve_entities", "error": "timeout"}] if bad else [],
                         "faithfulness": 1.0})
    rca = RCAAgent(store, tmp_path / "rca")
    rep = rca.analyze({"ts": time.time(), "kind": "latency_pressure", "severity": "warning", "message": "p95", "context": {}})
    ids = [f["id"] for f in rep["findings"]]
    assert ids[0] == "mcp_tool_failure" and ids.index("mcp_tool_failure") < ids.index("graph_traversal_slow")
