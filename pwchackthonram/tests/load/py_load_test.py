"""Dependency-light load harness (asyncio + httpx) for environments without k6/JMeter.
Same staged ramp and thresholds as k6_stress_test.js; writes JSON + Markdown to tests/load/.
   python tests/load/py_load_test.py --base http://localhost:8000 --peak 1000 --stage-secs 10 [--api-key K --admin-key A]
NOTE: a single load-generator process is bounded by the host CPU; for the real 1,000 VU test run k6/JMeter
from a separate machine against the Azure endpoint."""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
QUESTIONS = [q["question"] for q in json.loads((HERE.parent.parent / "data/eval/eval_set.json").read_text())["questions"] if q["tenant"] == "hospital_A"]
SUFFIX = ["", " Please be concise.", " (for audit)", " Cite sources."]


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))] if v else 0.0


async def vu(client, stop_at, target_fn, vid, res, headers):
    while time.time() < stop_at:
        if vid >= target_fn():  # this VU is above the current stage target: idle
            await asyncio.sleep(0.2)
            continue
        base = random.choice(QUESTIONS)
        q = base if random.random() < 0.6 else base + random.choice(SUFFIX)
        t0 = time.perf_counter()
        try:
            r = await client.post("/v1/query", json={"query": q, "max_hops": random.choice([2, 3])}, headers=headers)
            ms = (time.perf_counter() - t0) * 1000
            body = r.json() if r.status_code == 200 else {}
            res.append({"ms": ms, "ok": r.status_code == 200, "status": r.status_code, "hit": body.get("cache_hit", False),
                        "degraded": body.get("degraded", False),
                        "throttled": any("hop throttle" in x for x in body.get("sre", {}).get("reasons", []))})
        except Exception:
            res.append({"ms": (time.perf_counter() - t0) * 1000, "ok": False, "status": 0, "hit": False, "degraded": False, "throttled": False})
        await asyncio.sleep(0.3 + random.random() * 0.7)


def render_html(rep: dict) -> str:
    import html
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(json.dumps(v))}</td></tr>" for k, v in rep.items() if k != "thresholds")
    th = "".join(f"<li style='color:{'green' if v else 'crimson'}'>{html.escape(k)}: {'PASS' if v else 'FAIL'}</li>" for k, v in rep["thresholds"].items())
    return ("<!doctype html><meta charset=utf-8><title>Load report</title><style>body{font:14px system-ui;margin:2em}"
            "td{border:1px solid #ddd;padding:4px 10px}table{border-collapse:collapse}</style>"
            f"<h2>Load test report</h2><ul>{th}</ul><table>{rows}</table>")


async def main(a):
    headers = {"X-Tenant-ID": "hospital_A", **({"X-API-Key": a.api_key} if a.api_key else {})}
    stages = [(a.stage_secs, 50), (a.stage_secs * 2, a.peak // 2), (a.stage_secs * 2, a.peak), (a.stage_secs * 2, a.peak), (a.stage_secs, 0)]
    total = sum(d for d, _ in stages)
    t_start = time.time()
    state = {"target": 0}

    def target():
        el, prev_t, acc = time.time() - t_start, 0, 0
        for d, tgt in stages:
            if el < acc + d:
                frac = (el - acc) / d
                return int(prev_t + (tgt - prev_t) * frac)
            acc, prev_t = acc + d, tgt
        return 0

    res: list[dict] = []
    limits = httpx.Limits(max_connections=a.peak + 50, max_keepalive_connections=a.peak + 50)
    async with httpx.AsyncClient(base_url=a.base, timeout=10, limits=limits) as client:
        tasks = [asyncio.create_task(vu(client, t_start + total, target, i, res, headers)) for i in range(a.peak)]
        await asyncio.gather(*tasks)
        admin = {"X-Admin-Key": a.admin_key} if a.admin_key else {}
        ops = (await client.get("/v1/ops/summary", headers=admin))
        ops = ops.json() if ops.status_code == 200 else {}
    ok = [r for r in res if r["ok"]]
    miss = [r["ms"] for r in ok if not r["hit"]]
    hit = [r["ms"] for r in ok if r["hit"]]
    rep = {"base": a.base, "peak_vus": a.peak, "duration_s": total, "requests": len(res),
           "rps": round(len(res) / total, 1), "error_rate": round(1 - len(ok) / max(1, len(res)), 4),
           "latency_ms": {"p50": pct([r["ms"] for r in ok], 50), "p95": pct([r["ms"] for r in ok], 95), "p99": pct([r["ms"] for r in ok], 99),
                          "p95_cache_miss": pct(miss, 95), "p95_cache_hit": pct(hit, 95)},
           "cache_hit_ratio": round(len(hit) / max(1, len(ok)), 3), "degraded_ratio": round(sum(r["degraded"] for r in ok) / max(1, len(ok)), 4),
           "hop_throttled_ratio": round(sum(r["throttled"] for r in ok) / max(1, len(ok)), 4),
           "thresholds": {}, "sre": ops.get("sre", {}).get("counters"), "breaker_final": ops.get("sre", {}).get("breaker"),
           "incidents": [i["kind"] for i in ops.get("incidents", [])]}
    rep["thresholds"] = {"p95_lt_2500": rep["latency_ms"]["p95"] < 2500, "error_rate_lt_1pct": rep["error_rate"] < 0.01,
                         "p95_cache_hit_lt_400": rep["latency_ms"]["p95_cache_hit"] < 400}
    out = Path(a.out)
    out.write_text(json.dumps(rep, indent=1))
    out.with_suffix(".html").write_text(render_html(rep))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--peak", type=int, default=1000)
    ap.add_argument("--stage-secs", type=int, default=10)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--admin-key", default="")
    ap.add_argument("--out", default=str(HERE / "py_load_summary.json"))
    asyncio.run(main(ap.parse_args()))
