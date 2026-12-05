"""Agent 2 - SRE: continuous health check + circuit breaker.

Signals: rolling P95 latency (cache misses), in-flight concurrency, LLM HTTP 429, Cosmos RU throttling (429/
x-ms-retry-after), error rate. Actions: throttle max_hops to 1, route to the fallback model, open the breaker
(fail fast / serve degraded) and emit alerts that trigger the RCA agent.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from ..config import Settings
from ..telemetry import pctl


@dataclass
class Decision:
    allow: bool = True
    max_hops: int = 2
    route: str = "primary"  # primary | fallback
    breaker: str = "closed"
    reasons: list[str] = field(default_factory=list)


class SREAgent:
    def __init__(self, s: Settings):
        self.s = s
        self.lock = threading.Lock()
        self.lat: deque[float] = deque(maxlen=s.sre_window)
        self.results: deque[int] = deque(maxlen=50)  # 1 = failure
        self.inflight = 0
        self.consec_fail = 0
        self.breaker = "closed"
        self.opened_at = 0.0
        self.last_429 = 0.0
        self.last_throttle = 0.0
        self.alerts: deque[dict] = deque(maxlen=200)
        self._last_alert: dict[str, float] = {}
        self.subscribers: list[Callable[[dict], None]] = []
        self.counters = {"hop_throttles": 0, "fallback_routes": 0, "breaker_trips": 0, "shed_requests": 0,
                         "llm_429": 0, "cosmos_throttles": 0}
        self._probe_inflight = False
        self.http_inflight = 0  # admitted HTTP requests incl. those queued for a worker thread

    # ---- lifecycle ----------------------------------------------------------------
    def subscribe(self, fn: Callable[[dict], None]) -> None:
        self.subscribers.append(fn)

    def p95(self) -> float:
        with self.lock:
            return pctl(list(self.lat), 95) if len(self.lat) >= self.s.sre_min_samples else 0.0

    def gate(self, requested_hops: int) -> Decision:
        now = time.time()
        d = Decision(max_hops=requested_hops)
        with self.lock:
            self.inflight += 1
            inflight = self.inflight
            if self.breaker == "open":
                if now - self.opened_at >= self.s.sre_breaker_cooldown_s and not self._probe_inflight:
                    self.breaker = "half_open"
                    self._probe_inflight = True
                else:
                    d.allow, d.breaker = False, "open"
                    d.reasons.append("circuit breaker open")
                    self.counters["shed_requests"] += 1
                    self.inflight -= 1  # request will not call release()
                    return d
            elif self.breaker == "half_open":
                if self._probe_inflight:
                    d.allow, d.breaker = False, "half_open"
                    d.reasons.append("breaker half-open: probe in progress")
                    self.counters["shed_requests"] += 1
                    self.inflight -= 1
                    return d
            d.breaker = self.breaker
        p95 = self.p95()
        limit = self.s.sre_inflight_limit
        inflight = max(inflight, self.http_inflight)
        if inflight > self.s.sre_shed_limit:  # bounded queue: shed uncached work instead of queueing for seconds
            d.allow, d.reasons = False, [f"load shedding (inflight={inflight} > {self.s.sre_shed_limit})"]
            with self.lock:
                self.counters["shed_requests"] += 1
                self.inflight -= 1
            self._alert("overload_shedding", "critical", f"in-flight {inflight} exceeds shed limit; serving degraded responses",
                        {"inflight": inflight, "p95_ms": p95})
            return d
        if p95 > 0.8 * self.s.target_p95_ms or inflight > 0.75 * limit:
            if requested_hops > 1:
                d.max_hops = 1
                d.reasons.append(f"hop throttle (p95={p95:.0f}ms, inflight={inflight})")
                with self.lock:
                    self.counters["hop_throttles"] += 1
                self._alert("latency_pressure", "warning",
                            f"P95 {p95:.0f}ms / inflight {inflight}: max_hops reduced to 1", {"p95_ms": p95, "inflight": inflight})
        if now - self.last_429 < 30:
            d.route = "fallback"
            d.reasons.append("recent LLM 429: fallback model")
            with self.lock:
                self.counters["fallback_routes"] += 1
        return d

    def shed_at_edge(self, inflight: int) -> None:
        with self.lock:
            self.counters["shed_requests"] += 1
            self.counters["edge_503"] = self.counters.get("edge_503", 0) + 1
        self._alert("overload_shedding", "critical",
                    f"admission control: in-flight {inflight} >= {self.s.sre_admit_limit}; returning 503 + Retry-After",
                    {"inflight": inflight, "p95_ms": self.p95()})

    def release(self, latency_ms: float, ok: bool, *, cache_hit: bool = False, rate_limited: bool = False,
                cosmos_throttled: bool = False) -> None:
        now = time.time()
        trip = False
        with self.lock:
            self.inflight = max(0, self.inflight - 1)
            if not cache_hit:
                self.lat.append(latency_ms)
            self.results.append(0 if ok else 1)
            if rate_limited:
                self.last_429 = now
                self.counters["llm_429"] += 1
            if cosmos_throttled:
                self.last_throttle = now
                self.counters["cosmos_throttles"] += 1
            self.consec_fail = 0 if ok else self.consec_fail + 1
            if self.breaker == "half_open":
                self._probe_inflight = False
                if ok:
                    self.breaker = "closed"
                else:
                    self.breaker, self.opened_at = "open", now
            elif self.breaker == "closed":
                recent = list(self.results)[-20:]
                err_rate = sum(recent) / len(recent) if len(recent) >= 10 else 0
                if self.consec_fail >= self.s.sre_breaker_failures or err_rate > 0.5:
                    self.breaker, self.opened_at = "open", now
                    self.counters["breaker_trips"] += 1
                    trip = True
        if trip:
            self._alert("breaker_open", "critical", "Circuit breaker opened after repeated failures",
                        {"consecutive_failures": self.consec_fail})
        if rate_limited:
            self._alert("llm_rate_limited", "warning", "LLM returned HTTP 429; routing to fallback model", {})
        if cosmos_throttled:
            self._alert("cosmos_throttled", "warning", "Cosmos DB RU/s throttling detected", {})

    def _alert(self, kind: str, severity: str, msg: str, ctx: dict) -> None:
        now = time.time()
        with self.lock:
            if now - self._last_alert.get(kind, 0) < 5:
                return
            self._last_alert[kind] = now
            alert = {"ts": now, "kind": kind, "severity": severity, "message": msg, "context": ctx}
            self.alerts.append(alert)
        for fn in self.subscribers:
            try:
                fn(alert)
            except Exception:  # pragma: no cover
                pass

    def raise_alert(self, kind: str, severity: str, msg: str, ctx: dict | None = None) -> None:
        self._alert(kind, severity, msg, ctx or {})

    def status(self) -> dict:
        with self.lock:
            return {"breaker": self.breaker, "inflight": self.inflight, "p95_ms": pctl(list(self.lat), 95),
                    "samples": len(self.lat), "counters": dict(self.counters),
                    "recent_alerts": list(self.alerts)[-10:]}
