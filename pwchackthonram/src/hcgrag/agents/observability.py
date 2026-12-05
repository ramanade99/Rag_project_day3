"""Agent 1 - Observability: asynchronous post-execution telemetry node.

The LangGraph `observe` node only enqueues the trace (O(1)); a daemon worker persists it and updates rolling
KPIs, so telemetry can never add latency to, or fail, the request path.
"""
from __future__ import annotations

import logging
import queue
import threading
from collections import deque

from ..telemetry import TelemetryStore, pctl

log = logging.getLogger(__name__)


class ObservabilityAgent:
    def __init__(self, store: TelemetryStore, window: int = 500):
        self.store = store
        self.q: queue.Queue[dict | None] = queue.Queue(maxsize=10000)
        self.dropped = 0
        self.lat = deque(maxlen=window)
        self.lat_miss = deque(maxlen=window)
        self.lat_hit = deque(maxlen=window)
        self.faith = deque(maxlen=window)
        self.coverage = deque(maxlen=window)
        self.recall = deque(maxlen=window)
        self.cache_flags = deque(maxlen=window)
        self.prompt_tokens = 0
        self.baseline_tokens = 0
        self.n = 0
        self.stage_ms: dict[str, deque] = {}
        self._worker = threading.Thread(target=self._run, daemon=True, name="observability")
        self._worker.start()

    def emit(self, trace: dict) -> None:
        try:
            self.q.put_nowait(trace)
        except queue.Full:
            self.dropped += 1

    def flush(self, timeout: float = 2.0) -> None:
        """Test helper / graceful shutdown: wait until the queue drained."""
        import time
        t0 = time.time()
        while not self.q.empty() and time.time() - t0 < timeout:
            time.sleep(0.01)
        time.sleep(0.02)

    def _run(self) -> None:
        while True:
            t = self.q.get()
            if t is None:
                return
            try:
                self.store.add_trace(t)
                self._update(t)
            except Exception:  # pragma: no cover
                log.exception("observability worker error")

    def _update(self, t: dict) -> None:
        self.n += 1
        lat = t.get("latency_ms", 0.0)
        self.lat.append(lat)
        (self.lat_hit if t.get("cache_hit") else self.lat_miss).append(lat)
        self.cache_flags.append(1 if t.get("cache_hit") else 0)
        if not t.get("blocked") and t.get("faithfulness") is not None:
            self.faith.append(t["faithfulness"])
            self.coverage.append(t.get("citation_coverage", 0.0))
            self.recall.append(t.get("evidence_coverage", 0.0))
        tok = t.get("tokens", {})
        self.prompt_tokens += tok.get("prompt_tokens", 0)
        self.baseline_tokens += tok.get("baseline_context_tokens", 0) if not t.get("blocked") else 0
        for k, v in (t.get("stage_ms") or {}).items():
            self.stage_ms.setdefault(k, deque(maxlen=500)).append(v)

    def summary(self) -> dict:
        avg = lambda d: round(sum(d) / len(d), 4) if d else None
        red = (1 - self.prompt_tokens / self.baseline_tokens) if self.baseline_tokens else None
        return {
            "requests": self.n, "dropped_traces": self.dropped,
            "latency_ms": {"p50": pctl(list(self.lat), 50), "p95": pctl(list(self.lat), 95),
                           "p95_cache_miss": pctl(list(self.lat_miss), 95), "p95_cache_hit": pctl(list(self.lat_hit), 95)},
            "cache_hit_ratio": avg(self.cache_flags),
            "rolling_faithfulness": avg(self.faith), "rolling_citation_coverage": avg(self.coverage),
            "rolling_evidence_coverage": avg(self.recall),
            "token_reduction_effective": round(red, 4) if red is not None else None,
            "stage_p95_ms": {k: pctl(list(v), 95) for k, v in self.stage_ms.items()},
        }
