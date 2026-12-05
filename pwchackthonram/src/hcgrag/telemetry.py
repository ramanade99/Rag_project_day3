"""Telemetry store: JSONL on disk (+ in-memory ring buffer). Cosmos DB / Azure Monitor sinks plug in via `sinks`.

Traces never contain raw user text: only the *redacted* query is stored (PHI never reaches logs).
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable


def pctl(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return float(s[k])


class TelemetryStore:
    def __init__(self, root: Path | None = None, capacity: int = 5000):
        self.root = Path(root) if root else None
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
        self.traces: deque[dict] = deque(maxlen=capacity)
        self.incidents: deque[dict] = deque(maxlen=500)
        self.rca_reports: deque[dict] = deque(maxlen=50)
        self.sinks: list[Callable[[str, dict], None]] = []
        self._lock = threading.Lock()
        self._fh: dict = {}
        self._last_flush = time.time()

    def _append(self, name: str, rec: dict) -> None:
        if self.root:
            fh = self._fh.get(name)
            if fh is None:
                fh = self._fh[name] = open(self.root / f"{name}.jsonl", "a", buffering=1 << 16)
            fh.write(json.dumps(rec, default=str) + "\n")
            if time.time() - self._last_flush > 1.0:  # batched durability: flush at most once a second
                self.flush()
        for s in self.sinks:
            try:
                s(name, rec)
            except Exception:
                pass

    def flush(self) -> None:
        for fh in self._fh.values():
            fh.flush()
        self._last_flush = time.time()

    def add_trace(self, trace: dict) -> None:
        with self._lock:
            self.traces.append(trace)
            self._append("traces", trace)

    def add_incident(self, inc: dict) -> None:
        with self._lock:
            self.incidents.append(inc)
            self._append("incidents", inc)

    def add_rca(self, rep: dict) -> None:
        with self._lock:
            self.rca_reports.append(rep)

    def recent(self, n: int = 100, **flt) -> list[dict]:
        with self._lock:
            items = list(self.traces)
        for k, v in flt.items():
            items = [t for t in items if t.get(k) == v]
        return items[-n:]

    def window(self, seconds: float) -> list[dict]:
        cut = time.time() - seconds
        with self._lock:
            return [t for t in self.traces if t.get("ts", 0) >= cut]
