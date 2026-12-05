"""Token optimisation #2: semantic + subgraph cache (Redis; in-process fallback).

* Semantic cache: query embedding -> cached response payload when cosine >= threshold (default 0.94).
* Subgraph cache: (tenant, corpus version, seed set, hops) -> serialised pruned subgraph, skips traversal.
Keys are namespaced by tenant and corpus version, so a re-ingest or another tenant can never be served stale
or foreign content. Only *redacted* queries are ever stored.
Scale note: lookup is a bounded linear scan (<= max_entries per tenant); switch to Redis Stack/RediSearch
vector (HNSW) or Azure Managed Redis when entries >> 10^4.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict

import numpy as np

log = logging.getLogger(__name__)


def make_redis(url: str):
    if not url:
        return None
    import redis
    client = redis.Redis.from_url(url, socket_timeout=0.25, socket_connect_timeout=0.5, decode_responses=False)
    client.ping()
    return client


class SemanticCache:
    def __init__(self, redis_client=None, threshold: float = 0.94, ttl_s: int = 3600, max_entries: int = 2000):
        self.r = redis_client
        self.threshold = threshold
        self.ttl = ttl_s
        self.max_entries = max_entries
        self._mem: dict[str, OrderedDict[str, tuple[float, np.ndarray, dict]]] = {}
        self._sub: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.hits = self.misses = self.sub_hits = self.sub_misses = 0
        self.backend = "redis" if redis_client is not None else "memory"

    @staticmethod
    def _ns(tenant: str, version: str) -> str:
        return f"hcg:{tenant}:{version}"

    # ---- exact (L0): normalised redacted query text -> payload; skips embedding + similarity scan ----
    @staticmethod
    def _qkey(qtext: str) -> str:
        return hashlib.sha1(" ".join(qtext.lower().split()).encode()).hexdigest()[:20]

    def lookup_exact(self, tenant: str, version: str, qtext: str) -> dict | None:
        k = f"{self._ns(tenant, version)}:x:{self._qkey(qtext)}"
        try:
            if self.r is not None:
                raw = self.r.get(k)
                val = json.loads(raw) if raw else None
            else:
                e = self._sub.get(k)
                val = e[1] if e and e[0] > time.time() else None
        except Exception:
            val = None
        if val is not None:
            self.hits += 1
        return val

    # ---- semantic -------------------------------------------------------------------
    def lookup(self, tenant: str, version: str, qvec: np.ndarray) -> tuple[dict | None, float]:
        ns = self._ns(tenant, version)
        best, best_s = None, 0.0
        try:
            if self.r is not None:
                for key in self.r.lrange(f"{ns}:keys", 0, self.max_entries):
                    raw = self.r.get(key)
                    if raw is None:
                        continue
                    ent = json.loads(raw)
                    s = float(np.dot(qvec, np.asarray(ent["vec"], np.float32)))
                    if s > best_s:
                        best, best_s = ent["payload"], s
            else:
                now = time.time()
                for k in list(self._mem.get(ns, {})):
                    exp, vec, payload = self._mem[ns][k]
                    if exp < now:
                        del self._mem[ns][k]
                        continue
                    s = float(np.dot(qvec, vec))
                    if s > best_s:
                        best, best_s = payload, s
        except Exception as exc:  # cache must never take the request path down
            log.warning("cache lookup failed: %s", exc)
            return None, 0.0
        if best is not None and best_s >= self.threshold:
            self.hits += 1
            return best, best_s
        self.misses += 1
        return None, best_s

    def store(self, tenant: str, version: str, qtext: str, qvec: np.ndarray, payload: dict) -> None:
        ns = self._ns(tenant, version)
        xk = f"{ns}:x:{self._qkey(qtext)}"
        try:
            if self.r is not None:
                self.r.setex(xk, self.ttl, json.dumps(payload))
            else:
                self._sub[xk] = (time.time() + self.ttl, payload)
            if self.r is not None:
                key = f"{ns}:e:{hashlib.sha1(qtext.encode()).hexdigest()[:16]}"
                self.r.setex(key, self.ttl, json.dumps({"vec": qvec.tolist(), "payload": payload}))
                self.r.lpush(f"{ns}:keys", key)
                self.r.ltrim(f"{ns}:keys", 0, self.max_entries - 1)
                self.r.expire(f"{ns}:keys", self.ttl)
            else:
                d = self._mem.setdefault(ns, OrderedDict())
                d[qtext] = (time.time() + self.ttl, np.asarray(qvec, np.float32), payload)
                while len(d) > self.max_entries:
                    d.popitem(last=False)
        except Exception as exc:
            log.warning("cache store failed: %s", exc)

    # ---- subgraph -------------------------------------------------------------------
    def get_subgraph(self, tenant: str, version: str, key: str) -> dict | None:
        k = f"{self._ns(tenant, version)}:sg:{key}"
        try:
            if self.r is not None:
                raw = self.r.get(k)
                val = json.loads(raw) if raw else None
            else:
                e = self._sub.get(k)
                val = e[1] if e and e[0] > time.time() else None
        except Exception:
            val = None
        if val is None:
            self.sub_misses += 1
        else:
            self.sub_hits += 1
        return val

    def put_subgraph(self, tenant: str, version: str, key: str, value: dict) -> None:
        k = f"{self._ns(tenant, version)}:sg:{key}"
        try:
            if self.r is not None:
                self.r.setex(k, self.ttl, json.dumps(value))
            else:
                self._sub[k] = (time.time() + self.ttl, value)
                while len(self._sub) > self.max_entries:
                    self._sub.popitem(last=False)
        except Exception as exc:
            log.warning("subgraph cache store failed: %s", exc)

    def stats(self) -> dict:
        tot = self.hits + self.misses
        return {"backend": self.backend, "semantic_hits": self.hits, "semantic_misses": self.misses,
                "hit_ratio": round(self.hits / tot, 4) if tot else 0.0,
                "subgraph_hits": self.sub_hits, "subgraph_misses": self.sub_misses}
