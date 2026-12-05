import fakeredis
import numpy as np

from hcgrag.storage.cache import SemanticCache


def _v(*x):
    v = np.array(x, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_threshold_and_tenant_isolation_memory_and_redis():
    for client in (None, fakeredis.FakeRedis()):
        c = SemanticCache(client, threshold=0.94)
        c.store("A", "v1", "q", _v(1, 0, 0), {"answer": "x"})
        assert c.lookup("A", "v1", _v(1, 0.05, 0))[0] == {"answer": "x"}      # cos ~0.9988 -> hit
        assert c.lookup("A", "v1", _v(1, 0.5, 0))[0] is None                   # cos ~0.894 -> miss
        assert c.lookup("B", "v1", _v(1, 0, 0))[0] is None                     # other tenant
        assert c.lookup("A", "v2", _v(1, 0, 0))[0] is None                     # corpus version changed
        assert c.stats()["semantic_hits"] == 1


def test_subgraph_cache_roundtrip():
    c = SemanticCache(fakeredis.FakeRedis())
    assert c.get_subgraph("A", "v", "k") is None
    c.put_subgraph("A", "v", "k", {"edges": [1]})
    assert c.get_subgraph("A", "v", "k") == {"edges": [1]}
    assert c.get_subgraph("B", "v", "k") is None


def test_cache_failure_does_not_raise():
    class Broken:
        def lrange(self, *a): raise ConnectionError("down")
        def setex(self, *a): raise ConnectionError("down")
        def lpush(self, *a): raise ConnectionError("down")
    c = SemanticCache(Broken())
    c.store("A", "v", "q", _v(1, 0), {"a": 1})
    assert c.lookup("A", "v", _v(1, 0))[0] is None
