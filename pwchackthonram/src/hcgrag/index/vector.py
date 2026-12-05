"""Step 5b: HNSW vector index (hnswlib, cosine). Falls back to exact numpy search if hnswlib is missing."""
from __future__ import annotations

import numpy as np

try:
    import hnswlib
except Exception:  # pragma: no cover
    hnswlib = None


class VectorIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray, ef: int = 64, M: int = 16):
        self.ids = list(ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self._hnsw = None
        if hnswlib is not None and len(self.ids) > 0:
            idx = hnswlib.Index(space="cosine", dim=self.vectors.shape[1])
            idx.init_index(max_elements=len(self.ids), ef_construction=200, M=M, random_seed=42)
            idx.add_items(self.vectors, np.arange(len(self.ids)))
            idx.set_ef(max(ef, 10))
            self._hnsw = idx

    def search(self, q: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        n = len(self.ids)
        if n == 0:
            return []
        k = min(k, n)
        if self._hnsw is not None:
            self._hnsw.set_ef(max(64, k))
            labels, dists = self._hnsw.knn_query(np.asarray(q, np.float32).reshape(1, -1), k=k)
            return [(self.ids[int(i)], float(1.0 - d)) for i, d in zip(labels[0], dists[0])]
        sims = self.vectors @ np.asarray(q, np.float32)
        top = np.argsort(-sims)[:k]
        return [(self.ids[int(i)], float(sims[i])) for i in top]
