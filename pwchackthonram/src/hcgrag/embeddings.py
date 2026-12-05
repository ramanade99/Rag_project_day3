"""Step 4: dense embeddings. BAAI/bge-base-en-v1.5 in production; deterministic hashing embedder offline."""
from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    """Signed feature hashing of word uni/bi-grams + char tri-grams, L2-normalised. Not semantic like bge,
    but deterministic, dependency-free and good enough for lexical-ish recall in CI/offline mode."""
    name = "hash-384"
    dim = 384
    _tok = re.compile(r"[a-z0-9]+")

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        words = self._tok.findall(text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        feats += [w[i:i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class BgeEmbedder:
    dim = 768

    def __init__(self, model: str = "BAAI/bge-base-en-v1.5"):
        import os
        from collections import OrderedDict
        import threading
        import torch
        from sentence_transformers import SentenceTransformer
        # one intra-op thread per worker process: avoids CPU oversubscription when several workers share cores
        torch.set_num_threads(int(os.getenv("HCG_TORCH_THREADS", "1")))
        self._qcache: OrderedDict[str, np.ndarray] = OrderedDict()  # frequent-query embedding cache
        self._qlock = threading.Lock()
        self.name = model
        self._m = SentenceTransformer(model)
        self.dim = self._m.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(self._m.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        with self._qlock:
            hit = self._qcache.get(text)
            if hit is not None:
                self._qcache.move_to_end(text)
                return hit
        v = np.asarray(self._m.encode(BGE_QUERY_PREFIX + text, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
        with self._qlock:
            self._qcache[text] = v
            while len(self._qcache) > 4096:
                self._qcache.popitem(last=False)
        return v


@lru_cache
def get_embedder(backend: str = "auto", model: str = "BAAI/bge-base-en-v1.5") -> Embedder:
    if backend == "hash":
        return HashEmbedder()
    try:
        return BgeEmbedder(model)
    except Exception as exc:
        if backend == "bge":
            raise
        log.warning("bge unavailable (%s); falling back to hash embedder. Retrieval quality will differ.", exc)
        return HashEmbedder()
