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
        from sentence_transformers import SentenceTransformer
        self.name = model
        self._m = SentenceTransformer(model)
        self.dim = self._m.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(self._m.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self._m.encode(BGE_QUERY_PREFIX + text, normalize_embeddings=True), dtype=np.float32)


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
