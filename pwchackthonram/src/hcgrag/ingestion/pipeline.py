"""Steps 1-6 orchestration: Blob -> load -> chunk -> extract -> resolve -> embed -> index -> persist."""
from __future__ import annotations

import logging
import time
from pathlib import Path

from ..embeddings import Embedder
from ..index.knowledge_index import TenantIndex, build_tenant_index
from ..storage.blob import BlobStore
from ..storage.graph_store import GraphStore
from .entities import EntityResolver
from .loaders import load_document

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".docx", ".md", ".txt", ".json", ".csv"}


def seed_blobs_from_corpus(blob: BlobStore, corpus_dir: Path, tenant: str) -> int:
    n = 0
    for p in sorted((Path(corpus_dir) / tenant).glob("*")):
        if p.suffix.lower() in SUPPORTED:
            blob.put(f"raw/{tenant}/{p.name}", p.read_bytes())
            n += 1
    return n


def ingest_tenant(tenant: str, blob: BlobStore, store: GraphStore, resolver: EntityResolver,
                  embedder: Embedder, size: int = 500, overlap: int = 50) -> tuple[TenantIndex, dict]:
    t0 = time.perf_counter()
    docs, skipped = [], []
    for name in blob.list(f"raw/{tenant}/"):
        try:
            docs.append(load_document(Path(name).name, blob.get(name), tenant))
        except Exception as exc:  # one bad file must not abort the batch
            log.error("skipping %s: %s", name, exc)
            skipped.append({"name": name, "error": str(exc)})
    if not docs:
        raise FileNotFoundError(f"no source documents for tenant {tenant}")
    idx, triples = build_tenant_index(tenant, docs, resolver, embedder, size, overlap)
    snap, vecs = idx.to_snapshot()
    store.save(tenant, snap, vecs)
    # snapshot also archived to Blob for DR / reproducibility
    blob.put(f"snapshots/{tenant}/{idx.version}.json", __import__("json").dumps(snap).encode())
    report = {"tenant": tenant, "documents": len(docs), "chunks": len(idx.chunks), "triples": len(triples),
              "nodes": len(idx.graph.nodes), "edges": len(idx.graph.edges), "communities": len(idx.communities),
              "version": idx.version, "embedder": embedder.name, "quarantined": idx.quarantined,
              "skipped": skipped, "seconds": round(time.perf_counter() - t0, 2)}
    return idx, report
