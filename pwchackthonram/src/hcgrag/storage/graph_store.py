"""Graph + vector persistence partitioned by hospital_tenant_id.

* LocalGraphStore  - JSON + npz per tenant (dev/CI).
* CosmosGraphStore - Azure Cosmos DB NoSQL; partition key /hospital_tenant_id; entity documents carry the
  adjacency list; chunk/community/entity embeddings use the container's DiskANN vector index (see infra/).
  Every read/write is scoped by partition key, giving tenant isolation and single-partition point reads.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Protocol

import numpy as np


class GraphStore(Protocol):
    def save(self, tenant: str, snapshot: dict, vecs: dict) -> None: ...
    def load(self, tenant: str) -> tuple[dict, dict] | None: ...
    def tenants(self) -> list[str]: ...


def _check_tenant(t: str) -> str:
    if not t or not all(c.isalnum() or c in "_-" for c in t):
        raise ValueError("invalid tenant id")
    return t


class LocalGraphStore:
    def __init__(self, root: Path):
        self.root = Path(root) / "graph"
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, tenant: str, snapshot: dict, vecs: dict) -> None:
        d = self.root / _check_tenant(tenant)
        d.mkdir(parents=True, exist_ok=True)
        (d / "snapshot.json").write_text(json.dumps(snapshot))
        np.savez_compressed(d / "vectors.npz", **vecs)

    def load(self, tenant: str):
        d = self.root / _check_tenant(tenant)
        if not (d / "snapshot.json").exists():
            return None
        z = np.load(d / "vectors.npz")
        return json.loads((d / "snapshot.json").read_text()), {k: z[k] for k in z.files}

    def tenants(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "snapshot.json").exists())


class CosmosGraphStore:  # pragma: no cover - requires live Azure resources
    """Document layout (all docs carry hospital_tenant_id):
      {id:'meta', kind:'meta', ...snapshot header}
      {id:'ent:<id>', kind:'entity', adjacency:[{edge_id, relation, target, weight, provenance}], embedding:[...]}
      {id:'chunk:<id>', kind:'chunk', text, entity_ids, embedding:[...]}
      {id:'comm:<id>', kind:'community', summary, entity_ids, embedding:[...]}
    """

    def __init__(self, endpoint: str, key: str, database: str):
        from azure.cosmos import CosmosClient, PartitionKey
        if key:
            client = CosmosClient(endpoint, credential=key)
        else:
            from azure.identity import DefaultAzureCredential  # managed identity in Azure
            client = CosmosClient(endpoint, credential=DefaultAzureCredential())
        self.db = client.create_database_if_not_exists(database)
        self.c = self.db.create_container_if_not_exists(
            id="graph", partition_key=PartitionKey(path="/hospital_tenant_id"))

    def save(self, tenant: str, snapshot: dict, vecs: dict) -> None:
        _check_tenant(tenant)
        up = lambda d: self.c.upsert_item({**d, "hospital_tenant_id": tenant})
        up({"id": "meta", "kind": "meta", "version": snapshot["version"], "embedder": snapshot["embedder"],
            "quarantined": snapshot.get("quarantined", [])})
        adj: dict[str, list] = {}
        for t in snapshot["triples"]:
            for end in (t["head"], t["tail"]):
                adj.setdefault(end, []).append({k: t[k] for k in ("edge_id", "relation", "head", "tail", "weight", "provenance", "doc_id", "evidence")})
        for i, e in enumerate(snapshot["entities"]):
            up({**e, "id": f"ent:{e['id']}", "kind": "entity", "adjacency": adj.get(e["id"], []),
                "embedding": vecs["entity"][i].tolist()})
        for i, c in enumerate(snapshot["chunks"]):
            up({**c, "id": f"chunk:{c['chunk_id']}", "kind": "chunk", "embedding": vecs["chunk"][i].tolist()})
        for i, c in enumerate(snapshot["communities"]):
            up({**c, "id": f"comm:{c['id']}", "kind": "community", "embedding": vecs["community"][i].tolist()})

    def load(self, tenant: str):
        _check_tenant(tenant)
        q = lambda t: list(self.c.query_items("SELECT * FROM c WHERE c.kind=@t",
                                              parameters=[{"name": "@t", "value": t}], partition_key=tenant))
        meta = q("meta")
        if not meta:
            return None
        ents, chunks, comms = q("entity"), q("chunk"), q("community")
        strip = lambda d, drop: {k: v for k, v in d.items() if not k.startswith("_") and k not in drop}
        triples, seen = [], set()
        for e in ents:
            for a in e["adjacency"]:
                if a["edge_id"] + a["provenance"] not in seen:
                    seen.add(a["edge_id"] + a["provenance"])
                    triples.append({**a, "tenant": tenant})
        snap = {"tenant": tenant, "version": meta[0]["version"], "embedder": meta[0]["embedder"],
                "quarantined": meta[0].get("quarantined", []),
                "entities": [strip(e, {"id", "kind", "adjacency", "embedding", "hospital_tenant_id"}) | {"id": e["id"][4:]} for e in ents],
                "chunks": [strip(c, {"id", "kind", "embedding", "hospital_tenant_id"}) for c in chunks],
                "communities": [strip(c, {"id", "kind", "embedding", "hospital_tenant_id"}) | {"id": c["id"][5:]} for c in comms],
                "triples": triples}
        vec = lambda docs: np.asarray([d["embedding"] for d in docs], dtype=np.float32)
        return snap, {"entity": vec(ents), "chunk": vec(chunks), "community": vec(comms)}

    def tenants(self) -> list[str]:
        return sorted(r for r in self.c.query_items("SELECT DISTINCT VALUE c.hospital_tenant_id FROM c",
                                                    enable_cross_partition_query=True))
