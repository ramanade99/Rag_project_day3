"""Raw-document and graph-snapshot storage: Azure Blob Storage in prod, local directory otherwise."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class BlobStore(Protocol):
    def list(self, prefix: str) -> list[str]: ...
    def get(self, name: str) -> bytes: ...
    def put(self, name: str, data: bytes) -> None: ...


def _safe(name: str) -> str:
    if ".." in Path(name).parts or name.startswith("/"):
        raise ValueError("invalid blob name")
    return name


class LocalBlobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self, prefix: str) -> list[str]:
        base = self.root / _safe(prefix)
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())

    def get(self, name: str) -> bytes:
        return (self.root / _safe(name)).read_bytes()

    def put(self, name: str, data: bytes) -> None:
        p = self.root / _safe(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


class AzureBlobStore:  # pragma: no cover - requires live Azure resources
    def __init__(self, connection_string: str = "", account_url: str = "", container: str = "hcgrag"):
        from azure.storage.blob import BlobServiceClient
        if connection_string:
            svc = BlobServiceClient.from_connection_string(connection_string)
        else:  # managed identity / workload identity (preferred in Azure)
            from azure.identity import DefaultAzureCredential
            svc = BlobServiceClient(account_url, credential=DefaultAzureCredential())
        self.c = svc.get_container_client(container)
        try:
            self.c.create_container()
        except Exception:
            pass

    def list(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self.c.list_blobs(name_starts_with=_safe(prefix)))

    def get(self, name: str) -> bytes:
        return self.c.download_blob(_safe(name)).readall()

    def put(self, name: str, data: bytes) -> None:
        self.c.upload_blob(_safe(name), data, overwrite=True)
