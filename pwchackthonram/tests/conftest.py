import tempfile
from pathlib import Path

import pytest

from hcgrag.config import Settings
from hcgrag.embeddings import HashEmbedder
from hcgrag.ingestion.entities import EntityResolver
from hcgrag.runtime import Runtime


@pytest.fixture(scope="session")
def settings():
    return Settings(data_dir=Path(tempfile.mkdtemp()), embedding_backend="hash")


@pytest.fixture(scope="session")
def resolver(settings):
    return EntityResolver.from_file(settings.terminology_path)


@pytest.fixture(scope="session")
def rt(settings):
    r = Runtime(settings, embedder=HashEmbedder(), start_hub=True)
    for t in ("hospital_A", "hospital_B"):
        r.index(t)
    yield r
    r.close()


@pytest.fixture()
def fresh_rt(tmp_path):
    """Isolated runtime (own cache/SRE/telemetry) for tests that mutate state."""
    r = Runtime(Settings(data_dir=tmp_path, embedding_backend="hash"), embedder=HashEmbedder(), start_hub=True)
    r.index("hospital_A")
    yield r
    r.close()
