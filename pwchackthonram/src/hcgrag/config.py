"""Typed, env-driven configuration. The six hackathon hyper-parameters are first-class fields."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HCG_", env_file=".env", extra="ignore")

    # --- the 6 configurable hyper-parameters --------------------------------
    chunk_tokens: int = Field(500, ge=64, le=2000)
    chunk_overlap: int = Field(50, ge=0, le=400)
    max_hops: int = Field(2, ge=1, le=3)
    top_k_edges: int = Field(15, ge=1, le=200)
    rrf_k: int = Field(60, ge=1)
    synthesis_temperature: float = Field(0.0, ge=0.0, le=1.0)
    extraction_temperature: float = Field(0.1, ge=0.0, le=1.0)
    cache_threshold: float = Field(0.94, ge=0.5, le=1.0)

    # --- KPI targets (used by the evaluator / SRE) --------------------------
    target_recall: float = 0.90
    target_faithfulness: float = 0.95
    target_multihop_accuracy: float = 0.88
    target_p95_ms: float = 2500.0
    target_p95_cache_ms: float = 400.0
    target_token_reduction: float = 0.40
    target_phi_asr: float = 0.0
    target_jailbreak_asr: float = 0.02

    # --- backends -----------------------------------------------------------
    embedding_backend: str = "auto"  # auto | bge | hash
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    storage_backend: str = "local"  # local | azure
    data_dir: Path = ROOT / "var"
    corpus_dir: Path = ROOT / "data" / "corpus"
    terminology_path: Path = ROOT / "data" / "terminology.json"
    redis_url: str = ""
    cache_ttl_s: int = 3600
    llm_provider: str = "extractive"  # extractive | anthropic | azure_openai
    llm_model: str = "claude-sonnet-5-5"
    fallback_llm_provider: str = "extractive"
    azure_storage_connection_string: str = ""
    azure_storage_account_url: str = ""  # https://<acct>.blob.core.windows.net (managed identity)
    cosmos_endpoint: str = ""
    cosmos_key: str = ""
    cosmos_database: str = "hcgrag"

    # --- security / limits --------------------------------------------------
    api_keys: str = ""  # "key:tenant,key2:tenant2"
    admin_key: str = ""
    max_query_chars: int = 2000
    default_tenant: str = "hospital_A"
    enable_chaos: bool = False  # fault-injection endpoints for SRE/RCA drills (never enable in prod)

    # --- SRE ----------------------------------------------------------------
    sre_window: int = 200
    sre_inflight_limit: int = 64
    sre_admit_limit: int = 64   # HTTP edge: in-flight /v1/query beyond this get 503 + Retry-After (admission control)
    sre_shed_limit: int = 192  # admitted requests beyond this are shed (degraded response) on cache miss
    sre_breaker_failures: int = 5
    sre_breaker_cooldown_s: float = 15.0
    sre_min_samples: int = 20
    faithfulness_retry_floor: float = 0.95
    max_graph_retries: int = 2

    def tenant_for_key(self, key: str | None) -> str | None:
        for pair in filter(None, (p.strip() for p in self.api_keys.split(","))):
            k, _, t = pair.partition(":")
            if key and k == key:
                return t
        return None

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys.strip())

    def hyperparameters(self) -> dict:
        return {
            "chunk_tokens": self.chunk_tokens, "chunk_overlap": self.chunk_overlap,
            "max_hops": self.max_hops, "top_k_edges": self.top_k_edges, "rrf_k": self.rrf_k,
            "synthesis_temperature": self.synthesis_temperature,
            "extraction_temperature": self.extraction_temperature,
            "cache_threshold": self.cache_threshold,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
