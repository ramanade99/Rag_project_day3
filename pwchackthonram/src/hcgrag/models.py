"""Core domain objects. Plain dataclasses keep (de)serialisation explicit and dependency-free."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Entity:
    id: str  # canonical, e.g. RXNORM:11289, ICD10:N18.3, CYP:3A4, POLICY:PA-101
    name: str
    type: str  # Drug | Condition | Enzyme | Policy | Procedure | Regulation | Concept
    aliases: list[str] = field(default_factory=list)
    codes: dict[str, str] = field(default_factory=dict)
    description: str = ""
    chunk_ids: list[str] = field(default_factory=list)  # entity -> chunks pointer
    tenant: str = ""


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    tenant: str
    section: str
    text: str
    n_tokens: int
    entity_ids: list[str] = field(default_factory=list)  # chunk -> entities pointer
    position: int = 0


@dataclass
class Triple:
    head: str  # entity id
    relation: str
    tail: str  # entity id
    provenance: str  # chunk id
    doc_id: str
    evidence: str  # supporting sentence (what is injected into the LLM, not the whole chunk)
    weight: float = 1.0
    tenant: str = ""

    @property
    def edge_id(self) -> str:
        return f"E:{self.head}|{self.relation}|{self.tail}"

    def cite(self) -> str:
        return f"[Source: {self.doc_id} | {self.edge_id}]"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["edge_id"] = self.edge_id
        return d


@dataclass
class Community:
    id: str
    tenant: str
    entity_ids: list[str]
    summary: str


@dataclass
class Document:
    doc_id: str
    tenant: str
    text: str
    source: str = ""
    meta: dict = field(default_factory=dict)
