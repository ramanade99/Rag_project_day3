"""Step 3b: canonical medical entity resolution (brand / generic / ICD-10 / RxNorm -> one node id)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..models import Entity

POLICY_RE = re.compile(r"\b(?:PA|BILL|REN-SOP|DDI-GL|FORM|POL-PRIV|POL)-[A-Z0-9-]*\d[A-Z0-9-]*\b")
CPT_RE = re.compile(r"\bCPT\s?(\d{5})\b")
ICD_RE = re.compile(r"\b([A-TV-Z]\d{2}(?:\.\d{1,3})?)\b")
RX_RE = re.compile(r"\bRxNorm[:\s]+(\d{2,8})\b", re.I)


@dataclass
class Mention:
    start: int
    end: int
    entity_id: str
    surface: str


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


class EntityResolver:
    """Alias -> canonical id. Short all-caps aliases are matched case-sensitively to avoid noise."""

    def __init__(self, entities: list[Entity]):
        self.entities: dict[str, Entity] = {e.id: e for e in entities}
        self.alias: dict[str, str] = {}
        self.code_index: dict[str, str] = {}
        for e in entities:
            for a in {e.name, *e.aliases}:
                self.alias[_norm(a)] = e.id
            for system, code in e.codes.items():
                self.code_index[f"{system.lower()}:{code.lower()}"] = e.id
        names = sorted({a for e in entities for a in {e.name, *e.aliases}}, key=len, reverse=True)
        self._cs = [n for n in names if len(n) <= 4 and (n.isupper() or any(c.isdigit() for c in n))]
        ci = [n for n in names if n not in self._cs]
        self._ci_re = re.compile(r"(?<![\w-])(" + "|".join(re.escape(n) for n in ci) + r")(?![\w-])", re.I) if ci else None
        self._cs_re = re.compile(r"(?<![\w-])(" + "|".join(re.escape(n) for n in self._cs) + r")(?![\w-])") if self._cs else None

    @classmethod
    def from_file(cls, path: Path) -> "EntityResolver":
        raw = json.loads(Path(path).read_text())
        return cls([Entity(**e) for e in raw["entities"]])

    # ---- lookups -----------------------------------------------------------------
    def resolve(self, text: str) -> str | None:
        key = _norm(text)
        if key in self.alias:
            return self.alias[key]
        m = re.match(r"(rxnorm|icd-10|icd10|cpt)[:\s]+(\S+)$", key)
        if m:
            sys = "icd-10" if m.group(1) in {"icd-10", "icd10"} else m.group(1)
            return self.code_index.get(f"{sys}:{m.group(2)}")
        return None

    def find_mentions(self, text: str) -> list[Mention]:
        """Non-overlapping, left-to-right mentions of known entities and pattern-based codes."""
        cands: list[Mention] = []
        for rx in (self._ci_re, self._cs_re):
            if rx:
                for m in rx.finditer(text):
                    eid = self.alias.get(_norm(m.group(1)))
                    if eid:
                        cands.append(Mention(m.start(1), m.end(1), eid, m.group(1)))
        for m in POLICY_RE.finditer(text):
            cands.append(Mention(m.start(), m.end(), f"POLICY:{m.group(0)}", m.group(0)))
        for m in CPT_RE.finditer(text):
            eid = self.code_index.get(f"cpt:{m.group(1)}", f"CPT:{m.group(1)}")
            cands.append(Mention(m.start(), m.end(), eid, m.group(0)))
        for m in ICD_RE.finditer(text):
            eid = self.code_index.get(f"icd-10:{m.group(1).lower()}")
            if eid:
                cands.append(Mention(m.start(1), m.end(1), eid, m.group(1)))
        for m in RX_RE.finditer(text):
            eid = self.code_index.get(f"rxnorm:{m.group(1)}")
            if eid:
                cands.append(Mention(m.start(), m.end(), eid, m.group(0)))
        cands.sort(key=lambda c: (c.start, -(c.end - c.start)))
        out: list[Mention] = []
        last_end = -1
        for c in cands:
            if c.start >= last_end:
                out.append(c)
                last_end = c.end
        return out

    def ensure(self, entity_id: str, surface: str, tenant: str) -> Entity:
        """Return the entity, creating a tenant-local node for unseen policy/procedure codes."""
        if entity_id in self.entities:
            return self.entities[entity_id]
        kind = entity_id.split(":", 1)[0]
        etype = {"POLICY": "Policy", "CPT": "Procedure"}.get(kind, "Concept")
        ent = Entity(id=entity_id, name=surface, type=etype, aliases=[surface], tenant=tenant)
        self.entities[entity_id] = ent
        self.alias[_norm(surface)] = entity_id
        return ent
