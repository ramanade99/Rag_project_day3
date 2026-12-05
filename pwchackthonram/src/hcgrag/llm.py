"""LLM layer: deterministic extractive synthesiser (offline, T=0) and LangChain chat models (Anthropic / Azure OpenAI).

Provider failures are normalised to RateLimited / LLMError so the SRE agent can route to the fallback model.
"""
from __future__ import annotations

import os
import re

from langchain_core.messages import HumanMessage, SystemMessage

from .config import Settings
from .index.hybrid import intent_relations


class LLMError(Exception):
    pass


class RateLimited(LLMError):
    pass


NO_EVIDENCE = "Insufficient evidence in the verified knowledge graph to answer this question."
DISCLAIMER = "Note: reference information from verified policy sources only; not diagnostic or prescribing advice."


class ExtractiveLLM:
    """Builds the answer only from retrieved evidence sentences, each with its citation. Faithful by construction;
    used offline, in CI and as the SRE fallback route."""
    name = "extractive"

    def synthesize(self, system: str, question: str, context: str, edges: list[dict], path_ids: list[str]) -> str:
        if not edges:
            return NO_EVIDENCE
        rels = intent_relations(question)
        pset = set(path_ids)
        top = edges[0]["score"] or 1.0
        picked, seen = [], set()
        for e in edges:
            rel_ok = e["edge_id"] in pset or e["relation"] in rels or e["score"] >= 0.6 * top
            key = e["evidence"].strip().lower()
            if rel_ok and key not in seen:
                seen.add(key)
                picked.append(e)
            if len(picked) >= 12:
                break
        picked = picked or edges[:3]
        lines = ["**Evidence-grounded answer**"]
        chain = [e for e in picked if e["edge_id"] in pset]
        if len(chain) >= 2:
            lines.append("Multi-hop reasoning chain:")
        for e in picked:
            ev = e["evidence"].strip()
            ev = ev if ev.endswith((".", ")")) else ev + "."
            lines.append(f"- {ev} [Source: {e['doc_id']} | {e['edge_id']}]")
        lines.append(DISCLAIMER)
        return "\n".join(lines)


class ChatLLM:
    def __init__(self, model, name: str):
        self.model = model
        self.name = name

    def synthesize(self, system: str, question: str, context: str, edges: list[dict], path_ids: list[str]) -> str:
        from .prompts import build_user_prompt
        try:
            msg = self.model.invoke([SystemMessage(content=system), HumanMessage(content=build_user_prompt(question, context))])
        except Exception as exc:
            code = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            if code == 429 or "ratelimit" in type(exc).__name__.lower() or "rate limit" in str(exc).lower():
                raise RateLimited(str(exc)) from exc
            raise LLMError(str(exc)) from exc
        text = msg.content if isinstance(msg.content, str) else "".join(
            b.get("text", "") for b in msg.content if isinstance(b, dict))
        return text.strip()


def build_llm(provider: str, s: Settings, temperature: float | None = None):
    t = s.synthesis_temperature if temperature is None else temperature
    if provider == "extractive":
        return ExtractiveLLM()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=s.llm_model, temperature=t, timeout=30, max_retries=0)
    if provider == "azure_openai":
        from langchain_openai import AzureChatOpenAI
        return AzureChatOpenAI(azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"], temperature=t,
                               timeout=30, max_retries=0)
    raise ValueError(f"unknown llm provider {provider}")


def get_llm(provider: str, s: Settings):
    if provider == "extractive":
        return ExtractiveLLM()
    return ChatLLM(build_llm(provider, s), provider)
