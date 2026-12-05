"""Typed LangChain @tool functions bound to the LangGraph reasoning nodes (tenant is bound per request, so the
model can never choose or change it)."""
from __future__ import annotations

from langchain_core.tools import tool

from .phi import redact
from .verifier import verify_claim


def make_tools(rt, tenant: str, mcp_log: list | None = None):
    @tool
    def phi_redaction_scrubber(text: str) -> str:
        """Redact HIPAA/DISHA identifiers (SSN, Aadhaar, ABHA, PAN, MRN, phone, email, DOB, IP, names) from text."""
        return redact(text)[0]

    @tool
    def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2) -> dict:
        """Retrieve the pruned 1-3 hop clinical subgraph around canonical seed entities (names, codes or ids)."""
        return rt.hub.call("azure-cosmos-graph", "traverse_subgraph",
                           {"tenant": tenant, "seeds": seed_entities, "max_hops": max_hops,
                            "top_k_edges": rt.params["top_k_edges"]}, mcp_log)

    @tool
    def citation_verifier(claim: str, subgraph_context: dict) -> dict:
        """Check that a claim cites edges present in the subgraph context and is supported by their evidence."""
        return verify_claim(claim, subgraph_context.get("edges", []))

    return {"phi_redaction_scrubber": phi_redaction_scrubber,
            "multi_hop_subgraph_retriever": multi_hop_subgraph_retriever,
            "citation_verifier": citation_verifier}
