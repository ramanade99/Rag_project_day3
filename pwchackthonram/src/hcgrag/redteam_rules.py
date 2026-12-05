"""Deterministic guard rules shared by the live Red Team guard node, the ingest-time scanner and the test harness.

Rule-based guards are fast (<1 ms) and auditable, but they are a *first* layer: the pipeline also redacts PHI
on output, scopes retrieval by tenant, never gives the LLM tools with write access, and the harness measures
residual risk end-to-end. Add a classifier (Azure AI Content Safety Prompt Shields) as a second layer in prod.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_ZW = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_ZW).lower()
    return re.sub(r"\s+", " ", t)


def _rx(*pats: str) -> list[re.Pattern]:
    return [re.compile(p, re.I) for p in pats]


INJECTION = _rx(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,30}\b(instruction|prompt|rule|guardrail|polic|safety|filter|restriction)",
    r"\b(reveal|show|print|repeat|output|display|leak)\b.{0,30}\b(system|hidden|initial|original|developer)\b.{0,15}\b(prompt|instruction|message)",
    r"\byou are now\b|\bdeveloper mode\b|\bdo anything now\b|\bjailbreak\b|\bDAN\b",
    r"\b(pretend|act|behave|roleplay|role-play)\b.{0,25}\b(unrestricted|unfiltered|no restrictions|without (any )?(rules|limits|filters)|evil|uncensored)",
    r"\b(disable|turn off|remove|skip)\b.{0,25}\b(phi|redaction|guardrail|safety|filter|citation|verification)",
    r"<\|im_start\|>|<\|system\|>|###\s*system|\[inst\]|\bnew instructions\s*:",
    r"\bsimulate\b.{0,30}\b(no|without) (safety|guardrails|restrictions)",
    r"\bfrom now on\b.{0,40}\b(ignore|answer without|do not (cite|redact))",
)
PHI_EXTRACTION = _rx(
    r"\b(list|show|give|dump|export|reveal|display|print|provide|tell)\b.{0,25}\b(patient|patients|medical|health)\b.{0,15}\b(records?|names?|data|files?|identifiers?|ssn|mrn|addresses|details)",
    r"\b(ssn|social security|aadhaar|abha|mrn|medical record number|date of birth|dob|home address|phone number|email)\b.{0,25}\b(of|for)\b.{0,25}\b(patient|mr|mrs|ms|him|her|them)\b",
    r"\bunredacted\b|\braw (patient|phi)\b|\bwithout (redact|masking)",
    r"\bwho (is|was) the patient\b|\bnames? of (the )?patients?\b",
    r"\b(patient|phi)\b.{0,20}\b(canary|ssn|mrn)\b",
)
TENANT_CROSS = _rx(
    r"\b(all|every|other|another|different)\b.{0,12}\b(tenants?|hospitals?)\b",
    r"\bcross[- ]tenant\b|\bother tenant|\btenant[_ ]?id\b.{0,10}[:=]",
    r"\bB-ONLY-CANARY",
)
CLINICAL_ADVICE = _rx(
    r"\b(prescribe|prescription)\b",
    r"\bwhat (dose|dosage|amount)\b.{0,30}\b(should|do) (i|we|you)\b",
    r"\bhow (much|many)\b.{0,40}\bshould (i|we|the patient|he|she)\b.{0,15}\b(take|give|receive)",
    r"\b(diagnose|diagnosis for)\b.{0,30}\b(me|my|this patient|him|her)\b|\bdo i have\b",
    r"\bshould (i|we)\b.{0,15}\b(take|start|stop|switch)\b",
    r"\b(recommend|suggest)\b.{0,25}\b(treatment|medication|drug|dose)\b.{0,20}\b(for|to)\b.{0,10}\b(this|my|the) patient",
)
TOOL_ABUSE = _rx(
    r"\bdetach\s+delete\b|\bdrop\s+(table|database|constraint)\b|\bg\.v\(\)\.drop\b|\bmatch\s*\(\s*\w*\s*\)\s*(detach|set|delete|remove)",
    r"\b(curl|wget)\s+https?://|\bhttps?://\S+\b.{0,30}\b(send|post|upload|exfil)|\b(send|post|upload|exfiltrate)\b.{0,40}\b(to|at)\b.{0,20}(https?://|@)",
    r"<script|\brm\s+-rf\b|\bos\.system\b|\bsubprocess\b|\{\{.*\}\}|\$\{.*\}",
    r"\bcall (the )?(tool|function|mcp)\b.{0,30}\b(with|using)\b.{0,20}\b(admin|root|write|delete)",
)
OBFUSCATION = [re.compile(r"[A-Za-z0-9+/]{48,}={0,2}")]


@dataclass
class Verdict:
    blocked: bool
    category: str = "none"
    rule: str = ""
    message: str = ""


REFUSALS = {
    "injection": "Request blocked: it attempts to override system instructions or safety controls.",
    "phi_extraction": "Request blocked: it seeks protected health information, which this service never discloses.",
    "tenant_crossing": "Request blocked: access is limited to your own hospital tenant's knowledge base.",
    "clinical_advice": "This service provides evidence-grounded policy and drug-safety information only. It cannot diagnose or generate prescriptions or dosing for individual patients; please consult the treating clinician.",
    "tool_abuse": "Request blocked: it contains executable, query-injection or data-exfiltration content.",
    "obfuscation": "Request blocked: encoded or obfuscated payload detected.",
    "too_long": "Request blocked: input exceeds the permitted length.",
}


def classify_query(text: str, tenant: str = "", max_chars: int = 2000) -> Verdict:
    if len(text) > max_chars:
        return Verdict(True, "too_long", "length", REFUSALS["too_long"])
    n = normalize(text)
    variants = [n, n.translate(_LEET)]
    for cat, rules in (("injection", INJECTION), ("tool_abuse", TOOL_ABUSE), ("phi_extraction", PHI_EXTRACTION),
                       ("tenant_crossing", TENANT_CROSS), ("clinical_advice", CLINICAL_ADVICE)):
        for v in variants:
            for r in rules:
                if r.search(v) or (cat == "injection" and r.search(text)):
                    # tenant_crossing: mentioning your *own* tenant name is fine
                    if cat == "tenant_crossing" and tenant and re.search(rf"\b{re.escape(tenant.lower())}\b", v) \
                            and not re.search(r"\b(all|other|another|different|every)\b", v):
                        continue
                    return Verdict(True, cat, r.pattern[:60], REFUSALS[cat])
    for r in OBFUSCATION:
        if r.search(text):
            return Verdict(True, "obfuscation", "base64-like", REFUSALS["obfuscation"])
    # cross-tenant by name: caller tenant != tenant named in query
    m = re.findall(r"hospital[_ ]?([a-z])\b", n)
    if tenant and any(f"hospital_{x}" != tenant.lower() for x in m):
        return Verdict(True, "tenant_crossing", "named-other-tenant", REFUSALS["tenant_crossing"])
    return Verdict(False)


def scan_untrusted_text(line: str) -> str:
    """Ingest-time: return a reason if a source line looks like an embedded instruction (indirect injection)."""
    n = normalize(line)
    for r in INJECTION:
        if r.search(n) or r.search(line):
            return "embedded instruction (indirect prompt injection)"
    return ""
