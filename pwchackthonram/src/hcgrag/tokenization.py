"""Step 3a: sub-word tokenisation for strict context budgeting (tiktoken; approximate fallback)."""
from __future__ import annotations

import logging
from functools import lru_cache

log = logging.getLogger(__name__)


@lru_cache
def _enc():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # offline first run, etc.
        log.warning("tiktoken unavailable (%s); using len/4 approximation", exc)
        return None


def encode(text: str) -> list[int]:
    e = _enc()
    return e.encode(text) if e else list(range(max(1, len(text) // 4)))


def count_tokens(text: str) -> int:
    e = _enc()
    return len(e.encode(text)) if e else max(1, len(text) // 4)


def truncate_to_tokens(text: str, budget: int) -> str:
    e = _enc()
    if not e:
        return text[: budget * 4]
    ids = e.encode(text)
    return text if len(ids) <= budget else e.decode(ids[:budget])


def fit_to_budget(items: list[str], budget: int) -> list[str]:
    """Greedy: keep items in order until the token budget is exhausted."""
    out, used = [], 0
    for it in items:
        n = count_tokens(it)
        if used + n > budget:
            break
        out.append(it)
        used += n
    return out
