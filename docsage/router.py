"""Query understanding: intent routing, follow-up detection and decomposition.

The intent decides the retrieval plan:

=============  ==========================================================
intent          plan
=============  ==========================================================
lookup          single query, top_k chunks
definition      + glossary definition injected as extra evidence
numeric         table chunks get a small prior, answer must quote figures
comparison      decompose into one sub-query per compared item, RRF-merge
multi_hop       LLM (or rule) decomposition into sub-questions, RRF-merge,
                larger context budget
=============  ==========================================================
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_FOLLOWUP_START = ("and ", "what about", "how about", "same for", "also ", "then ", "but ", "what if",
                   "in that case", "for ", "ok ", "okay ")
_REFERRING = {"it", "its", "that", "this", "these", "those", "they", "them", "their", "same", "above",
              "previous", "earlier", "instead", "else", "too", "he", "she", "his", "her", "there"}


@dataclass
class Route:
    intent: str
    sub_queries: list[str] = field(default_factory=list)
    is_followup: bool = False
    k_multiplier: float = 1.0


def looks_like_followup(q: str) -> bool:
    ql = q.strip().lower()
    words = re.findall(r"[a-z']+", ql)
    if not words:
        return False
    if any(ql.startswith(s) for s in _FOLLOWUP_START):
        return True
    return len(words) <= 6 and bool(set(words) & _REFERRING)


def classify(q: str) -> str:
    ql = q.lower()
    if re.search(r"\b(compare|comparison|difference between|differ|versus|vs\.?|better than|compared to)\b", ql):
        return "comparison"
    if re.search(r"\b(if|suppose|assuming|given that|in case)\b.+\b(can|could|will|would|should|eligible|allowed|qualify)\b", ql) \
            or len(re.findall(r"\b(and|also|both|as well as)\b", ql)) >= 2 or ql.count("?") > 1:
        return "multi_hop"
    if re.search(r"\b(how (much|many|long|old)|what (is|are) the (minimum|maximum|limit|rate|percentage|amount|fee)|percent|%|ratio)\b", ql):
        return "numeric"
    if re.search(r"^(what (is|are|does)|define|meaning of|what do you mean by)\b", ql) and len(ql.split()) <= 8:
        return "definition"
    return "lookup"


def rule_decompose(q: str, intent: str) -> list[str]:
    """Cheap decomposition used when no LLM is configured."""
    if intent == "comparison":
        m = re.search(r"(?:between|compare)\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:\?|$| in | for | on )", q, re.I)
        if m:
            rest = q[m.end():].strip(" ?")
            a, b = m.group(1).strip(), m.group(2).strip()
            return [f"{a} {rest}".strip(), f"{b} {rest}".strip()]
        parts = re.split(r"\s+(?:vs\.?|versus)\s+", q, flags=re.I)
        if len(parts) == 2:
            return [p.strip(" ?") for p in parts]
    if intent == "multi_hop":
        parts = [p.strip(" ?,") for p in re.split(r"\?\s+|;\s+|,?\s+and also\s+|,?\s+and then\s+", q) if len(p.split()) >= 3]
        if len(parts) > 1:
            return parts
    return []


def route(q: str, history: list[dict] | None = None) -> Route:
    intent = classify(q)
    subs = rule_decompose(q, intent)
    mult = 1.5 if intent in ("comparison", "multi_hop") else 1.0
    return Route(intent, subs, bool(history) and looks_like_followup(q), mult)
